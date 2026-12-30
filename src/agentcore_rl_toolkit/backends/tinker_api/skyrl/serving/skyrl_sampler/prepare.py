"""Download and merge one version on this node (child process), and per-node preparation bookkeeping.

The node's leader worker starts ``python -m <package>.prepare <version> <status-file> [mode]``
(``NodePreparation``); the child downloads SkyRL's sampler archive, merges it into the
immutable base on CPU and writes the status file the node's workers read.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import REFRESH_MODES, is_model_name, load_settings, s3_location
from .merge import delta_names, merge_adapter

MAX_ARCHIVE_BYTES: int = 4 * 1024 * 1024 * 1024
STATUS_DIR: str = ".refresh"  # <merged_dir>/.refresh/<version>/<attempt>.json: per-attempt preparation results.


# --- Checkpoint storage: SkyRL sampler archives in S3 ---------------------------------


def s3_client() -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        config=Config(connect_timeout=10, read_timeout=60, retries={"mode": "standard", "max_attempts": 2}),
    )


def sampler_checkpoint_key(version: str, trainer_checkpoints_uri: str, client: Any) -> tuple[str, str]:
    """Find SkyRL's ``<model_id>/sampler_weights/<ckpt>.tar.gz`` for ``<model_id>_<ckpt>``.

    Both IDs may contain ``_``. Every split is checked; exactly one archive must exist.
    """
    from botocore.exceptions import ClientError

    bucket, prefix = s3_location(trainer_checkpoints_uri)
    found: list[str] = []
    for index, char in enumerate(version):
        model_id, checkpoint_id = version[:index], version[index + 1 :]
        if char != "_" or not is_model_name(model_id) or not is_model_name(checkpoint_id):
            continue
        key = "/".join(filter(None, (prefix, model_id, "sampler_weights", f"{checkpoint_id}.tar.gz")))
        try:
            client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            # Without s3:ListBucket, S3 reports a missing key as 403 rather than 404.
            if error.response.get("Error", {}).get("Code") not in ("403", "404", "NoSuchKey", "NotFound"):
                raise
            continue
        found.append(key)
    if len(found) != 1:
        raise LookupError(
            f"No unique readable SkyRL sampler checkpoint for model {version!r} "
            f"under {trainer_checkpoints_uri} (missing, ambiguous or access denied)"
        )
    return bucket, found[0]


def download_adapter(client: Any, bucket: str, key: str, directory: str | Path) -> Path:
    """Download and extract SkyRL's sampler archive into ``directory / "adapter"``; return that path."""
    archive, adapter = Path(directory) / "adapter.tar.gz", Path(directory) / "adapter"
    response = client.get_object(Bucket=bucket, Key=key)
    if not 0 < response["ContentLength"] <= MAX_ARCHIVE_BYTES:
        response["Body"].close()
        raise ValueError("Sampler archive must be between 1 byte and 4 GiB")
    with response["Body"] as stream, archive.open("wb") as output:
        shutil.copyfileobj(stream, output, 8 * 1024 * 1024)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(adapter, filter="data")
    return adapter


def prepare_adapter(
    version: str,
    *,
    base_checkpoint: str,
    merged_dir: str | Path,
    trainer_checkpoints_uri: str,
    client: Any = None,
    mode: str = "full",
) -> Path:
    """Publish ``<merged_dir>/<version>``: SkyRL's adapter for ``version`` merged into the immutable base."""
    merged_dir = Path(merged_dir).resolve(strict=True)
    target = version_dir(merged_dir, version)
    if target.exists():
        # merge_adapter publishes atomically, so an existing directory is complete. A full merge
        # replaces a delta of the same version that the resident model could not apply (it was never
        # staged: the API server prepares the full merge before blocking requests).
        if mode != "full" or delta_names(target) is None:
            return target
        shutil.rmtree(target)
    client = client if client is not None else s3_client()
    bucket, key = sampler_checkpoint_key(version, trainer_checkpoints_uri, client)
    with tempfile.TemporaryDirectory(dir=merged_dir, prefix=".adapter-") as temporary:
        adapter = download_adapter(client, bucket, key, temporary)
        # merge.adapter_targets checks the archive holds a plain LoRA adapter for this base.
        merge_adapter(base_checkpoint, adapter, target, mode=mode)
    return target


# --- Per-node preparation: the node leader's child process and its status files ----------


def version_dir(merged_dir: str | Path, version: str) -> Path:
    """``<merged_dir>/<version>`` for a requested model name; raises ``LookupError`` for any other name."""
    if not is_model_name(version):
        raise LookupError(f"{version!r} is not a SkyRL <model_id>_<checkpoint_id> name")
    return Path(merged_dir) / version


def status_path(merged_dir: str | Path, version: str, attempt: str) -> Path:
    """One preparation attempt's result; the middleware names each attempt with a new UUID."""
    return version_dir(Path(merged_dir) / STATUS_DIR, version) / f"{attempt}.json"


def write_status(path: Path, status: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(status))
    os.replace(temporary, path)  # Readers see either no file or a complete one.


def prepare_node(
    version: str, status_file: str | Path, environ: Mapping[str, str] = os.environ, mode: str | None = None
) -> dict[str, Any]:
    """Child-process entry point: prepare ``version`` on this node and write its status file.

    ``mode`` (``delta`` or ``full``) overrides ``ART_WEIGHT_REFRESH_MODE`` for this attempt.
    Every merge reads the node's immutable base, never an earlier merged version.
    """
    try:
        settings = load_settings(environ)
        checkpoint = prepare_adapter(
            version,
            base_checkpoint=settings.base_checkpoint,
            merged_dir=settings.merged_dir,
            trainer_checkpoints_uri=settings.trainer_checkpoints_uri,
            mode=mode or settings.mode,
        )
        status: dict[str, Any] = {"state": "ready", "checkpoint": str(checkpoint)}
    except Exception as exc:
        status = {"state": "failed", "error": f"{type(exc).__name__}: {exc}", "not_found": isinstance(exc, LookupError)}
    write_status(Path(status_file), status)
    return status


class NodePreparation:
    """The node leader's preparation child (``python -m <package>.prepare``); at most one runs per node.

    Only the leader worker holds one (see ``WeightRefreshWorker.leads_node``). The child runs outside
    the worker process: it does not block the engine loop, share the worker's random state, or keep
    the CPU model resident. An attempt that arrives while an earlier child runs starts after it.
    The child runs ``threads`` OpenMP/MKL threads (``Settings.prepare_threads``).
    """

    def __init__(self, threads: int) -> None:
        self.threads = threads
        self.running: tuple[Path, subprocess.Popen[bytes]] | None = None  # (status file, child)

    def poll(self, merged_dir: str | Path, version: str, attempt: str, mode: str | None = None) -> None:
        if self.running is not None:
            status_file, process = self.running
            code = process.poll()
            if code is None:
                return
            if not status_file.exists():  # The child died (for example, out of memory) before writing it.
                write_status(status_file, {"state": "failed", "error": f"Preparation exited with code {code}"})
            self.running = None
        status_file = status_path(merged_dir, version, attempt)
        if not status_file.exists():
            # As a module of this package, so the child imports it the way the worker did.
            command = [sys.executable, "-m", f"{__package__}.prepare", version, str(status_file)]
            threads = str(self.threads)
            env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
            self.running = (status_file, subprocess.Popen(command + ([mode] if mode else []), env=env))


def node_status(
    merged_dir: str | Path,
    version: str,
    attempt: str,
    mode: str | None = None,
    leader: NodePreparation | None = None,
) -> dict[str, Any]:
    """This node's preparation status; ``leader`` is the node leader's ``NodePreparation``, else None."""
    if mode is not None and mode not in REFRESH_MODES:
        return {"state": "failed", "error": f"Invalid refresh mode {mode!r}"}
    try:
        status_file = status_path(merged_dir, version, attempt)
    except LookupError as exc:
        return {"state": "failed", "error": str(exc), "not_found": True}
    if leader is not None:
        leader.poll(merged_dir, version, attempt, mode)
    try:
        return json.loads(status_file.read_text())
    except FileNotFoundError:
        return {"state": "preparing"}


def release_node(merged_dir: str | Path, base_checkpoint: str, version: str) -> None:
    """Delete this node's merged checkpoint and status files for a replaced version; never the base."""
    merged_dir = Path(merged_dir).resolve()
    try:
        old = version_dir(merged_dir, version)
    except LookupError:
        return
    shutil.rmtree(version_dir(merged_dir / STATUS_DIR, version), ignore_errors=True)
    if old.is_dir() and not old.is_symlink() and old.resolve() != Path(base_checkpoint).resolve():
        shutil.rmtree(old, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m skyrl_sampler.prepare <version> <status-file> [delta|full]``: see ``NodePreparation``."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] not in REFRESH_MODES):
        raise SystemExit("usage: python -m skyrl_sampler.prepare <version> <status-file> [delta|full]")
    version, status_file = argv[0], argv[1]
    mode = argv[2] if len(argv) == 3 else None
    return 0 if prepare_node(version, status_file, mode=mode)["state"] == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
