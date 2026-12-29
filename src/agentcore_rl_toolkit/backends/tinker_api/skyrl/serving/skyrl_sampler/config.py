"""Weight refresh settings and shared names (every process)."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_NAME_CHARS: re.Pattern[str] = re.compile(r"[A-Za-z0-9_-]+")

REFRESH_MODES: tuple[str, ...] = ("delta", "full")


@dataclass(frozen=True)
class Settings:
    """This node's sampler settings, from ``load_settings``."""

    # This host's working directory for merged checkpoints, and its immutable base checkpoint.
    merged_dir: str
    base_checkpoint: str
    # The GPU trainer's SkyRL --checkpoints-base in S3, holding sampler archives. boto3 finds the
    # region as usual (AWS_REGION or the host's AWS configuration).
    trainer_checkpoints_uri: str
    # delta: merge and reload only the adapter's target tensors (full merge if unsupported).
    mode: str
    # For serving profiles whose sampler returns only each sampled token's logprob; see
    # middleware.prepare_request.
    sampled_logprobs_only: bool
    # OpenMP threads of the preparation child, which would otherwise inherit the worker's (one on
    # vLLM-Neuron). Default: half the CPUs, one per physical core on trn2.48xlarge (the merge was
    # slower on all 192 hardware threads, and the engines keep serving while it runs).
    prepare_threads: int


def is_model_name(name: object) -> bool:
    """Whether ``name`` may be a requested model name or one of its two IDs.

    SkyRL requests ``<model_id>_<checkpoint_id>``, and both IDs use these characters. The name
    becomes the version's directory and S3 archive name, so every character must be a letter,
    digit, ``_`` or ``-``: no ``/``, ``.``, whitespace or empty name.
    """
    return isinstance(name, str) and _NAME_CHARS.fullmatch(name) is not None


def load_settings(environ: Mapping[str, str] = os.environ) -> Settings:
    """Read and validate the sampler's settings from the environment; raises at ``vllm serve`` startup."""
    names = ("ART_MERGED_CHECKPOINTS_DIR", "ART_BASE_CHECKPOINT", "ART_TRAINER_CHECKPOINTS_URI")
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ValueError(f"Weight refresh requires {', '.join(missing)}")
    mode = environ.get("ART_WEIGHT_REFRESH_MODE") or "delta"
    if mode not in REFRESH_MODES:
        raise ValueError(f"ART_WEIGHT_REFRESH_MODE must be one of {', '.join(REFRESH_MODES)}")
    sampled_logprobs_only = environ.get("ART_SAMPLED_LOGPROBS_ONLY") or "0"
    if sampled_logprobs_only not in ("0", "1"):
        raise ValueError("ART_SAMPLED_LOGPROBS_ONLY must be 0 or 1")
    trainer_checkpoints_uri = environ["ART_TRAINER_CHECKPOINTS_URI"]
    s3_location(trainer_checkpoints_uri)
    prepare_threads = environ.get("ART_PREPARE_THREADS") or str(max(1, (os.cpu_count() or 1) // 2))
    if not prepare_threads.isdecimal() or int(prepare_threads) < 1:
        raise ValueError("ART_PREPARE_THREADS must be a positive integer")
    return Settings(
        merged_dir=str(Path(environ["ART_MERGED_CHECKPOINTS_DIR"]).resolve(strict=True)),
        base_checkpoint=str(Path(environ["ART_BASE_CHECKPOINT"]).resolve(strict=True)),
        trainer_checkpoints_uri=trainer_checkpoints_uri,
        mode=mode,
        sampled_logprobs_only=sampled_logprobs_only == "1",
        prepare_threads=int(prepare_threads),
    )


def s3_location(uri: str) -> tuple[str, str]:
    """(bucket, key prefix) of SkyRL's ``s3://bucket[/prefix]`` checkpoints base.

    Split as SkyRL's cloudpathlib does, so both name the same objects: the bucket is the text up to
    the first ``/`` and the prefix is the rest, without empty segments (``?``, ``#`` and ``:`` are
    ordinary key characters). S3 itself rejects an invalid bucket name.
    """
    bucket, _, path = uri.removeprefix("s3://").partition("/") if uri.startswith("s3://") else ("", "", "")
    if not bucket:
        raise ValueError("Checkpoint storage must be an s3://bucket[/prefix] URI")
    return bucket, "/".join(part for part in path.split("/") if part)
