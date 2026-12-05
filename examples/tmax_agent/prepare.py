"""Build sandboxd overlays from reviewed, downloaded Harbor task bundles."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SANDBOX_PORT = 11000


def write_json(path, value):
    """Replace ``path`` atomically, so an interrupted write never leaves a truncated manifest."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def reproducible(info):
    """Drop file times and owners from an archive entry; a re-download must not change the hash."""
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def command(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def build(context, repository, tag, ecr):
    uri = f"{repository}:{tag}"
    try:
        ecr.describe_images(repositoryName=repository.split("/", 1)[1], imageIds=[{"imageTag": tag}])
        print(f"Reusing {uri}", flush=True)
        return uri
    except ecr.exceptions.ImageNotFoundException:
        pass
    command(
        "docker",
        "buildx",
        "build",
        "--platform",
        "linux/arm64",
        "--provenance=false",
        "--load",
        "-t",
        uri,
        str(context),
    )
    command("docker", "push", uri)
    return uri


def prepare_task(task_dir, binary, repository, bucket, s3, ecr, scratch):
    config = tomllib.loads((task_dir / "task.toml").read_text())
    source = json.loads((task_dir / "SOURCE.json").read_text())
    context = scratch / task_dir.name
    # The build context contains only environment/, never instruction/tests/solution.
    shutil.copytree(task_dir / "environment", context)
    shutil.copy2(binary, context / "agentcore-sandboxd")
    with (context / "Dockerfile").open("a") as dockerfile:
        dockerfile.write(
            "\nENV TMPDIR=/var/tmp\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
            "RUN mkdir -p /workspace /output /logs/verifier /root && ([ -d /app ] || ln -sf /workspace /app)\n"
            "WORKDIR /app\n"
            "COPY --chmod=755 agentcore-sandboxd /usr/local/bin/agentcore-sandboxd\n"
            f"EXPOSE {SANDBOX_PORT}\n"
            f'CMD ["/usr/local/bin/agentcore-sandboxd", "--listen", "0.0.0.0:{SANDBOX_PORT}"]\n'
        )
    digest = hashlib.sha256()
    for file in sorted(context.rglob("*")):
        if file.is_file():
            digest.update(str(file.relative_to(context)).encode())
            digest.update(file.read_bytes())
    image = build(context, repository, f"{task_dir.name}-{digest.hexdigest()[:12]}", ecr)
    archive = scratch / f"{task_dir.name}.tar.gz"
    # A fixed gzip timestamp keeps the archive hash, and so its S3 key, stable across reruns.
    with open(archive, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            tar.add(task_dir / "tests", arcname="tests", filter=reproducible)
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    key = f"tmax/verifiers/{task_dir.name}/{archive_hash}.tar.gz"
    s3.upload_file(str(archive), bucket, key)
    return {
        "task_id": task_dir.name,
        "source": source,
        "image_uri": image,
        "serving_port": SANDBOX_PORT,
        "instruction": (task_dir / "instruction.md").read_text(),
        "verifier_key": key,
        "verifier_sha256": archive_hash,
        "agent_timeout": config["agent"]["timeout_sec"],
        "verifier_timeout": int(config["verifier"]["timeout_sec"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, help="task images built concurrently")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="record a failed task under failed_tasks in the manifest and continue with the others",
    )
    parser.add_argument("tasks", type=Path, nargs="+")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    s3 = boto3.client("s3", region_name=config["verifier_region"])
    # One client shared by all build threads: clients are thread-safe, client creation is not.
    ecr = boto3.client("ecr", region_name=config["repository"].split(".")[3])
    # Runtime ARNs from an earlier deploy survive a rebuild of the manifest.
    previous = json.loads(args.output.read_text()) if args.output.exists() else {}
    previous_arns = {t["task_id"]: t["runtime_arn"] for t in previous.get("tasks", []) if t.get("runtime_arn")}
    with tempfile.TemporaryDirectory(prefix="tmax-build-") as tmp:
        scratch = Path(tmp)
        binary = scratch / "agentcore-sandboxd"
        command(
            "go",
            "build",
            "-ldflags",
            "-s -w",
            "-o",
            str(binary),
            ".",
            cwd=ROOT / "sandboxd",
            env={**os.environ, "GOOS": "linux", "GOARCH": "arm64", "CGO_ENABLED": "0"},
        )
        harness = scratch / "harness"
        harness.mkdir()
        for name in ("Dockerfile", "app.py", "harness.py"):
            shutil.copy2(HERE / name, harness / name)
        digest = hashlib.sha256()
        for file in sorted(harness.iterdir()):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
        manifest = {
            "harness_image": build(harness, config["repository"], f"harness-{digest.hexdigest()[:12]}", ecr),
            "tasks": [],
        }
        if previous.get("harness_arn"):
            manifest["harness_arn"] = previous["harness_arn"]
        results = {}
        lock = threading.Lock()

        def prepare_one(task):
            try:
                entry = prepare_task(task, binary, config["repository"], config["verifier_bucket"], s3, ecr, scratch)
                if task.name in previous_arns:
                    entry["runtime_arn"] = previous_arns[task.name]
            except Exception as exc:
                if not args.keep_going:
                    raise
                print(f"Failed {task.name}: {exc}", flush=True)
                entry = {"task_id": task.name, "error": f"{type(exc).__name__}: {exc}"}
            with lock:
                results[task] = entry
                # Keep the command-line order, so reruns produce the same manifest.
                done = [results[t] for t in args.tasks if t in results]
                manifest["tasks"] = [e for e in done if "error" not in e]
                manifest["failed_tasks"] = [e for e in done if "error" in e]
                write_json(args.output, manifest)

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            list(pool.map(prepare_one, args.tasks))
        if manifest.get("failed_tasks"):
            print(f"{len(manifest['failed_tasks'])} task(s) failed; see failed_tasks in {args.output}", flush=True)


if __name__ == "__main__":
    main()
