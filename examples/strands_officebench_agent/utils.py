import json
import logging
import os
import shutil
import tarfile

import boto3
from models import TaskConfig

logger = logging.getLogger(__name__)

TESTBED_DIR = "/testbed"

# Top-level archive directories that only the grader reads: reference/ holds the expected
# files and cache/ the original ones. The agent must not find them in its workspace.
GRADING_DIRS = ("reference", "cache")


def parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"{s3_uri} does not start with s3://")
    _, _, bucket_and_key = s3_uri.partition("s3://")
    bucket, _, key = bucket_and_key.partition("/")
    return bucket, key


def load_task_from_s3(task_uri: str) -> dict:
    """Download task config JSON from S3, validate its shape, and return as dict.

    The task config is untrusted (task_uri comes from the invocation payload).
    We validate it against TaskConfig before use so that `task` is guaranteed to
    be a string — it is handed to an agent holding shell + ALL_TOOLS — and the
    evaluation list is well-formed. A malformed config raises a pydantic
    ValidationError, which the entrypoint surfaces as an error result instead of
    letting a non-string/content-block value reach the agent.
    """
    s3 = boto3.client("s3")
    bucket, key = parse_s3_uri(task_uri)
    response = s3.get_object(Bucket=bucket, Key=key)
    content = response["Body"].read().decode("utf-8")
    task_config = json.loads(content)
    # Validate shape; raises pydantic.ValidationError on malformed configs.
    TaskConfig(**task_config)
    return task_config


def _extract_testbed(testbed_uri: str | None, *, grading: bool) -> bool:
    """Download the testbed tar.gz and extract its GRADING_DIRS, or everything else, into /testbed/.

    Returns False if there is no archive (not all tasks have testbed data).
    """
    if not testbed_uri:
        return False

    from botocore.exceptions import ClientError

    s3 = boto3.client("s3")
    bucket, key = parse_s3_uri(testbed_uri)
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] == "404":
            logger.info(f"No testbed archive at {testbed_uri}")
            return False
        raise

    tar_path = "/tmp/testbed.tar.gz"
    s3.download_file(bucket, key, tar_path)

    # Extract tar.gz — the archive should contain the testbed contents
    # (data/, calendar/, emails/ directories). The archive is fetched from an
    # attacker-influenceable S3 URI, so use filter="data" (Python 3.9+) to reject
    # members with absolute paths or ".." traversal that would escape TESTBED_DIR
    # (CVE-2007-4559).
    os.makedirs(TESTBED_DIR, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if (os.path.normpath(m.name).split("/")[0] in GRADING_DIRS) == grading]
        tar.extractall(path=TESTBED_DIR, members=members, filter="data")

    os.remove(tar_path)
    return True


def clear_grading_paths(testbed_dir: str) -> None:
    """Remove what the agent left at GRADING_DIRS, and its links that could lead there."""
    root = os.path.realpath(testbed_dir)
    grading = [os.path.join(root, name) for name in GRADING_DIRS]
    for path in grading:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)

    # A link into these directories would make the expected file pass as the agent's result.
    # A link out of the testbed can lead to another link that does the same.
    for folder, dirs, files in os.walk(root):
        for name in dirs + files:
            path = os.path.join(folder, name)
            if not os.path.islink(path):
                continue
            target = os.path.realpath(path) + os.sep
            if not target.startswith(root + os.sep) or any(target.startswith(g + os.sep) for g in grading):
                os.remove(path)


def add_grading_files(testbed_uri: str | None) -> None:
    """Extract GRADING_DIRS into /testbed/. Call it after the agent is done, before the reward."""
    clear_grading_paths(TESTBED_DIR)
    _extract_testbed(testbed_uri, grading=True)


def setup_testbed(testbed_uri: str | None) -> str:
    """Set up the testbed directory.

    If testbed_uri is provided, downloads and extracts tar.gz from S3 into /testbed/,
    without GRADING_DIRS (see add_grading_files).
    Otherwise, creates empty /testbed/{data,calendar,emails} directories.

    Returns the testbed directory path.
    """
    # Clean up existing testbed contents (keep the directory itself,
    # which may be owned by root in Docker)
    if os.path.exists(TESTBED_DIR):
        for entry in os.listdir(TESTBED_DIR):
            entry_path = os.path.join(TESTBED_DIR, entry)
            if os.path.isdir(entry_path):
                shutil.rmtree(entry_path)
            else:
                os.remove(entry_path)

    if _extract_testbed(testbed_uri, grading=False):
        logger.info(f"Extracted testbed from {testbed_uri} to {TESTBED_DIR}")
    else:
        logger.info("No testbed data, using empty testbed directories")

    # Ensure standard directories exist
    os.makedirs(os.path.join(TESTBED_DIR, "data"), exist_ok=True)
    os.makedirs(os.path.join(TESTBED_DIR, "calendar"), exist_ok=True)
    os.makedirs(os.path.join(TESTBED_DIR, "emails"), exist_ok=True)

    logger.info(f"Testbed contents: {os.listdir(TESTBED_DIR)}")
    return TESTBED_DIR
