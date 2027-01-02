"""The files only the grader reads stay out of the agent's workspace.

Run `python -m pytest tests` from the example's directory.
"""

import shutil
from pathlib import Path

import pytest
import utils
from preprocess import upload_task


class LocalS3:
    """The S3 calls preprocess.py and utils.py make, on a local directory."""

    def __init__(self, root: Path):
        self.root = root

    def upload_file(self, filename, bucket, key):
        (self.root / bucket / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(filename, self.root / bucket / key)

    def head_object(self, Bucket, Key):
        assert (self.root / Bucket / Key).exists()

    def download_file(self, bucket, key, filename):
        shutil.copy(self.root / bucket / key, filename)


@pytest.fixture
def testbed(tmp_path, monkeypatch):
    """Package a task with preprocess.py, unpack it with setup_testbed, and return the testbed."""
    task = tmp_path / "task"
    for name, text in {
        "subtasks/0.json": "{}",
        "testbed/data/score.txt": "original",
        "reference/score.txt": "expected",
    }.items():
        (task / name).parent.mkdir(parents=True, exist_ok=True)
        (task / name).write_text(text)
    s3 = LocalS3(tmp_path / "s3")
    upload_task(s3, str(task), "1-1", "bucket", "officebench")

    monkeypatch.setattr(utils.boto3, "client", lambda service: s3)
    monkeypatch.setattr(utils, "TESTBED_DIR", str(tmp_path / "testbed"))
    utils.setup_testbed("s3://bucket/officebench/1-1/testbed.tar.gz")
    return tmp_path / "testbed"


def test_setup_leaves_out_the_grading_files(testbed):
    assert sorted(p.name for p in testbed.iterdir()) == ["calendar", "data", "emails"]
    assert (testbed / "data/score.txt").read_text() == "original"


def test_grading_files_come_from_the_archive(testbed):
    (testbed / "data/score.txt").write_text("edited by the agent")
    (testbed / "reference").mkdir()
    (testbed / "reference/score.txt").write_text("written by the agent")
    (testbed / "cache").symlink_to(testbed / "data")

    utils.add_grading_files("s3://bucket/officebench/1-1/testbed.tar.gz")

    assert (testbed / "reference/score.txt").read_text() == "expected"
    assert (testbed / "cache/data/score.txt").read_text() == "original"
    assert (testbed / "data/score.txt").read_text() == "edited by the agent"


def test_links_to_the_grading_files_are_removed(testbed, tmp_path):
    reference = testbed / "reference"
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/score.txt").symlink_to(reference / "score.txt")
    (testbed / "reference2").mkdir()
    links = {
        "data/file.txt": reference / "score.txt",
        "data/relative.txt": "../reference/score.txt",
        "data/folder": reference,
        "data/outside": tmp_path / "outside",
        "data/kept.txt": "score.txt",
        "data/kept": testbed / "reference2",
    }
    for name, target in links.items():
        (testbed / name).symlink_to(target)

    utils.add_grading_files("s3://bucket/officebench/1-1/testbed.tar.gz")

    assert sorted(p.name for p in (testbed / "data").iterdir()) == ["kept", "kept.txt", "score.txt"]
