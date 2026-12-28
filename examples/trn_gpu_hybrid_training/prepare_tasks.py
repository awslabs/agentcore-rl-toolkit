"""Write this example's task files from AppWorld's split lists.

- ``appworld_train_4_epochs.jsonl``: AppWorld's ``train`` tasks four times, each pass shuffled with
  ``random.Random(epoch)``. ART's training loop reads ``steps * batch_size`` rows in file order and has
  no notion of epochs, so the epochs are written out as rows.
- ``appworld_dev.jsonl``: the ``dev`` tasks in AppWorld's order, for in-loop evaluation.

Each row is one agent payload, ``{"task_id": ...}``. Both files are written next to this script, where
``config.tinker.json.example`` names them. Only the standard library is needed.

Usage, from any directory:
    python prepare_tasks.py [--datasets PATH]
PATH is AppWorld's ``data/datasets`` directory (default: the AppWorld example's, which
``appworld download data`` creates; see ../strands_appworld_agent/README.md).
"""

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPOCHS = 4
TRAIN_FILE = HERE / "appworld_train_4_epochs.jsonl"
DEV_FILE = HERE / "appworld_dev.jsonl"


def read_split(datasets: Path, split: str) -> list[str]:
    path = datasets / f"{split}.txt"
    if not path.is_file():
        raise SystemExit(
            f"{path} not found. Run `appworld download data` as in ../strands_appworld_agent/README.md, "
            "or pass --datasets with AppWorld's data/datasets directory."
        )
    return path.read_text().split()


def write_rows(path: Path, task_ids: list[str]) -> None:
    path.write_text("".join(json.dumps({"task_id": task_id}) + "\n" for task_id in task_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--datasets",
        type=Path,
        default=HERE.parent / "strands_appworld_agent" / "data" / "datasets",
        help="AppWorld's data/datasets directory, holding train.txt and dev.txt",
    )
    args = parser.parse_args()
    train, dev = read_split(args.datasets, "train"), read_split(args.datasets, "dev")

    rows: list[str] = []
    for epoch in range(EPOCHS):
        shuffled = list(train)
        random.Random(epoch).shuffle(shuffled)
        rows += shuffled
    write_rows(TRAIN_FILE, rows)
    write_rows(DEV_FILE, dev)
    print(f"{TRAIN_FILE.name}: {len(rows)} rows ({len(train)} train tasks x {EPOCHS} epochs)")
    print(f"{DEV_FILE.name}: {len(dev)} rows")

    # The loop stops at startup if the dataset has fewer than steps * batch_size rows.
    config_path = HERE / "config.tinker.json"
    if not config_path.is_file():
        config_path = HERE / "config.tinker.json.example"
    config = json.loads(config_path.read_text())
    needed = config["steps"] * config["batch_size"]
    if len(rows) < needed:
        raise SystemExit(
            f"{config_path.name} needs {needed} rows (steps x batch_size); {TRAIN_FILE.name} has {len(rows)}"
        )


if __name__ == "__main__":
    main()
