"""Write slime train/test JSONL from a deployed manifest and the two subset files.

Each row carries the harness payload ``{"task": <manifest entry>}`` in ``metadata.payload``
(the slime backend's dataset contract) and the instruction as a chat prompt.
"""

import argparse
import json
from pathlib import Path


def names(subset):
    return {task["package"]["name"] for task in json.loads(Path(subset).read_text())["tasks"]}


def row(task, agent_timeout_cap, max_steps):
    task = dict(task)
    if agent_timeout_cap:
        task["agent_timeout"] = min(task["agent_timeout"], agent_timeout_cap)
    if max_steps:
        task["max_steps"] = max_steps
    return {
        "prompt": [{"role": "user", "content": task["instruction"]}],
        "label": "",
        "metadata": {"payload": {"task": task}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-subset", type=Path, required=True)
    parser.add_argument("--test-subset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--agent-timeout-cap", type=float, default=0, help="seconds; applies to train rows; 0 = off")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="agent turns; applies to train rows; 0 = harness default"
    )
    parser.add_argument("--exclude", nargs="*", default=[], help="task names left out of the train rows")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    deployed = {task["task_id"]: task for task in manifest["tasks"] if task.get("runtime_arn")}
    train, test = names(args.train_subset), names(args.test_subset)
    unknown = set(args.exclude) - train
    if unknown:
        raise SystemExit(f"--exclude names not in the train subset: {sorted(unknown)}")
    train -= set(args.exclude)
    if train & test:
        raise SystemExit(f"Tasks in both subsets: {sorted(train & test)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    limits = {"train": (args.agent_timeout_cap, args.max_steps), "test": (0, 0)}
    for split, wanted in (("train", train), ("test", test)):
        rows = [row(deployed[name], *limits[split]) for name in sorted(wanted) if name in deployed]
        missing = sorted(wanted - deployed.keys())
        path = args.output_dir / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{path}: {len(rows)} rows" + (f"; not deployed, skipped: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
