"""Write SealQA's Seal-Hard tasks (254) as invocation payloads, one JSON line each with task_id (the row index), from
the Hugging Face dataset vtllms/sealqa at a pinned revision; with N, only N tasks drawn with seed 0.

    python -m search_agent.sealqa.tasks OUT.jsonl [N]        (needs the sealqa extra: pip install -e ".[sealqa]")
"""

import json
import random
import sys
from pathlib import Path

REPO, REVISION = "vtllms/sealqa", "0c298f5"


def main(out: Path, n: int | None = None):
    from datasets import load_dataset

    rows = load_dataset(REPO, data_files="seal-hard.parquet", revision=REVISION, split="train")
    tasks = [{"task_id": i, "question": r["question"], "gold": r["answer"]} for i, r in enumerate(rows)]
    if n:
        keep = set(random.Random(0).sample(range(len(tasks)), n))
        tasks = [t for t in tasks if t["task_id"] in keep]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"{len(tasks)} tasks -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
