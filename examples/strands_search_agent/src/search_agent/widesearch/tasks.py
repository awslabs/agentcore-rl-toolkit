"""Write WideSearch's 100 English tasks as invocation payloads, one JSON line each with task_id, from the Hugging Face
dataset ByteDance-Seed/WideSearch at a pinned revision, with their gold tables; with N, only N tasks drawn with seed 0.

    python -m search_agent.widesearch.tasks OUT.jsonl [N]        (needs the widesearch extra)
"""

import json
import random
import sys
from pathlib import Path

REPO, REVISION = "ByteDance-Seed/WideSearch", "6531a7e"


def download(name: str) -> str:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION)).read_text()


def main(out: Path, n: int | None = None):
    rows = [json.loads(line) for line in download("widesearch.jsonl").splitlines() if line.strip()]
    rows = [r for r in rows if r["language"] == "en"]
    if n:
        keep = set(random.Random(0).sample([r["instance_id"] for r in rows], n))
        rows = [r for r in rows if r["instance_id"] in keep]
    tasks = [
        {
            "task_id": r["instance_id"],
            "question": r["query"],
            "evaluation": json.loads(r["evaluation"]) if isinstance(r["evaluation"], str) else r["evaluation"],
            "gold_csv": download(f"widesearch_gold/{r['instance_id']}.csv"),
        }
        for r in rows
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"{len(tasks)} tasks -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
