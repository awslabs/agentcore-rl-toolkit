"""Run a search agent locally, without AgentCore Runtime: the episode runs in this process.

The web agents need SEARCH_GATEWAY_URL and AWS credentials for Bedrock and the gateway; HSCodeComp also needs the HTS
tables and the ruling corpus (data/hscodecomp/).

    python test_local.py --tasks tasks.jsonl --model_id us.anthropic.claude-opus-5 \
        --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'
"""

import argparse
import importlib
import json
from pathlib import Path

BENCHMARKS = ("hscodecomp", "livebrowsecomp", "sealqa", "widesearch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="hscodecomp", choices=BENCHMARKS)
    parser.add_argument("--tasks", type=Path, required=True, help="JSONL of task payloads")
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--base_url", help="OpenAI-compatible endpoint; without it, model_id is a Bedrock model")
    parser.add_argument("--bedrock_fields", type=json.loads, help="additionalModelRequestFields of a Bedrock model")
    args = parser.parse_args()
    config = {"model_id": args.model_id, "base_url": args.base_url, "bedrock_fields": args.bedrock_fields}
    run = importlib.import_module(f"search_agent.{args.benchmark}.agent").run
    for task in (json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()):
        result = run({**task, "_config": config})
        print(
            json.dumps(
                {
                    "task_id": task["task_id"],
                    "gold": task.get("gold"),
                    **{k: result[k] for k in ("reward", "metrics", "stop", "turns") if k in result},
                }
            )
        )


if __name__ == "__main__":
    main()
