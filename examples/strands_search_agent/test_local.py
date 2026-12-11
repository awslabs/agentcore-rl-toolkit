"""Run a search agent locally, without AgentCore Runtime: the episode runs in this process.

The web agents need SEARCH_GATEWAY_URL and AWS credentials for Bedrock and the gateway; HSCodeComp also needs the HTS
tables and the ruling corpus (data/hscodecomp/).

    python test_local.py --tasks tasks.jsonl --model_id us.anthropic.claude-opus-5 \
        --bedrock_fields '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}'
"""

import argparse
import json
from pathlib import Path

from search_agent.hscodecomp import agent as hscodecomp_agent
from search_agent.livebrowsecomp import agent as livebrowsecomp_agent
from search_agent.sealqa import agent as sealqa_agent

BENCHMARKS = {  # benchmark -> run(payload)
    "hscodecomp": hscodecomp_agent.run,
    "livebrowsecomp": livebrowsecomp_agent.run,
    "sealqa": sealqa_agent.run,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="hscodecomp", choices=sorted(BENCHMARKS))
    parser.add_argument("--tasks", type=Path, required=True, help="JSONL of task payloads (task_id, question, gold)")
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--base_url", help="OpenAI-compatible endpoint; without it, model_id is a Bedrock model")
    parser.add_argument("--bedrock_fields", type=json.loads, help="additionalModelRequestFields of a Bedrock model")
    args = parser.parse_args()
    config = {"model_id": args.model_id, "base_url": args.base_url, "bedrock_fields": args.bedrock_fields}
    run = BENCHMARKS[args.benchmark]
    for task in (json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()):
        result = run({**task, "_config": config})
        print(
            json.dumps(
                {
                    "task_id": task["task_id"],
                    "gold": task["gold"],
                    **{k: result[k] for k in ("reward", "stop", "turns")},
                }
            )
        )


if __name__ == "__main__":
    main()
