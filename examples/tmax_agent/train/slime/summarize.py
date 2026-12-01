"""Summarize slime runs: per-step metrics from train.log, per-rollout outcomes from the harness log.

Writes <run>/summary.json for each run and prints a side-by-side table.
"""

import argparse
import ast
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

import boto3

TIMESTAMP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")
METRIC = re.compile(r" - (rollout|perf|eval) (\d+): (\{.*\})")
CLAIM = re.compile(r"preopened=(\d) preopen_wait_s=([\d.]+) preopen_idle_s=([\d.]+) sid=(\S+)")
SESSION = re.compile(r"\[agentcore\] .*\bsid=([0-9a-f-]{36})")
CONTEXT_REJECTED = "maximum context length"


def epoch(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def parse_log(path):
    steps, evals, claims, context_errors, times, sessions = {}, {}, [], 0, [], set()
    for line in path.open(errors="replace"):
        match = TIMESTAMP.search(line)
        if match:
            times.append(epoch(match.group(1)))
        if session := SESSION.search(line):
            sessions.add(session.group(1))
        if metric := METRIC.search(line):
            kind, step, values = metric.group(1), int(metric.group(2)), ast.literal_eval(metric.group(3))
            if kind == "eval":
                evals[step] = values
            else:
                steps.setdefault(step, {}).update(values)
        elif claim := CLAIM.search(line):
            claims.append(
                {
                    "preopened": claim.group(1) == "1",
                    "wait_s": float(claim.group(2)),
                    "idle_s": float(claim.group(3)),
                    "session_id": claim.group(4),
                }
            )
        elif CONTEXT_REJECTED in line and "SGLangEngine" in line:
            context_errors += 1
    return {
        "steps": steps,
        "evals": evals,
        "claims": claims,
        "sglang_context_errors": context_errors,
        "sessions": sessions,
        "start": min(times) if times else None,
        "end": max(times) if times else None,
    }


def harness_rollouts(region, harness_arn, start, end, sessions):
    """The harness's records for this run's rollouts: the window bounds the query, the session ids
    logged by the trainer select the records, so a run started right after this one is excluded."""
    group = f"/aws/bedrock-agentcore/runtimes/{harness_arn.rsplit('/', 1)[-1]}-DEFAULT"
    logs = boto3.client("logs", region_name=region)
    kwargs = {
        "logGroupName": group,
        "startTime": int(start * 1000),
        "endTime": int(end * 1000),
        "filterPattern": '"tmax_rollout"',
    }
    records, seen = [], set()
    for page in logs.get_paginator("filter_log_events").paginate(**kwargs):
        for event in page["events"]:
            try:
                record = json.loads(event["message"])
            except json.JSONDecodeError:
                continue
            sid = record.get("session_id") if isinstance(record, dict) else None
            if sid in sessions and sid not in seen:
                seen.add(sid)
                records.append(record)
    return records


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def summarize(run_dir, region, harness_arn, test_ids):
    log = parse_log(run_dir / "train.log")
    rollouts = (
        harness_rollouts(region, harness_arn, log["start"] - 60, log["end"] + 900, log["sessions"])
        if log["start"]
        else []
    )
    train = [r for r in rollouts if r["task_id"] not in test_ids]
    test = [r for r in rollouts if r["task_id"] in test_ids]
    claims = log["claims"]
    hits = [c for c in claims if c["preopened"]]
    starts = [r["sandbox_start_s"] for r in train if r.get("sandbox_start_s") is not None]
    by_step = sorted(log["steps"].items())

    def mean(key):
        values = [v[key] for _, v in by_step if key in v]
        return (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0) if values else None

    summary = {
        "run": run_dir.name,
        "steps": len(by_step),
        "trainer_sessions": len(log["sessions"]),
        "wall_min": round((log["end"] - log["start"]) / 60, 1) if log["start"] else None,
        "step_time_s": mean("perf/step_time"),
        "rollout_time_s": mean("perf/rollout_time"),
        "actor_train_s": mean("perf/actor_train_time"),
        "raw_reward": mean("rollout/raw_reward"),
        "train_rollouts": len(train),
        "train_solved": sum(r["reward"] > 0 for r in train),
        "test_rollouts": len(test),
        "test_solved": sum(r["reward"] > 0 for r in test),
        "eval": log["evals"],
        "stop_reasons": {
            k: sum(r.get("stop_reason") == k for r in train) for k in {r.get("stop_reason") for r in train}
        },
        "harness_sandbox_start_s": {
            "n": len(starts),
            "median": quantile(starts, 0.5),
            "p95": quantile(starts, 0.95),
            "max": max(starts) if starts else None,
        },
        "claims": len(claims),
        "claim_hits": len(hits),
        "claim_wait_s": {
            "median": quantile([c["wait_s"] for c in claims], 0.5),
            "p95": quantile([c["wait_s"] for c in claims], 0.95),
            "max": max((c["wait_s"] for c in claims), default=None),
        },
        "preopen_idle_h": round(sum(c["idle_s"] for c in hits) / 3600, 2),
        "sglang_context_errors": log["sglang_context_errors"],
        "per_step": {
            s: {k: v.get(k) for k in ("perf/step_time", "perf/rollout_time", "rollout/raw_reward")} for s, v in by_step
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    (run_dir / "harness_rollouts.json").write_text(json.dumps(rollouts, indent=1) + "\n")
    return summary


def fmt(value):
    if isinstance(value, tuple):
        return f"{value[0]:.1f} ± {value[1]:.1f}"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--test-subset", type=Path, required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    harness_arn = json.loads(args.manifest.read_text())["harness_arn"]
    test_ids = {t["package"]["name"] for t in json.loads(args.test_subset.read_text())["tasks"]}
    summaries = [summarize(run, args.region, harness_arn, test_ids) for run in args.runs]
    rows = [
        "steps",
        "wall_min",
        "step_time_s",
        "rollout_time_s",
        "actor_train_s",
        "raw_reward",
        "train_rollouts",
        "train_solved",
        "test_rollouts",
        "test_solved",
        "claims",
        "claim_hits",
        "claim_wait_s",
        "harness_sandbox_start_s",
        "preopen_idle_h",
        "sglang_context_errors",
        "stop_reasons",
    ]
    width = max(len(s["run"]) for s in summaries) + 2
    print("metric".ljust(24) + "".join(s["run"].ljust(width) for s in summaries))
    for row in rows:
        print(row.ljust(24) + "".join(fmt(s[row]).ljust(width) for s in summaries))


if __name__ == "__main__":
    main()
