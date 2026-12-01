#!/usr/bin/env bash
# Step 6: summarize one or more runs and compare them side by side.
#   bash 06_summarize.sh "$WORK_DIR"/runs/preopen_* "$WORK_DIR"/runs/baseline_*
# Reads <run>/train.log and the harness's tmax_rollout records in CloudWatch Logs.
# Output: <run>/summary.json and <run>/harness_rollouts.json for each run.
source "$(dirname "$0")/common.sh"
require WORK_DIR AWS_REGION SUBSET_TEST
[ $# -ge 1 ] || { echo "usage: $0 RUN_DIR [RUN_DIR ...]" >&2; exit 2; }

RUNS=()
for run in "$@"; do
  [[ "$run" = /* ]] || run="$CALLER_DIR/$run"
  [ -f "$run/train.log" ] || { echo "Skipping $run: no train.log" >&2; continue; }
  RUNS+=("$run")
done
[ ${#RUNS[@]} -ge 1 ] || { echo "No run directory with a train.log." >&2; exit 2; }

uv run --no-project --with boto3 python "$RECIPE_DIR/summarize.py" \
  --manifest "$MANIFEST" --test-subset "$SUBSET_TEST" --region "$AWS_REGION" "${RUNS[@]}"
