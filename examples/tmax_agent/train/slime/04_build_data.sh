#!/usr/bin/env bash
# Step 4: write the slime datasets from the deployed manifest.
# Output: $WORK_DIR/data/train.jsonl and $WORK_DIR/data/test.jsonl
source "$(dirname "$0")/common.sh"
require WORK_DIR SUBSET_TRAIN SUBSET_TEST
[ -f "$MANIFEST" ] || { echo "Run 02_prepare.sh and 03_deploy.sh first." >&2; exit 2; }

python3 "$RECIPE_DIR/build_data.py" --manifest "$MANIFEST" \
  --train-subset "$SUBSET_TRAIN" --test-subset "$SUBSET_TEST" \
  --output-dir "$WORK_DIR/data" --agent-timeout-cap "${AGENT_TIMEOUT_CAP:-0}" --max-steps "${MAX_STEPS:-0}" \
  --exclude ${EXCLUDE_TRAIN:-}
