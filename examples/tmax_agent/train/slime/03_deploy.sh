#!/usr/bin/env bash
# Step 3: create (or update) the harness Runtime and one Runtime per task in the manifest.
# Runtimes that already exist under the same name are reused. Writes each Runtime ARN
# into $WORK_DIR/manifest.json as it becomes READY, so an interrupted run can be resumed.
source "$(dirname "$0")/common.sh"
require TMAX_CONFIG WORK_DIR
DEPLOY_JOBS="${DEPLOY_JOBS:-4}"
[ -f "$MANIFEST" ] || { echo "Run 02_prepare.sh first ($MANIFEST is missing)." >&2; exit 2; }

uv run --script "$TMAX_DIR/deploy.py" --config "$TMAX_CONFIG" --manifest "$MANIFEST" \
  --jobs "$DEPLOY_JOBS" 2>&1 | tee "$WORK_DIR/deploy.log"

python3 - "$MANIFEST" <<'EOF'
import json, sys
manifest = json.load(open(sys.argv[1]))
missing = [t["task_id"] for t in manifest["tasks"] if not t.get("runtime_arn")]
print(f"Harness: {manifest.get('harness_arn')}")
print(f"Task Runtimes: {len(manifest['tasks']) - len(missing)} READY, {len(missing)} missing")
sys.exit(1 if missing or not manifest.get("harness_arn") else 0)
EOF
