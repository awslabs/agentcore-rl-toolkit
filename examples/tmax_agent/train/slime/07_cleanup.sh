#!/usr/bin/env bash
# Step 7: delete the task Runtimes listed in the manifest. Pass --harness to delete the
# harness Runtime too. ECR images and S3 verifiers are kept; delete them separately if needed.
# Deleting a Runtime ends its sessions, including pre-opened ones a crashed trainer left behind.
source "$(dirname "$0")/common.sh"
require WORK_DIR AWS_REGION
[ -f "$MANIFEST" ] || { echo "No manifest at $MANIFEST" >&2; exit 2; }
WITH_HARNESS=0
[ "${1:-}" = "--harness" ] && WITH_HARNESS=1

COUNT=$(python3 -c "
import json, sys
m = json.load(open(sys.argv[1]))
print(sum(bool(t.get('runtime_arn')) for t in m['tasks']) + (sys.argv[2] == '1' and bool(m.get('harness_arn'))))
" "$MANIFEST" "$WITH_HARNESS")
# Read the answer from the terminal, not stdin, so the prompt works when stdin is redirected.
read -r -p "Delete $COUNT Runtime(s) recorded in $MANIFEST ($AWS_REGION)? Type 'delete' to confirm: " ANSWER </dev/tty
[ "$ANSWER" = delete ] || { echo "Aborted."; exit 1; }

uv run --no-project --with boto3 python - "$MANIFEST" "$AWS_REGION" "$WITH_HARNESS" <<'EOF'
import json, sys, time
import boto3
manifest_path, region, with_harness = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
manifest = json.load(open(manifest_path))
client = boto3.client("bedrock-agentcore-control", region_name=region)
arns = [t["runtime_arn"] for t in manifest["tasks"] if t.get("runtime_arn")]
if with_harness and manifest.get("harness_arn"):
    arns.append(manifest["harness_arn"])
for arn in arns:
    try:
        client.delete_agent_runtime(agentRuntimeId=arn.rsplit("/", 1)[-1])
        print(f"Deleted {arn}")
    except client.exceptions.ResourceNotFoundException:
        print(f"Already gone: {arn}")
    time.sleep(1)
for task in manifest["tasks"]:
    task.pop("runtime_arn", None)
if with_harness:
    manifest.pop("harness_arn", None)
with open(manifest_path + ".tmp", "w") as f:
    json.dump(manifest, f, indent=2)
import os
os.replace(manifest_path + ".tmp", manifest_path)
EOF
