#!/usr/bin/env bash
# Step 2: build the harness image and one arm64 sandboxd image per task, push them to ECR,
# and upload each task's verifier to S3. Images whose tag already exists in ECR are reused,
# so rerunning after a failure only builds what is missing.
# Output: $WORK_DIR/manifest.json (tasks that built) and its failed_tasks list.
source "$(dirname "$0")/common.sh"
require TMAX_CONFIG WORK_DIR SUBSET_TRAIN SUBSET_TEST
PREPARE_JOBS="${PREPARE_JOBS:-4}"

# prepare.py cross-compiles sandboxd with Go; use a user-local toolchain if one exists.
if ! command -v go >/dev/null && [ -x "$HOME/.local/go/bin/go" ]; then
  export PATH="$HOME/.local/go/bin:$PATH"
fi
command -v go >/dev/null || { echo "Install Go 1.24+ (prepare.py builds sandboxd)." >&2; exit 2; }
# Capture first: piping into grep -q fails under pipefail when grep exits before docker does.
BUILDER="$(docker buildx inspect 2>/dev/null || true)"
grep -q "linux/arm64" <<<"$BUILDER" \
  || { echo "The docker buildx builder must support linux/arm64 (install QEMU binfmt on x86 hosts)." >&2; exit 2; }

mapfile -t TASKS < <(python3 -c "
import json, sys
for path in sys.argv[2:]:
    for task in json.load(open(path))['tasks']:
        print(sys.argv[1] + '/tasks/' + task['package']['name'])
" "$WORK_DIR" "$SUBSET_TRAIN" "$SUBSET_TEST")
echo "Building ${#TASKS[@]} task images with $PREPARE_JOBS jobs (log: $WORK_DIR/prepare.log)"

uv run --project "$TMAX_DIR" python "$TMAX_DIR/prepare.py" \
  --config "$TMAX_CONFIG" --output "$MANIFEST" \
  --jobs "$PREPARE_JOBS" --keep-going "${TASKS[@]}" 2>&1 | tee "$WORK_DIR/prepare.log"

python3 - "$MANIFEST" <<'EOF'
import json, sys
manifest = json.load(open(sys.argv[1]))
print(f"Built {len(manifest['tasks'])} task(s); {len(manifest.get('failed_tasks', []))} failed.")
for failed in manifest.get("failed_tasks", []):
    print(f"  FAILED {failed['task_id']}: {failed['error'][:200]}")
EOF
