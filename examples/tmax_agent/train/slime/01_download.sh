#!/usr/bin/env bash
# Step 1: download the pinned tasks of both subsets from the Harbor registry.
# Output: $WORK_DIR/tasks/<task_id>/ (task.toml, environment/, tests/, solution/, SOURCE.json)
source "$(dirname "$0")/common.sh"
require WORK_DIR SUBSET_TRAIN SUBSET_TEST

for subset in "$SUBSET_TRAIN" "$SUBSET_TEST"; do
  echo "== Downloading $subset"
  uv run --no-project --python 3.12 --with harbor==0.23.0 \
    python "$TMAX_DIR/download.py" --subset "$subset" --output "$WORK_DIR/tasks"
done

# Every listed task must have a directory; leftovers from other subsets do not count.
python3 - "$WORK_DIR/tasks" "$SUBSET_TRAIN" "$SUBSET_TEST" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
names = [t["package"]["name"] for p in sys.argv[2:] for t in json.load(open(p))["tasks"]]
missing = [n for n in names if not (root / n / "task.toml").is_file()]
print(f"{len(names) - len(missing)} of {len(names)} subset tasks downloaded to {root}")
sys.exit(f"Missing: {', '.join(missing)}" if missing else 0)
EOF
