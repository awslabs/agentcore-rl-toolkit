# shellcheck shell=bash
# Sourced by every step script: load env.sh, run from the repository root, check settings.
set -euo pipefail

# The directory the user ran the step from; relative arguments resolve against it.
CALLER_DIR="$PWD"
RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$RECIPE_DIR/../../../.." && pwd)"
# shellcheck disable=SC2034  # used by the step scripts that source this file
TMAX_DIR="$REPO_ROOT/examples/tmax_agent"

ENV_FILE="${ENV_FILE:-$RECIPE_DIR/env.sh}"
[[ "$ENV_FILE" = /* ]] || ENV_FILE="$CALLER_DIR/$ENV_FILE"
if [ ! -f "$ENV_FILE" ]; then
  echo "Missing $ENV_FILE. Copy env.example.sh to env.sh and fill it in." >&2
  exit 2
fi
cd "$REPO_ROOT"
# shellcheck source=/dev/null
source "$ENV_FILE"

require() {
  local name
  for name in "$@"; do
    if [ -z "${!name:-}" ]; then
      echo "Set $name in $ENV_FILE" >&2
      exit 2
    fi
  done
}

# env.sh paths may be relative to the repository root. Make them absolute, because Ray
# jobs and other processes do not run from the repository root.
for name in TMAX_CONFIG WORK_DIR SUBSET_TRAIN SUBSET_TEST HF_CHECKPOINT REF_CHECKPOINT MODEL_ARGS_SCRIPT \
  SLIME_DIR MEGATRON_DIR; do
  if [ -n "${!name:-}" ]; then
    export "$name=$(realpath -m "${!name}")"
  fi
done

# shellcheck disable=SC2034
MANIFEST="${WORK_DIR:?Set WORK_DIR in $ENV_FILE}/manifest.json"
mkdir -p "$WORK_DIR"
