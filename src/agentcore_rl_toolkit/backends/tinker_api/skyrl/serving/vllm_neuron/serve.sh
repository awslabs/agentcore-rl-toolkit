#!/usr/bin/env bash
# Start stock `vllm serve` on Neuron as SkyRL's external sampler, with LoRA refresh (README.md).
#
# Required: ART_BASE_CHECKPOINT (this host's immutable base checkpoint, served and merged into),
#   ART_MERGED_CHECKPOINTS_DIR (existing local directory, e.g. on NVMe, for merged checkpoints),
#   ART_TRAINER_CHECKPOINTS_URI (the GPU trainer's SKYRL_CHECKPOINTS_BASE in S3, s3://bucket[/prefix],
#   where SkyRL uploads each LoRA adapter).
# Optional: ART_WEIGHT_REFRESH_MODE (delta|full; default delta),
#   ART_SAMPLED_LOGPROBS_ONLY (0|1; set by profiles whose sampler returns only sampled-token logprobs),
#   ART_PREPARE_THREADS (OpenMP threads of the node's merge; default half the CPUs),
#   ART_INSTANCE_TYPE (trn2.48xlarge),
#   ART_SERVING_PROFILE (qwen3.6-27b), ART_MODEL_VERSION (initial), VLLM_NEURON_BIND_HOST
#   (127.0.0.1; a private address requires VLLM_API_KEY), VLLM_NEURON_PORT (8000),
#   VLLM_API_KEY (read by vLLM; the trainer sends it), NEURON_LIBTORCH_CACHE_ROOT.
# Multi-node data parallelism (README.md): ART_NUM_NODES (1), ART_NODE_RANK (0 = head, serves
#   HTTP; others run headless replicas), ART_HEAD_ADDRESS (head's private IP, required with
#   more than one node), ART_DATA_PARALLEL_RPC_PORT (13345). Every node runs this script with
#   its own refresh settings and the profile's replicas per node.
# Additional arguments are passed to `vllm serve`.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
: "${ART_BASE_CHECKPOINT:?Set ART_BASE_CHECKPOINT to the local base checkpoint directory}"
: "${ART_MERGED_CHECKPOINTS_DIR:?Set ART_MERGED_CHECKPOINTS_DIR to an existing directory for merged checkpoints}"
: "${ART_TRAINER_CHECKPOINTS_URI:?Set ART_TRAINER_CHECKPOINTS_URI to the SKYRL_CHECKPOINTS_BASE of the trainer}"

nodes="${ART_NUM_NODES:-1}" rank="${ART_NODE_RANK:-0}"
[[ "$nodes" =~ ^[1-9][0-9]*$ && "$rank" =~ ^[0-9]+$ && "$rank" -lt "$nodes" ]] ||
  { echo "ART_NODE_RANK must be in [0, ART_NUM_NODES)" >&2; exit 1; }
host="${VLLM_NEURON_BIND_HOST:-127.0.0.1}"
# Headless nodes serve no HTTP; only the head binds the API.
if [[ "$rank" == 0 && "$host" != 127.0.0.1 && "$host" != ::1 && -z "${VLLM_API_KEY:-}" ]]; then
  echo "Binding to $host requires VLLM_API_KEY (also set as the trainer's SKYRL_EXTERNAL_INFERENCE_API_KEY)" >&2
  exit 1
fi
instance_type="${ART_INSTANCE_TYPE:-trn2.48xlarge}"
profile="${ART_SERVING_PROFILE:-qwen3.6-27b}"
config="$here/config/$instance_type/$profile.yaml"
[[ -f "$config" ]] || { echo "No serving profile $config" >&2; exit 1; }

# vLLM's internal load balancing: the head's API server dispatches to every replica, and
# headless nodes connect to it. Engine coordination uses unauthenticated ZMQ on the head's
# address, so it must be a private address reachable only from the other sampler nodes.
api_args=(--host "$host" --port "${VLLM_NEURON_PORT:-8000}" --api-server-count 1)
role_args=("${api_args[@]}")
if (( nodes > 1 )); then
  head="${ART_HEAD_ADDRESS:?Set ART_HEAD_ADDRESS to the head node private IP}"
  case "$head" in
    0.0.0.0|::|"[::]"|localhost|127.*|::1)
      echo "ART_HEAD_ADDRESS must be the head node's private IP, not $head" >&2; exit 1 ;;
  esac
  local_replicas="${ART_DATA_PARALLEL_SIZE_LOCAL:-$(sed -n 's/^data-parallel-size-local:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$config")}"
  [[ "$local_replicas" =~ ^[1-9][0-9]*$ ]] ||
    { echo "Set ART_DATA_PARALLEL_SIZE_LOCAL; $config has no data-parallel-size-local" >&2; exit 1; }
  role_args=(
    --data-parallel-size "$(( nodes * local_replicas ))" --data-parallel-size-local "$local_replicas"
    --data-parallel-address "$head" --data-parallel-rpc-port "${ART_DATA_PARALLEL_RPC_PORT:-13345}"
  )
  if (( rank == 0 )); then
    role_args+=("${api_args[@]}")
  else
    # vLLM rejects --api-server-count with --headless.
    role_args+=(--headless --data-parallel-start-rank "$(( rank * local_replicas ))")
  fi
fi
# Model- and instance-specific Neuron runtime settings live beside the vLLM profile.
if [[ -f "${config%.yaml}.env" ]]; then source "${config%.yaml}.env"; fi
# Settings left over from other Neuron launches would conflict with the profile's devices.
unset NEURON_RT_VISIBLE_CORES NEURON_RT_ROOT_COMM_ID NKI_SIMULATOR VLLM_NEURON_BACKEND

# NEURON_VISIBLE_DEVICES must hold one core per TP rank of every replica on this node. Arguments
# passed to vllm serve override the profile; a list other than ranges and numbers is not checked.
profile_value() { sed -n "s/^$1:[[:space:]]*\([0-9][0-9]*\).*/\1/p" "$config"; }
argument_value() {  # The last value given for any of the options named in $1, if any.
  local names="$1" found="" previous="" arg name
  shift
  for arg in "$@"; do
    for name in $names; do
      if [[ "$previous" == "$name" ]]; then found="$arg"; fi
      if [[ "$arg" == "$name="* ]]; then found="${arg#*=}"; fi
    done
    previous="$arg"
  done
  echo "$found"
}
core_count() {  # Cores in a list such as 0-31 or 0-7,16-23; empty for any other form.
  local total=0 part parts
  IFS=, read -ra parts <<< "$1"
  for part in "${parts[@]}"; do
    if [[ "$part" =~ ^([0-9]+)-([0-9]+)$ ]] && (( BASH_REMATCH[2] >= BASH_REMATCH[1] )); then
      total=$(( total + BASH_REMATCH[2] - BASH_REMATCH[1] + 1 ))
    elif [[ "$part" =~ ^[0-9]+$ ]]; then
      total=$(( total + 1 ))
    else
      return 0
    fi
  done
  echo "$total"
}
tp="$(argument_value "--tensor-parallel-size -tp" "$@")"
tp="${tp:-$(profile_value tensor-parallel-size)}"
if (( nodes > 1 )); then
  replicas="$local_replicas"
else
  replicas="$(argument_value "--data-parallel-size-local -dpl" "$@")"
  replicas="${replicas:-$(argument_value "--data-parallel-size -dp" "$@")}"
  replicas="${replicas:-$(profile_value data-parallel-size-local)}"
  replicas="${replicas:-$(profile_value data-parallel-size)}"
fi
visible="$(core_count "${NEURON_VISIBLE_DEVICES:-}")"
if [[ -n "$visible" && "${tp:-1}" =~ ^[1-9][0-9]*$ && "${replicas:-1}" =~ ^[1-9][0-9]*$ ]] &&
  (( visible != ${tp:-1} * ${replicas:-1} )); then
  echo "NEURON_VISIBLE_DEVICES=$NEURON_VISIBLE_DEVICES has $visible cores, but TP ${tp:-1} x ${replicas:-1}" \
    "replicas on this node need $(( ${tp:-1} * ${replicas:-1} )); change them together" >&2
  exit 1
fi
# Keep the compile cache stable across restarts and refreshes; compiling takes hours.
export NEURON_LIBTORCH_CACHE_ROOT="${NEURON_LIBTORCH_CACHE_ROOT:-$HOME/.cache/art-inference/$instance_type/$profile}"

# Read by the plugins in every process; the served base is the one every LoRA update is merged into.
export ART_BASE_CHECKPOINT ART_MERGED_CHECKPOINTS_DIR ART_TRAINER_CHECKPOINTS_URI
# vLLM imports both plugins from the hardware-independent skyrl_sampler package beside this folder:
# the middleware in the API server, the extension in each worker. The serving folder on PYTHONPATH
# adds only skyrl_sampler (this folder has no __init__.py, so it cannot shadow the vllm_neuron package).
# One API server process: refresh state (served version, in-flight refresh) lives in its middleware.
export PYTHONPATH="$(dirname "$here")${PYTHONPATH:+:$PYTHONPATH}"
exec vllm serve "$ART_BASE_CHECKPOINT" \
  --config "$config" \
  --served-model-name "${ART_MODEL_VERSION:-initial}" \
  --middleware skyrl_sampler.ModelResolver --worker-extension-cls skyrl_sampler.WeightRefreshWorker \
  "${role_args[@]}" \
  "$@"
