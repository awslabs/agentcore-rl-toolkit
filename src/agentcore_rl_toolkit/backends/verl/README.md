# Training AgentCore agents with verl

Train agents deployed on Bedrock AgentCore Runtime (ACR) with [verl](https://github.com/volcengine/verl),
using the [rollout gateway](../../rollout_gateway/) for token-level trajectory
capture.

The integration uses verl's public v1 agent-loop interface. Replay buffering,
filtering, checkpointing, rollout correction, worker execution, and data-parallel
balancing remain verl-owned.

## Trainer modes

verl's built-in `trainer.v1.trainer_mode` values work when every rollout is
guaranteed to produce exactly one training row. `trainer.py` registers one
`agentcore_*` name per verl v1 backend for the case where a rollout may produce
several rows, and for AgentCore-specific observability:

| `trainer.v1.trainer_mode` | wraps verl's |
|---|---|
| `agentcore_sync` | `sync` |
| `agentcore_colocate_async` | `colocate_async` |
| `agentcore_separate_async` | `separate_async` |

Each is that verl trainer plus three mixins from
[`trainer_mixins/`](trainer_mixins/) — `VariableRowBatchingMixin` (below),
`AgentLoopMetricsMixin` (agent-reported metrics as tracker series and
`reward_extra_info`), and `AdvantageZeroMetricsMixin` (collapsed-GRPO-group
accounting). An `agentcore_*` name is only a registry key: the trainer writes
verl's own mode string back into `trainer.v1.trainer_mode` before the base
trainer initializes, because `PPOTrainer` compares that string literally to pick
the replay buffer, refill semantics, and the `trainer.v1.<mode>` config node it
reads `parameter_sync_step` from.

Register the modes by naming the module in `VERL_USE_EXTERNAL_MODULES` before
running `python -m verl.trainer.main_ppo`:

```bash
export VERL_USE_EXTERNAL_MODULES=agentcore_rl_toolkit.backends.verl.trainer
```

verl imports the external module in the driver and inherited Ray actor
environments before its process-local trainer lookup. On a cluster started with
`ray start`, the variable must already be in each node's environment — verl does
not forward it.

### Variable-row batching

`VariableRowBatchingMixin` keeps the configured actor optimizer schedule stable
when one rollout expands into a variable number of trajectory rows. verl's `step`
splits a training batch into `parameter_sync_step` `sample -> update` triggers, so
with

```
M = data.train_batch_size / parameter_sync_step / actor.ppo_mini_batch_size
```

the trainer pads only to `actor_data_parallel_size * M` and sends
`num_mini_batch=M` to the actor worker instead of verl's fixed
`mini_batch_size`. The expanded row count can therefore change the number of rows
in each mini-batch without silently creating additional optimizer steps. `M`
reduces to `train_batch_size / ppo_mini_batch_size` for `agentcore_sync` and
`agentcore_colocate_async` (both held to `parameter_sync_step=1`) and to `1` for
`agentcore_separate_async`, which verl requires to satisfy
`train_batch_size == parameter_sync_step * ppo_mini_batch_size`.

Every `agentcore_*` mode requires v1 actor-only training with distillation
disabled and `loss_agg_mode=seq-mean-token-sum` or `seq-mean-token-mean` (below); the colocated modes additionally
require `parameter_sync_step=1`, since they sleep their rollout engines for the
whole training pass and a second trigger would wait forever. Unsupported
configurations fail at startup. The loss mode ensures that expanded rows add
token-loss mass without replacing the configured pre-expansion denominator; other
aggregation modes change that normalization or weighting. With `M=1`, all emitted
rows are optimized together. With `M > 1`, rows from one rollout may cross
optimizer steps, although the configured step count and additive weighting within
each step remain stable. See the
[variable-row batching design](../../../../designs/verl_variable_trajectory_batching.md)
for the derivation.

`loss_agg_mode=seq-mean-token-mean` gives every rollout one vote: the mean of its
trainable-token losses across all its rows, for the policy, entropy (`entropy_coeff`) and
KL (`use_kl_loss`) terms alike. verl's own `agg_loss` cannot do that for expanded rows (it
averages each row and adds the row means, so a rollout split into `k` rows counts `k`
times). Instead the trainer writes `1 / n` to every token of every row as
`rollout_token_weight`, where `n` is the rollout's trainable-token count (the
`response_mask` sum over its rows), and replaces the actor workers' loss with
`per_rollout_token_mean_loss` (`per_rollout_token_mean.py`): verl's `ppo_loss` in
`seq-mean-token-sum` with all three token-loss matrices multiplied by that weight. The
configured `loss_agg_mode` stays `seq-mean-token-mean`. This mode requires
`policy_loss.loss_mode=vanilla` and rejects `rollout_correction.score_centering`.

verl's `actor/entropy` aggregates per row with the configured `loss_agg_mode`: under
`seq-mean-token-sum` it is each row's summed entropy averaged over rows; under
`seq-mean-token-mean` each row's token-mean entropy averaged over rows. With
`seq-mean-token-mean` the trainer also logs `actor/entropy_rollout_token_mean`, each
rollout's token-mean entropy over all its rows, averaged over rollouts.

## Rollouts and trajectory capture

```
verl main_ppo (v1) ──> AgentLoopWorker ──> AgentCoreAgentLoop.run()
                                             │  1. create gateway session (sid = uuid4)
                                             │  2. AgentCoreHttpSession.run(task)
                                             │       _config.base_url=<gateway>/v1  ────────────> ACR agent
   RolloutGateway (thread, this process) <───┼─────  agent's OpenAI/Anthropic calls
     └─ VerlSamplingBackend ──> verl LLMServerClient (token-in/token-out, sticky by sid)
                                             │  3. await result (completion + scalar reward)
                                             │  4. finish_session -> TraceRecords -> AgentLoopOutputs
```

- Each rollout uses one session ID for ACR's `runtimeSessionId` and `_config.api_key`.
  The agent forwards this key through its LLM client; the gateway reads it from
  the Bearer/`X-Api-Key` header to identify the capture session.
- The advertised `base_url` follows the OpenAI-SDK convention and **includes `/v1`**
  (the SDK appends `/chat/completions`) — pass it to an OpenAI-compatible client
  verbatim. TODO: it is not directly usable by Anthropic-SDK agents (that SDK
  appends `/v1/messages` and does not normalize an existing `/v1`, yielding
  `/v1/v1/messages`); how to serve both SDK families cleanly is unresolved.
- Each `AgentLoopWorker` hosts one gateway on a background thread and an
  auto-assigned port. Its [handle](../../../../designs/gateway_serving_and_workers.md)
  dispatches session operations to the gateway's event loop.
  **ACR containers must be able to reach that port.** Set `gateway_public_host`
  if the Ray node IP is not reachable from ACR.
- A trajectory tree can fork; each leaf becomes a training row.
  `run()` returns `list[AgentLoopOutput]`, requiring `trainer.use_v1=true`.

The agent must forward the trainer-supplied key when it constructs its model client:

```python
rollout_config = payload["_config"]
api_key = rollout_config.get("api_key") or "EMPTY"
model = OpenAIModel(
    client_args={"api_key": api_key, "base_url": rollout_config["base_url"]},
    model_id=rollout_config["model_id"],
    params=rollout_config.get("sampling_params", {}),
)
```

The `"EMPTY"` fallback supports local evaluation and unauthenticated inference
endpoints.

With verl's `trainer.rollout_data_dir` set, the agent loop also writes every rollout to
`<rollout_data_dir>/agent_loop/<host>-<pid>.jsonl`: verl's dump holds the batch after
group filtering, while these lines also cover the groups filtering drops, rollouts that
raised (no trajectory, an invalid reward, a broken agent contract), and the agent's
result and error. Each line has verl's `step`, `uid`, `session_id` (the rollout's index
in its group) and `score` (`null` if the rollout raised), the row's `task_id`, the
`acr_session_id`, the result, the error, turns, seconds, and the trajectories (each
trace record's tokens decoded, with the number of trained tokens). `trajectories[i]` is
the row `{uid}_{session_id}_{i}` of verl's dump. Training and validation rollouts share
the files, and verl does not tell the agent loop which is which; match them by `task_id`
or `uid`.

## Install

From a checkout of this repo:

```bash
uv sync --extra verl
```

The pinned stack uses CUDA 13 wheels and requires driver >= 580.65.06 and compute
capability >= 7.5. `flash-attn` comes from Astral's prebuilt GPU wheel index, so a
local CUDA toolkit is not required for installation.

### Megatron engine

Megatron requires Python 3.12:

```bash
uv sync --extra verl --group verl-megatron
```

- Use NVIDIA Megatron-Bridge with `megatron.use_mbridge=True`.

## Dataset contract: the `payload` column

A training row carries the agent's exact ACR invoke payload in a single **`payload`**
column, authored against the agent's own API — the trainer forwards it verbatim and
the agent never learns any trainer/dataset conventions:

```python
# one row, e.g. for examples/strands_math_agent (rl_app.py reads prompt + answer)
{"payload": {"prompt": "Natalia sold clips to...", "answer": "72"}}
```

verl's dataloader machinery needs a chat-format `prompt` column internally;
**`PayloadDataset`** synthesizes it at load time from `payload["prompt"]`, so
dataset authors never write that ceremony column. If your payloads name the
prompt field differently (say `input`), point the synthesis at it with
`+data.payload_prompt_field=input` — a mismatched field fails loudly at dataset
load, never silently:

```yaml
data:
  custom_cls:
    path: pkg://agentcore_rl_toolkit.backends.verl.dataset
    name: PayloadDataset
```

Rows that already have an explicit chat-format `prompt` column are left untouched.

The `payload` column is the **single** dataset contract: rows without it fail
loudly at the first rollout. Payload values must contain only JSON-serializable
types. Plain row fields are never forwarded because the row namespace is shared
with verl's own plumbing fields.

Dataset fields alongside `payload` are reserved for **dispatch metadata** (routing,
not agent input). In particular, `agent` is the designated field for routing rows to
different ACR endpoints if multi-endpoint training lands — don't put dispatch
concerns inside `payload`.

## Rewards

The reward is **built into the agent** (`reward_mode="built_in"`, the only supported
mode): the agent returns `{"reward": ...}` in its session result (a finite scalar). The score becomes `rm_scores` directly and verl skips reward
computation.

- Failed rollouts with captured tokens (timeout, ACR error, handler exception) score 0.0.
- Missing, non-numeric, or non-finite `reward` values raise because it indicates a recurring
  agent-side contract error. verl contains the exception to the affected prompt
  group, so training continues without rows from that group.

To aggregate numeric fields from the agent result's `metrics` dict, declare each
field and its missing-value default under `reward_extra_info_defaults` in
`agentcore_agent.yaml`. Only declared fields are forwarded, so every rollout has
the same keys. `reward` is omitted because verl derives it from `rm_scores`.

**Trainer-side rewards (`reward_mode="separate"`) are not supported yet** and are
rejected at startup because verl's v1 reward managers require dataset columns that
the payload-first contract does not provide.

## Examples

- [GSM8K math agent](../../../../examples/strands_math_agent/train/verl/): FSDP full
  fine-tuning, FSDP LoRA, and Megatron LoRA
- [MigrationBench](../../../../examples/strands_migration_agent/train/verl/): Megatron LoRA
  on Qwen3-Coder-30B-A3B and Qwen3.6-27B
- [OfficeBench](../../../../examples/strands_officebench_agent/train/verl/): Megatron LoRA on
  Qwen3.6-27B
- [HSCodeComp search agent](../../../../examples/strands_search_agent/train/verl/): FSDP LoRA
  on Qwen3.6-27B
- [GWAS Catalog and Open Targets agents](../../../../examples/strands_biomedical_db_agent/train/verl/):
  Megatron LoRA on Qwen3.6-27B
- [TMAX agent](../../../../examples/tmax_agent/train/verl/): Megatron LoRA, synchronous and
  asynchronous GRPO on Qwen3.5-9B
- [SWE-Gym with OpenHands](../../../../examples/openhands_swe_agent/train/verl/): the
  experimental `RolloutSessionAgentLoop` with Megatron expert parallelism and LoRA on
  Qwen3-Coder-30B-A3B
- [Public setup guide](../../../../docs/site/src/content/docs/guides/verl-backend-setup.md)

Each shell-script recipe separates verl configuration in its shell script from
`AgentCoreAgentLoop` kwargs in `agentcore_agent.yaml`. Shell-script arguments accept
Hydra overrides, but loop kwargs are loaded worker-side and are not CLI-addressable;
edit the YAML or use `${oc.env:...}` interpolation.

## Trainer observability

Every `agentcore_*` mode logs, per actor update, `batching/total_real_rows`,
`batching/total_rows`, `batching/total_padding_rows`, and
`training/rollout_failure/total_missing_sessions` (nominal rollouts for the trigger
minus the distinct sessions actually seen). These are per-trigger counts, and verl
reduces a step's metrics by name: the `total_*` naming is what makes all four sum
across the triggers of a step (separate-async with `parameter_sync_step > 1`) rather
than being sample-weighted-averaged. The metric mixins add
`agent_loop/<name>/{mean,min,max,sum}` for every metric an agent loop reports
through `AgentLoopOutput.extra_fields`, plus `critic/advantages/zero_mean` and
`critic/advantages/zero_pass_mean` for collapsed GRPO groups.

## Token budgets

The integration keeps four limits separate:

- `rollout.max_model_len` is the inference engine's model-context capacity. It
  must be set explicitly; verl validates it against the model's Hugging
  Face `max_position_embeddings`.
- `prompt_length` is verl's fixed storage width for the leading context of each
  emitted training row; it does not cap the prompts the gateway sends to the
  inference engine. A row may begin at the first model turn or at a later
  trajectory fork, so its leading context can include a long accumulated
  multi-turn prompt.
- `response_length` is verl's storage width for everything after the leading
  prompt region and the gateway's cumulative trajectory budget. It must not
  exceed `max_model_len`.
- `max_tokens_per_turn` is a required `agentcore_agent.yaml` setting. It becomes
  the gateway's default `max_new_tokens` for each model call; a smaller request
  limit and the remaining model context can clamp it further.

To let variable-length prompts use the full model window, set
`response_length = max_model_len` and enable
`actor_rollout_ref.model.use_remove_padding=true`. This gives verl a nominal
`prompt_length + response_length` padded width, but the gateway limits valid
tokens to `max_model_len`. If both lengths equal `max_model_len`, the nominal
row width is therefore `2 * max_model_len`; remove-padding avoids most model
compute on padding, but the wider fixed-width staging tensors still increase
memory and transfer overhead. Set `prompt_length` high enough for the leading
contexts expected in emitted rows (or to `max_model_len` to rule out overflow).
If a leading context does exceed `prompt_length`, the adapter preserves its
overflow at the front of the response region with loss mask and rollout logprob
zero. Training remains correct, but verl's existing length metrics count those
overflow tokens as part of the response region, so overflow should be a
fallback rather than the normal configuration.

Trace-less rollout failures raise from the agent loop and produce no synthetic
training row. With synchronous replay, successful sessions for the same prompt
remain trainable. With asynchronous replay, verl's existing failed-group policy
evicts and refills the entire prompt group, including successful sibling
trajectories. Preserving partial failed groups in asynchronous training requires
session-level or partial-group failure handling in verl's replay buffer.
The `training/rollout_failure/total_missing_sessions` metric reports
`data.train_batch_size / parameter_sync_step * rollout.n` minus the number of
materialized rollout sessions in each actor update, summed over a step's updates.

## Troubleshooting

- **Every rollout fails, warning about "static session 'EMPTY'"**: the deployed agent
  image predates the session-key contract and sends a fixed api key — its turns
  accumulate under one shared session while each rollout's real session drains empty.
  Rebuild/redeploy the agent image with the contract above.
- **Agent-side 404s on every rollout**: an agent constructing its own URL paths
  instead of using an OpenAI/Anthropic SDK may miss the `/v1` convention (see above).
- Stop-string text trimmed by verl's rollout servers is excluded from trained ids
  (same behavior as verl's own agent loops).
- Sub-agents that reuse the same session id fork within one tree and are captured; a
  sub-agent given a *different* session id becomes a separate tree and is not joined
  to the episode (cross-session grouping is future work).
