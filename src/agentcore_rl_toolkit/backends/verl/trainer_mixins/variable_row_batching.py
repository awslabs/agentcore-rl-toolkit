"""Stable actor optimizer-step batching for variable-row AgentCore rollouts.

An agentic rollout can emit a variable number of training rows (context compaction,
trajectory forks, sub-agents). verl v1 partitions the actor update by a fixed *row count*,
so the emitted-row count silently changes how many optimizer steps one training batch
takes. This mixin fixes the partition *count* instead and lets the partition size float,
keeping the configured schedule stable while still training every emitted row. See
``designs/verl_variable_trajectory_batching.md`` for the derivation.

The mixin is trainer-mode agnostic. verl's ``PPOTrainer.step`` splits a training batch into
``parameter_sync_step`` sample->update triggers and calls ``_update_actor`` once per
trigger, so the partition count is derived from the batch *one trigger* consumes:

    num_mini_batch = data.train_batch_size / parameter_sync_step / actor.ppo_mini_batch_size

That reduces to ``train_batch_size / ppo_mini_batch_size`` for the synchronous and
colocate-async trainers (which this mixin holds to ``parameter_sync_step == 1``) and to
``1`` for the separate-async trainer, which requires
``train_batch_size == parameter_sync_step * ppo_mini_batch_size``.

Loss aggregation. Expanded rows stay additive only under ``seq-mean-token-sum``: it sums
token losses and divides by the configured pre-expansion sequence count, so splitting a
rollout into rows changes nothing. ``seq-mean-token-mean`` is also accepted, with its intended
meaning -- every rollout one vote, the mean of the token losses across *all* its rows -- which
verl's own ``agg_loss`` cannot give expanded rows: it averages each *row* and adds the row
means, so a rollout split into ``k`` rows counts ``k`` times. For that mode the trainer writes
``1 / n`` (``n`` = the rollout's trainable tokens over all its rows, after rollout correction)
to every row as ``rollout_token_weight`` and installs
``backends.verl.per_rollout_token_mean.per_rollout_token_mean_loss`` on the actor workers: verl's
``ppo_loss`` in ``seq-mean-token-sum`` with the policy, entropy and KL token losses all multiplied
by that weight. The aggregate is ``sum over rollouts of mean token loss / N`` however the rows fall
into micro- and mini-batches. The user's ``loss_agg_mode`` is left as configured.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import Any

import torch
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict
from transfer_queue import KVBatchMeta
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.utils import need_critic
from verl.trainer.ppo.v1 import PPOTrainerSeparateAsync
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict

from ..per_rollout_token_mean import SUM_MODE, WEIGHT_FIELD, per_rollout_token_mean_loss
from .base import TrainerMixinBase

MEAN_MODE = "seq-mean-token-mean"
# seq-mean-token-mean only: each rollout's token-mean entropy, averaged over rollouts (verl's
# actor/entropy aggregates per row).
ENTROPY_METRIC = "actor/entropy_rollout_token_mean"


def _validate_config(config: DictConfig, name: str) -> None:
    """Reject configurations outside the contract, before the base trainer initializes."""
    if not config.trainer.use_v1:
        raise ValueError(f"{name} requires trainer.use_v1=true")
    if need_critic(config):
        raise ValueError(f"{name} supports only actor-only training")
    if is_distillation_enabled(config.get("distillation")):
        raise ValueError(f"{name} does not support distillation")
    # Keep expanded rows additive: sum their token losses, but normalize by the
    # configured pre-expansion mini-batch size rather than the expanded row or
    # token count. seq-mean-token-mean runs as sum mode with per-rollout token weights
    # (module docstring). See the variable-row batching contract in README.md.
    if config.actor_rollout_ref.actor.loss_agg_mode not in (SUM_MODE, MEAN_MODE):
        raise ValueError(f"{name} requires loss_agg_mode={SUM_MODE} or {MEAN_MODE}")
    if config.actor_rollout_ref.actor.loss_agg_mode == MEAN_MODE:
        policy_loss = config.actor_rollout_ref.actor.policy_loss
        # The weights reach a policy loss only through agg_loss in the configured mode, which is
        # checked for vanilla PPO; other policy losses are not.
        loss_mode = policy_loss.get("loss_mode", "vanilla")
        if loss_mode != "vanilla":
            raise ValueError(
                f"{name}: loss_agg_mode={MEAN_MODE} requires policy_loss.loss_mode=vanilla, got {loss_mode}"
            )
        # Score centering replaces ppo_loss with its own loss (engine_workers.py), which the
        # installed per-rollout loss would drop.
        if (policy_loss.get("rollout_correction", None) or {}).get("score_centering", False):
            raise ValueError(f"{name}: loss_agg_mode={MEAN_MODE} does not support rollout_correction.score_centering")


def rollout_of(key: str) -> str:
    """ReplayBuffer keys are ``{uid}_{session_id}_{trajectory_index}``; a rollout's rows differ in the index only."""
    return key.rsplit("_", 1)[0]


def per_rollout_scales(keys: list[str], tags: list[dict], response_masks: list[torch.Tensor]) -> list[float]:
    """``1 / n`` for each row, ``n`` = the trainable tokens of its rollout summed over all its rows.

    Padding rows (verl's divisibility fill) and rollouts without a trainable token keep ``1``.
    """
    totals: dict[str, float] = {}
    for key, tag, mask in zip(keys, tags, response_masks, strict=True):
        if not tag.get("is_padding", False):
            totals[rollout_of(key)] = totals.get(rollout_of(key), 0.0) + float(mask.sum().item())
    scales = []
    for key, tag in zip(keys, tags, strict=True):
        total = 0.0 if tag.get("is_padding", False) else totals[rollout_of(key)]
        scales.append(1.0 / total if total > 0 else 1.0)
    return scales


def rollout_token_mean(
    keys: list[str], tags: list[dict], values: list[torch.Tensor], response_masks: list[torch.Tensor]
) -> float | None:
    """Each rollout's mean of ``values`` over its trainable tokens (all its rows), averaged over rollouts.

    Padding rows and rollouts without a trainable token are left out; ``None`` if nothing is left.
    """
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}
    for key, tag, value, mask in zip(keys, tags, values, response_masks, strict=True):
        if tag.get("is_padding", False):
            continue
        rollout = rollout_of(key)
        mask = mask.to(value.dtype)
        sums[rollout] = sums.get(rollout, 0.0) + float((value * mask).sum())
        counts[rollout] = counts.get(rollout, 0.0) + float(mask.sum())
    means = [sums[rollout] / counts[rollout] for rollout in sums if counts[rollout] > 0]
    return sum(means) / len(means) if means else None


def sum_mode_actor_config(config: DictConfig):
    """The actor config the workers build (``omega_conf_to_dataclass``), aggregating in sum mode."""
    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    return dataclasses.replace(actor_config, loss_agg_mode=SUM_MODE)


def _num_mini_batches(config: DictConfig, parameter_sync_step: int, name: str) -> int:
    """Actor optimizer partitions per ``_update_actor`` call, i.e. per sync trigger."""
    train_batch_size = config.data.train_batch_size
    ppo_mini_batch_size = config.actor_rollout_ref.actor.ppo_mini_batch_size
    if train_batch_size % parameter_sync_step:
        raise ValueError(f"{name} requires data.train_batch_size divisible by parameter_sync_step")
    sample_batch_size = train_batch_size // parameter_sync_step
    if sample_batch_size % ppo_mini_batch_size:
        raise ValueError(
            f"{name} requires data.train_batch_size / parameter_sync_step "
            "must be divisible by actor.ppo_mini_batch_size"
        )
    return sample_batch_size // ppo_mini_batch_size


class VariableRowBatchingMixin(TrainerMixinBase):
    """Keeps the actor optimizer-step count stable under rollout row expansion.

    Layer it onto any verl v1 PPO trainer, ahead of the trainer class in the bases.
    """

    def __init__(self, config: DictConfig):
        name = type(self).__name__
        _validate_config(config, name)
        # seq-mean-token-mean: the actor workers get a sum-mode loss with per-token weights (on_init_end)
        self._per_rollout_token_mean = config.actor_rollout_ref.actor.loss_agg_mode == MEAN_MODE
        super().__init__(config)
        # Every trainer but separate-async sleeps its rollout engines in ``on_sample_end``
        # for the whole training pass, so a second sample->update trigger would wait
        # forever for generation that can no longer happen.
        if not isinstance(self, PPOTrainerSeparateAsync) and self.parameter_sync_step != 1:
            raise ValueError(f"{name} requires parameter_sync_step=1")
        self._num_actor_mini_batches = _num_mini_batches(self.config, self.parameter_sync_step, name)

    def _get_required_batch_multiple(self, dp_size: int) -> int:
        # Pad only for the DP ranks and the configured optimizer partitions, not for a
        # fixed row count per partition.
        return dp_size * self._num_actor_mini_batches

    def on_init_end(self):
        super().on_init_end()
        if self._per_rollout_token_mean:
            # The workers installed verl's ppo_loss in init_model (engine_workers.py); replace it.
            self.actor_rollout_wg.set_loss_fn(
                partial(per_rollout_token_mean_loss, config=sum_mode_actor_config(self.config))
            )

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        batch = super()._compute_old_log_prob(batch, metrics)
        # verl records actor/entropy whenever it computes entropy here (not in bypass mode).
        if self._per_rollout_token_mean and "actor/entropy" in metrics:
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["entropy", "response_mask"]
            )
            value = rollout_token_mean(
                list(batch.keys), list(batch.tags), list(data["entropy"].unbind()), list(data["response_mask"].unbind())
            )
            if value is not None:
                metrics[ENTROPY_METRIC] = value
        return batch

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """verl's advantages; for seq-mean-token-mean, also each row's per-rollout token weight."""
        batch = super()._compute_advantage(batch, metrics)
        if not self._per_rollout_token_mean:
            return batch
        # Read after verl's write-back: rollout correction may have masked tokens out of response_mask.
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["advantages", "response_mask"]
        )
        scales = per_rollout_scales(list(batch.keys), list(batch.tags), list(data["response_mask"].unbind()))
        # Every row, padding included: TransferQueue hands the workers only the fields all rows have.
        weights = torch.nested.as_nested_tensor(
            [torch.full_like(row, scale) for row, scale in zip(data["advantages"].unbind(), scales, strict=True)],
            layout=torch.jagged,
        )
        return tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict({WEIGHT_FIELD: weights}, batch_size=len(batch)),
        )

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Mirror verl's actor-update path, using a fixed mini-batch count."""

        # Keep aligned with PPOTrainer._update_actor.
        global_batch_size = (
            self.config.actor_rollout_ref.actor.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        )
        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        score_centering = bool(
            self.config.actor_rollout_ref.actor.policy_loss.get("rollout_correction", {}).get("score_centering", False)
        )
        extra_info: dict[str, Any] = {
            "calculate_entropy": calculate_entropy,
            "distillation_use_topk": False,
            "distillation_only": False,
            "score_centering": score_centering,
            "global_batch_size": global_batch_size,
            "epochs": self.config.actor_rollout_ref.actor.ppo_epochs,
            "seed": self.config.actor_rollout_ref.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }

        # AgentCore change: fix the number of optimizer partitions instead of
        # fixing their row size, so rollout row expansion does not add steps.
        extra_info["num_mini_batch"] = self._num_actor_mini_batches
        batch.extra_info.update(extra_info)

        # Keep aligned with verl's worker call and metric handling.
        output: TensorDict = self.actor_rollout_wg.update_actor(batch)
        output = rename_dict(output["metrics"], "actor/")
        output["perf/mfu/actor"] = output.pop("actor/mfu")
        metrics.update(reduce_metrics(output))

        # AgentCore-specific update metrics.
        total_rows = len(batch.tags)
        padding_rows = sum(tag.get("is_padding", False) for tag in batch.tags)
        # Multiple trajectory rows from one rollout session count once.
        actual_sessions = {
            rollout_of(key) for key, tag in zip(batch.keys, batch.tags, strict=True) if not tag.get("is_padding", False)
        }
        # One trigger consumes train_batch_size / parameter_sync_step source prompts.
        expected_sessions = (
            self.config.data.train_batch_size // self.parameter_sync_step * self.config.actor_rollout_ref.rollout.n
        )
        # These are per-trigger counts, and a step can hold several triggers
        # (separate-async with parameter_sync_step > 1). verl reduces a step's metrics by
        # name: a key containing "sum" or "total" is summed, anything else is
        # sample-weighted-averaged. Name every counter "total_*" so all four aggregate the
        # same way and stay comparable across modes.
        metrics.update(
            {
                "batching/total_real_rows": total_rows - padding_rows,
                "batching/total_rows": total_rows,
                "batching/total_padding_rows": padding_rows,
                "training/rollout_failure/total_missing_sessions": expected_sessions - len(actual_sessions),
            }
        )
        return batch
