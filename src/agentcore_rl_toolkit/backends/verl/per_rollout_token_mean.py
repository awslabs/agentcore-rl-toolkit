"""Worker-side actor loss for ``loss_agg_mode=seq-mean-token-mean`` under variable-row batching.

``VariableRowBatchingMixin`` installs :func:`per_rollout_token_mean_loss` on the actor workers
(``set_loss_fn``) and writes :data:`WEIGHT_FIELD`, ``1 / n`` on every response token of a row
whose rollout has ``n`` trainable tokens over all its rows. The loss runs verl's own ``ppo_loss`` in
``seq-mean-token-sum``, multiplying every per-token loss matrix ``ppo_loss`` aggregates (policy,
entropy, KL) by that weight. Each rollout then adds the mean of its token losses divided by the
configured sequence count, however its rows are cut or batched.

This module is imported by the actor worker processes, so it depends on torch and verl's loss
modules only.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import verl.trainer.ppo.core_algos as core_algos
import verl.workers.utils.losses as verl_losses
from tensordict import TensorDict

SUM_MODE = "seq-mean-token-sum"
WEIGHT_FIELD = "rollout_token_weight"

_logged = False


@contextmanager
def _weighted_agg_loss(weight: torch.Tensor) -> Iterator[None]:
    """Within the block, verl's ``agg_loss`` weights the token losses of every ``seq-mean-token-sum`` call.

    ``ppo_loss`` (``verl.workers.utils.losses``) and the policy losses (``verl.trainer.ppo.core_algos``)
    each look ``agg_loss`` up in their own module, so both names are swapped and restored on exit.
    Calls in other modes (e.g. the ``token-mean`` metrics) pass through unchanged.
    """
    original_core, original_losses = core_algos.agg_loss, verl_losses.agg_loss

    def weighted(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str, *args, **kwargs):
        if loss_agg_mode == SUM_MODE:
            if loss_mat.shape != weight.shape:
                raise ValueError(f"{WEIGHT_FIELD} has shape {tuple(weight.shape)}, the loss {tuple(loss_mat.shape)}")
            loss_mat = loss_mat * weight
        return original_core(loss_mat, loss_mask, loss_agg_mode, *args, **kwargs)

    core_algos.agg_loss = verl_losses.agg_loss = weighted
    try:
        yield
    finally:
        core_algos.agg_loss, verl_losses.agg_loss = original_core, original_losses


def per_rollout_token_mean_loss(model_output, data: TensorDict, dp_group=None, *, config):
    """verl's ``ppo_loss`` with every aggregated token loss weighted by :data:`WEIGHT_FIELD`.

    ``config`` is the actor config with ``loss_agg_mode=seq-mean-token-sum``.
    """
    global _logged
    if WEIGHT_FIELD not in data.keys():
        raise KeyError(f"{WEIGHT_FIELD} missing from the actor batch; the trainer writes it in _compute_advantage")
    if config.loss_agg_mode != SUM_MODE:
        raise ValueError(f"per_rollout_token_mean_loss requires loss_agg_mode={SUM_MODE}, got {config.loss_agg_mode}")
    # Padded like ppo_loss pads advantages, so it lines up with the loss matrices.
    weight = data.select(WEIGHT_FIELD).to_padded_tensor()[WEIGHT_FIELD]
    if not _logged:
        # print, not logging: worker log levels vary; the smoke test greps for this line
        print("agentcore_rl_toolkit: per-rollout token-mean actor loss active", file=sys.stderr, flush=True)
        _logged = True
    with _weighted_agg_loss(weight):
        return verl_losses.ppo_loss(config, model_output, data, dp_group)
