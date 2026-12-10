"""``loss_agg_mode=seq-mean-token-mean`` under row expansion: every rollout one vote, the mean of its
trainable-token losses across all its rows, however its rows are cut or batched.

The oracle is verl's own ``seq-mean-token-mean`` on one row per rollout (its trainable tokens laid
end to end), where verl's aggregation is correct. What the trainer runs is verl's ``seq-mean-token-sum``
on the expanded rows with per-rollout scaled advantages. Both go through verl's real
``compute_policy_loss_vanilla`` and ``agg_loss``; the TransferQueue is faked.
"""

import random
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.trainer.ppo.v1 import PPOTrainer

from agentcore_rl_toolkit.backends.verl.trainer import AgentCorePPOTrainerSync
from agentcore_rl_toolkit.backends.verl.trainer_mixins import variable_row_batching as vrb

from .test_trainer_batching import TRAINER_MODES, _make_config, _trainer

N = 3  # rollouts in the mini-batch (the configured pre-expansion sequence count)


def _actor_config():
    return OmegaConf.create(
        {
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.28,
            "clip_ratio_c": 3.0,
            "global_batch_info": {"dp_size": 1, "global_batch_size": N},
        }
    )


def _rollouts(seed: int):
    """N rollouts of trainable tokens: (advantage, old_log_prob, log_prob, is_weight) per token.

    One advantage per rollout (GRPO); ratios spread past both clip bounds and below 1 / clip_ratio_c,
    so plain clipping and the dual-clip branch (negative advantage) are both exercised."""
    rng = random.Random(seed)
    out = []
    for adv in (1.5, -2.0, 0.7)[:N]:
        n = rng.randint(3, 9)
        old = [rng.uniform(-3, -0.1) for _ in range(n)]
        new = [o + rng.choice([-2.0, -0.5, 0.0, 0.1, 0.4, 1.5]) for o in old]
        isw = [rng.uniform(0.5, 2.0) for _ in range(n)]
        out.append([(adv, o, w, i) for o, w, i in zip(old, new, isw, strict=True)])
    return out


def _loss(rows, mode, with_is):
    """verl's vanilla policy loss over ``rows`` (lists of (adv, old, new, isw, mask)), padded to one batch."""
    width = max(len(r) for r in rows)

    def col(i, fill):
        return torch.tensor([[t[i] for t in r] + [fill] * (width - len(r)) for r in rows], dtype=torch.float64)

    adv, old, new, isw, mask = col(0, 0.0), col(1, 0.0), col(2, 0.0), col(3, 1.0), col(4, 0.0)
    loss, _ = compute_policy_loss_vanilla(
        old, new, adv, mask, loss_agg_mode=mode, config=_actor_config(), rollout_is_weights=isw if with_is else None
    )
    return loss.item()


def _oracle(rollouts, with_is):
    """verl's seq-mean-token-mean with one row per rollout: its intended value."""
    rows = [[(*t, 1.0) for t in r] for r in rollouts]
    return _loss(rows, "seq-mean-token-mean", with_is)


def _expand(rollouts, seed: int):
    """Cut each rollout into rows at random points; each row also carries a masked history prefix
    (the tokens the context rewrite kept, already trained in an earlier row)."""
    rng = random.Random(seed)
    keys, rows = [], []
    for r_i, tokens in enumerate(rollouts):
        cuts = sorted(rng.sample(range(1, len(tokens)), k=rng.randint(0, min(3, len(tokens) - 1))))
        for idx, (a, b) in enumerate(zip([0, *cuts], [*cuts, len(tokens)], strict=True)):
            history = [(t[0], t[1], t[2], t[3], 0.0) for t in tokens[: rng.randint(0, a)]]
            keys.append(f"uid{r_i}_s{r_i}_{idx}")
            rows.append(history + [(*t, 1.0) for t in tokens[a:b]])
    return keys, rows


def _scaled(keys, rows):
    masks = [torch.tensor([t[4] for t in r]) for r in rows]
    scales = vrb.per_rollout_scales(keys, [{} for _ in keys], masks)
    return [[(t[0] * s, *t[1:]) for t in r] for r, s in zip(rows, scales, strict=True)]


def _trainer_loss(keys, rows, with_is, micro_batches=1):
    """Sum mode over the scaled rows, split into micro-batches as gradient accumulation adds them."""
    rows = _scaled(keys, rows)
    size = -(-len(rows) // micro_batches)
    chunks = [rows[i : i + size] for i in range(0, len(rows), size)]
    return sum(_loss(chunk, "seq-mean-token-sum", with_is) for chunk in chunks)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("with_is", [False, True])
@pytest.mark.parametrize("micro_batches", [1, 2, 3])
def test_expanded_rows_give_verls_one_row_per_rollout_value(seed, with_is, micro_batches):
    rollouts = _rollouts(seed)
    keys, rows = _expand(rollouts, seed)
    assert len(rows) > N or seed == 0  # most seeds do split
    # abs: verl's seq-mean-token-mean divides by (n + 1e-8), and rollouts of opposite sign cancel
    assert _trainer_loss(keys, rows, with_is, micro_batches) == pytest.approx(_oracle(rollouts, with_is), abs=1e-8)


def test_the_value_does_not_depend_on_how_a_rollout_is_cut():
    rollouts = _rollouts(1)
    values = [_trainer_loss(*_expand(rollouts, cut_seed), with_is=True) for cut_seed in range(10)]
    assert max(values) - min(values) < 1e-12


def test_verls_own_mode_on_expanded_rows_is_what_this_fixes():
    """The motivating bug: verl averages each row and adds the row means, so a split rollout votes per row."""
    rollouts = _rollouts(1)
    keys, rows = _expand(rollouts, 1)
    assert len(rows) > N
    assert abs(_loss(rows, "seq-mean-token-mean", False) - _oracle(rollouts, False)) > 1e-3


def test_scales_sum_trainable_tokens_over_every_row_of_a_rollout():
    # a padding row never counts, even under a real rollout's key prefix; a rollout with nothing to train keeps 1
    keys = ["u0_s0_0", "u0_s0_1", "u1_s1_0", "u0_s0_9", "u2_s2_0"]
    tags = [{}, {}, {}, {"is_padding": True}, {}]
    masks = [
        torch.tensor([1, 1, 0]),
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([1, 1, 1]),
        torch.tensor([1, 1]),
        torch.tensor([0, 0]),
    ]
    assert vrb.per_rollout_scales(keys, tags, masks) == [0.25, 0.25, pytest.approx(1 / 3), 1.0, 1.0]


def test_rollout_of_drops_only_the_trajectory_index():
    assert vrb.rollout_of("ab_cd_e_f-g_7") == "ab_cd_e_f-g"


class _FakeTQ:
    def __init__(self, advantages, masks):
        self.store = {"advantages": advantages, "response_mask": masks}
        self.put = None

    def kv_batch_get(self, *, keys, partition_id, select_fields):
        return {f: torch.nested.as_nested_tensor(self.store[f], layout=torch.jagged) for f in select_fields}

    def kv_batch_put(self, *, keys, partition_id, fields):
        self.put = fields
        return "put-meta"


class _Batch:
    def __init__(self, keys, tags):
        self.keys, self.tags, self.partition_id = keys, tags, "train"

    def __len__(self):
        return len(self.keys)


def _with_fake_advantage(trainer, fake):
    return patch.object(PPOTrainer, "_compute_advantage", lambda self, batch, metrics: batch), patch.object(
        vrb, "tq", fake
    )


def test_mean_mode_runs_verl_in_sum_mode_and_scales_the_written_advantages():
    trainer = AgentCorePPOTrainerSync(_make_config("actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean"))
    assert trainer.config.actor_rollout_ref.actor.loss_agg_mode == "seq-mean-token-sum"  # what verl's workers see
    advantages = [torch.tensor([2.0, 2.0, 2.0]), torch.tensor([2.0, 2.0, 2.0, 2.0]), torch.tensor([-1.0, -1.0])]
    masks = [torch.tensor([1.0, 1.0, 1.0]), torch.tensor([0.0, 0.0, 0.0, 1.0]), torch.tensor([1.0, 1.0])]
    fake = _FakeTQ(advantages, masks)
    batch = _Batch(["u0_s0_0", "u0_s0_1", "u1_s1_0"], [{}, {}, {}])
    p1, p2 = _with_fake_advantage(trainer, fake)
    with p1, p2:
        assert trainer._compute_advantage(batch, {}) == "put-meta"
    assert isinstance(fake.put, TensorDict) and list(fake.put.keys()) == ["advantages"]
    rows = [t.tolist() for t in fake.put["advantages"].unbind()]
    assert rows == [[0.5] * 3, [0.5] * 4, [-0.5, -0.5]]  # rollout u0: 3 + 1 trainable tokens; u1: 2


def test_sum_mode_leaves_the_advantages_alone():
    trainer = AgentCorePPOTrainerSync(_make_config())
    fake = _FakeTQ([torch.tensor([2.0])], [torch.tensor([1.0])])
    batch = _Batch(["u0_s0_0"], [{}])
    p1, p2 = _with_fake_advantage(trainer, fake)
    with p1, p2:
        assert trainer._compute_advantage(batch, {}) is batch
    assert fake.put is None


@pytest.mark.parametrize("mode", list(TRAINER_MODES))
def test_every_mode_accepts_seq_mean_token_mean(mode):
    trainer = _trainer(mode, "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean")
    assert trainer._per_rollout_token_mean
    assert trainer.config.actor_rollout_ref.actor.loss_agg_mode == "seq-mean-token-sum"


def test_mean_mode_requires_the_vanilla_policy_loss():
    with pytest.raises(ValueError, match="loss_mode=vanilla"):
        AgentCorePPOTrainerSync(
            _make_config(
                "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean",
                "actor_rollout_ref.actor.policy_loss.loss_mode=gspo",
            )
        )
