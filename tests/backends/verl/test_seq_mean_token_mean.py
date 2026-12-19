"""``loss_agg_mode=seq-mean-token-mean`` under row expansion: every rollout one vote, the mean of its
trainable-token losses across all its rows, for the policy, entropy and KL terms alike.

The oracle is verl's own ``ppo_loss`` in ``seq-mean-token-mean`` on one row per rollout (its trainable
tokens laid end to end), where verl's per-row aggregation is correct. What the trainer runs is
``per_rollout_token_mean_loss`` on the expanded rows, split into micro-batches: verl's ``ppo_loss`` in
``seq-mean-token-sum`` with the per-rollout token weights. Both go through verl's real ``ppo_loss``,
``compute_policy_loss_vanilla``, ``kl_penalty`` and ``agg_loss``; only the TransferQueue and the actor
worker group are faked. Every rollout in these tests is cut into at least two rows.
"""

import random
from functools import partial

import pytest
import torch
import verl.trainer.ppo.core_algos as core_algos
import verl.workers.utils.losses as verl_losses
from tensordict import TensorDict
from verl.trainer.ppo.v1 import PPOTrainer, PPOTrainerSync
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig, PolicyLossConfig

from agentcore_rl_toolkit.backends.verl import per_rollout_token_mean as prtm
from agentcore_rl_toolkit.backends.verl.trainer import AgentCorePPOTrainerSync
from agentcore_rl_toolkit.backends.verl.trainer_mixins import variable_row_batching as vrb

from .test_trainer_batching import TRAINER_MODES, _make_config, _trainer

N = 3  # rollouts in the mini-batch (the configured pre-expansion sequence count)
PROMPT_LEN = 2
SUM, MEAN = "seq-mean-token-sum", "seq-mean-token-mean"
ATOL = 1e-7
TERMS = ("actor/pg_loss", "kl_loss", "actor/entropy_loss")
_ORIGINAL_AGG_LOSS = core_algos.agg_loss


def _actor_config(mode, *, kl=True, entropy_coeff=0.01):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode="vanilla"),
        loss_agg_mode=mode,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        clip_ratio_c=3.0,
        use_kl_loss=kl,
        kl_loss_type="low_var_kl",
        kl_loss_coef=0.05,
        entropy_coeff=entropy_coeff,
    )


# ---------------------------------------------------------------------------------------------------
# Synthetic rollouts. A token is a dict; "logp" and "ent" index the differentiable per-token parameters
# of its rollout, so the oracle and the expanded rows put their gradients on the same leaves.


def _rollouts(seed):
    """N rollouts of trainable tokens: one advantage per rollout (GRPO), ratios past both clip bounds and
    below 1 / clip_ratio_c, so plain clipping and the dual-clip branch (negative advantage) are exercised."""
    rng = random.Random(seed)
    rollouts = []
    for r, adv in enumerate((1.5, -2.0, 0.7)[:N]):
        tokens = []
        for t in range(rng.randint(4, 9)):
            old = rng.uniform(-3, -0.1)
            tokens.append(
                {
                    "rollout": r,
                    "index": t,
                    "adv": adv,
                    "old": old,
                    "new": old + rng.choice([-2.0, -0.5, 0.0, 0.1, 0.4, 1.5]),
                    "ref": old + rng.uniform(-0.5, 0.5),
                    "ent": rng.uniform(0.1, 2.0),
                    "isw": rng.uniform(0.5, 2.0),
                    "mask": 1.0,
                }
            )
        rollouts.append(tokens)
    return rollouts


def _params(rollouts):
    """Leaf tensors holding every trainable token's log-prob and entropy, per rollout."""
    logp = [torch.tensor([t["new"] for t in r], dtype=torch.float64, requires_grad=True) for r in rollouts]
    ent = [torch.tensor([t["ent"] for t in r], dtype=torch.float64, requires_grad=True) for r in rollouts]
    return logp, ent


def _expand(rollouts, seed):
    """Cut every rollout into 2 or 3 rows; each row after the first carries a masked history prefix
    (tokens a context rewrite kept, already trained in an earlier row)."""
    rng = random.Random(seed)
    keys, rows = [], []
    for r, tokens in enumerate(rollouts):
        k = 2 + (r + seed) % 2
        cuts = sorted(rng.sample(range(1, len(tokens)), k=k - 1))
        for idx, (a, b) in enumerate(zip([0, *cuts], [*cuts, len(tokens)], strict=True)):
            history = [dict(t, mask=0.0) for t in tokens[: rng.randint(0, a)]]
            keys.append(f"uid{r}_s{r}_{idx}")
            rows.append(history + tokens[a:b])
    return keys, rows


def _micro_batch(rows, params, *, weights=None, adv_scales=None, with_is=True):
    """A worker micro-batch: padded response fields, and model outputs laid out as verl's engines return
    them (one flat tensor over every sequence's prompt and response, read back by no_padding_2_padding)."""
    logp, ent = params
    width = max(len(r) for r in rows)
    adv_scales = adv_scales or [1.0] * len(rows)

    def col(field, fill, scales=None):
        return torch.tensor(
            [
                [t[field] * (s if scales else 1.0) for t in r] + [fill] * (width - len(r))
                for r, s in zip(rows, scales or [1.0] * len(rows), strict=True)
            ],
            dtype=torch.float64,
        )

    response_mask = col("mask", 0.0)
    response_attention = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
    fields = {
        "prompts": torch.zeros(len(rows), PROMPT_LEN, dtype=torch.long),
        "responses": torch.zeros(len(rows), width, dtype=torch.long),
        "attention_mask": torch.cat([torch.ones(len(rows), PROMPT_LEN, dtype=torch.long), response_attention], 1),
        "response_mask": response_mask,
        "old_log_probs": col("old", 0.0),
        "advantages": col("adv", 0.0, adv_scales),
        "ref_log_prob": col("ref", 0.0),
    }
    if with_is:
        fields["rollout_is_weights"] = col("isw", 1.0)
    if weights is not None:
        fields[prtm.WEIGHT_FIELD] = torch.tensor(
            [[w] * len(r) + [0.0] * (width - len(r)) for r, w in zip(rows, weights, strict=True)], dtype=torch.float64
        )
    data = TensorDict(fields, batch_size=[len(rows)])
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(response_mask.sum()), global_batch_size=N)

    def flat(per_rollout):
        # response token j of a row sits at sequence position PROMPT_LEN - 1 + j (left shift by one)
        pad = torch.zeros(1, dtype=torch.float64)
        pieces = []
        for r in rows:
            pieces += [pad] * (PROMPT_LEN - 1)
            pieces += [per_rollout[t["rollout"]][t["index"]].reshape(1) for t in r]
            pieces.append(pad)
        return torch.cat(pieces)

    return {"log_probs": flat(logp), "entropy": flat(ent)}, data


def _chunks(keys, rows, micro_batches, seed):
    """Shuffle the rows and split them into micro-batches, so a rollout's rows land in different ones."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    size = -(-len(order) // micro_batches)
    return [order[i : i + size] for i in range(0, len(order), size)]


def _run(loss_fn, batches, params):
    """Sum each micro-batch's loss and term metrics (gradient accumulation), then backprop the total."""
    total, terms = 0.0, dict.fromkeys(TERMS, 0.0)
    for model_output, data in batches:
        loss, metrics = loss_fn(model_output, data)
        total = total + loss
        for term in TERMS:
            if term in metrics:  # kl_loss only with use_kl_loss
                terms[term] += metrics[term].values[0]
    for leaf in [*params[0], *params[1]]:
        leaf.grad = None
    total.backward()
    grads = torch.cat([leaf.grad.clone() for leaf in [*params[0], *params[1]]])
    return total.item(), terms, grads


def _oracle(rollouts, params, with_is=True, **config):
    batch = _micro_batch(rollouts, params, with_is=with_is)
    return _run(partial(verl_losses.ppo_loss, _actor_config(MEAN, **config)), [batch], params)


def _expanded(rollouts, params, seed, micro_batches, with_is=True, **config):
    keys, rows = _expand(rollouts, seed)
    masks = [torch.tensor([t["mask"] for t in r]) for r in rows]
    weights = vrb.per_rollout_scales(keys, [{} for _ in keys], masks)
    batches = [
        _micro_batch([rows[i] for i in chunk], params, weights=[weights[i] for i in chunk], with_is=with_is)
        for chunk in _chunks(keys, rows, micro_batches, seed)
    ]
    loss_fn = partial(prtm.per_rollout_token_mean_loss, config=_actor_config(SUM, **config))
    return _run(lambda model_output, data: loss_fn(model_output, data), batches, params)


def _advantage_scaling(rollouts, params, seed, micro_batches):
    """What #264 first did: verl's plain ppo_loss in sum mode with each row's advantages scaled by 1 / n."""
    keys, rows = _expand(rollouts, seed)
    masks = [torch.tensor([t["mask"] for t in r]) for r in rows]
    scales = vrb.per_rollout_scales(keys, [{} for _ in keys], masks)
    batches = [
        _micro_batch([rows[i] for i in chunk], params, adv_scales=[scales[i] for i in chunk])
        for chunk in _chunks(keys, rows, micro_batches, seed)
    ]
    return _run(partial(verl_losses.ppo_loss, _actor_config(SUM)), batches, params)


# ---------------------------------------------------------------------------------------------------
# The loss


@pytest.mark.parametrize("seed", range(6))
def test_every_rollout_is_cut_into_rows_that_cross_micro_batches(seed):
    keys, rows = _expand(_rollouts(seed), seed)
    rows_per_rollout = [sum(vrb.rollout_of(k) == f"uid{r}_s{r}" for k in keys) for r in range(N)]
    assert min(rows_per_rollout) >= 2
    chunk_of = {i: c for c, chunk in enumerate(_chunks(keys, rows, 3, seed)) for i in chunk}
    spans = [{chunk_of[i] for i, k in enumerate(keys) if vrb.rollout_of(k) == f"uid{r}_s{r}"} for r in range(N)]
    assert max(len(s) for s in spans) >= 2


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("micro_batches", [1, 2, 3])
@pytest.mark.parametrize("with_is", [False, True])
def test_expanded_rows_give_verls_one_row_per_rollout_value(seed, micro_batches, with_is):
    rollouts = _rollouts(seed)
    params = _params(rollouts)
    want_loss, want_terms, want_grads = _oracle(rollouts, params, with_is=with_is)
    got_loss, got_terms, got_grads = _expanded(rollouts, params, seed, micro_batches, with_is=with_is)
    assert got_loss == pytest.approx(want_loss, abs=ATOL)
    for term in TERMS:
        assert got_terms[term] == pytest.approx(want_terms[term], abs=ATOL), term
    torch.testing.assert_close(got_grads, want_grads, atol=ATOL, rtol=0)


@pytest.mark.parametrize(("kl", "entropy_coeff"), [(False, 0.0), (True, 0.0), (False, 0.01)])
def test_each_term_alone_matches(kl, entropy_coeff):
    rollouts = _rollouts(2)
    params = _params(rollouts)
    want_loss, _, want_grads = _oracle(rollouts, params, kl=kl, entropy_coeff=entropy_coeff)
    got_loss, _, got_grads = _expanded(rollouts, params, 2, 2, kl=kl, entropy_coeff=entropy_coeff)
    assert got_loss == pytest.approx(want_loss, abs=ATOL)
    torch.testing.assert_close(got_grads, want_grads, atol=ATOL, rtol=0)


def test_the_value_does_not_depend_on_how_a_rollout_is_cut():
    rollouts = _rollouts(1)
    params = _params(rollouts)
    values = [_expanded(rollouts, params, cut_seed, 2)[0] for cut_seed in range(10)]
    assert max(values) - min(values) < ATOL


def test_advantage_scaling_fixes_only_the_policy_term():
    """The bug this replaces: scaled advantages reach the policy loss, but KL and entropy still add every
    token's value, as if their coefficients were multiplied by each rollout's token count."""
    rollouts = _rollouts(3)
    params = _params(rollouts)
    want_loss, want_terms, _ = _oracle(rollouts, params)
    got_loss, got_terms, _ = _advantage_scaling(rollouts, params, 3, 2)
    assert got_terms["actor/pg_loss"] == pytest.approx(want_terms["actor/pg_loss"], abs=ATOL)
    assert abs(got_terms["kl_loss"] - want_terms["kl_loss"]) > 1e-3
    assert abs(got_terms["actor/entropy_loss"] - want_terms["actor/entropy_loss"]) > 1e-3
    assert abs(got_loss - want_loss) > 1e-4


def test_verls_own_mode_on_expanded_rows_counts_a_rollout_per_row():
    """The motivating bug: verl averages each row and adds the row means, so a split rollout votes per row."""
    rollouts = _rollouts(1)
    params = _params(rollouts)
    keys, rows = _expand(rollouts, 1)
    want_loss = _oracle(rollouts, params)[0]
    got_loss = _run(partial(verl_losses.ppo_loss, _actor_config(MEAN)), [_micro_batch(rows, params)], params)[0]
    assert abs(got_loss - want_loss) > 1e-3


def test_ppo_loss_aggregates_three_sum_mode_terms_with_the_weight_shape():
    """verl-upgrade sentinel: the weight reaches the loss only through agg_loss calls in sum mode."""
    rollouts = _rollouts(0)
    params = _params(rollouts)
    keys, rows = _expand(rollouts, 0)
    model_output, data = _micro_batch(rows, params, weights=[0.5] * len(rows))
    calls = []

    def spy(loss_mat, loss_mask, loss_agg_mode, *args, **kwargs):
        calls.append((loss_agg_mode, tuple(loss_mat.shape)))
        return _ORIGINAL_AGG_LOSS(loss_mat, loss_mask, loss_agg_mode, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core_algos, "agg_loss", spy)
        mp.setattr(verl_losses, "agg_loss", spy)
        prtm.per_rollout_token_mean_loss(model_output, data, config=_actor_config(SUM))
        assert core_algos.agg_loss is spy and verl_losses.agg_loss is spy  # restored to what was there
    width = max(len(r) for r in rows)
    assert [c for c in calls if c[0] == SUM] == [(SUM, (len(rows), width))] * 3


def test_agg_loss_is_untouched_by_import_and_restored_after_an_error():
    assert core_algos.agg_loss is _ORIGINAL_AGG_LOSS and verl_losses.agg_loss is _ORIGINAL_AGG_LOSS
    rollouts = _rollouts(0)
    params = _params(rollouts)
    model_output, data = _micro_batch(rollouts, params, weights=[1.0] * N)
    data[prtm.WEIGHT_FIELD] = data[prtm.WEIGHT_FIELD][:, :-1]  # wrong width
    with pytest.raises(ValueError, match="shape"):
        prtm.per_rollout_token_mean_loss(model_output, data, config=_actor_config(SUM))
    assert core_algos.agg_loss is _ORIGINAL_AGG_LOSS and verl_losses.agg_loss is _ORIGINAL_AGG_LOSS


def test_the_loss_refuses_a_batch_without_weights_or_a_mean_mode_config():
    rollouts = _rollouts(0)
    params = _params(rollouts)
    model_output, data = _micro_batch(rollouts, params)
    with pytest.raises(KeyError, match=prtm.WEIGHT_FIELD):
        prtm.per_rollout_token_mean_loss(model_output, data, config=_actor_config(SUM))
    model_output, data = _micro_batch(rollouts, params, weights=[1.0] * N)
    with pytest.raises(ValueError, match="seq-mean-token-sum"):
        prtm.per_rollout_token_mean_loss(model_output, data, config=_actor_config(MEAN))


# ---------------------------------------------------------------------------------------------------
# Trainer side: weights, installing the loss, the entropy metric, validation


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
    def __init__(self, **store):
        self.store = store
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


class _ActorWorkerGroup:
    def __init__(self):
        self.loss_fns = []

    def set_loss_fn(self, loss_fn):
        self.loss_fns.append(loss_fn)


# rollout u0 has two rows (3 + 1 trainable tokens), u1 one row (2); the last row is verl's padding
_KEYS = ["u0_s0_0", "u0_s0_1", "u1_s1_0", "pad_0_0"]
_TAGS = [{}, {}, {}, {"is_padding": True}]
_MASKS = [torch.tensor([1.0, 1.0, 1.0]), torch.tensor([0.0, 0.0, 0.0, 1.0]), torch.tensor([1.0, 1.0]), torch.zeros(2)]
_ADVANTAGES = [torch.full((3,), 2.0), torch.full((4,), 2.0), torch.full((2,), -1.0), torch.zeros(2)]


def _mean_trainer(*overrides):
    return AgentCorePPOTrainerSync(
        _make_config(
            "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
            *overrides,
        )
    )


def test_mean_mode_writes_a_weight_on_every_row_and_leaves_the_advantages_alone(monkeypatch):
    trainer = _mean_trainer()
    fake = _FakeTQ(advantages=_ADVANTAGES, response_mask=_MASKS)
    monkeypatch.setattr(PPOTrainer, "_compute_advantage", lambda self, batch, metrics: batch)
    monkeypatch.setattr(vrb, "tq", fake)
    assert trainer._compute_advantage(_Batch(_KEYS, _TAGS), {}) == "put-meta"
    assert isinstance(fake.put, TensorDict) and list(fake.put.keys()) == [prtm.WEIGHT_FIELD]
    rows = [t.tolist() for t in fake.put[prtm.WEIGHT_FIELD].unbind()]
    assert rows == [[0.25] * 3, [0.25] * 4, [0.5] * 2, [1.0] * 2]


def test_sum_mode_writes_nothing(monkeypatch):
    trainer = AgentCorePPOTrainerSync(_make_config())
    fake = _FakeTQ(advantages=_ADVANTAGES, response_mask=_MASKS)
    batch = _Batch(_KEYS, _TAGS)
    monkeypatch.setattr(PPOTrainer, "_compute_advantage", lambda self, batch, metrics: batch)
    monkeypatch.setattr(vrb, "tq", fake)
    assert trainer._compute_advantage(batch, {}) is batch
    assert fake.put is None


def _on_init_end(trainer, monkeypatch):
    """Run the trainer's on_init_end with verl's own (weight sync after checkpoint load) recorded, not run."""
    verl_calls = []
    monkeypatch.setattr(PPOTrainerSync, "on_init_end", lambda self: verl_calls.append(self))
    trainer.actor_rollout_wg = _ActorWorkerGroup()
    trainer.on_init_end()
    assert verl_calls == [trainer]


def test_mean_mode_installs_the_sum_mode_loss_and_keeps_the_users_config(monkeypatch):
    trainer = _mean_trainer()
    _on_init_end(trainer, monkeypatch)
    assert trainer.config.actor_rollout_ref.actor.loss_agg_mode == MEAN
    (loss_fn,) = trainer.actor_rollout_wg.loss_fns
    assert loss_fn.func is prtm.per_rollout_token_mean_loss
    config = loss_fn.keywords["config"]
    assert isinstance(config, ActorConfig) and config.loss_agg_mode == SUM
    assert config.use_kl_loss == trainer.config.actor_rollout_ref.actor.use_kl_loss


def test_sum_mode_keeps_verls_loss(monkeypatch):
    trainer = AgentCorePPOTrainerSync(_make_config("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1"))
    _on_init_end(trainer, monkeypatch)
    assert trainer.actor_rollout_wg.loss_fns == []


def _entropy_metric(trainer, monkeypatch, verl_metrics):
    def verl_old_log_prob(self, batch, metrics):
        metrics.update(verl_metrics)
        return batch

    entropy = [
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([9.0, 9.0, 9.0, 4.0]),
        torch.tensor([5.0, 7.0]),
        torch.ones(2),
    ]
    monkeypatch.setattr(PPOTrainer, "_compute_old_log_prob", verl_old_log_prob)
    monkeypatch.setattr(vrb, "tq", _FakeTQ(entropy=entropy, response_mask=_MASKS))
    metrics = {}
    trainer._compute_old_log_prob(_Batch(_KEYS, _TAGS), metrics)
    return metrics


def test_mean_mode_logs_each_rollouts_token_mean_entropy(monkeypatch):
    metrics = _entropy_metric(_mean_trainer(), monkeypatch, {"actor/entropy": 0.0})
    # u0: (1 + 2 + 3 + 4) / 4 over both rows; u1: (5 + 7) / 2; padding left out
    assert metrics[vrb.ENTROPY_METRIC] == pytest.approx((2.5 + 6.0) / 2)


def test_no_entropy_metric_in_sum_mode_or_without_verls_entropy(monkeypatch):
    sum_trainer = AgentCorePPOTrainerSync(_make_config())
    assert vrb.ENTROPY_METRIC not in _entropy_metric(sum_trainer, monkeypatch, {"actor/entropy": 0.0})
    # bypass mode: verl computes no entropy and records no actor/entropy
    assert vrb.ENTROPY_METRIC not in _entropy_metric(_mean_trainer(), monkeypatch, {})


@pytest.mark.parametrize("mode", list(TRAINER_MODES))
def test_every_mode_accepts_seq_mean_token_mean(mode):
    trainer = _trainer(mode, "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean")
    assert trainer._per_rollout_token_mean
    assert trainer.config.actor_rollout_ref.actor.loss_agg_mode == MEAN


def test_mean_mode_requires_the_vanilla_policy_loss():
    with pytest.raises(ValueError, match="loss_mode=vanilla"):
        _mean_trainer("actor_rollout_ref.actor.policy_loss.loss_mode=gspo")


def test_mean_mode_rejects_score_centering():
    with pytest.raises(ValueError, match="score_centering"):
        _mean_trainer("++actor_rollout_ref.actor.policy_loss.rollout_correction={score_centering:true}")
