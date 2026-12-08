"""Tests for the slime backend's sandbox pre-open wiring and LookaheadDataSource."""

from __future__ import annotations

import copy
import random
import sys
from types import ModuleType, SimpleNamespace

import pytest

from agentcore_rl_toolkit.sandbox.preopen import ClaimedSession

# ---------------------------------------------------------------------------
# A fake slime.rollout.data_source mirroring slime's RolloutDataSource order logic
# (sequential offset, reshuffle with seed + epoch on wrap), so the look-ahead
# prediction can be checked against what the data source actually yields.
# ---------------------------------------------------------------------------


class _FakeDataset:
    def __init__(self, samples, seed, shuffle):
        self.origin_samples = list(samples)
        self.samples = list(samples)
        self.seed = seed
        self.epoch_id = -1
        if shuffle:
            self.shuffle(0)

    def shuffle(self, new_epoch_id):
        if self.epoch_id == new_epoch_id:
            return
        random.seed(self.seed + new_epoch_id)
        permutation = list(range(len(self.samples)))
        random.shuffle(permutation)
        self.samples = [self.origin_samples[i] for i in permutation]
        self.epoch_id = new_epoch_id

    def __len__(self):
        return len(self.samples)


class _FakeRolloutDataSourceWithBuffer:
    def __init__(self, args):
        self.args = args
        self.epoch_id = 0
        self.sample_offset = 0
        self.sample_index = 0
        self.sample_group_index = 0
        self.buffer = []
        self.dataset = _FakeDataset(args.prompts, args.rollout_seed, args.rollout_shuffle)

    def get_buffer_length(self):
        return len(self.buffer)

    buffer_filter = None  # like --buffer-filter-path: (buffer, n) -> groups it takes out of the buffer

    def get_samples(self, num_samples):
        if self.buffer_filter is None:
            out = self.buffer[:num_samples]
            self.buffer = self.buffer[num_samples:]
        else:
            out = self.buffer_filter(self.buffer, num_samples)
            for group in out:
                self.buffer.remove(group)
        num_samples -= len(out)
        if num_samples == 0:
            return out
        if self.sample_offset + num_samples <= len(self.dataset):
            prompts = self.dataset.samples[self.sample_offset : self.sample_offset + num_samples]
            self.sample_offset += num_samples
        else:
            prompts = self.dataset.samples[self.sample_offset :]
            num_samples -= len(prompts)
            self.epoch_id += 1
            if self.args.rollout_shuffle:
                self.dataset.shuffle(self.epoch_id)
            prompts += self.dataset.samples[:num_samples]
            self.sample_offset = num_samples
        for prompt in prompts:
            group = []
            for _ in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(prompt)
                sample.group_index = self.sample_group_index
                group.append(sample)
            self.sample_group_index += 1
            out.append(group)
        return out

    def add_samples(self, samples):
        self.buffer.extend(samples)

    def load(self, rollout_id=None):
        # slime restores offset/epoch from args.load; these tests resume with no saved state.
        if not self.args.rollout_global_dataset or self.args.load is None:
            return
        raise NotImplementedError


if "slime.rollout.data_source" not in sys.modules:
    _ds = ModuleType("slime.rollout.data_source")
    _ds.RolloutDataSourceWithBuffer = _FakeRolloutDataSourceWithBuffer
    _rollout = ModuleType("slime.rollout")
    _rollout.data_source = _ds
    sys.modules.update({"slime.rollout": _rollout, "slime.rollout.data_source": _ds})

from agentcore_rl_toolkit.backends.slime.integration import lookahead  # noqa: E402
from agentcore_rl_toolkit.backends.slime.integration import rollout as rollout_mod  # noqa: E402
from agentcore_rl_toolkit.backends.slime.integration.rollout import PreopenSettings  # noqa: E402

# ---------------------------------------------------------------------------
# PreopenSettings
# ---------------------------------------------------------------------------


def test_settings_absent_means_disabled():
    assert PreopenSettings.from_config(None) is None
    assert PreopenSettings.from_config({}) is None


def test_settings_parse_and_key_lookup():
    settings = PreopenSettings.from_config({"runtime_arn_path": "task.runtime_arn", "lookahead_batches": 3})
    assert settings.lookahead_batches == 3 and settings.max_preopened == 256
    assert settings.key({"task": {"runtime_arn": "arn:x"}}) == "arn:x"
    assert settings.key({"task": {}}) is None
    assert settings.key({"task": "not a dict"}) is None
    assert settings.key(None) is None


def test_settings_idle_limit_defaults_to_lifetime_minus_rollout_budget(monkeypatch):
    budgets = []
    monkeypatch.setattr(rollout_mod, "max_idle_from_lifetime", lambda budget: budgets.append(budget) or "lookup")
    default = PreopenSettings.from_config({"runtime_arn_path": "task.runtime_arn"})
    assert default.idle_limit(max_rollout_time=1800) == "lookup"
    budgeted = PreopenSettings.from_config({"runtime_arn_path": "task.runtime_arn", "rollout_budget_s": 600})
    assert budgeted.idle_limit(max_rollout_time=1800) == "lookup"
    assert budgets == [1800, 600.0]
    fixed = PreopenSettings.from_config({"runtime_arn_path": "task.runtime_arn", "max_idle_s": 900})
    assert fixed.idle_limit(max_rollout_time=1800) == 900.0


def test_settings_per_task_rollout_budget_from_payload_paths(monkeypatch):
    captured = []
    monkeypatch.setattr(rollout_mod, "max_idle_from_lifetime", lambda budget: captured.append(budget) or "lookup")
    settings = PreopenSettings.from_config(
        {
            "runtime_arn_path": "task.runtime_arn",
            "rollout_budget_paths": ["task.agent_timeout", "task.verifier_timeout"],
            "rollout_budget_s": 300,
        }
    )
    assert settings.key({"task": {"runtime_arn": "arn:a", "agent_timeout": 450.0, "verifier_timeout": 900}}) == "arn:a"
    assert settings.key({"task": {"runtime_arn": "arn:b", "agent_timeout": 450.0}}) == "arn:b"  # incomplete
    assert settings.idle_limit(max_rollout_time=7500) == "lookup"
    budget = captured[0]
    assert budget("arn:a") == 1650.0
    assert budget("arn:b") == 7500  # no complete payload recorded: the rollout timeout


@pytest.mark.parametrize(
    "block",
    [{"lookahead_batches": 2}, {"runtime_arn_path": "a", "bogus": 1}, {"runtime_arn_path": "a", "max_preopened": -1}],
)
def test_settings_reject_bad_blocks(block):
    with pytest.raises(ValueError):
        PreopenSettings.from_config(block)


# ---------------------------------------------------------------------------
# generate(): claimed session ID is the rollout session ID, and it is released
# ---------------------------------------------------------------------------


class _FakePreopener:
    def __init__(self, claim):
        self._claim = claim
        self.claimed, self.released = [], []

    async def claim(self, key):
        self.claimed.append(key)
        return self._claim

    async def release(self, key, session_id):
        self.released.append((key, session_id))


def _service(preopener):
    return SimpleNamespace(
        preopener=preopener,
        preopen=PreopenSettings.from_config({"runtime_arn_path": "task.runtime_arn"}) if preopener else None,
    )


def _sample(make_sample, arn="arn:aws:bedrock-agentcore:us-west-2:1:runtime/t"):
    return make_sample(metadata={"payload": {"task": {"runtime_arn": arn}}})


@pytest.fixture
def patched(monkeypatch):
    seen = {}

    def install(service, fail=False):
        monkeypatch.setattr(rollout_mod, "AgentCoreRLService", lambda args: service)
        monkeypatch.setattr(rollout_mod, "_score_centering_top_k", lambda args: 0)

        async def fake_generate(service, args, sample, sampling_params, payload, sid, top_k):
            seen["sid"] = sid
            if fail:
                raise RuntimeError("rollout broke")
            return ["ok"]

        monkeypatch.setattr(rollout_mod, "_generate", fake_generate)
        return seen

    return install


@pytest.mark.asyncio
async def test_generate_uses_claimed_session_and_releases_it(make_sample, patched):
    claim = ClaimedSession(key="k", session_id="s" * 36, preopened=True, wait_s=0.0, idle_s=12.0)
    pre = _FakePreopener(claim)
    seen = patched(_service(pre))
    sample = _sample(make_sample)
    assert await rollout_mod.generate(SimpleNamespace(), sample, {}) == ["ok"]
    assert seen["sid"] == claim.session_id == sample.session_id
    assert pre.released == [(pre.claimed[0], claim.session_id)]
    assert sample.metadata["preopen"] == {"preopened": True, "wait_s": 0.0, "idle_s": 12.0}


@pytest.mark.asyncio
async def test_generate_on_a_miss_uses_a_fresh_id_and_still_releases(make_sample, patched):
    pre = _FakePreopener(None)
    seen = patched(_service(pre))
    sample = _sample(make_sample)
    await rollout_mod.generate(SimpleNamespace(), sample, {})
    assert len(seen["sid"]) == 36
    assert pre.released == [(pre.claimed[0], seen["sid"])]
    assert sample.metadata["preopen"]["preopened"] is False


@pytest.mark.asyncio
async def test_generate_releases_when_the_rollout_raises(make_sample, patched):
    claim = ClaimedSession(key="k", session_id="s" * 36, preopened=True, wait_s=0.0, idle_s=0.0)
    pre = _FakePreopener(claim)
    patched(_service(pre), fail=True)
    with pytest.raises(RuntimeError):
        await rollout_mod.generate(SimpleNamespace(), _sample(make_sample), {})
    assert pre.released == [(pre.claimed[0], claim.session_id)]


@pytest.mark.asyncio
async def test_generate_without_preopen_is_unchanged(make_sample, patched):
    seen = patched(_service(None))
    sample = _sample(make_sample)
    await rollout_mod.generate(SimpleNamespace(), sample, {})
    assert len(seen["sid"]) == 36
    assert "preopen" not in sample.metadata


# ---------------------------------------------------------------------------
# LookaheadDataSource
# ---------------------------------------------------------------------------


class _RecordingPreopener:
    def __init__(self):
        self.calls = []

    def reserve(self, drawn, upcoming):
        self.calls.append((list(drawn), list(upcoming)))

    def preopened_count(self):
        return 0


def _args(make_sample, n_prompts, shuffle=True, num_rollout=None, batch=2, n=2):
    prompts = [
        make_sample(metadata={"payload": {"task": {"runtime_arn": f"arn:{i}"}}}, prompt=f"p{i}")
        for i in range(n_prompts)
    ]
    return SimpleNamespace(
        prompts=prompts,
        rollout_seed=42,
        rollout_shuffle=shuffle,
        rollout_batch_size=batch,
        over_sampling_batch_size=batch,
        n_samples_per_prompt=n,
        num_rollout=num_rollout,
        partial_rollout=False,
        rollout_global_dataset=True,
        load=None,  # no data-source state to restore
    )


@pytest.fixture
def source(monkeypatch, make_sample):
    pre = _RecordingPreopener()
    service = SimpleNamespace(
        preopener=pre,
        preopen=PreopenSettings.from_config({"runtime_arn_path": "task.runtime_arn", "lookahead_batches": 2}),
    )
    monkeypatch.setattr(lookahead, "AgentCoreRLService", lambda args: service)

    def build(**kwargs):
        return lookahead.LookaheadDataSource(_args(make_sample, **kwargs)), pre

    return build


@pytest.mark.parametrize("shuffle", [True, False])
def test_upcoming_matches_the_next_draws_across_epochs(source, shuffle):
    ds, pre = source(n_prompts=5, shuffle=shuffle)  # batches of 2 over 5 prompts wrap every few draws
    for _ in range(12):
        ds.get_samples(2)
    for i in range(len(pre.calls) - 2):
        _, upcoming = pre.calls[i]
        actual = pre.calls[i + 1][0] + pre.calls[i + 2][0]
        assert upcoming == actual, f"draw {i}"


def test_drawn_and_upcoming_repeat_keys_per_response(source):
    ds, pre = source(n_prompts=6, n=3)
    groups = ds.get_samples(2)
    drawn, upcoming = pre.calls[0]
    assert len(drawn) == 2 * 3 and len(upcoming) == 2 * 2 * 3
    assert drawn == [g[0].metadata["payload"]["task"]["runtime_arn"] for g in groups for _ in range(3)]


def test_lookahead_stops_at_the_last_draw(source):
    ds, pre = source(n_prompts=10, num_rollout=3)
    for _ in range(3):
        ds.get_samples(2)
    assert [len(up) for _, up in pre.calls] == [8, 4, 0]


@pytest.mark.parametrize("loaded", [None, -1, 0, 1])
def test_lookahead_stops_at_the_last_draw_of_a_resumed_run(source, loaded):
    # slime resumes at loaded + 1 (a "release" base checkpoint loads as 0) and calls
    # load(start_rollout_id - 1); only the remaining draws may be announced.
    ds, pre = source(n_prompts=10, num_rollout=3)
    ds.load(loaded)
    start = 0 if loaded is None else loaded + 1
    for _ in range(3 - start):
        ds.get_samples(2)
    assert [len(up) for _, up in pre.calls] == [8, 4, 0][start:]


def test_requeued_groups_are_reported_again_when_redrawn(source):
    ds, pre = source(n_prompts=10, num_rollout=3)
    first = ds.get_samples(2)
    ds.add_samples(first)
    again = ds.get_samples(2)
    assert [g[0].prompt for g in again] == [g[0].prompt for g in first]
    assert pre.calls[1][0] == pre.calls[0][0]
    # A redrawn group does not advance the run, so the window still covers two draws.
    assert len(pre.calls[1][1]) == 8


def test_rejects_over_sampling(make_sample, monkeypatch):
    args = _args(make_sample, 4)
    args.over_sampling_batch_size = 4
    with pytest.raises(ValueError):
        lookahead.LookaheadDataSource(args)


def test_rejects_dynamic_sampling_filter(make_sample):
    args = _args(make_sample, 4)
    args.dynamic_sampling_filter_path = "my.filter"
    with pytest.raises(ValueError, match="dynamic-sampling-filter"):
        lookahead.LookaheadDataSource(args)


def test_budgets_of_the_whole_dataset_are_read_before_the_first_reserve(monkeypatch, make_sample):
    args = _args(make_sample, 4, shuffle=False)  # the first window covers prompts 0 to 2 only
    for i, prompt in enumerate(args.prompts):
        # Prompts 0 and 3 share a Runtime; the later one has the longer verifier.
        prompt.metadata["payload"]["task"]["runtime_arn"] = "arn:shared" if i in (0, 3) else f"arn:{i}"
        prompt.metadata["payload"]["task"]["verifier_timeout"] = 600 if i == 0 else 3600
    settings = PreopenSettings.from_config(
        {"runtime_arn_path": "task.runtime_arn", "rollout_budget_paths": ["task.verifier_timeout"]}
    )
    seen = []

    class Pre(_RecordingPreopener):
        def reserve(self, drawn, upcoming):
            seen.append(dict(settings._budgets))
            super().reserve(drawn, upcoming)

    service = SimpleNamespace(preopener=Pre(), preopen=settings)
    monkeypatch.setattr(lookahead, "AgentCoreRLService", lambda args: service)
    ds = lookahead.LookaheadDataSource(args)
    ds.get_samples(1)  # the window holds only part of the dataset
    assert seen[0]["arn:shared"] == 3600


def test_dataset_draws_are_counted_when_a_buffer_filter_returns_fewer_groups(source):
    ds, pre = source(n_prompts=10, num_rollout=3)
    first = ds.get_samples(2)
    ds.add_samples(first)
    ds.buffer_filter = lambda buffer, n: buffer[:1]  # hands back one of the two buffered groups
    ds.get_samples(2)  # one from the buffer, one new from the dataset
    ds.buffer_filter = None
    ds.get_samples(2)  # the rest of the buffer and one new prompt
    assert ds._groups_drawn == 4  # dataset prompts drawn, whatever the filter returned
