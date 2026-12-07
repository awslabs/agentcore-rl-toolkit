"""slime data source that announces upcoming rollouts to the sandbox pre-opener.

    --data-source-path agentcore_rl_toolkit.backends.slime.integration.lookahead.LookaheadDataSource

Requires ``sandbox_preopen`` in the ``--custom-config-path`` YAML (see ``rollout.py``). On every
draw it reports the drawn rollouts and the rollouts of the next ``lookahead_batches`` draws to
``SandboxPreopener.reserve()``, one key per rollout (``n_samples_per_prompt`` per prompt). The
prediction replays slime's own order (a sequential offset through the dataset, reshuffled with
``seed + epoch`` each epoch) without advancing the data source, and stops at the run's last draw.

Groups slime returns to the buffer (``add_samples``) are drawn again later and reported again
then. A drawn rollout stays in the pre-opener's demand until it claims a session, so a group slime
aborts before its rollouts start would hold sessions for the rest of the run. The data source
therefore rejects the options under which slime aborts drawn groups: over-sampling, partial
rollouts, and a dynamic sampling filter.

With ``rollout_budget_paths``, the per-task rollout budgets of the whole dataset are read before
the first session starts, so each task Runtime's idle limit covers the longest task that uses it.
"""

from __future__ import annotations

import logging
import random
from typing import Any

from slime.rollout.data_source import RolloutDataSourceWithBuffer
from slime.utils.types import Sample

from .rollout import AgentCoreRLService

logger = logging.getLogger(__name__)


class LookaheadDataSource(RolloutDataSourceWithBuffer):
    def __init__(self, args):
        super().__init__(args)
        if getattr(args, "over_sampling_batch_size", args.rollout_batch_size) != args.rollout_batch_size:
            raise ValueError("LookaheadDataSource requires --over-sampling-batch-size equal to --rollout-batch-size")
        if getattr(args, "partial_rollout", False):
            raise ValueError("LookaheadDataSource does not support --partial-rollout")
        if getattr(args, "dynamic_sampling_filter_path", None) is not None:
            raise ValueError("LookaheadDataSource does not support --dynamic-sampling-filter-path")
        self._groups_drawn = 0  # prompts drawn from the dataset (not the buffer) by this process
        # The rollout manager is created before the start rollout is known, so its args do not
        # carry it; the trainer reports it through load(start_rollout_id - 1).
        self._start_rollout_id = 0
        self._budgets_read = False

    def load(self, rollout_id=None):
        super().load(rollout_id)
        if rollout_id is not None:
            self._start_rollout_id = rollout_id + 1

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        buffered = self.get_buffer_length()
        samples = super().get_samples(num_samples)
        # A buffer filter may return fewer groups than it was asked for; count what left the buffer.
        self._groups_drawn += len(samples) - (buffered - self.get_buffer_length())
        service = AgentCoreRLService(self.args)
        if service.preopener is not None and self.dataset is not None:
            settings = service.preopen
            if not self._budgets_read:
                # Record every task's budget before any idle limit is resolved from it.
                for prompt in self.dataset.origin_samples:
                    settings.key((prompt.metadata or {}).get("payload"))
                self._budgets_read = True
            drawn = [k for group in samples for k in self._keys(settings, group[0])]
            ahead = settings.lookahead_batches * self.args.rollout_batch_size
            upcoming = [k for prompt in self._peek(ahead) for k in self._keys(settings, prompt)]
            service.preopener.reserve(drawn=drawn, upcoming=upcoming)
            logger.info(
                "[agentcore] lookahead drawn=%d upcoming=%d preopened=%d",
                len(drawn),
                len(upcoming),
                service.preopener.preopened_count(),
            )
        return samples

    def _keys(self, settings, prompt: Sample) -> list[str]:
        key = settings.key((prompt.metadata or {}).get("payload"))
        return [key] * self.args.n_samples_per_prompt if key else []

    def _peek(self, count: int) -> list[Sample]:
        """The next ``count`` prompts the dataset will yield, without advancing it."""
        total = getattr(self.args, "num_rollout", None)
        if total is not None:
            draws_left = total - self._start_rollout_id
            remaining = draws_left * self.args.rollout_batch_size - self._groups_drawn - self.get_buffer_length()
            count = max(0, min(count, remaining))
        out: list[Any] = []
        order = self.dataset.samples
        offset, epoch = self.sample_offset, self.epoch_id
        while len(out) < count and len(self.dataset) > 0:
            if offset >= len(order):
                epoch += 1
                order = self._order(epoch)
                offset = 0
            take = min(count - len(out), len(order) - offset)
            out.extend(order[offset : offset + take])
            offset += take
        return out

    def _order(self, epoch: int) -> list[Sample]:
        """The dataset order for ``epoch``, as slime's ``Dataset.shuffle`` produces it."""
        if not self.args.rollout_shuffle:
            return list(self.dataset.samples)
        permutation = list(range(len(self.dataset.origin_samples)))
        random.Random(self.dataset.seed + epoch).shuffle(permutation)
        return [self.dataset.origin_samples[i] for i in permutation]
