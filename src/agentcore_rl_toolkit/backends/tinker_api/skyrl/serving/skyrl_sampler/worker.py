"""vLLM worker extension (``--worker-extension-cls``): runs in every worker process on every node."""

from __future__ import annotations

import ctypes
import gc
import os
import socket
import time
from types import MethodType, ModuleType
from typing import TYPE_CHECKING, Any

from . import neuron
from .config import Settings, load_settings
from .merge import delta_names
from .prepare import NodePreparation, node_status, release_node, version_dir

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module

# Parameter dtypes a delta may be cast to; quantized parameters would also need their scales.
DELTA_DTYPES: tuple[str, ...] = ("torch.bfloat16", "torch.float16", "torch.float32")


def delta_subset(sources: dict[str, list[str]], names: set[str]) -> dict[str, list[str]]:
    """Parameters whose checkpoint tensors are all in ``names``; every name must be covered.

    A packed parameter needs all of its sources, so a delta that supplies only some of them cannot
    be applied without the base values of the rest.
    """
    subset = {param: value for param, value in sources.items() if set(value) <= names}
    covered = {source for value in subset.values() for source in value}
    if covered != names:
        missing = sorted(names - covered)
        raise ValueError(f"Delta tensors do not fill whole parameters: {missing[:4]}")
    return subset


def release_host_memory(trim: bool = True) -> None:
    """Free host memory a refresh no longer uses; ``trim`` also returns free glibc heap pages to the kernel.

    Staging builds per-call loader classes (``neuron._run_load_weights``). A class is always in a
    reference cycle, so only a full collection frees it and the staged shard its methods reference,
    and glibc keeps freed heap pages until ``malloc_trim``. Measurements: ``serving/vllm_neuron/README.md``.
    """
    gc.collect()
    malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None) if trim else None  # glibc only
    if malloc_trim is not None:
        malloc_trim(0)


def reset_text_only_encoder_cache(worker: WeightRefreshWorker) -> None:
    """``reset_encoder_cache`` for a platform worker that has none; see ``supply_encoder_cache_reset``.

    Text-only serving has no encoder cache to invalidate. Reject an encoder rather than silently retain it.
    """
    if worker.loader.has_encoder(worker.model_runner):
        raise ValueError("Persistent refresh does not support a vision encoder")


class WeightRefreshWorker:
    """vLLM worker extension; no changes to vLLM or its platform worker classes.

    Everything platform-specific goes through ``loader``: ``neuron`` for vLLM-Neuron models. Another
    vLLM platform subclasses this worker with a module providing the same functions
    (``has_encoder``, ``check_serving_mode``, ``empty_copy``, ``load_full``, ``weight_mappings``,
    ``load_delta``) and passes the subclass to ``--worker-extension-cls``.

    Paths are resolved on the worker's own node from its environment, so nodes may use
    different merged-checkpoint directories.
    """

    loader: ModuleType = neuron

    if TYPE_CHECKING:  # Set by the vLLM worker this class is mixed into.
        rank: int
        local_rank: int
        vllm_config: Any
        model_runner: Any

    # Per-worker state. vLLM mixes this class into its worker without calling an __init__ of ours,
    # so these class attributes are the defaults; the methods below assign per-worker values.
    _art_settings: Settings | None = None  # This node's settings, read from the worker's environment
    _art_preparation: NodePreparation | None = None  # The node leader's; None on every other worker
    _art_mappings: dict[str, list[str]] | None = None  # Parameter -> base tensors, from load_weights
    _art_staged: tuple[str, dict[str, Tensor], bool] | None = None  # (version, CPU shard, is_delta)
    _art_delta_parameters: frozenset[str] = frozenset()  # Parameters the current delta version changed

    def settings(self) -> Settings:
        """This node's settings, read from the worker's environment once."""
        if self._art_settings is None:
            self._art_settings = load_settings()
        return self._art_settings

    def leads_node(self) -> bool:
        """Whether this worker runs its node's preparation: rank 0 of the node's first data-parallel engine.

        vLLM numbers engines per node (``data_parallel_rank_local``, also on headless nodes) and workers
        per engine (``local_rank``), so exactly one worker per ``vllm serve`` process qualifies. Each
        node runs one ``vllm serve`` per merged-checkpoints directory.
        """
        local_engine = self.vllm_config.parallel_config.data_parallel_rank_local
        return not local_engine and self.local_rank == 0

    def acknowledgement(self, version: str, **fields: Any) -> dict[str, Any]:
        return {"host": socket.gethostname(), "pid": os.getpid(), "rank": self.rank, "version": version, **fields}

    def prepare_checkpoint(self, version: str, attempt: str, mode: str | None = None) -> dict[str, Any]:
        """Start or poll this node's download and merge; returns immediately.

        A ready checkpoint is also checked against this worker's resident model here, before the API
        server blocks requests: model and serving checks fail the preparation (the old version keeps
        serving), and a delta this model cannot apply reports ``delta_unsupported`` so the API server
        prepares a full merge instead.
        """
        self.supply_encoder_cache_reset()
        if self._art_preparation is None and self.leads_node():
            self._art_preparation = NodePreparation(self.settings().prepare_threads)
        status = node_status(self.settings().merged_dir, version, attempt, mode, self._art_preparation)
        if status["state"] == "ready":
            self.resident_model()
            changed = delta_names(status["checkpoint"])
            if changed is not None:
                try:
                    self.delta_plan(changed)
                except (ValueError, RuntimeError) as exc:
                    status = {"state": "delta_unsupported", "error": f"{type(exc).__name__}: {exc}"}
        return self.acknowledgement(version, **status)

    def release_checkpoint(self, version: str) -> dict[str, Any]:
        settings = self.settings()
        release_node(settings.merged_dir, settings.base_checkpoint, version)
        return self.acknowledgement(version)

    def supply_encoder_cache_reset(self) -> None:
        """Give this worker ``reset_encoder_cache`` if its platform worker class has none.

        The refresh pauses with ``clear_cache=True``, which calls ``reset_encoder_cache`` on every
        worker, and some vLLM-Neuron workers have none. This class cannot define it: vLLM refuses a
        worker extension that defines an attribute of the worker class, and vLLM's GPU worker and
        other vLLM-Neuron workers do define it. ``prepare_checkpoint`` calls this; every worker answers
        it before the refresh pauses. A worker's own method is kept, and ``resident_model`` still
        rejects an encoder through ``loader.check_serving_mode``.
        """
        if not hasattr(self, "reset_encoder_cache"):
            self.reset_encoder_cache = MethodType(reset_text_only_encoder_cache, self)

    def resident_model(self) -> Module:
        """The served model, after checking it is a model and serving mode refresh supports."""
        runner = self.model_runner
        model = getattr(runner.model, "_orig_mod", runner.model)
        if not callable(getattr(model, "load_weights", None)) or not hasattr(model, "config"):
            raise ValueError(f"Persistent refresh requires a model with load_weights, not {type(model)}")
        self.loader.check_serving_mode(runner)
        return model

    def delta_plan(self, changed: set[str]) -> dict[str, list[str]]:
        """Parameter -> checkpoint tensors, for the parameters a delta fills; raises if the model cannot apply it.

        The model's own mappings are captured once per worker and reused, so an incompatible
        platform build is found while preparing rather than while serving is blocked.
        """
        model = self.resident_model()
        if self._art_mappings is None:
            base = self.settings().base_checkpoint
            self._art_mappings = self.loader.weight_mappings(self.loader.empty_copy(model), base)
        # A packed parameter (for example [q|gate, k, v]) must be filled by the delta as a whole.
        subset = delta_subset(self._art_mappings, changed)
        target: dict[str, Tensor] = dict(model.named_parameters())
        unknown = sorted(set(subset) - set(target))
        if unknown:
            raise ValueError(f"Delta parameters unknown to the model: {unknown[:4]}")
        # Parameters an earlier delta changed must be replaced again, or they would keep stale values.
        stale = sorted(self._art_delta_parameters - set(subset))
        if stale:
            raise ValueError(f"Delta omits parameters an earlier version changed: {stale[:4]}")
        quantized = sorted(name for name in subset if str(target[name].dtype) not in DELTA_DTYPES)
        if quantized:
            raise ValueError(f"Delta refresh supports 16- and 32-bit float parameters only: {quantized[:4]}")
        return subset

    def stage_checkpoint(self, version: str) -> dict[str, Any]:
        """Load this worker's shard of ``version`` to CPU and check it; runs after requests are paused."""
        import torch

        release_host_memory()  # What an earlier refresh or failed staging left, before this shard adds its own.
        # This node's copy, written by prepare_checkpoint.
        checkpoint = str(version_dir(self.settings().merged_dir, version))
        model = self.resident_model()
        started = time.monotonic()
        staged = self.loader.empty_copy(model)
        target: dict[str, Tensor] = dict(model.named_parameters())
        changed = delta_names(checkpoint)
        delta = changed is not None
        source: dict[str, Tensor]
        if changed is None:
            source = self.loader.load_full(staged, checkpoint)
            if source.keys() != target.keys():
                raise ValueError("Checkpoint parameter names differ")
        else:
            # Delta: shard only the parameters the changed tensors fill, as checked in prepare_checkpoint.
            plan = self.delta_plan(changed)
            source = self.loader.load_delta(staged, checkpoint, plan, self.settings().base_checkpoint)
            source = {name: tensor.to(target[name].dtype) for name, tensor in source.items()}
        for name, tensor in source.items():
            old = target[name]
            if tensor.shape != old.shape or tensor.dtype != old.dtype:
                raise ValueError(f"Checkpoint shape/dtype differs: {name}")
            # The merge checked every tensor it wrote; a delta's cast to the parameter dtype can still overflow.
            if delta and not torch.isfinite(tensor).all().item():
                raise ValueError(f"Nonfinite checkpoint parameter: {name}")
        self._art_staged = (version, source, delta)
        release_host_memory(trim=False)  # This call's loader classes, which still hold the shard before any cast.
        return self.acknowledgement(
            version,
            mode="delta" if delta else "full",
            parameters=len(source),
            stage_seconds=time.monotonic() - started,
        )

    def apply_checkpoint(self, version: str) -> dict[str, Any]:
        """Copy the staged shard into the resident parameters in place and read each one back."""
        import torch

        started = time.monotonic()
        if self._art_staged is None or self._art_staged[0] != version:
            raise ValueError("No staged checkpoint for requested version")
        _, source, delta = self._art_staged
        target: dict[str, Tensor] = dict(self.resident_model().named_parameters())
        changed = 0
        with torch.no_grad():
            for name, tensor in source.items():
                old = target[name]
                # Keep the tensor/storage identity used by compiled graphs.
                before = old.cpu()
                changed += int(not torch.equal(before, tensor))
                old.copy_(tensor)
                if not torch.equal(old.cpu(), tensor):
                    raise RuntimeError(f"Device weight verification failed: {name}")
        self._art_staged = None
        # A full refresh rewrites every parameter, so nothing is left from earlier deltas.
        self._art_delta_parameters = frozenset(source) if delta else frozenset()
        parameters = len(source)
        del source  # Its last reference outside the cycles release_host_memory collects.
        release_host_memory()
        return self.acknowledgement(
            version,
            changed_parameters=changed,
            parameters=parameters,
            apply_seconds=time.monotonic() - started,
        )
