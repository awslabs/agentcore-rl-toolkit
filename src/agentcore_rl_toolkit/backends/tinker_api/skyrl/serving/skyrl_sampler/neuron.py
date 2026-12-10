"""Weight loading for vLLM-Neuron models (worker processes): the platform-specific part of ``worker``.

``WeightRefreshWorker`` reaches the resident model only through these functions. vLLM-Neuron
models are built from their config, load a checkpoint directory with
``load_weights(path, device, ...)`` and shard it through their module's ``SafetensorsCheckpoint``.
Serving on another vLLM platform needs a module with the same functions for its models.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module


def has_encoder(runner: Any) -> bool:
    """Whether the runner serves a vision or other encoder (text-only serving has none)."""
    return getattr(runner, "encoder_neuron_config", getattr(runner, "vision_neuron_config", None)) is not None


def check_serving_mode(runner: Any) -> None:
    """Raise unless the runner serves text only, without speculative decoding."""
    if getattr(runner, "drafter", None) is not None or has_encoder(runner):
        raise ValueError("Persistent refresh requires text-only, non-speculative serving")


def checkpoint_class(model: Module) -> type:
    """The ``SafetensorsCheckpoint`` the model's module loads weights through."""
    module: Any = sys.modules[type(model).__module__]
    if not hasattr(module, "SafetensorsCheckpoint"):
        raise RuntimeError(f"{type(model).__name__} does not load weights through SafetensorsCheckpoint")
    return module.SafetensorsCheckpoint


def empty_copy(model: Module) -> Module:
    """A parameterless (meta-device) instance of the resident model's class, for staging."""
    import torch

    with torch.device("meta"):
        return type(model)(model.config)


def load_full(staged: Any, checkpoint: str) -> dict[str, Tensor]:
    """This rank's shard of every parameter, loaded from a full checkpoint into ``staged``."""
    import torch

    staged.load_weights(checkpoint, torch.device("cpu"), None)
    return dict(staged.named_parameters())


def _float_dtype(config: Any) -> Any:
    """The dtype ``load_weights`` casts loaded tensors to (bfloat16 when the config does not say)."""
    import torch

    dtype = getattr(config, "torch_dtype", None) or getattr(config, "dtype", None) or torch.bfloat16
    return getattr(torch, dtype) if isinstance(dtype, str) else dtype


@functools.lru_cache(maxsize=4)
def tensor_shapes(checkpoint: str) -> dict[str, tuple[int, ...]]:
    """Name -> shape of every tensor in a safetensors checkpoint directory, read from file headers."""
    from safetensors import safe_open

    shapes: dict[str, tuple[int, ...]] = {}
    for path in sorted(Path(checkpoint).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as handle:
            for name in handle.keys():
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    if not shapes:
        raise RuntimeError(f"No safetensors tensors in {checkpoint}")
    return shapes


class _Stop(Exception):
    """Raised from the staged model's ``load_state_dict`` to end ``load_weights`` with its state dict."""

    def __init__(self, state: dict[str, Tensor]) -> None:
        self.state = state


class _Recorder(dict):  # type: ignore[type-arg]
    """``load_weights``' rank-sharded state dict, recording what each later write was computed from.

    Models write parameters they build from raw checkpoint tensors (fused or reordered projections)
    into this dict after the mapped load. A write depends on the tensors read since the previous
    write; a write with no new reads to a new name reuses the previous write's tensors (two
    parameters split from the same reads, such as query and gate), and one to a name already set
    (a dtype cast) keeps its dependencies.
    """

    def __init__(self, state: dict[str, Tensor], mapped: set[str]) -> None:
        super().__init__(state)
        self.mapped = mapped
        self.pending: list[str] = []
        self.last: list[str] = []
        self.written: dict[str, list[str]] = {}

    def __setitem__(self, name: str, value: Tensor) -> None:
        if self.pending:
            self.last, self.pending = self.pending, []
            self.written[name] = self.last
        elif name not in self.written and name not in self.mapped:
            self.written[name] = self.last
        super().__setitem__(name, value)


def _run_load_weights(
    staged: Any,
    path: str,
    names: set[str],
    read: Callable[[str], Tensor],
    load_mapped: Callable[[Module, dict[str, str | list[str]]], dict[str, Tensor]],
) -> tuple[dict[str, str | list[str]], _Recorder]:
    """Run ``staged.load_weights(path)`` with its module's ``SafetensorsCheckpoint`` replaced.

    The replacement loads the mapped parameters with ``load_mapped`` and serves the raw tensors the
    model reads afterwards (``_tensor_name_to_file`` / ``_open_safetensor_files``) with ``read``,
    for the checkpoint tensors in ``names``. ``load_weights`` stops at ``load_state_dict``, so
    ``staged`` keeps no weights. Returns the model's mappings and its final state dict.
    """
    import torch

    module: Any = sys.modules[type(staged).__module__]  # Its SafetensorsCheckpoint is swapped below.
    original = checkpoint_class(staged)
    run: dict[str, Any] = {}

    class Index(dict):  # type: ignore[type-arg]
        def __missing__(self, name: str) -> str:
            if name not in names:
                raise KeyError(name)
            return name  # One "file" per tensor; Files below serves it.

        def __contains__(self, name: object) -> bool:
            return name in names

    class Handle:
        def get_tensor(self, name: str) -> Tensor:
            if "state" in run:
                run["state"].pending.append(name)
            return read(name)

    class Files(dict):  # type: ignore[type-arg]
        def __missing__(self, file: str) -> Handle:
            return Handle()

    class Checkpoint:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._tensor_name_to_file = Index()
            self._open_safetensor_files = Files()

        def load_sharded_pipelined(
            self,
            rank: int,
            world_size: int,
            model: Module,
            mappings: dict[str, str | list[str]],
            *args: object,
            **kwargs: object,
        ) -> SimpleNamespace:
            run["mappings"] = dict(mappings)
            run["state"] = _Recorder(load_mapped(model, mappings), set(mappings))
            return SimpleNamespace(state_dict=run["state"], missing_keys=[], unexpected_keys=[])

        load_sharded = load_sharded_pipelined

    def stop(state: dict[str, Tensor], *args: object, **kwargs: object) -> None:
        raise _Stop(state)

    module.SafetensorsCheckpoint = Checkpoint
    staged.load_state_dict = stop
    try:
        staged.load_weights(path, torch.device("cpu"), None)
    except _Stop:
        pass
    except Exception as exc:
        raise RuntimeError(
            f"{type(staged).__name__}.load_weights failed while staging: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        module.SafetensorsCheckpoint = original
        del staged.load_state_dict
    if "state" not in run:
        raise RuntimeError(f"{type(staged).__name__}.load_weights did not load through SafetensorsCheckpoint")
    return run["mappings"], run["state"]


def _meta_like(params: dict[str, Tensor], names: Iterable[str]) -> dict[str, Tensor]:
    import torch

    return {
        name: torch.empty(params[name].shape, dtype=params[name].dtype, device="meta")
        for name in names
        if name in params
    }


def weight_mappings(staged: Any, base_checkpoint: str) -> dict[str, list[str]]:
    """Parameter -> the base checkpoint tensors it is computed from, captured from ``load_weights``.

    ``staged`` is an ``empty_copy``. Its ``load_weights`` runs on meta tensors shaped like
    ``base_checkpoint``'s, so nothing is read but file headers. A mapped parameter depends on its
    mapping's tensors; a parameter the model builds after the mapped load (for example Qwen3.5's
    fused ``[q, k, v]`` and ``gate`` projections, split from the checkpoint's interleaved
    ``q_proj``) depends on the tensors read to build it. This keeps each model's packing and
    sharding rules in vLLM-Neuron.
    """
    import torch

    shapes = tensor_shapes(str(base_checkpoint))
    dtype = _float_dtype(staged.config)
    params = dict(staged.named_parameters())
    mappings, state = _run_load_weights(
        staged,
        str(base_checkpoint),
        set(shapes),
        lambda name: torch.empty(shapes[name], dtype=dtype, device="meta"),
        lambda model, mappings: _meta_like(params, mappings),
    )
    sources = {name: value if isinstance(value, list) else [value] for name, value in mappings.items()}
    sources.update(state.written)
    if not sources:
        raise RuntimeError("Could not capture the model's checkpoint mappings")
    return sources


def load_delta(staged: Any, checkpoint: str, plan: dict[str, list[str]], base_checkpoint: str) -> dict[str, Tensor]:
    """This rank's shards of the parameters in ``plan`` (from ``weight_mappings``), read from a delta.

    Runs ``staged.load_weights`` on the delta checkpoint: the planned mapped parameters are sharded
    by the module's own ``SafetensorsCheckpoint.load_sharded``, the tensors the model reads to build
    the rest come from the delta, and every other tensor is a meta placeholder shaped like
    ``base_checkpoint``'s, so only the delta is read.
    """
    import torch
    from safetensors import safe_open

    shapes = tensor_shapes(str(base_checkpoint))
    dtype = _float_dtype(staged.config)
    owner: dict[str, Any] = {}
    for path in sorted(Path(checkpoint).glob("*.safetensors")):
        handle = safe_open(str(path), framework="pt", device="cpu")
        owner.update(dict.fromkeys(handle.keys(), handle))
    params = dict(staged.named_parameters())
    original = checkpoint_class(staged)  # Resolved now: _run_load_weights swaps the module's class.

    def read(name: str) -> Tensor:
        if name in owner:
            return owner[name].get_tensor(name)
        return torch.empty(shapes[name], dtype=dtype, device="meta")

    def load_mapped(model: Module, mappings: dict[str, str | list[str]]) -> dict[str, Tensor]:
        # Parameters outside the plan get a key no checkpoint has, so load_sharded skips them.
        wanted = {name: mappings.get(name, name) if name in plan else "\0unplanned" for name in params}
        loaded = original(str(checkpoint)).load_sharded(
            staged.rank, staged.world_size, model, wanted, torch.device("cpu"), strict=False
        )
        return {**_meta_like(params, mappings), **loaded.state_dict}

    _, state = _run_load_weights(staged, str(checkpoint), set(shapes) | set(owner), read, load_mapped)
    tensors: dict[str, Tensor] = {name: state[name] for name in plan if name in state and not state[name].is_meta}
    if set(tensors) != set(plan):
        raise RuntimeError(f"Delta checkpoint did not fill {sorted(set(plan) - set(tensors))[:4]}")
    return tensors
