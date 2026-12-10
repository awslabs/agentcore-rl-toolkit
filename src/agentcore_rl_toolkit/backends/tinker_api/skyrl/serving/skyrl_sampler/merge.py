"""Model-independent LoRA merges on CPU, by base checkpoint tensor name (preparation child process).

The adapter must name the base checkpoint's own tensors: ``base_model.model.<module>.lora_{A,B}.weight``
for a ``<module>.weight`` in the base's ``model.safetensors.index.json`` (or single
``model.safetensors``). Megatron-Bridge exports adapters this way. Each target tensor is merged with
PEFT's ``merge_and_unload`` arithmetic, so no model class, config or architecture is loaded.

``merge_adapter`` publishes either a delta (only the merged target tensors, plus a marker; workers
replace just the parameters those tensors fill) or a full checkpoint in the base's layout.

The adapter's ``adapter_config.json`` is read with PEFT's ``LoraConfig`` (defaults and validation), and
any setting that changes how PEFT would merge it (DoRA, biases, ``modules_to_save``, per-module rank or
alpha patterns, ...) is rejected. torch, safetensors and peft are imported only inside the functions.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from peft import LoraConfig
    from torch import Tensor

# Written by delta merges; lists the base-checkpoint tensors the partial checkpoint replaces.
DELTA_MARKER: str = "art-delta.json"
WEIGHT_INDEX: str = "model.safetensors.index.json"
ADAPTER_FILES: tuple[str, ...] = ("adapter_config.json", "adapter_model.safetensors")
ADAPTER_KEY: re.Pattern[str] = re.compile(r"base_model\.model\.(?P<module>.+)\.lora_(?P<part>[AB])\.weight")
# LoraConfig settings that change the merge beyond (B @ A) * scaling; each must keep PEFT's default.
UNSUPPORTED_SETTINGS: tuple[str, ...] = (
    "use_dora",
    "bias",
    "lora_bias",
    "fan_in_fan_out",
    "modules_to_save",
    "rank_pattern",
    "alpha_pattern",
    "target_parameters",
    "trainable_token_indices",
    "layer_replication",
    "use_qalora",
    "alora_invocation_tokens",
)


def checkpoint_weight_map(base_path: str | Path) -> dict[str, str]:
    """Base checkpoint tensor name -> safetensors file, from its index (or a single file)."""
    base_path = Path(base_path)
    index = base_path / WEIGHT_INDEX
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    single = base_path / "model.safetensors"
    if not single.is_file():
        raise ValueError(f"Base checkpoint {base_path} has no {WEIGHT_INDEX} or model.safetensors")
    from safetensors import safe_open

    with safe_open(str(single), framework="pt") as f:
        return {name: single.name for name in f.keys()}


def lora_config(adapter_path: Path) -> LoraConfig:
    """The adapter's PEFT ``LoraConfig``; raises unless it is a plain LoRA adapter.

    Read from the local ``adapter_config.json`` only: ``LoraConfig.from_pretrained`` would fall back to
    the Hugging Face Hub for a missing file.
    """
    from peft import LoraConfig, PeftConfig, PeftType

    attributes = LoraConfig.check_kwargs(**LoraConfig.from_json_file(str(adapter_path / "adapter_config.json")))
    config = PeftConfig.from_peft_type(**attributes)  # Validated by the config class of its peft_type.
    if config.peft_type != PeftType.LORA:
        raise ValueError(f"Weight refresh supports LoRA adapters only, not {config.peft_type}")
    defaults = LoraConfig()
    unsupported = [name for name in UNSUPPORTED_SETTINGS if getattr(config, name) != getattr(defaults, name)]
    if unsupported:
        raise ValueError(f"Weight refresh supports plain LoRA adapters only (unsupported: {unsupported})")
    return config


def adapter_targets(
    adapter_path: str | Path, weight_map: dict[str, str]
) -> tuple[dict[str, tuple[Tensor, Tensor]], float]:
    """Return ({checkpoint tensor: (lora_A, lora_B)}, scaling) for a plain PEFT LoRA adapter.

    Every adapter tensor must be a lora_A/lora_B pair for a module whose ``<module>.weight`` is a
    base checkpoint tensor; anything else fails the merge rather than serving a partial update.
    """
    from safetensors.torch import load_file

    adapter_path = Path(adapter_path)
    missing = [name for name in ADAPTER_FILES if not (adapter_path / name).is_file()]
    if missing:
        raise ValueError(f"Adapter is missing {', '.join(missing)}")
    config = lora_config(adapter_path)
    # As peft.tuners.lora.LoraLayer.update_layer computes it.
    scaling = config.lora_alpha / (math.sqrt(config.r) if config.use_rslora else config.r)
    parts: dict[str, dict[str, Tensor]] = {}
    for key, tensor in load_file(str(adapter_path / "adapter_model.safetensors")).items():
        match = ADAPTER_KEY.fullmatch(key)
        if not match:
            raise ValueError(f"Unsupported adapter tensor {key}")
        name = f"{match['module']}.weight"
        if name not in weight_map:
            raise ValueError(f"Adapter module {match['module']} names no base checkpoint tensor ({name})")
        parts.setdefault(name, {})[match["part"]] = tensor
    incomplete = sorted(name for name, pair in parts.items() if set(pair) != {"A", "B"})
    if incomplete or not parts:
        raise ValueError(f"Adapter needs lora_A and lora_B for every module (incomplete: {incomplete[:3]})")
    return {name: (pair["A"], pair["B"]) for name, pair in parts.items()}, scaling


def merged_weight(name: str, weight: Tensor, lora_a: Tensor, lora_b: Tensor, scaling: float) -> Tensor:
    """PEFT's merge on CPU: ``(B @ A) * scaling`` in float32, cast to the weight dtype, added to it."""
    import torch

    delta = ((lora_b.float() @ lora_a.float()) * scaling).to(weight.dtype)
    if delta.shape != weight.shape:
        raise ValueError(f"LoRA update shape {tuple(delta.shape)} differs from {name} {tuple(weight.shape)}")
    updated = weight + delta
    if not torch.isfinite(updated).all():
        raise ValueError(f"Nonfinite merged tensor {name}")
    return updated.contiguous()


def merge_adapter(
    base_path: str | Path, adapter_path: str | Path, output_path: str | Path, mode: str = "full"
) -> list[str]:
    """Merge the adapter into the base and publish ``output_path``; return the merged tensor names.

    ``mode="full"`` writes a complete checkpoint in the base's layout: shards holding a target tensor
    are rewritten, and the others are hard-linked from the base (copied across file systems).
    ``mode="delta"`` writes only the merged target tensors, as ``model.safetensors`` with base
    checkpoint names, plus the marker ``delta_names`` reads. Either way the base is never written,
    and only weights are written: the config and tokenizer are the resident model's.
    The checkpoint is staged beside ``output_path`` and renamed into place, so an existing
    ``output_path`` is always complete.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    if mode not in ("delta", "full"):
        raise ValueError(f"Unknown merge mode {mode!r}")
    base_path, output_path = Path(base_path), Path(output_path)
    weight_map = checkpoint_weight_map(base_path)
    targets, scaling = adapter_targets(adapter_path, weight_map)
    by_file: dict[str, list[str]] = {}  # Shard file -> the target tensors it holds.
    for name in targets:
        by_file.setdefault(weight_map[name], []).append(name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".merge-") as temporary:
        staged = Path(temporary) / "checkpoint"
        delta: dict[str, Tensor] = {}
        staged.mkdir()
        for file_name in sorted(set(weight_map.values())):
            source, target = base_path / file_name, staged / file_name
            if file_name not in by_file:
                if mode == "full":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(source, target)
                    except OSError:
                        shutil.copy2(source, target)
                continue
            with safe_open(str(source), framework="pt") as f:
                metadata = f.metadata()
                names = by_file[file_name] if mode == "delta" else f.keys()
                tensors: dict[str, Tensor] = {name: f.get_tensor(name) for name in names}
            for name in by_file[file_name]:
                tensors[name] = merged_weight(name, tensors[name], *targets[name], scaling)
            if mode == "delta":
                delta.update(tensors)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                save_file(tensors, str(target), metadata=metadata)
        if mode == "delta":
            save_file(delta, str(staged / "model.safetensors"))
            (staged / DELTA_MARKER).write_text(json.dumps({"base_tensors": sorted(delta)}))
        elif (base_path / WEIGHT_INDEX).is_file():
            shutil.copy2(base_path / WEIGHT_INDEX, staged / WEIGHT_INDEX)
        staged.rename(output_path)
    return sorted(targets)


def delta_names(checkpoint: str | Path) -> set[str] | None:
    """Base tensors replaced by a delta checkpoint, or None for a full checkpoint."""
    marker = Path(checkpoint) / DELTA_MARKER
    return set(json.loads(marker.read_text())["base_tensors"]) if marker.is_file() else None
