"""DropPath (Stochastic Depth) hooks for Whisper Decoder LoRA branches or Decoder layers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora import LoraLayer
from torch.utils.hooks import RemovableHandle

DECODER_LAYER_RE = re.compile(r"\.decoder\.layers\.(\d+)\.")


def apply_drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """
    Per-sample Stochastic Depth (DropPath).
    - If not training or drop_prob <= 0: returns x unchanged.
    - If drop_prob >= 1.0: returns zeros_like(x) safely (avoids division by zero).
    - Otherwise drops entire sample slice with prob drop_prob and scales survivors by 1/(1-p).
    """
    if not training or drop_prob <= 0.0:
        return x
    if drop_prob >= 1.0:
        return torch.zeros_like(x)
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    return x.div(keep_prob) * random_tensor


@dataclass(frozen=True)
class DropPathSpec:
    enabled: bool = True
    scope: str = "decoder_lora"  # "decoder_lora" or "decoder_layer"
    drop_prob: float = 0.10
    schedule: str = "linear"     # "linear" or "constant"

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "DropPathSpec":
        cfg = cfg or {}
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            scope=str(cfg.get("scope", "decoder_lora")),
            drop_prob=float(cfg.get("drop_prob", 0.0)),
            schedule=str(cfg.get("schedule", "linear")),
        )


class DropPathController:
    """Manages forward hooks for DropPath on Whisper Decoder modules and clean removal."""

    def __init__(self, spec: DropPathSpec) -> None:
        self.spec = spec
        self.handles: list[RemovableHandle] = []
        self.layer_probs: dict[int, float] = {}
        self.attached_modules: list[str] = []

    def _compute_layer_prob(self, layer_idx: int, num_layers: int) -> float:
        if not self.spec.enabled or self.spec.drop_prob <= 0.0:
            return 0.0
        if self.spec.schedule == "constant" or num_layers <= 1:
            return self.spec.drop_prob
        if self.spec.schedule == "linear":
            return self.spec.drop_prob * (layer_idx / (num_layers - 1))
        raise ValueError(f"Unsupported DropPath schedule: {self.spec.schedule!r}")

    def attach(self, model: nn.Module, num_decoder_layers: int) -> "DropPathController":
        self.remove()
        if not self.spec.enabled or self.spec.drop_prob <= 0.0:
            return self

        for layer_idx in range(num_decoder_layers):
            self.layer_probs[layer_idx] = self._compute_layer_prob(layer_idx, num_decoder_layers)

        if self.spec.scope == "decoder_lora":
            self._attach_decoder_lora(model)
        elif self.spec.scope == "decoder_layer":
            self._attach_decoder_layer_submodules(model)
        else:
            raise ValueError(
                f"Unsupported DropPath scope: {self.spec.scope!r} (use 'decoder_lora' or 'decoder_layer')"
            )
        return self

    def _make_tensor_hook(self, drop_prob: float):
        def _hook(module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, torch.Tensor):
                return apply_drop_path(output, drop_prob, module.training)
            if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                dropped = apply_drop_path(output[0], drop_prob, module.training)
                return (dropped,) + output[1:]
            return output

        return _hook

    def _attach_decoder_lora(self, model: nn.Module) -> None:
        """
        Attach DropPath directly to `lora_B['default']` of every Decoder LoraLayer.
        When dropped, the sample gracefully falls back to the frozen pretrained Whisper backbone.
        """
        for name, module in model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            m = DECODER_LAYER_RE.search(name)
            if not m:
                continue
            layer_idx = int(m.group(1))
            prob = self.layer_probs.get(layer_idx, self.spec.drop_prob)
            if "default" in module.lora_B:
                lora_b = module.lora_B["default"]
                handle = lora_b.register_forward_hook(self._make_tensor_hook(prob))
                self.handles.append(handle)
                self.attached_modules.append(f"{name}.lora_B.default(p={prob:.4f})")

    def _attach_decoder_layer_submodules(self, model: nn.Module) -> None:
        """Optional ablation scope: attach DropPath to self_attn/encoder_attn/fc2 residual outputs."""
        for name, module in model.named_modules():
            m = DECODER_LAYER_RE.search(name)
            if not m:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in {"self_attn", "encoder_attn", "fc2"}:
                continue
            layer_idx = int(m.group(1))
            prob = self.layer_probs.get(layer_idx, self.spec.drop_prob)
            handle = module.register_forward_hook(self._make_tensor_hook(prob))
            self.handles.append(handle)
            self.attached_modules.append(f"{name}(p={prob:.4f})")

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.attached_modules.clear()

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.spec.enabled,
            "scope": self.spec.scope,
            "drop_prob": self.spec.drop_prob,
            "schedule": self.spec.schedule,
            "num_hooks": len(self.handles),
            "layer_probs_min_max": (
                [min(self.layer_probs.values()), max(self.layer_probs.values())]
                if self.layer_probs
                else [0.0, 0.0]
            ),
        }
