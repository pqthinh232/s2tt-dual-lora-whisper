"""Asymmetric Dual-LoRA builder & strict rank/alpha verification for Whisper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import WhisperForConditionalGeneration


@dataclass(frozen=True)
class DualLoraSpec:
    enc_r: int = 16
    enc_alpha: int = 32
    enc_dropout: float = 0.05
    enc_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
    enc_include_ffn: bool = False

    dec_r: int = 64
    dec_alpha: int = 128
    dec_dropout: float = 0.05
    dec_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
    dec_include_cross_attn: bool = True
    dec_include_ffn: bool = False

    bias: str = "none"

    @classmethod
    def from_config(cls, lora_cfg: dict[str, Any]) -> "DualLoraSpec":
        enc = lora_cfg.get("encoder", {})
        dec = lora_cfg.get("decoder", {})
        return cls(
            enc_r=int(enc.get("r", 16)),
            enc_alpha=int(enc.get("alpha", 32)),
            enc_dropout=float(enc.get("dropout", 0.05)),
            enc_target_modules=tuple(
                enc.get("target_modules", ["q_proj", "k_proj", "v_proj", "out_proj"])
            ),
            enc_include_ffn=bool(enc.get("include_ffn", False)),
            dec_r=int(dec.get("r", 64)),
            dec_alpha=int(dec.get("alpha", 128)),
            dec_dropout=float(dec.get("dropout", 0.05)),
            dec_target_modules=tuple(
                dec.get("target_modules", ["q_proj", "k_proj", "v_proj", "out_proj"])
            ),
            dec_include_cross_attn=bool(dec.get("include_cross_attn", True)),
            dec_include_ffn=bool(dec.get("include_ffn", False)),
            bias=str(lora_cfg.get("bias", "none")),
        )


def collect_whisper_target_patterns(
    base_model: WhisperForConditionalGeneration, spec: DualLoraSpec
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """
    Enumerate exact leaf nn.Linear module paths for Whisper encoder & decoder.
    Using exact full module paths guarantees version-independent PEFT matching.
    """
    if spec.enc_r < 0 or spec.dec_r < 0:
        raise ValueError(f"Ranks must be >= 0, got enc_r={spec.enc_r}, dec_r={spec.dec_r}")
    if spec.enc_r == 0 and spec.dec_r == 0:
        raise ValueError("Both enc_r and dec_r cannot be 0.")

    enc_suffixes = set(spec.enc_target_modules)
    if spec.enc_include_ffn:
        enc_suffixes.update({"fc1", "fc2"})

    dec_suffixes = set(spec.dec_target_modules)
    if spec.dec_include_ffn:
        dec_suffixes.update({"fc1", "fc2"})

    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, int] = {}

    for full_name, module in base_model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]

        if full_name.startswith("model.encoder.layers."):
            if spec.enc_r > 0 and leaf in enc_suffixes:
                rank_pattern[full_name] = spec.enc_r
                alpha_pattern[full_name] = spec.enc_alpha
        elif full_name.startswith("model.decoder.layers."):
            if spec.dec_r <= 0:
                continue
            if not spec.dec_include_cross_attn and ".encoder_attn." in full_name:
                continue
            if leaf in dec_suffixes:
                rank_pattern[full_name] = spec.dec_r
                alpha_pattern[full_name] = spec.dec_alpha

    target_modules = sorted(rank_pattern.keys())
    if not target_modules:
        raise RuntimeError("No Whisper target Linear modules matched DualLoraSpec!")

    return target_modules, rank_pattern, alpha_pattern


def build_dual_lora_whisper(
    base_model: WhisperForConditionalGeneration, spec: DualLoraSpec
) -> PeftModel:
    """Attach Asymmetric Dual-LoRA (or Frozen-Encoder / Uniform LoRA) to Whisper."""
    target_modules, rank_pattern, alpha_pattern = collect_whisper_target_patterns(
        base_model, spec
    )

    # Cleanly support r_enc=0 (frozen encoder) by using dec_r as LoraConfig default
    default_r = spec.enc_r if spec.enc_r > 0 else spec.dec_r
    default_alpha = spec.enc_alpha if spec.enc_r > 0 else spec.dec_alpha
    # PEFT LoraConfig takes a single lora_dropout scalar; override encoder/decoder if needed
    default_dropout = spec.dec_dropout if spec.enc_r == 0 else spec.enc_dropout

    lora_cfg = LoraConfig(
        r=default_r,
        lora_alpha=default_alpha,
        lora_dropout=default_dropout,
        target_modules=target_modules,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        bias=spec.bias,
    )

    peft_model = get_peft_model(base_model, lora_cfg)

    # Apply distinct dropout if enc_dropout != dec_dropout
    if spec.enc_r > 0 and spec.dec_r > 0 and spec.enc_dropout != spec.dec_dropout:
        for name, mod in peft_model.named_modules():
            if isinstance(mod, LoraLayer) and ".decoder.layers." in name:
                if "default" in mod.lora_dropout and isinstance(
                    mod.lora_dropout["default"], nn.Dropout
                ):
                    mod.lora_dropout["default"].p = spec.dec_dropout

    verify_dual_lora_ranks(peft_model, spec)
    return peft_model


def verify_dual_lora_ranks(peft_model: PeftModel, spec: DualLoraSpec) -> dict[str, Any]:
    """Assert every injected LoraLayer has the exact expected rank and alpha scaling."""
    enc_count = 0
    dec_count = 0
    dec_cross_count = 0

    for name, module in peft_model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        r_actual = module.r["default"]
        alpha_actual = module.lora_alpha["default"]
        scaling_actual = module.scaling["default"]
        a_shape = tuple(module.lora_A["default"].weight.shape)
        b_shape = tuple(module.lora_B["default"].weight.shape)

        if ".encoder.layers." in name:
            if spec.enc_r == 0:
                raise AssertionError(
                    f"Encoder should be frozen (enc_r=0), but found LoraLayer at {name}"
                )
            assert r_actual == spec.enc_r, f"{name}: expected r={spec.enc_r}, got {r_actual}"
            assert alpha_actual == spec.enc_alpha, (
                f"{name}: expected alpha={spec.enc_alpha}, got {alpha_actual}"
            )
            assert a_shape[0] == spec.enc_r and b_shape[1] == spec.enc_r, (
                f"{name}: weight shape mismatch A={a_shape}, B={b_shape}, r={spec.enc_r}"
            )
            expected_scale = spec.enc_alpha / spec.enc_r
            assert abs(scaling_actual - expected_scale) < 1e-6, (
                f"{name}: expected scaling={expected_scale}, got {scaling_actual}"
            )
            enc_count += 1
        elif ".decoder.layers." in name:
            if spec.dec_r == 0:
                raise AssertionError(
                    f"Decoder should be frozen (dec_r=0), but found LoraLayer at {name}"
                )
            assert r_actual == spec.dec_r, f"{name}: expected r={spec.dec_r}, got {r_actual}"
            assert alpha_actual == spec.dec_alpha, (
                f"{name}: expected alpha={spec.dec_alpha}, got {alpha_actual}"
            )
            assert a_shape[0] == spec.dec_r and b_shape[1] == spec.dec_r, (
                f"{name}: weight shape mismatch A={a_shape}, B={b_shape}, r={spec.dec_r}"
            )
            expected_scale = spec.dec_alpha / spec.dec_r
            assert abs(scaling_actual - expected_scale) < 1e-6, (
                f"{name}: expected scaling={expected_scale}, got {scaling_actual}"
            )
            dec_count += 1
            if ".encoder_attn." in name:
                dec_cross_count += 1
        else:
            raise AssertionError(f"Unexpected LoraLayer outside encoder/decoder: {name}")

    if spec.enc_r > 0 and enc_count == 0:
        raise AssertionError("Expected Encoder LoraLayers > 0 when enc_r > 0")
    if spec.dec_r > 0 and dec_count == 0:
        raise AssertionError("Expected Decoder LoraLayers > 0 when dec_r > 0")

    enc_params = sum(
        p.numel()
        for n, p in peft_model.named_parameters()
        if p.requires_grad and ".encoder." in n
    )
    dec_params = sum(
        p.numel()
        for n, p in peft_model.named_parameters()
        if p.requires_grad and ".decoder." in n
    )
    total_params = sum(p.numel() for p in peft_model.parameters())

    return {
        "enc_lora_modules": enc_count,
        "dec_lora_modules": dec_count,
        "dec_cross_attn_lora_modules": dec_cross_count,
        "enc_trainable_params": enc_params,
        "dec_trainable_params": dec_params,
        "total_lora_trainable_params": enc_params + dec_params,
        "total_base_plus_lora_params": total_params,
        "trainable_pct": round(100.0 * (enc_params + dec_params) / max(1, total_params), 4),
    }
