"""Asymmetric Dual-LoRA & 4-Zone Function-Aware Selective LoRA/DoRA builder & verifier for Whisper."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import WhisperForConditionalGeneration

ZONE_NAMES: tuple[str, ...] = (
    "encoder_low",
    "encoder_high",
    "decoder_self_attn",
    "decoder_cross_attn",
)

_ENC_LAYER_RE = re.compile(r"\.encoder\.layers\.(\d+)\.")


def classify_whisper_zone(full_name: str, encoder_split_layer: int) -> str | None:
    """Map a Whisper module/parameter path (base or PeftModel wrapped) to one of 4 functional zones."""
    norm = "." + full_name.lstrip(".")
    m_enc = _ENC_LAYER_RE.search(norm)
    if m_enc is not None:
        layer_idx = int(m_enc.group(1))
        return "encoder_low" if layer_idx < encoder_split_layer else "encoder_high"
    if ".decoder.layers." in norm:
        if ".encoder_attn." in norm:
            return "decoder_cross_attn"
        if ".self_attn." in norm:
            return "decoder_self_attn"
        # Decoder FFN layers (fc1, fc2) belong to decoder_self_attn functional block
        return "decoder_self_attn"
    return None


@dataclass(frozen=True)
class DualLoraSpec:
    # Legacy 2-zone fields (preserved for 100% backward compatibility)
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

    # 4-zone Function-Aware Selective LoRA overrides (None -> inherit from legacy 2-zone fields)
    encoder_split_layer: int = 16
    enc_low_r: int | None = None
    enc_low_alpha: int | None = None
    enc_high_r: int | None = None
    enc_high_alpha: int | None = None
    dec_self_r: int | None = None
    dec_self_alpha: int | None = None
    dec_cross_r: int | None = None
    dec_cross_alpha: int | None = None

    bias: str = "none"
    use_dora: bool = False

    def resolved_zones(self) -> dict[str, tuple[int, int]]:
        """Return exact (r, alpha) for each of the 4 functional zones."""
        return {
            "encoder_low": (
                self.enc_r if self.enc_low_r is None else self.enc_low_r,
                self.enc_alpha if self.enc_low_alpha is None else self.enc_low_alpha,
            ),
            "encoder_high": (
                self.enc_r if self.enc_high_r is None else self.enc_high_r,
                self.enc_alpha if self.enc_high_alpha is None else self.enc_high_alpha,
            ),
            "decoder_self_attn": (
                self.dec_r if self.dec_self_r is None else self.dec_self_r,
                self.dec_alpha if self.dec_self_alpha is None else self.dec_self_alpha,
            ),
            "decoder_cross_attn": (
                (self.dec_r if self.dec_include_cross_attn else 0)
                if self.dec_cross_r is None
                else self.dec_cross_r,
                (self.dec_alpha if self.dec_include_cross_attn else 0)
                if self.dec_cross_alpha is None
                else self.dec_cross_alpha,
            ),
        }

    def is_selective_mode(self) -> bool:
        return any(
            x is not None
            for x in (self.enc_low_r, self.enc_high_r, self.dec_self_r, self.dec_cross_r)
        )

    @classmethod
    def from_config(cls, lora_cfg: dict[str, Any]) -> "DualLoraSpec":
        enc = lora_cfg.get("encoder", {}) or {}
        dec = lora_cfg.get("decoder", {}) or {}
        shared_dropout = float(lora_cfg.get("dropout", enc.get("dropout", 0.05)))
        shared_targets = tuple(
            lora_cfg.get(
                "target_modules",
                enc.get("target_modules", ["q_proj", "k_proj", "v_proj", "out_proj"]),
            )
        )

        def _parse_zone(key: str) -> tuple[int | None, int | None]:
            if key not in lora_cfg or lora_cfg[key] is None:
                return None, None
            z = lora_cfg[key]
            zr = int(z["r"])
            za = int(z.get("alpha", zr * 2 if zr > 0 else 0))
            return zr, za

        enc_low_r, enc_low_alpha = _parse_zone("encoder_low")
        enc_high_r, enc_high_alpha = _parse_zone("encoder_high")
        dec_self_r, dec_self_alpha = _parse_zone("decoder_self_attn")
        dec_cross_r, dec_cross_alpha = _parse_zone("decoder_cross_attn")

        return cls(
            enc_r=int(enc.get("r", 16)),
            enc_alpha=int(enc.get("alpha", 32)),
            enc_dropout=float(enc.get("dropout", shared_dropout)),
            enc_target_modules=tuple(enc.get("target_modules", shared_targets)),
            enc_include_ffn=bool(enc.get("include_ffn", False)),
            dec_r=int(dec.get("r", 64)),
            dec_alpha=int(dec.get("alpha", 128)),
            dec_dropout=float(dec.get("dropout", shared_dropout)),
            dec_target_modules=tuple(dec.get("target_modules", shared_targets)),
            dec_include_cross_attn=bool(dec.get("include_cross_attn", True)),
            dec_include_ffn=bool(dec.get("include_ffn", False)),
            encoder_split_layer=int(lora_cfg.get("encoder_split_layer", 16)),
            enc_low_r=enc_low_r,
            enc_low_alpha=enc_low_alpha,
            enc_high_r=enc_high_r,
            enc_high_alpha=enc_high_alpha,
            dec_self_r=dec_self_r,
            dec_self_alpha=dec_self_alpha,
            dec_cross_r=dec_cross_r,
            dec_cross_alpha=dec_cross_alpha,
            bias=str(lora_cfg.get("bias", "none")),
            use_dora=bool(lora_cfg.get("use_dora", False)),
        )


def collect_whisper_target_patterns(
    base_model: WhisperForConditionalGeneration, spec: DualLoraSpec
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """
    Enumerate exact leaf nn.Linear module paths across Whisper's 4 functional zones.
    Zones with r == 0 are completely omitted (frozen) from target_modules.
    Using exact full module paths guarantees version-independent PEFT matching.
    """
    zones = spec.resolved_zones()
    for zname, (zr, za) in zones.items():
        if zr < 0 or za < 0:
            raise ValueError(f"Zone {zname}: rank/alpha must be >= 0, got r={zr}, alpha={za}")
    if all(zr == 0 for zr, _ in zones.values()):
        raise ValueError("All 4 functional zones have r=0; at least one zone must have r > 0.")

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
        zone = classify_whisper_zone(full_name, spec.encoder_split_layer)
        if zone is None:
            continue
        zr, za = zones[zone]
        if zr <= 0:
            continue

        leaf = full_name.rsplit(".", 1)[-1]
        allowed = enc_suffixes if zone.startswith("encoder_") else dec_suffixes
        if leaf in allowed:
            rank_pattern[full_name] = zr
            alpha_pattern[full_name] = za

    target_modules = sorted(rank_pattern.keys())
    if not target_modules:
        raise RuntimeError("No Whisper target Linear modules matched DualLoraSpec!")

    return target_modules, rank_pattern, alpha_pattern


def build_dual_lora_whisper(
    base_model: WhisperForConditionalGeneration, spec: DualLoraSpec
) -> PeftModel:
    """Attach Asymmetric Dual-LoRA or 4-Zone Function-Aware Selective LoRA/DoRA to Whisper."""
    target_modules, rank_pattern, alpha_pattern = collect_whisper_target_patterns(
        base_model, spec
    )
    zones = spec.resolved_zones()

    # Pick first active zone as LoraConfig default (every matched module is explicitly pinned in rank_pattern)
    default_r, default_alpha = next((zr, za) for zr, za in zones.values() if zr > 0)
    enc_active = zones["encoder_low"][0] > 0 or zones["encoder_high"][0] > 0
    dec_active = zones["decoder_self_attn"][0] > 0 or zones["decoder_cross_attn"][0] > 0
    default_dropout = spec.enc_dropout if enc_active else spec.dec_dropout

    lora_cfg = LoraConfig(
        r=default_r,
        lora_alpha=default_alpha,
        lora_dropout=default_dropout,
        target_modules=target_modules,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        bias=spec.bias,
        use_dora=spec.use_dora,
    )

    peft_model = get_peft_model(base_model, lora_cfg)

    # Apply distinct dropout if enc_dropout != dec_dropout and both sides are active
    if enc_active and dec_active and spec.enc_dropout != spec.dec_dropout:
        for name, mod in peft_model.named_modules():
            if isinstance(mod, LoraLayer) and ".decoder.layers." in name:
                if "default" in mod.lora_dropout and isinstance(
                    mod.lora_dropout["default"], nn.Dropout
                ):
                    mod.lora_dropout["default"].p = spec.dec_dropout

    verify_dual_lora_ranks(peft_model, spec)
    return peft_model


def verify_dual_lora_ranks(peft_model: PeftModel, spec: DualLoraSpec) -> dict[str, Any]:
    """
    Assert every injected LoraLayer matches the exact expected rank, alpha, scaling, and DoRA flag
    across all 4 functional zones, and verify frozen (r=0) zones have zero LoRA modules and requires_grad=False.
    """
    zones = spec.resolved_zones()
    zone_module_counts: dict[str, int] = {z: 0 for z in ZONE_NAMES}

    for name, module in peft_model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        zone = classify_whisper_zone(name, spec.encoder_split_layer)
        if zone is None:
            raise AssertionError(f"Unexpected LoraLayer outside Whisper encoder/decoder: {name}")

        exp_r, exp_alpha = zones[zone]
        if exp_r == 0:
            raise AssertionError(
                f"Zone {zone} should be frozen (r=0), but found LoraLayer at {name}"
            )

        r_actual = module.r["default"]
        alpha_actual = module.lora_alpha["default"]
        scaling_actual = module.scaling["default"]
        a_shape = tuple(module.lora_A["default"].weight.shape)
        b_shape = tuple(module.lora_B["default"].weight.shape)

        assert r_actual == exp_r, f"{name} ({zone}): expected r={exp_r}, got {r_actual}"
        assert alpha_actual == exp_alpha, (
            f"{name} ({zone}): expected alpha={exp_alpha}, got {alpha_actual}"
        )
        assert a_shape[0] == exp_r and b_shape[1] == exp_r, (
            f"{name} ({zone}): weight shape mismatch A={a_shape}, B={b_shape}, r={exp_r}"
        )
        expected_scale = exp_alpha / exp_r
        assert abs(scaling_actual - expected_scale) < 1e-6, (
            f"{name} ({zone}): expected scaling={expected_scale}, got {scaling_actual}"
        )
        if spec.use_dora:
            dora_map = getattr(module, "use_dora", {})
            assert bool(dora_map.get("default", False)), (
                f"{name} ({zone}): expected use_dora=True, got {dora_map}"
            )

        zone_module_counts[zone] += 1

    # Verify active zones have modules and frozen zones have zero trainable parameters
    if spec.is_selective_mode():
        for zname, (exp_r, _) in zones.items():
            if exp_r > 0 and zone_module_counts[zname] == 0:
                raise AssertionError(
                    f"Expected LoraLayers > 0 for active zone {zname} (r={exp_r}, split={spec.encoder_split_layer})"
                )
    else:
        if spec.enc_r > 0 and (zone_module_counts["encoder_low"] + zone_module_counts["encoder_high"]) == 0:
            raise AssertionError("Expected Encoder LoraLayers > 0 when enc_r > 0")
        if spec.dec_r > 0 and (
            zone_module_counts["decoder_self_attn"] + zone_module_counts["decoder_cross_attn"]
        ) == 0:
            raise AssertionError("Expected Decoder LoraLayers > 0 when dec_r > 0")

    zone_trainable_params: dict[str, int] = {z: 0 for z in ZONE_NAMES}
    total_params = 0
    for pname, param in peft_model.named_parameters():
        total_params += param.numel()
        zone = classify_whisper_zone(pname, spec.encoder_split_layer)
        if zone is not None:
            if zones[zone][0] == 0:
                assert not param.requires_grad, (
                    f"Frozen zone {zone} (r=0) has trainable parameter: {pname}"
                )
            elif param.requires_grad:
                zone_trainable_params[zone] += param.numel()
        else:
            assert not param.requires_grad, f"Unexpected trainable parameter outside zones: {pname}"

    enc_count = zone_module_counts["encoder_low"] + zone_module_counts["encoder_high"]
    dec_count = zone_module_counts["decoder_self_attn"] + zone_module_counts["decoder_cross_attn"]
    enc_params = zone_trainable_params["encoder_low"] + zone_trainable_params["encoder_high"]
    dec_params = zone_trainable_params["decoder_self_attn"] + zone_trainable_params["decoder_cross_attn"]
    total_lora = enc_params + dec_params

    return {
        "mode": "selective_4zone" if spec.is_selective_mode() else "dual_2zone",
        "use_dora": spec.use_dora,
        "encoder_split_layer": spec.encoder_split_layer,
        "enc_lora_modules": enc_count,
        "dec_lora_modules": dec_count,
        "dec_cross_attn_lora_modules": zone_module_counts["decoder_cross_attn"],
        "enc_trainable_params": enc_params,
        "dec_trainable_params": dec_params,
        "zones": {
            z: {
                "r": zones[z][0],
                "alpha": zones[z][1],
                "lora_modules": zone_module_counts[z],
                "trainable_params": zone_trainable_params[z],
            }
            for z in ZONE_NAMES
        },
        "total_lora_trainable_params": total_lora,
        "total_base_plus_lora_params": total_params,
        "trainable_pct": round(100.0 * total_lora / max(1, total_params), 4),
    }
