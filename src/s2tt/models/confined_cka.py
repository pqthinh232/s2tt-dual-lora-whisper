"""Online CAFE-Style Zone-Confined Encoder CKA Distillation (50 Hz Pre-Adapter w2v-BERT 2.0 -> Whisper enc_high).

Implements `docs/PHASE2_TRISIGNAL_SPEC.md` Section 3.1:
  - Extracts ONLY `speech_encoder` from `SeamlessM4Tv2Model.from_pretrained("facebook/seamless-m4t-v2-large")`,
    deletes `text_encoder`, `text_decoder`, `t2u_model`, `vocoder`, AND strips the post-Conformer
    `adapter` (stride=8 -> 6.25 Hz) so only the 24-layer 50 Hz `SeamlessM4Tv2ConformerEncoder` (`d=1024`)
    and `feature_projection` remain in memory (~1.15 GiB BF16, frozen `requires_grad=False`, `.eval()`).
  - Attaches direct forward hooks onto Teacher Conformer layers `{13, 17, 21, 23}` (50 Hz, `d=1024`)
    and Student Whisper `enc_high` layers `{19, 23, 27, 31}` (50 Hz, `d=1280`).
  - Slices strictly valid non-padded speech frames `T_valid = min(round(duration_sec * 50), T_student, T_teacher)`
    per utterance before concatenating into `X: (N, D_s)` and `Y: (N, D_t)` in FP32.
  - Computes projection-free feature-space Linear CKA (`O(N * D_s * D_t)`, zero `N x N` Gram matrix,
    zero extra inference parameters -> 0% deployment overhead after DoRA merge).
  - Confines CKA gradients 100% to `enc_high` DoRA adapters (`enc_low` has `r=0`, `decoder` untouched).
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ConfinedCKASpec:
    enabled: bool = False
    lambda_cka: float = 0.0
    teacher_model_name: str = "facebook/seamless-m4t-v2-large"
    student_layers: tuple[int, ...] = (19, 23, 27, 31)
    teacher_layers: tuple[int, ...] = (13, 17, 21, 23)

    @property
    def is_active(self) -> bool:
        return bool(self.enabled) and float(self.lambda_cka) > 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "ConfinedCKASpec":
        if not cfg:
            return cls(enabled=False, lambda_cka=0.0)
        lam = float(cfg.get("lambda_cka", 0.0))
        enabled = bool(cfg.get("enabled", lam > 0.0))
        s_layers = tuple(int(x) for x in cfg.get("student_layers", [19, 23, 27, 31]))
        t_layers = tuple(int(x) for x in cfg.get("teacher_layers", [13, 17, 21, 23]))
        if len(s_layers) != len(t_layers) or len(s_layers) == 0:
            raise ValueError(
                f"cka.student_layers ({s_layers}) and cka.teacher_layers ({t_layers}) "
                "must be non-empty and have equal length."
            )
        return cls(
            enabled=enabled,
            lambda_cka=lam,
            teacher_model_name=str(cfg.get("teacher_model_name", "facebook/seamless-m4t-v2-large")),
            student_layers=s_layers,
            teacher_layers=t_layers,
        )


def compute_linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Projection-free Feature-Space Linear CKA in FP32 (Kornblith et al., ICML 2019):
      X: (N, D_s) Student representations (FP32 cast, autograd preserved)
      Y: (N, D_t) Teacher representations (FP32 cast)

    Uses the cross-covariance Frobenius identity:
      hsic_xy = || Y_c^T X_c ||_F^2
      hsic_xx = || X_c^T X_c ||_F^2
      hsic_yy = || Y_c^T Y_c ||_F^2
      CKA(X, Y) = hsic_xy / (sqrt(hsic_xx) * sqrt(hsic_yy) + eps)

    Both centered matrices are scaled by `1 / sqrt(N)` prior to matrix multiplication
    (exact scalar invariance) so `hsic_xx` and `hsic_yy` stay `O(D)` and never overflow
    FP32 even at large batch frame counts (`N > 10,000`).
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"Linear CKA expects 2D tensors (N, D), got X={tuple(x.shape)}, Y={tuple(y.shape)}")
    if x.size(0) != y.size(0):
        raise ValueError(f"Linear CKA frame count mismatch: X has N={x.size(0)}, Y has N={y.size(0)}")
    if x.size(0) < 2:
        return x.float().sum() * 0.0

    x_f = x.float()
    y_f = y.float()
    x_c = x_f - x_f.mean(dim=0, keepdim=True)
    y_c = y_f - y_f.mean(dim=0, keepdim=True)

    inv_sqrt_n = 1.0 / math.sqrt(float(x_c.size(0)))
    x_n = x_c * inv_sqrt_n
    y_n = y_c * inv_sqrt_n

    hsic_xy = (y_n.T @ x_n).pow(2).sum()
    hsic_xx = (x_n.T @ x_n).pow(2).sum()
    hsic_yy = (y_n.T @ y_n).pow(2).sum()

    denom = torch.sqrt(hsic_xx.clamp(min=1e-20)) * torch.sqrt(hsic_yy.clamp(min=1e-20)) + eps
    return hsic_xy / denom


def compute_t_valid_per_sample(
    durations_sec: torch.Tensor | list[float],
    t_student: int,
    t_teacher: int,
    teacher_attention_mask: torch.Tensor | None = None,
) -> list[int]:
    """
    Compute exact 50 Hz valid speech frame count for each utterance `i`, stripping
    Whisper's 30-second (1,500-frame) mel padding and any batch padding on Teacher:
      T_valid_i = min(int(round(duration_sec_i * 50)), T_student, T_teacher, T_teacher_mask_i)
    """
    if isinstance(durations_sec, torch.Tensor):
        dur_list = [float(v) for v in durations_sec.detach().cpu().tolist()]
    else:
        dur_list = [float(v) for v in durations_sec]

    mask_lens: list[int] | None = None
    if teacher_attention_mask is not None:
        mask_lens = [int(v) for v in teacher_attention_mask.detach().long().sum(dim=-1).cpu().tolist()]

    cap = min(int(t_student), int(t_teacher))
    if cap < 1:
        raise ValueError(f"Invalid encoder sequence lengths: t_student={t_student}, t_teacher={t_teacher}")

    t_valids: list[int] = []
    for idx, dur in enumerate(dur_list):
        t_dur = int(round(max(0.0, dur) * 50.0))
        cand = min(t_dur, cap)
        if mask_lens is not None:
            cand = min(cand, mask_lens[idx])
        t_valids.append(max(1, cand))
    return t_valids


def slice_and_concat_50hz_frames(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    durations_sec: torch.Tensor | list[float],
    teacher_attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """
    Slice valid 50 Hz frames `[:T_valid_i]` per sample from Student `(B, T_s, D_s)` and
    Teacher `(B, T_t, D_t)` and concatenate into 2D matrices `X: (N, D_s)` and `Y: (N, D_t)`.
    """
    if student_hidden.ndim != 3 or teacher_hidden.ndim != 3:
        raise ValueError(
            f"Expected 3D hidden states (B, T, D), got student={tuple(student_hidden.shape)}, "
            f"teacher={tuple(teacher_hidden.shape)}"
        )
    if student_hidden.size(0) != teacher_hidden.size(0):
        raise ValueError(
            f"Batch size mismatch: student B={student_hidden.size(0)} vs teacher B={teacher_hidden.size(0)}"
        )

    t_valids = compute_t_valid_per_sample(
        durations_sec=durations_sec,
        t_student=int(student_hidden.size(1)),
        t_teacher=int(teacher_hidden.size(1)),
        teacher_attention_mask=teacher_attention_mask,
    )

    x_chunks = [student_hidden[i, :tv, :] for i, tv in enumerate(t_valids)]
    y_chunks = [teacher_hidden[i, :tv, :].detach() for i, tv in enumerate(t_valids)]
    return torch.cat(x_chunks, dim=0), torch.cat(y_chunks, dim=0), t_valids


def resolve_whisper_encoder_layers(student_model: nn.Module) -> nn.ModuleList:
    """Locate `WhisperEncoder.layers` (`nn.ModuleList`) across raw Whisper, PeftModel, or MultiTask wrapper."""
    root = getattr(student_model, "whisper", student_model)
    for chain in (
        ("base_model", "model", "model", "encoder", "layers"),
        ("model", "model", "encoder", "layers"),
        ("model", "encoder", "layers"),
        ("encoder", "layers"),
    ):
        cur: Any = root
        ok = True
        for attr in chain:
            if not hasattr(cur, attr):
                ok = False
                break
            cur = getattr(cur, attr)
        if ok and isinstance(cur, nn.ModuleList):
            return cur

    for name, mod in root.named_modules():
        if name.endswith("encoder.layers") and isinstance(mod, nn.ModuleList):
            return mod
    raise RuntimeError(f"Could not locate Whisper encoder.layers ModuleList inside {type(student_model)}")


def resolve_teacher_conformer_layers(teacher_encoder: nn.Module) -> nn.ModuleList:
    """Locate 50 Hz pre-adapter Conformer `layers` (`nn.ModuleList`) on `SeamlessM4Tv2SpeechEncoder` or mock."""
    if hasattr(teacher_encoder, "encoder") and hasattr(teacher_encoder.encoder, "layers"):
        layers = teacher_encoder.encoder.layers
        if isinstance(layers, nn.ModuleList):
            return layers
    if hasattr(teacher_encoder, "layers") and isinstance(teacher_encoder.layers, nn.ModuleList):
        return teacher_encoder.layers
    for name, mod in teacher_encoder.named_modules():
        if name.endswith("encoder.layers") and isinstance(mod, nn.ModuleList):
            return mod
    raise RuntimeError(f"Could not locate 50 Hz Conformer layers ModuleList inside {type(teacher_encoder)}")


def load_frozen_w2vbert2_speech_encoder(
    model_name: str = "facebook/seamless-m4t-v2-large",
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | None = None,
) -> nn.Module:
    """
    Load ONLY the frozen 50 Hz pre-adapter `speech_encoder` (`w2v-BERT 2.0`, 24 Conformer layers, `d=1024`)
    from `SeamlessM4Tv2Model`, deleting `text_encoder`, `text_decoder`, `t2u_model`, `vocoder`, AND the
    post-Conformer 6.25 Hz `adapter` + `intermediate_ffn` (~1.15 GiB VRAM in BF16).
    """
    from transformers import SeamlessM4Tv2Model

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dtype = dtype if target_device.type == "cuda" else torch.float32
    print(
        f"[CAFE-CKA] Loading compact w2v-BERT 2.0 speech_encoder from `{model_name}` (dtype={load_dtype}) ...",
        flush=True,
    )
    try:
        full_model = SeamlessM4Tv2Model.from_pretrained(model_name, dtype=load_dtype)
    except TypeError:
        full_model = SeamlessM4Tv2Model.from_pretrained(model_name, torch_dtype=load_dtype)

    speech_encoder: nn.Module = full_model.speech_encoder
    # Strip post-Conformer 6.25 Hz adapter & intermediate_ffn so only 50 Hz Conformer layers stay in memory
    for unused_attr in ("adapter", "intermediate_ffn", "inner_layer_norm"):
        if hasattr(speech_encoder, unused_attr):
            setattr(speech_encoder, unused_attr, None)

    del full_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    speech_encoder = speech_encoder.to(device=target_device, dtype=load_dtype)
    speech_encoder.eval()
    speech_encoder.requires_grad_(False)

    num_params = sum(p.numel() for p in speech_encoder.parameters())
    param_gib = sum(p.numel() * p.element_size() for p in speech_encoder.parameters()) / (1024**3)
    print(
        f"[CAFE-CKA] Frozen 50 Hz w2v-BERT 2.0 ready: {num_params:,} params ({param_gib:.2f} GiB), "
        "0 trainable params, post-Conformer 6.25Hz adapter stripped.",
        flush=True,
    )
    return speech_encoder


class ConfinedEncoderCKADistiller:
    """
    Online CAFE-Style Zone-Confined Encoder CKA Distiller:
      - Hooks Student Whisper `enc_high` layers (default `{19, 23, 27, 31}`) during normal student forward.
      - Runs frozen Teacher `w2v-BERT 2.0` pre-adapter 50 Hz Conformer layers (default `{13, 17, 21, 23}`)
        under `torch.no_grad()` on unmasked clean speech features.
      - Computes mean `L_CKA = 1.0 - CKA(X_l, Y_l)` in FP32 across valid non-padded 50 Hz frames.
    """

    def __init__(
        self,
        student_model: nn.Module,
        teacher_encoder: nn.Module,
        spec: ConfinedCKASpec,
        enforce_enc_high_confinement: bool = True,
    ) -> None:
        self.student_model = student_model
        self.teacher_encoder = teacher_encoder
        self.spec = spec
        self.lambda_cka = float(spec.lambda_cka)
        self._active = True
        self._verified_shapes = False

        self.teacher_encoder.eval()
        self.teacher_encoder.requires_grad_(False)

        lora_spec = getattr(student_model, "lora_spec", None)
        if enforce_enc_high_confinement and lora_spec is not None:
            zones = lora_spec.resolved_zones()
            if zones["encoder_low"][0] == 0:
                split_idx = int(lora_spec.encoder_split_layer)
                bad = [idx for idx in spec.student_layers if idx < split_idx]
                if bad:
                    raise ValueError(
                        f"CAFE-CKA confinement violation: student_layers {bad} fall inside frozen "
                        f"encoder_low (< split {split_idx})!"
                    )

        self._student_layers_mod = resolve_whisper_encoder_layers(student_model)
        self._teacher_layers_mod = resolve_teacher_conformer_layers(teacher_encoder)

        for s_idx in spec.student_layers:
            if s_idx < 0 or s_idx >= len(self._student_layers_mod):
                raise IndexError(
                    f"Student layer index {s_idx} out of range [0, {len(self._student_layers_mod) - 1}]"
                )
        for t_idx in spec.teacher_layers:
            if t_idx < 0 or t_idx >= len(self._teacher_layers_mod):
                raise IndexError(
                    f"Teacher layer index {t_idx} out of range [0, {len(self._teacher_layers_mod) - 1}]"
                )

        self._student_cache: dict[int, torch.Tensor] = {}
        self._teacher_cache: dict[int, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

        for s_idx in set(spec.student_layers):
            h = self._student_layers_mod[s_idx].register_forward_hook(self._make_student_hook(s_idx))
            self._handles.append(h)

        for t_idx in set(spec.teacher_layers):
            h = self._teacher_layers_mod[t_idx].register_forward_hook(self._make_teacher_hook(t_idx))
            self._handles.append(h)

    def _make_student_hook(self, layer_idx: int) -> Any:
        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if not self._active:
                return
            tensor = output[0] if isinstance(output, tuple) else output
            self._student_cache[layer_idx] = tensor

        return _hook

    def _make_teacher_hook(self, layer_idx: int) -> Any:
        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if not self._active:
                return
            tensor = output[0] if isinstance(output, tuple) else output
            self._teacher_cache[layer_idx] = tensor.detach()

        return _hook

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if not self._active:
            self.clear_caches()

    def clear_caches(self) -> None:
        self._student_cache.clear()
        self._teacher_cache.clear()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear_caches()

    @torch.no_grad()
    def _forward_teacher_50hz(
        self,
        teacher_input_features: torch.Tensor,
        teacher_attention_mask: torch.Tensor | None = None,
    ) -> None:
        """Execute ONLY the 50 Hz pre-adapter Conformer stack on clean unmasked features."""
        self.teacher_encoder.eval()
        t_param = next(self.teacher_encoder.parameters(), None)
        t_device = t_param.device if t_param is not None else teacher_input_features.device
        t_dtype = t_param.dtype if t_param is not None else teacher_input_features.dtype

        feats = teacher_input_features.to(device=t_device, dtype=t_dtype)
        mask = teacher_attention_mask.to(device=t_device) if teacher_attention_mask is not None else None

        if hasattr(self.teacher_encoder, "feature_projection") and hasattr(self.teacher_encoder, "encoder"):
            projected = self.teacher_encoder.feature_projection(feats)
            _ = self.teacher_encoder.encoder(projected, attention_mask=mask)
        else:
            try:
                _ = self.teacher_encoder(feats, attention_mask=mask)
            except TypeError:
                _ = self.teacher_encoder(feats)

    def compute_distillation_loss(
        self,
        teacher_input_features: torch.Tensor,
        durations_sec: torch.Tensor | list[float],
        teacher_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """
        Compute averaged `L_CKA = mean_k (1.0 - CKA(X_{s_k}, Y_{t_k}))` across all mapped layer pairs.
        Must be called right after the Student forward pass on the same batch.
        """
        try:
            missing_s = [idx for idx in self.spec.student_layers if idx not in self._student_cache]
            if missing_s:
                raise RuntimeError(
                    f"Missing hooked Student encoder activations for layers {missing_s}. "
                    "Ensure Student forward pass ran with distiller active before compute_distillation_loss()."
                )

            self._teacher_cache.clear()
            self._forward_teacher_50hz(
                teacher_input_features=teacher_input_features,
                teacher_attention_mask=teacher_attention_mask,
            )
            missing_t = [idx for idx in self.spec.teacher_layers if idx not in self._teacher_cache]
            if missing_t:
                raise RuntimeError(f"Missing hooked Teacher Conformer activations for layers {missing_t}.")

            if not self._verified_shapes:
                t_in_len = int(teacher_input_features.size(1))
                for s_idx, t_idx in zip(self.spec.student_layers, self.spec.teacher_layers):
                    sh = self._student_cache[s_idx]
                    th = self._teacher_cache[t_idx]
                    assert sh.ndim == 3 and th.ndim == 3, (
                        f"Expected 3D tensors, got student={tuple(sh.shape)}, teacher={tuple(th.shape)}"
                    )
                    # Guard against the 6.25 Hz post-adapter downsampling trap!
                    assert abs(int(th.size(1)) - t_in_len) <= 2, (
                        f"50 Hz pre-adapter mismatch on Teacher layer {t_idx}: got T_t={th.size(1)} "
                        f"vs 50 Hz input length {t_in_len} (post-adapter 6.25 Hz leak detected!)."
                    )
                    if self.student_model.training:
                        assert sh.requires_grad, (
                            f"Student enc_high layer {s_idx} output has requires_grad=False during training!"
                        )
                s0 = self._student_cache[self.spec.student_layers[0]]
                t0 = self._teacher_cache[self.spec.teacher_layers[0]]
                print(
                    f"[CAFE-CKA VERIFIED] 50 Hz Pre-Adapter Shapes OK: "
                    f"Student={tuple(s0.shape)} <-> Teacher={tuple(t0.shape)} | "
                    f"pairs={list(zip(self.spec.student_layers, self.spec.teacher_layers))}",
                    flush=True,
                )
                self._verified_shapes = True

            pair_losses: list[torch.Tensor] = []
            pair_ckas: list[torch.Tensor] = []
            total_valid_frames = 0

            for s_idx, t_idx in zip(self.spec.student_layers, self.spec.teacher_layers):
                s_h = self._student_cache[s_idx]
                t_h = self._teacher_cache[t_idx].to(device=s_h.device)
                x_mat, y_mat, t_valids = slice_and_concat_50hz_frames(
                    student_hidden=s_h,
                    teacher_hidden=t_h,
                    durations_sec=durations_sec,
                    teacher_attention_mask=teacher_attention_mask,
                )
                total_valid_frames = int(x_mat.size(0))
                cka_val = compute_linear_cka(x_mat, y_mat)
                pair_ckas.append(cka_val)
                pair_losses.append(1.0 - cka_val)

            mean_cka = torch.stack(pair_ckas).mean()
            cka_loss = torch.stack(pair_losses).mean()
            return {
                "cka_loss": cka_loss,
                "mean_cka": mean_cka.detach(),
                "pair_ckas": [round(float(v.detach().cpu().item()), 4) for v in pair_ckas],
                "num_valid_frames": total_valid_frames,
            }
        finally:
            self.clear_caches()
