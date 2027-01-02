"""WhisperForConditionalGeneration + Asymmetric Dual-LoRA + DropPath + Multi-Task CTC Head."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from transformers import WhisperForConditionalGeneration

from s2tt.models.droppath import DropPathController, DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec, build_dual_lora_whisper, verify_dual_lora_ranks


@dataclass(frozen=True)
class SpecAugmentSpec:
    enabled: bool = False
    mask_time_prob: float = 0.05
    mask_time_length: int = 10
    mask_time_min_masks: int = 2
    mask_feature_prob: float = 0.05
    mask_feature_length: int = 10
    mask_feature_min_masks: int = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "SpecAugmentSpec":
        if not cfg:
            return cls(enabled=False)
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            mask_time_prob=float(cfg.get("mask_time_prob", 0.05)),
            mask_time_length=int(cfg.get("mask_time_length", 10)),
            mask_time_min_masks=int(cfg.get("mask_time_min_masks", 2)),
            mask_feature_prob=float(cfg.get("mask_feature_prob", 0.05)),
            mask_feature_length=int(cfg.get("mask_feature_length", 10)),
            mask_feature_min_masks=int(cfg.get("mask_feature_min_masks", 0)),
        )


def configure_whisper_spec_augment(
    whisper_model: nn.Module, spec: SpecAugmentSpec
) -> None:
    """Configure Whisper's native SpecAugment flags on all linked config objects."""
    configs = []
    for candidate in (
        getattr(whisper_model, "config", None),
        getattr(getattr(whisper_model, "model", None), "config", None),
        getattr(getattr(whisper_model, "base_model", None), "config", None),
        getattr(getattr(getattr(whisper_model, "base_model", None), "model", None), "config", None),
        getattr(
            getattr(getattr(getattr(whisper_model, "base_model", None), "model", None), "model", None),
            "config",
            None,
        ),
    ):
        if candidate is not None and candidate not in configs:
            configs.append(candidate)

    for cfg in configs:
        cfg.apply_spec_augment = bool(spec.enabled)
        if spec.enabled:
            cfg.mask_time_prob = float(spec.mask_time_prob)
            cfg.mask_time_length = int(spec.mask_time_length)
            cfg.mask_time_min_masks = int(spec.mask_time_min_masks)
            cfg.mask_feature_prob = float(spec.mask_feature_prob)
            cfg.mask_feature_length = int(spec.mask_feature_length)
            cfg.mask_feature_min_masks = int(spec.mask_feature_min_masks)


def compute_weighted_sequence_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Confidence-Weighted Sequence-Level Cross-Entropy Loss (`L_CP-QWD`):
      1. For each utterance `i` in the batch, compute token-averaged CE `l_i` across all
         non-masked (`labels != -100`) target positions (preserving final EOS and `label_smoothing`)
         in FP32.
      2. Aggregate `L_CP-QWD = sum(w_i * l_i) / (sum(w_i) + eps)`.
      3. When `sample_weights is None` (unweighted mode), uses `w_i = 1.0` for all valid
         samples so `all(w_i == 1.0)` matches unweighted mode identically in both loss and gradients.
    """
    bsz, seq_len, vocab_size = logits.shape
    logits_fp32 = logits.float()
    token_ce = F.cross_entropy(
        logits_fp32.reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
        label_smoothing=float(label_smoothing),
    ).reshape(bsz, seq_len)

    valid_mask_f = (labels != -100).to(dtype=logits_fp32.dtype)
    token_ce = token_ce * valid_mask_f
    tok_counts = valid_mask_f.sum(dim=1)  # (B,)
    has_valid = (tok_counts > 0).to(dtype=logits_fp32.dtype)

    per_sample_ce = token_ce.sum(dim=1) / tok_counts.clamp(min=1.0)  # l_i: (B,)

    if sample_weights is None:
        weights = has_valid
    else:
        weights = (
            sample_weights.to(device=logits_fp32.device, dtype=logits_fp32.dtype).reshape(bsz)
            * has_valid
        )

    return (weights * per_sample_ce).sum() / (weights.sum() + eps)


class WhisperDualLoraMultiTask(nn.Module):
    """
    Unified model wrapper for Asymmetric Dual-LoRA S2TT:
      L = lambda * L_CTC(encoder_hidden_states, vi_char_targets) + (1 - lambda) * L_CE(decoder_logits, en_targets)

    Notes:
    - CTC log_probs are explicitly cast to FP32 before nn.CTCLoss for numerical stability.
    - At inference export time, `export_inference_model()` strips DropPath hooks, merges
      LoRA adapters via `merge_and_unload()`, and returns a pure WhisperForConditionalGeneration
      without `ctc_head` (zero inference latency overhead).
    """

    def __init__(
        self,
        peft_whisper: PeftModel,
        lora_spec: DualLoraSpec,
        droppath_spec: DropPathSpec,
        ctc_vocab_size: int = 0,
        ctc_weight: float = 0.30,
        ctc_head_dropout: float = 0.10,
        ctc_zero_infinity: bool = True,
        label_smoothing: float = 0.0,
        spec_augment_spec: SpecAugmentSpec | None = None,
    ) -> None:
        super().__init__()
        self.whisper = peft_whisper
        self.lora_spec = lora_spec
        self.droppath_spec = droppath_spec
        self.spec_augment_spec = spec_augment_spec or SpecAugmentSpec(enabled=False)
        configure_whisper_spec_augment(self.whisper, self.spec_augment_spec)
        self.ctc_weight = float(ctc_weight)
        self.ctc_vocab_size = int(ctc_vocab_size)
        self.label_smoothing = float(label_smoothing)

        d_model = int(self.whisper.config.d_model)
        num_dec_layers = int(self.whisper.config.decoder_layers)

        if self.ctc_weight > 0.0:
            if self.ctc_vocab_size < 2:
                raise ValueError(
                    f"ctc_vocab_size must be >= 2 when ctc_weight > 0, got {self.ctc_vocab_size}"
                )
            self.ctc_dropout = nn.Dropout(ctc_head_dropout)
            self.ctc_head = nn.Linear(d_model, self.ctc_vocab_size)
            self.ctc_loss_fn = nn.CTCLoss(
                blank=0,
                reduction="mean",
                zero_infinity=ctc_zero_infinity,
            )
        else:
            self.ctc_dropout = None
            self.ctc_head = None
            self.ctc_loss_fn = None

        self.droppath_controller = DropPathController(droppath_spec).attach(
            self.whisper, num_decoder_layers=num_dec_layers
        )

    @classmethod
    def from_base_model(
        cls,
        base_model: WhisperForConditionalGeneration,
        lora_spec: DualLoraSpec,
        droppath_spec: DropPathSpec,
        ctc_vocab_size: int = 0,
        ctc_weight: float = 0.30,
        ctc_head_dropout: float = 0.10,
        ctc_zero_infinity: bool = True,
        label_smoothing: float = 0.0,
        spec_augment_spec: SpecAugmentSpec | None = None,
    ) -> "WhisperDualLoraMultiTask":
        spec_aug = spec_augment_spec or SpecAugmentSpec(enabled=False)
        configure_whisper_spec_augment(base_model, spec_aug)
        peft_whisper = build_dual_lora_whisper(base_model, lora_spec)
        return cls(
            peft_whisper=peft_whisper,
            lora_spec=lora_spec,
            droppath_spec=droppath_spec,
            ctc_vocab_size=ctc_vocab_size,
            ctc_weight=ctc_weight,
            ctc_head_dropout=ctc_head_dropout,
            ctc_zero_infinity=ctc_zero_infinity,
            label_smoothing=label_smoothing,
            spec_augment_spec=spec_aug,
        )

    def _compute_ce_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return compute_weighted_sequence_ce_loss(
            logits=logits,
            labels=labels,
            sample_weights=sample_weights,
            label_smoothing=self.label_smoothing,
        )

    def forward(
        self,
        input_features: torch.Tensor,
        labels: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        ctc_labels: torch.Tensor | None = None,
        ctc_label_lengths: torch.Tensor | None = None,
        encoder_input_lengths: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> dict[str, Any]:
        # WhisperModel._mask_input_features mutates input_features in-place during SpecAugment
        feats_in = (
            input_features.clone()
            if (self.training and self.spec_augment_spec.enabled)
            else input_features
        )
        # Only forward `labels` into HF Whisper when `decoder_input_ids` is omitted (so HF constructs
        # `decoder_input_ids` via `shift_tokens_right`); we always compute FP32 per-sample CE below.
        hf_labels = labels if decoder_input_ids is None else None
        outputs = self.whisper(
            input_features=feats_in,
            decoder_input_ids=decoder_input_ids,
            labels=hf_labels,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        result: dict[str, Any] = {
            "logits": outputs.logits,
            "encoder_last_hidden_state": outputs.encoder_last_hidden_state,
        }
        if output_hidden_states:
            result["encoder_hidden_states"] = outputs.encoder_hidden_states
            result["decoder_hidden_states"] = outputs.decoder_hidden_states

        if labels is None:
            return result

        ce_loss = self._compute_ce_loss(
            outputs.logits, labels, sample_weights=sample_weights
        )
        result["ce_loss"] = ce_loss

        if self.ctc_weight > 0.0 and self.ctc_head is not None and ctc_labels is not None:
            enc_hidden = outputs.encoder_last_hidden_state  # [B, T_enc, D]
            ctc_logits = self.ctc_head(self.ctc_dropout(enc_hidden))  # [B, T_enc, V_ctc]
            # Strictly cast to FP32 before log_softmax + CTCLoss for numerical stability
            log_probs = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)  # [T, B, V]

            max_t = log_probs.size(0)
            if encoder_input_lengths is None:
                input_lengths = torch.full(
                    (enc_hidden.size(0),), max_t, dtype=torch.long, device=enc_hidden.device
                )
            else:
                input_lengths = encoder_input_lengths.to(device=enc_hidden.device, dtype=torch.long)
                input_lengths = torch.clamp(input_lengths, min=1, max=max_t)

            if ctc_label_lengths is None:
                raise ValueError("ctc_label_lengths is required when ctc_labels is provided.")
            target_lengths = ctc_label_lengths.to(device=enc_hidden.device, dtype=torch.long)
            # Ensure input_lengths >= target_lengths to satisfy CTCLoss constraint
            input_lengths = torch.maximum(input_lengths, target_lengths).clamp(max=max_t)

            ctc_loss = self.ctc_loss_fn(
                log_probs,
                ctc_labels.to(device=enc_hidden.device, dtype=torch.long),
                input_lengths,
                target_lengths,
            )
            total_loss = self.ctc_weight * ctc_loss + (1.0 - self.ctc_weight) * ce_loss
            result["ctc_loss"] = ctc_loss
            result["loss"] = total_loss
        else:
            result["ctc_loss"] = torch.zeros_like(ce_loss)
            result["loss"] = ce_loss

        return result

    @torch.inference_mode()
    def generate(self, input_features: torch.Tensor, **gen_kwargs: Any) -> torch.Tensor:
        return self.whisper.generate(input_features=input_features, **gen_kwargs)

    def parameter_summary(self) -> dict[str, Any]:
        lora_stats = verify_dual_lora_ranks(self.whisper, self.lora_spec)
        ctc_params = (
            sum(p.numel() for p in self.ctc_head.parameters() if p.requires_grad)
            if self.ctc_head is not None
            else 0
        )
        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_all = sum(p.numel() for p in self.parameters())
        return {
            **lora_stats,
            "ctc_head_trainable_params": ctc_params,
            "total_trainable_params": total_trainable,
            "total_params": total_all,
            "total_trainable_pct": round(100.0 * total_trainable / max(1, total_all), 4),
            "droppath": self.droppath_controller.summary(),
            "spec_augment": {
                "enabled": self.spec_augment_spec.enabled,
                "mask_time_prob": self.spec_augment_spec.mask_time_prob,
                "mask_time_length": self.spec_augment_spec.mask_time_length,
                "mask_feature_prob": self.spec_augment_spec.mask_feature_prob,
                "mask_feature_length": self.spec_augment_spec.mask_feature_length,
            },
        }

    def save_adapter_and_head(self, save_dir: Path) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        self.whisper.save_pretrained(str(save_dir / "lora_adapter"))
        if self.ctc_head is not None:
            torch.save(
                {
                    "state_dict": self.ctc_head.state_dict(),
                    "ctc_vocab_size": self.ctc_vocab_size,
                    "ctc_weight": self.ctc_weight,
                },
                save_dir / "ctc_head.pt",
            )

    def load_adapter_and_head(self, load_dir: Path, map_location: str | torch.device = "cpu") -> None:
        adapter_dir = load_dir / "lora_adapter"
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Missing LoRA adapter directory: {adapter_dir}")
        self.whisper.load_adapter(str(adapter_dir), adapter_name="default")
        ctc_path = load_dir / "ctc_head.pt"
        if self.ctc_head is not None and ctc_path.exists():
            ckpt = torch.load(ctc_path, map_location=map_location, weights_only=True)
            self.ctc_head.load_state_dict(ckpt["state_dict"])

    def export_inference_model(
        self,
        save_dir: Path | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> WhisperForConditionalGeneration:
        """
        Export a pure merged WhisperForConditionalGeneration for deployment/inference:
        - Strips all DropPath hooks
        - Upcasts adapter + base weights to FP32 before `merge_and_unload()` to eliminate
          BF16 column-norm rounding error in DoRA, then casts back to `target_dtype`
          (defaults to the base model's original parameter dtype, e.g. BF16 on GPU / FP32 on CPU)
        - Excludes `ctc_head` completely (zero inference overhead, 0 `LoraLayer` modules)
        Works on a CPU deep copy so the training wrapper stays intact if needed.
        """
        was_training = self.training
        self.eval()
        orig_param = next(self.whisper.parameters(), None)
        out_dtype = target_dtype if target_dtype is not None else (
            orig_param.dtype if orig_param is not None else torch.float32
        )

        # Temporarily detach DropPath hooks before copying so merged model has zero hooks
        self.droppath_controller.remove()
        try:
            peft_copy = copy.deepcopy(self.whisper).cpu().float()
            merged: WhisperForConditionalGeneration = peft_copy.merge_and_unload()
            if out_dtype != torch.float32:
                merged = merged.to(dtype=out_dtype)
            merged.eval()
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                merged.save_pretrained(str(save_dir))
            return merged
        finally:
            self.droppath_controller.attach(
                self.whisper, num_decoder_layers=int(self.whisper.config.decoder_layers)
            )
            self.train(was_training)
