"""VIVOS-ViEn-MT PyTorch Dataset and Whisper Multi-Task DataCollator (EOS-safe!)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from s2tt.data.cpqwd_scoring import check_candidate_hard_filter
from s2tt.data.ctc_vocab import VietnameseCharCTCVocab


def load_manifest_jsonl(path: Path, max_samples: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def is_fleurs_manifest_row(row: dict[str, Any]) -> bool:
    """Return True if a manifest entry originates from Google FLEURS."""
    ds_name = str(row.get("dataset", "")).strip().lower()
    if "fleurs" in ds_name:
        return True
    if row.get("fleurs_id") is not None:
        return True
    utt_id = str(row.get("utt_id", "")).strip().upper()
    if utt_id.startswith("FLEURS_"):
        return True
    for path_key in ("audio_root", "audio_relpath", "audio_abspath"):
        val = str(row.get(path_key, "")).strip().lower()
        if "fleurs_raw" in val or "/fleurs_" in val or "\\fleurs_" in val:
            return True
    return False


class VivosS2TTDataset(Dataset):
    """Loads VIVOS / Hybrid / 60h Open KD 16kHz audio + Vietnamese transcript + English target + CP-QWD weights."""

    def __init__(
        self,
        manifest_path: Path,
        audio_root: Path,
        feature_extractor: Any,
        tokenizer: Any,
        ctc_vocab: VietnameseCharCTCVocab | None = None,
        max_duration_sec: float = 30.0,
        max_samples: int = 0,
        target_sr: int = 16000,
        include_fleurs: bool = True,
        include_vivos: bool = True,
        deduplicate_fleurs_before_upsample: bool = False,
        extra_manifest_paths: list[Path] | None = None,
        kd_audio_root: Path | None = None,
        target_field: str = "en",
        use_sample_weights: bool = True,
        normalize_kd_weights: bool = False,
        fleurs_upsample_factor: int = 1,
        teacher_feature_extractor: Any | None = None,
    ) -> None:
        self.audio_root = Path(audio_root)
        self.kd_audio_root = Path(kd_audio_root) if kd_audio_root is not None else None
        self.feature_extractor = feature_extractor
        self.teacher_feature_extractor = teacher_feature_extractor
        self.tokenizer = tokenizer
        self.ctc_vocab = ctc_vocab
        self.target_sr = target_sr
        self.include_fleurs = bool(include_fleurs)
        self.include_vivos = bool(include_vivos)
        self.deduplicate_fleurs_before_upsample = bool(deduplicate_fleurs_before_upsample)
        self.target_field = str(target_field or "en").strip() or "en"
        self.use_sample_weights = bool(use_sample_weights)
        self.normalize_kd_weights = bool(normalize_kd_weights)
        self.fleurs_upsample_factor = max(0, int(fleurs_upsample_factor))

        raw_rows = load_manifest_jsonl(manifest_path, max_samples=0)
        base_kept: list[dict[str, Any]] = []
        excluded_fleurs = 0
        excluded_vivos = 0
        upsampled_fleurs_added = 0

        for r in raw_rows:
            is_fl = is_fleurs_manifest_row(r)
            if is_fl:
                if not self.include_fleurs or self.fleurs_upsample_factor == 0:
                    excluded_fleurs += 1
                    continue
                if self.deduplicate_fleurs_before_upsample:
                    uid_str = str(r.get("utt_id", ""))
                    if re.search(r"_rep\d+$", uid_str):
                        continue
                for copy_idx in range(self.fleurs_upsample_factor):
                    row_copy = dict(r)
                    row_copy["_is_kd_external"] = False
                    if copy_idx > 0:
                        upsampled_fleurs_added += 1
                    base_kept.append(row_copy)
            else:
                if not self.include_vivos:
                    excluded_vivos += 1
                    continue
                row_copy = dict(r)
                row_copy["_is_kd_external"] = False
                base_kept.append(row_copy)

        self.excluded_fleurs_count = excluded_fleurs
        self.excluded_vivos_count = excluded_vivos
        self.upsampled_fleurs_added_count = upsampled_fleurs_added
        self.dropped_invalid_kd_target_count = 0
        self.kd_weight_norm_scale = 1.0

        extra_kept: list[dict[str, Any]] = []
        for extra_path in extra_manifest_paths or []:
            ep = Path(extra_path)
            for r in load_manifest_jsonl(ep, max_samples=0):
                row_copy = dict(r)
                row_copy["_is_kd_external"] = True
                tgt = self._resolve_target_text(row_copy)
                if not tgt:
                    self.dropped_invalid_kd_target_count += 1
                    continue
                # When ablating raw single-teacher columns (`en_teacher_a` or `en_teacher_b`) on
                # `cpqwd_60h.jsonl`, single-survivor rescued rows may have an invalid other-teacher candidate.
                if self.target_field in ("en_teacher_a", "en_teacher_b"):
                    vi_src = str(row_copy.get("vi_asr") or row_copy.get("vi_norm") or row_copy.get("vi_raw") or "")
                    ok, _ = check_candidate_hard_filter(vi_src, tgt)
                    if not ok:
                        self.dropped_invalid_kd_target_count += 1
                        continue
                extra_kept.append(row_copy)

        if self.use_sample_weights and self.normalize_kd_weights and extra_kept:
            raw_ws = [float(r.get("sample_weight", 1.0) or 0.0) for r in extra_kept]
            mean_w = sum(raw_ws) / max(1, len(raw_ws))
            if mean_w > 1e-6:
                self.kd_weight_norm_scale = 1.0 / mean_w
                for r in extra_kept:
                    r["sample_weight"] = float(r.get("sample_weight", 1.0) or 0.0) * self.kd_weight_norm_scale

        base_filtered = [
            r for r in base_kept if float(r.get("duration_sec", 0.0)) <= max_duration_sec
        ]
        extra_filtered = [
            r for r in extra_kept if float(r.get("duration_sec", 0.0)) <= max_duration_sec
        ]

        self.base_row_count = len(base_filtered)
        self.kd_row_count = len(extra_filtered)

        if max_samples > 0:
            if extra_filtered and base_filtered:
                n_base = max(1, max_samples // 2)
                n_extra = max(1, max_samples - n_base)
                self.rows = base_filtered[:n_base] + extra_filtered[:n_extra]
                self.rows = self.rows[:max_samples]
            else:
                self.rows = (base_filtered + extra_filtered)[:max_samples]
        else:
            self.rows = base_filtered + extra_filtered

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_target_text(self, row: dict[str, Any]) -> str:
        # For external KD rows, prioritize `self.target_field` (e.g. `en_teacher_a`, `en_teacher_b`, `en_target`).
        # For supervised rows (`hybrid_train.jsonl`), fall back cleanly to `en` if `self.target_field` is absent.
        if self.target_field in row and row[self.target_field] is not None:
            cand = str(row[self.target_field]).strip()
            if cand or bool(row.get("_is_kd_external", False)):
                return cand
        for fallback_key in ("en_target", "en"):
            if row.get(fallback_key) is not None:
                return str(row[fallback_key]).strip()
        return ""

    def _resolve_wav_path(self, row: dict[str, Any]) -> Path:
        abs_cand = row.get("audio_abspath") or row.get("audio_path")
        if abs_cand:
            p = Path(str(abs_cand))
            if p.is_absolute():
                if p.exists() or self.kd_audio_root is None:
                    return p
                norm_str = str(p).replace("\\", "/")
                if "/audio/" in norm_str:
                    rel_after_audio = norm_str.split("/audio/", 1)[1]
                    alt = self.kd_audio_root / "audio" / rel_after_audio
                    if alt.exists():
                        return alt
                return p
            base_root = self.kd_audio_root if (row.get("_is_kd_external") and self.kd_audio_root) else self.audio_root
            return base_root / p

        rel = Path(str(row["audio_relpath"]))
        if rel.is_absolute():
            return rel
        if row.get("audio_root"):
            return Path(str(row["audio_root"])) / rel
        if row.get("_is_kd_external") and self.kd_audio_root is not None:
            return self.kd_audio_root / rel
        return self.audio_root / rel

    def _load_audio(self, row: dict[str, Any]) -> tuple[np.ndarray, float]:
        wav_path = self._resolve_wav_path(row)
        if not wav_path.exists():
            raise FileNotFoundError(
                f"Audio file missing on disk: {wav_path} "
                f"(utt_id={row.get('utt_id') or row.get('utterance_id')})"
            )
        try:
            audio, sr = sf.read(str(wav_path), dtype="float32")
        except Exception as exc:
            # soundfile.LibsndfileError fails to unpickle across PyTorch DataLoader workers
            raise RuntimeError(
                f"Failed to decode audio {wav_path}: {type(exc).__name__}: {exc}"
            ) from None
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != self.target_sr:
            import librosa

            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
        duration_sec = len(audio) / float(self.target_sr)
        return audio, duration_sec

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        audio, duration_sec = self._load_audio(row)

        feats = self.feature_extractor(
            audio, sampling_rate=self.target_sr, return_tensors="pt"
        )
        input_features = feats.input_features[0]  # [128, 3000] for whisper-large-v3

        # Whisper encoder stride-2 conv produces 50 frames/sec (20ms/frame), capped at 1500
        max_enc_frames = input_features.shape[-1] // 2
        enc_input_len = max(1, min(max_enc_frames, math.ceil(duration_sec * 50.0)))

        # Encode target English text WITHOUT relying on pad_token_id == eos_token_id masking!
        target_text = self._resolve_target_text(row)
        target_ids = self.tokenizer(target_text, add_special_tokens=False).input_ids
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define eos_token_id.")
        # Explicitly append the single true EOS token at the end
        label_ids = list(target_ids) + [int(self.tokenizer.eos_token_id)]

        if self.use_sample_weights:
            raw_w = row.get("sample_weight", 1.0)
            sample_weight = float(1.0 if raw_w is None else raw_w)
        else:
            sample_weight = 1.0

        utt_id = str(row.get("utt_id") or row.get("utterance_id") or f"utt_{idx:06d}")
        vi_text = str(row.get("vi_norm") or row.get("vi_raw") or row.get("vi_asr") or "")

        item: dict[str, Any] = {
            "utt_id": utt_id,
            "speaker_id": row.get("speaker_id", ""),
            "input_features": input_features,
            "label_ids": label_ids,
            "encoder_input_length": enc_input_len,
            "vi_norm": vi_text,
            "en": target_text,
            "is_seen_in_train": bool(row.get("is_seen_in_train", False)),
            "duration_sec": duration_sec,
            "sample_weight": sample_weight,
        }

        if self.teacher_feature_extractor is not None:
            # Asymmetric SpecAugment guarantee: extract clean 50 Hz 160-dim fbank features
            # directly from unmasked 16kHz mono waveform for frozen w2v-BERT 2.0 Teacher.
            t_feats = self.teacher_feature_extractor(
                audio, sampling_rate=self.target_sr, return_tensors="pt"
            )
            t_in = t_feats["input_features"][0]
            item["teacher_input_features"] = t_in
            if "attention_mask" in t_feats:
                item["teacher_attention_mask"] = t_feats["attention_mask"][0].to(dtype=torch.long)
            else:
                item["teacher_attention_mask"] = torch.ones(t_in.size(0), dtype=torch.long)

        if self.ctc_vocab is not None:
            item["ctc_label_ids"] = self.ctc_vocab.encode(item["vi_norm"])

        return item


@dataclass
class WhisperMultiTaskCollator:
    """
    EOS-Safe & Prefix-Aligned DataCollator for Whisper Multi-Task S2TT.

    CRITICAL WHISPER GOTCHAS HANDLED EXPLICITLY:
    1. `pad_token_id == eos_token_id` (50257): never replace `eos_token_id` with `-100`;
       pad `labels` directly with `-100` so the true final EOS is always supervised.
    2. Prefix masking with `shift_tokens_right`: if `-100` is placed at prefix positions in
       `labels` without passing explicit `decoder_input_ids`, Whisper's `shift_tokens_right`
       replaces those `-100`s with `pad_token_id` (50257), destroying `<|vi|><|translate|><|notimestamps|>`!
    Therefore, when `prefix_token_ids` is non-empty, we build BOTH `decoder_input_ids` and
    `labels` explicitly with exact causal 1-step alignment:
      decoder_input_ids = [p_0, p_1, ..., p_{P-1}, t_0, ..., t_{K-1}]  (padded with eos_token_id)
      labels            = [-100, ..., -100 (P-1 times), t_0, ..., t_{K-1}, eos_token_id] (padded with -100)
    So position P-1 (input = `<|notimestamps|>`) predicts `t_0`, matching `generate()` 100%!
    """

    eos_token_id: int
    prefix_token_ids: tuple[int, ...] = ()
    mask_prefix_in_loss: bool = True
    include_ctc: bool = True

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        input_features = torch.stack([f["input_features"] for f in features], dim=0)
        encoder_input_lengths = torch.tensor(
            [int(f["encoder_input_length"]) for f in features], dtype=torch.long
        )

        prefix = list(self.prefix_token_ids)
        dec_in_seqs: list[list[int]] = []
        label_seqs: list[list[int]] = []

        for f in features:
            # Ensure target sequence ends with exactly one true eos_token_id
            tgt = list(f["label_ids"])
            if not tgt or tgt[-1] != self.eos_token_id:
                tgt.append(self.eos_token_id)

            if prefix:
                # Causal next-token alignment:
                # decoder_input_ids: prefix + tgt[:-1] (i.e. all target tokens before final EOS)
                # labels:            prefix[1:] (masked to -100 if mask_prefix_in_loss) + tgt (including final EOS)
                dec_in = prefix + tgt[:-1]
                lbl_prefix = (
                    [-100] * (len(prefix) - 1) if self.mask_prefix_in_loss else prefix[1:]
                )
                lbl = lbl_prefix + tgt
                assert len(dec_in) == len(lbl), f"Length mismatch: {len(dec_in)} vs {len(lbl)}"
                dec_in_seqs.append(dec_in)
                label_seqs.append(lbl)
            else:
                label_seqs.append(tgt)

        max_len = max(len(s) for s in label_seqs)
        labels = torch.full((len(label_seqs), max_len), -100, dtype=torch.long)
        for i, seq in enumerate(label_seqs):
            labels[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        sample_weights = torch.tensor(
            [float(f.get("sample_weight", 1.0)) for f in features], dtype=torch.float32
        )
        durations_sec = torch.tensor(
            [float(f.get("duration_sec", 0.0)) for f in features], dtype=torch.float32
        )

        batch: dict[str, Any] = {
            "input_features": input_features,
            "labels": labels,
            "encoder_input_lengths": encoder_input_lengths,
            "sample_weights": sample_weights,
            "durations_sec": durations_sec,
            "utt_ids": [f["utt_id"] for f in features],
            "vi_norms": [f["vi_norm"] for f in features],
            "en_refs": [f["en"] for f in features],
            "is_seen_in_train": [bool(f.get("is_seen_in_train", False)) for f in features],
        }

        if dec_in_seqs:
            decoder_input_ids = torch.full(
                (len(dec_in_seqs), max_len), self.eos_token_id, dtype=torch.long
            )
            for i, seq in enumerate(dec_in_seqs):
                decoder_input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            batch["decoder_input_ids"] = decoder_input_ids

        if "teacher_input_features" in features[0]:
            t_seqs = [f["teacher_input_features"] for f in features]
            t_masks = [f["teacher_attention_mask"] for f in features]
            max_t_len = max(int(t.size(0)) for t in t_seqs)
            feat_dim = int(t_seqs[0].size(-1))
            padded_t_feats = torch.zeros(
                (len(t_seqs), max_t_len, feat_dim), dtype=t_seqs[0].dtype
            )
            padded_t_masks = torch.zeros((len(t_seqs), max_t_len), dtype=torch.long)
            for i, (tf, tm) in enumerate(zip(t_seqs, t_masks)):
                t_len = int(tf.size(0))
                padded_t_feats[i, :t_len, :] = tf
                padded_t_masks[i, : int(tm.size(0))] = tm
            batch["teacher_input_features"] = padded_t_feats
            batch["teacher_attention_mask"] = padded_t_masks

        if self.include_ctc and "ctc_label_ids" in features[0]:
            ctc_seqs = [f["ctc_label_ids"] for f in features]
            ctc_lengths = torch.tensor([len(s) for s in ctc_seqs], dtype=torch.long)
            ctc_flat = [tok for seq in ctc_seqs for tok in seq]
            batch["ctc_labels"] = torch.tensor(ctc_flat, dtype=torch.long)
            batch["ctc_label_lengths"] = ctc_lengths

        return batch


def get_whisper_forced_prefix_ids(processor: Any, language: str = "vi", task: str = "translate") -> tuple[int, ...]:
    """
    Returns standard Whisper decoder prefix token IDs:
    [<|startoftranscript|>, <|vi|>, <|translate|>, <|notimestamps|>]
    Compatible across transformers 4.x and 5.x.
    """
    tok = processor.tokenizer
    sot_id = tok.convert_tokens_to_ids("<|startoftranscript|>")
    prompt_pairs = processor.get_decoder_prompt_ids(language=language, task=task, no_timestamps=True)
    prompt_tokens = [int(tid) for _, tid in sorted(prompt_pairs, key=lambda x: x[0])]
    if isinstance(sot_id, int) and sot_id >= 0 and (not prompt_tokens or prompt_tokens[0] != sot_id):
        return (int(sot_id),) + tuple(prompt_tokens)
    return tuple(prompt_tokens)
