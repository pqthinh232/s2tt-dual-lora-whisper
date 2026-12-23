"""VIVOS-ViEn-MT PyTorch Dataset and Whisper Multi-Task DataCollator (EOS-safe!)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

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
    """Loads VIVOS / Hybrid 16kHz audio + Vietnamese transcript (for CTC) + English target (for CE)."""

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
    ) -> None:
        self.audio_root = Path(audio_root)
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.ctc_vocab = ctc_vocab
        self.target_sr = target_sr
        self.include_fleurs = bool(include_fleurs)

        raw_rows = load_manifest_jsonl(manifest_path, max_samples=0)
        if not self.include_fleurs:
            kept_rows = [r for r in raw_rows if not is_fleurs_manifest_row(r)]
            self.excluded_fleurs_count = len(raw_rows) - len(kept_rows)
        else:
            kept_rows = raw_rows
            self.excluded_fleurs_count = 0

        filtered = [
            r for r in kept_rows if float(r.get("duration_sec", 0.0)) <= max_duration_sec
        ]
        if max_samples > 0:
            filtered = filtered[:max_samples]
        self.rows = filtered

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_wav_path(self, row: dict[str, Any]) -> Path:
        if row.get("audio_abspath"):
            return Path(str(row["audio_abspath"]))
        rel = Path(str(row["audio_relpath"]))
        if rel.is_absolute():
            return rel
        if row.get("audio_root"):
            return Path(str(row["audio_root"])) / rel
        return self.audio_root / rel

    def _load_audio(self, row: dict[str, Any]) -> tuple[np.ndarray, float]:
        wav_path = self._resolve_wav_path(row)
        audio, sr = sf.read(str(wav_path), dtype="float32")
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
        target_text = str(row["en"]).strip()
        target_ids = self.tokenizer(target_text, add_special_tokens=False).input_ids
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define eos_token_id.")
        # Explicitly append the single true EOS token at the end
        label_ids = list(target_ids) + [int(self.tokenizer.eos_token_id)]

        item: dict[str, Any] = {
            "utt_id": row["utt_id"],
            "speaker_id": row.get("speaker_id", ""),
            "input_features": input_features,
            "label_ids": label_ids,
            "encoder_input_length": enc_input_len,
            "vi_norm": str(row.get("vi_norm") or row.get("vi_raw") or ""),
            "en": target_text,
            "is_seen_in_train": bool(row.get("is_seen_in_train", False)),
            "duration_sec": duration_sec,
        }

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

        batch: dict[str, Any] = {
            "input_features": input_features,
            "labels": labels,
            "encoder_input_lengths": encoder_input_lengths,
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
