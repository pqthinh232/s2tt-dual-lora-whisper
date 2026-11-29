"""Human-translated FLEURS (vi_vn -> en_us) aligned dataset loader for final benchmark evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from datasets import Audio, load_dataset
from torch.utils.data import Dataset


class FleursViEnDataset(Dataset):
    """
    Loads Google FLEURS `vi_vn` audio aligned by utterance `id` with `en_us` human reference text.
    Provides a 100% human-translated, zero-overlap international benchmark (~2.5h test split).
    """

    def __init__(
        self,
        feature_extractor: Any,
        split: str = "test",
        max_samples: int = 0,
        target_sr: int = 16000,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.target_sr = target_sr

        print(f"[FLEURS] Loading google/fleurs vi_vn & en_us ({split}) ...", flush=True)
        # Load English text references keyed by shared FLEURS sentence ID
        en_ds = load_dataset("google/fleurs", "en_us", split=split, trust_remote_code=True)
        en_by_id: dict[int, str] = {}
        for row in en_ds:
            sent_id = int(row["id"])
            ref = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
            if ref and sent_id not in en_by_id:
                en_by_id[sent_id] = ref

        vi_ds = load_dataset("google/fleurs", "vi_vn", split=split, trust_remote_code=True)
        vi_ds = vi_ds.cast_column("audio", Audio(sampling_rate=target_sr))

        aligned: list[dict[str, Any]] = []
        for idx, row in enumerate(vi_ds):
            sent_id = int(row["id"])
            if sent_id not in en_by_id:
                continue
            aligned.append(
                {
                    "utt_id": f"FLEURS_{split}_{sent_id}_{idx}",
                    "fleurs_id": sent_id,
                    "audio": row["audio"],
                    "vi_raw": str(row.get("raw_transcription") or row.get("transcription") or "").strip(),
                    "en": en_by_id[sent_id],
                }
            )
            if max_samples > 0 and len(aligned) >= max_samples:
                break

        self.rows = aligned
        print(f"[FLEURS] Aligned {len(self.rows)} vi_vn -> en_us {split} utterances.", flush=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        audio_arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        sr = int(row["audio"]["sampling_rate"])
        if audio_arr.ndim > 1:
            audio_arr = audio_arr.mean(axis=1)
        if sr != self.target_sr:
            import librosa

            audio_arr = librosa.resample(audio_arr, orig_sr=sr, target_sr=self.target_sr)

        feats = self.feature_extractor(
            audio_arr, sampling_rate=self.target_sr, return_tensors="pt"
        )
        return {
            "utt_id": row["utt_id"],
            "input_features": feats.input_features[0],
            "vi_norm": row["vi_raw"].lower(),
            "en": row["en"],
            "duration_sec": len(audio_arr) / float(self.target_sr),
        }


def collate_eval_batch(features: list[dict[str, Any]]) -> dict[str, Any]:
    import math

    enc_lens = [
        int(f["encoder_input_length"])
        if "encoder_input_length" in f
        else max(1, min(1500, math.ceil(float(f.get("duration_sec", 5.0)) * 50.0)))
        for f in features
    ]
    return {
        "input_features": torch.stack([f["input_features"] for f in features], dim=0),
        "encoder_input_lengths": torch.tensor(enc_lens, dtype=torch.long),
        "utt_ids": [f["utt_id"] for f in features],
        "vi_norms": [f["vi_norm"] for f in features],
        "en_refs": [f["en"] for f in features],
        "is_seen_in_train": [bool(f.get("is_seen_in_train", False)) for f in features],
    }
