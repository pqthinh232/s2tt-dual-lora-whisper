#!/usr/bin/env python3
"""Materialize Google FLEURS (vi_vn -> en_us) train/val/test & build audited Low-Resource Hybrid manifests.

Combines:
  - Gold Human S2TT: Google FLEURS `train` (~10h, 1,509 disjoint sentences, human English translations)
  - Silver MT S2TT : VIVOS `train` (~13.5h, 10,610 utterances, Hy-MT3-30B translations)
Total unique speech supervision: ~23.5 hours (<25h Low-Resource regime, <10h human-labeled).

Performs strict automated Zero-Leakage Audits:
  1. 0% FLEURS sentence `id` overlap across `train`, `validation`, and `test`.
  2. 0% normalized Vietnamese or English text overlap between `hybrid_train` and `fleurs_test`.
  3. Preserves VIVOS `is_seen_in_train` flags for `vivos_val` and `vivos_test` (`Unseen` evaluation).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def normalize_vi_for_ctc(text: str) -> str:
    """NFC lowercase Vietnamese normalization stripping punctuation for clean char-CTC targets."""
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def normalize_for_overlap(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE).replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def materialize_fleurs_split(
    split: str,
    fleurs_audio_root: Path,
    target_sr: int = 16000,
    max_duration_sec: float = 30.0,
) -> tuple[list[dict[str, Any]], set[int]]:
    print(f"[FLEURS] Loading google/fleurs en_us & vi_vn ({split}) ...", flush=True)
    en_ds = load_dataset("google/fleurs", "en_us", split=split, trust_remote_code=True)
    en_by_id: dict[int, str] = {}
    for row in en_ds:
        sid = int(row["id"])
        ref = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
        if ref and sid not in en_by_id:
            en_by_id[sid] = ref

    vi_ds = load_dataset("google/fleurs", "vi_vn", split=split, trust_remote_code=True)
    vi_ds = vi_ds.cast_column("audio", Audio(sampling_rate=target_sr))

    split_wav_dir = fleurs_audio_root / "waves" / split
    split_wav_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    sent_ids: set[int] = set()
    dropped_long = 0

    for idx, row in enumerate(vi_ds):
        sid = int(row["id"])
        if sid not in en_by_id:
            continue
        vi_raw = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
        vi_norm = normalize_vi_for_ctc(vi_raw)
        en_ref = en_by_id[sid]
        if not vi_norm or not en_ref:
            continue

        audio_arr = np.asarray(row["audio"]["array"], dtype=np.float32)
        sr = int(row["audio"]["sampling_rate"])
        if audio_arr.ndim > 1:
            audio_arr = audio_arr.mean(axis=1)
        if sr != target_sr:
            import librosa

            audio_arr = librosa.resample(audio_arr, orig_sr=sr, target_sr=target_sr)

        dur = round(len(audio_arr) / float(target_sr), 3)
        if dur < 0.2 or (split == "train" and dur > max_duration_sec):
            dropped_long += 1
            continue

        utt_id = f"FLEURS_{split}_{sid}_{idx}"
        relpath = f"waves/{split}/{utt_id}.wav"
        wav_path = fleurs_audio_root / relpath
        if not wav_path.exists() or wav_path.stat().st_size == 0:
            sf.write(str(wav_path), audio_arr, target_sr, subtype="PCM_16")

        sent_ids.add(sid)
        rows.append(
            {
                "utt_id": utt_id,
                "fleurs_id": sid,
                "speaker_id": f"FLEURS_SPK_{row.get('speaker_id', idx)}",
                "dataset": "fleurs_gold",
                "split": split,
                "audio_root": str(fleurs_audio_root),
                "audio_relpath": relpath,
                "sample_rate": target_sr,
                "duration_sec": dur,
                "vi_raw": vi_raw,
                "vi_norm": vi_norm,
                "en": en_ref,
                "label_source": "human_gold",
                "is_seen_in_train": False,
            }
        )

    hours = sum(r["duration_sec"] for r in rows) / 3600.0
    print(
        f"[FLEURS] Split={split}: {len(rows)} utterances ({len(sent_ids)} unique IDs, "
        f"{hours:.2f}h, dropped_over_30s={dropped_long})",
        flush=True,
    )
    return rows, sent_ids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build audited Hybrid (FLEURS Gold + VIVOS Silver) S2TT manifests.")
    p.add_argument(
        "--vivos_manifest_dir",
        type=Path,
        default=Path("/home/marimo/s2tt-dual-lora-whisper/outputs/vivos_mt_clean"),
    )
    p.add_argument(
        "--vivos_audio_root",
        type=Path,
        default=Path("/home/marimo/s2tt-dual-lora-whisper/data/vivos_raw/vivos"),
    )
    p.add_argument(
        "--fleurs_audio_root",
        type=Path,
        default=Path("/home/marimo/s2tt-dual-lora-whisper/data/fleurs_raw"),
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/home/marimo/s2tt-dual-lora-whisper/outputs/hybrid_clean"),
    )
    p.add_argument(
        "--fleurs_upsample",
        type=int,
        default=2,
        help="Upsample factor for Gold FLEURS-train to balance token volume (~56% Gold / ~44% Silver at 2x).",
    )
    p.add_argument("--max_duration_sec", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.fleurs_audio_root.mkdir(parents=True, exist_ok=True)

    fleurs_train, ids_train = materialize_fleurs_split("train", args.fleurs_audio_root, max_duration_sec=args.max_duration_sec)
    fleurs_val, ids_val = materialize_fleurs_split("validation", args.fleurs_audio_root, max_duration_sec=args.max_duration_sec)
    fleurs_test, ids_test = materialize_fleurs_split("test", args.fleurs_audio_root, max_duration_sec=args.max_duration_sec)

    # Strict Zero-Leakage Check #1: FLEURS sentence IDs must be mutually disjoint
    overlap_tr_val = ids_train & ids_val
    overlap_tr_te = ids_train & ids_test
    overlap_val_te = ids_val & ids_test
    if overlap_tr_val or overlap_tr_te or overlap_val_te:
        raise AssertionError(
            f"FLEURS ID leakage detected! tr&val={len(overlap_tr_val)}, "
            f"tr&test={len(overlap_tr_te)}, val&test={len(overlap_val_te)}"
        )

    # Auto-materialize VIVOS WAVs from HF Parquet mirror if missing in fresh Molab session
    if not (args.vivos_audio_root / "train" / "waves").exists():
        print(f"[VIVOS] Local WAVs missing at {args.vivos_audio_root}; materializing from HF Hub...", flush=True)
        from prepare_vivos_mt import materialize_vivos_from_hf

        args.vivos_audio_root.parent.mkdir(parents=True, exist_ok=True)
        materialize_vivos_from_hf(args.vivos_audio_root.parent)

    # Auto-fetch cleaned VIVOS silver manifests from Drive if missing locally
    if not (args.vivos_manifest_dir / "train.jsonl").exists():
        print(f"[VIVOS] Fetching vivos_hy_mt3_30b_clean from Google Drive into {args.vivos_manifest_dir}...", flush=True)
        args.vivos_manifest_dir.mkdir(parents=True, exist_ok=True)
        rclone_bin = shutil.which("rclone")
        if rclone_bin:
            subprocess.run(
                [
                    rclone_bin,
                    "copy",
                    "gdrive:S2TT_Data/vivos_hy_mt3_30b_clean",
                    str(args.vivos_manifest_dir),
                    "--transfers=8",
                ],
                check=False,
            )
        if not (args.vivos_manifest_dir / "train.jsonl").exists():
            raise FileNotFoundError(
                f"Missing {args.vivos_manifest_dir / 'train.jsonl'}! "
                "Please ensure $HOME/env_rclone.sh is created and `source $HOME/env_rclone.sh && rclone lsd gdrive:` works."
            )

    # Load cleaned VIVOS manifests and attach explicit audio_root for multi-source compatibility
    vivos_train_raw = read_jsonl(args.vivos_manifest_dir / "train.jsonl")
    vivos_val_raw = read_jsonl(args.vivos_manifest_dir / "val.jsonl")
    vivos_test_raw = read_jsonl(args.vivos_manifest_dir / "test.jsonl")

    def tag_vivos(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tagged = []
        for r in rows:
            item = dict(r)
            item["dataset"] = "vivos_silver"
            item["audio_root"] = str(args.vivos_audio_root)
            item["vi_norm"] = normalize_vi_for_ctc(item.get("vi_norm") or item.get("vi_raw") or "")
            item["label_source"] = "hy_mt3_30b_silver"
            tagged.append(item)
        return tagged

    vivos_train = tag_vivos(vivos_train_raw)
    vivos_val = tag_vivos(vivos_val_raw)
    vivos_test = tag_vivos(vivos_test_raw)

    # Strict Zero-Leakage Check #2: Normalized text overlap between ANY train row and FLEURS-test
    fleurs_test_vi = {normalize_for_overlap(r["vi_raw"]) for r in fleurs_test}
    fleurs_test_en = {normalize_for_overlap(r["en"]) for r in fleurs_test}

    train_vi_leak = sum(
        1 for r in (fleurs_train + vivos_train) if normalize_for_overlap(r["vi_raw"]) in fleurs_test_vi
    )
    train_en_leak = sum(
        1 for r in (fleurs_train + vivos_train) if normalize_for_overlap(r["en"]) in fleurs_test_en
    )
    if train_vi_leak > 0 or train_en_leak > 0:
        raise AssertionError(
            f"Text overlap with FLEURS-test detected! vi_leak={train_vi_leak}, en_leak={train_en_leak}"
        )

    # Build Hybrid Train Manifest: 1x VIVOS Silver + `fleurs_upsample`x FLEURS Gold
    hybrid_train: list[dict[str, Any]] = list(vivos_train)
    for rep_idx in range(args.fleurs_upsample):
        for r in fleurs_train:
            item = dict(r)
            if rep_idx > 0:
                item["utt_id"] = f"{r['utt_id']}_rep{rep_idx}"
            hybrid_train.append(item)

    rng = random.Random(args.seed)
    rng.shuffle(hybrid_train)

    write_jsonl(args.output_dir / "hybrid_train.jsonl", hybrid_train)
    write_jsonl(args.output_dir / "fleurs_train.jsonl", fleurs_train)
    write_jsonl(args.output_dir / "fleurs_val.jsonl", fleurs_val)
    write_jsonl(args.output_dir / "fleurs_test.jsonl", fleurs_test)
    write_jsonl(args.output_dir / "vivos_val.jsonl", vivos_val)
    write_jsonl(args.output_dir / "vivos_test.jsonl", vivos_test)

    # Also copy VIVOS unseen test/val manifests for convenience
    for extra in ["val_unseen.jsonl", "test_unseen.jsonl"]:
        src = args.vivos_manifest_dir / extra
        if src.exists():
            shutil.copy2(src, args.output_dir / f"vivos_{extra}")

    fleurs_train_hours = round(sum(r["duration_sec"] for r in fleurs_train) / 3600.0, 3)
    vivos_train_hours = round(sum(r["duration_sec"] for r in vivos_train) / 3600.0, 3)
    gold_en_words = sum(len(r["en"].split()) for r in fleurs_train) * args.fleurs_upsample
    silver_en_words = sum(len(r["en"].split()) for r in vivos_train)

    summary = {
        "status": "ZERO_LEAKAGE_VERIFIED",
        "fleurs_upsample_factor": args.fleurs_upsample,
        "unique_fleurs_train_utts": len(fleurs_train),
        "unique_fleurs_train_sentence_ids": len(ids_train),
        "unique_fleurs_train_hours_gold": fleurs_train_hours,
        "unique_vivos_train_utts": len(vivos_train),
        "unique_vivos_train_hours_silver": vivos_train_hours,
        "total_unique_speech_hours": round(fleurs_train_hours + vivos_train_hours, 3),
        "hybrid_train_effective_utts": len(hybrid_train),
        "gold_target_token_share_pct": round(100.0 * gold_en_words / max(1, gold_en_words + silver_en_words), 2),
        "fleurs_val_utts": len(fleurs_val),
        "fleurs_test_utts": len(fleurs_test),
        "vivos_val_utts": len(vivos_val),
        "vivos_test_utts": len(vivos_test),
        "fleurs_id_overlap_train_val": len(overlap_tr_val),
        "fleurs_id_overlap_train_test": len(overlap_tr_te),
        "fleurs_id_overlap_val_test": len(overlap_val_te),
        "fleurs_test_text_leak_count": train_vi_leak + train_en_leak,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.output_dir / "audit_hybrid_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== HYBRID DATA AUDIT & MATERIALIZATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
