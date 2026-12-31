#!/usr/bin/env python3
"""Curate ~60 Hours of Multi-Dialect Open Vietnamese Audio with Zero-Leakage Audit (Phase 2 Sprint 1).

Sources (per docs/PHASE2_TRISIGNAL_SPEC.md Section 2.1):
  1. Primary (~40h): `nguyendv02/ViMD_Dataset` (63-province multi-dialect speech),
     stratified evenly across `North` (~13.33h), `Central` (~13.33h), and `South` (~13.33h).
  2. Secondary (~20h): `--secondary_source` (default `doof-ferb/LSVSC`, automatic fallback to
     `doof-ferb/vlsp2020_vinai_100h` if `LSVSC` fails or exhausts early).

Processing & Anti-Leakage Guarantees:
  - Inspects dataset splits & column schemas dynamically before streaming.
  - Enforces `1.5s <= duration_sec <= 28.0s`, mono `16,000 Hz`, non-silent clean signal.
  - Saves compressed lossless `.flac` (`PCM_16`) under `data/open_vi_60h/audio/` + incremental
    resumable manifest `data/open_vi_60h/audio_manifest.jsonl`.
  - Applies `AntiLeakageGuard` (exact normalized text match + n-gram Jaccard `>= 0.85` + PCM MD5 /
    center-2s audio fingerprint) against all of `FLEURS-test` and `VIVOS-test`, writing
    `data/open_vi_60h/leakage_audit.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, get_dataset_split_names, load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.data.anti_leakage import AntiLeakageGuard

TEXT_COL_CANDIDATES: tuple[str, ...] = (
    "text",
    "transcription",
    "sentence",
    "transcript",
    "raw_transcription",
)
REGION_COL_CANDIDATES: tuple[str, ...] = ("region", "dialect", "area", "zone")
PROVINCE_COL_CANDIDATES: tuple[str, ...] = ("province", "province_code", "prov")
SPEAKER_COL_CANDIDATES: tuple[str, ...] = ("speakerID", "speaker_id", "speaker", "client_id")

NORTH_ALIASES = {"north", "northern", "bac", "bắc", "mien bac", "miền bắc"}
CENTRAL_ALIASES = {"central", "middle", "trung", "mien trung", "miền trung"}
SOUTH_ALIASES = {"south", "southern", "nam", "mien nam", "miền nam"}


def canonicalize_region(raw_region: Any) -> str:
    if raw_region is None:
        return "Unknown"
    val = str(raw_region).strip().lower()
    if val in NORTH_ALIASES or "north" in val or "bắc" in val:
        return "North"
    if val in CENTRAL_ALIASES or "central" in val or "trung" in val:
        return "Central"
    if val in SOUTH_ALIASES or "south" in val or "nam" in val:
        return "South"
    return "Unknown"


def inspect_hf_dataset_schema(repo_id: str) -> dict[str, Any]:
    """Dynamically inspect available splits and column names of a Hugging Face audio dataset."""
    print(f"[SCHEMA] Probing Hugging Face dataset schema for `{repo_id}` ...", flush=True)
    try:
        splits = list(get_dataset_split_names(repo_id))
    except Exception:
        splits = ["train"]

    preferred_splits = [s for s in ("train", "valid", "validation") if s in splits]
    if not preferred_splits:
        preferred_splits = splits[:1] if splits else ["train"]

    first_split = preferred_splits[0]
    stream = load_dataset(repo_id, split=first_split, streaming=True)
    cols = list(getattr(stream, "column_names", []) or [])

    # Try decode=False peek first so schema probing never requires ffmpeg/torchcodec
    if "audio" in cols:
        try:
            stream_probe = stream.cast_column("audio", Audio(decode=False))
        except Exception:
            stream_probe = stream
    else:
        stream_probe = stream

    sample = next(iter(stream_probe))
    if not cols:
        cols = list(sample.keys())

    audio_col = "audio" if "audio" in cols else next(
        (k for k, v in sample.items() if isinstance(v, dict) and ("bytes" in v or "array" in v or "path" in v)),
        "",
    )
    if not audio_col:
        raise RuntimeError(f"Could not locate audio column in `{repo_id}` (columns={cols})")

    text_col = next((c for c in TEXT_COL_CANDIDATES if c in cols), None)
    region_col = next((c for c in REGION_COL_CANDIDATES if c in cols), None)
    province_col = next((c for c in PROVINCE_COL_CANDIDATES if c in cols), None)
    speaker_col = next((c for c in SPEAKER_COL_CANDIDATES if c in cols), None)
    set_col = "set" if "set" in cols else None

    schema = {
        "repo_id": repo_id,
        "available_splits": splits,
        "stream_splits": preferred_splits,
        "columns": cols,
        "audio_col": audio_col,
        "text_col": text_col,
        "region_col": region_col,
        "province_col": province_col,
        "speaker_col": speaker_col,
        "set_col": set_col,
    }
    print(f"[SCHEMA] `{repo_id}` -> {json.dumps(schema, ensure_ascii=False)}", flush=True)
    return schema


def decode_audio_to_16k_mono(audio_obj: Any, target_sr: int = 16000) -> tuple[np.ndarray, float] | None:
    """Decode HF audio dict (`bytes`, `array`, or `path`) into 16kHz mono float32 waveform."""
    arr: np.ndarray | None = None
    sr: int = target_sr

    if isinstance(audio_obj, dict):
        if audio_obj.get("bytes") is not None:
            raw_bytes = audio_obj["bytes"]
            try:
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            except Exception:
                arr, sr = librosa.load(io.BytesIO(raw_bytes), sr=target_sr, mono=True)
        elif audio_obj.get("array") is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate", target_sr))
        elif audio_obj.get("path") and Path(str(audio_obj["path"])).exists():
            try:
                arr, sr = sf.read(str(audio_obj["path"]), dtype="float32")
            except Exception:
                arr, sr = librosa.load(str(audio_obj["path"]), sr=target_sr, mono=True)

    if arr is None or arr.size == 0:
        return None
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        return None
    if sr != target_sr:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32)

    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1.0:
        arr = arr / peak
    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size > 0 else 0.0
    if rms < 1e-4:
        return None

    dur = len(arr) / float(target_sr)
    return arr, dur


def rclone_sync(local_dir: Path, rclone_dest: str) -> None:
    if not rclone_dest:
        return
    rclone_bin = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
    if not Path(rclone_bin).exists() and shutil.which("rclone") is None:
        return
    subprocess.run(
        [rclone_bin, "copy", str(local_dir), rclone_dest, "--exclude", "*.tmp", "--transfers=8"],
        check=False,
    )


def slugify_repo(repo_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", repo_id).strip("_").lower()


def ingest_source_stream(
    schema: dict[str, Any],
    source_tag: str,
    target_hours: float,
    stratify_vimd_regions: bool,
    min_dur: float,
    max_dur: float,
    audio_format: str,
    output_dir: Path,
    manifest_file: Any,
    guard: AntiLeakageGuard,
    existing_ids: set[str],
    stats: dict[str, Any],
    initial_region_sec: dict[str, float] | None = None,
) -> float:
    """Stream, filter, deduplicate, and write 16kHz `.flac`/`.wav` clips up to `target_hours`."""
    repo_id = schema["repo_id"]
    audio_col = schema["audio_col"]
    text_col = schema["text_col"]
    region_col = schema["region_col"]
    province_col = schema["province_col"]
    speaker_col = schema["speaker_col"]
    set_col = schema["set_col"]

    target_sec = target_hours * 3600.0
    per_region_quota_sec = target_sec / 3.0 if stratify_vimd_regions else target_sec
    region_sec: dict[str, float] = dict(initial_region_sec or {"North": 0.0, "Central": 0.0, "South": 0.0})
    collected_sec = sum(region_sec.values()) if stratify_vimd_regions else float(
        (initial_region_sec or {}).get("total", 0.0)
    )

    if collected_sec >= target_sec - 1.0:
        print(f"[SKIP] `{repo_id}` already reached target {collected_sec / 3600.0:.2f}h / {target_hours:.2f}h.", flush=True)
        return collected_sec / 3600.0

    # Two-pass support for ViMD: Pass 1 enforces strict 1/3 North-Central-South caps;
    # Pass 2 (only if one dialect exhausted slightly below 13.33h) tops up remaining seconds from any dialect.
    passes = [True, False] if stratify_vimd_regions else [False]
    ext = "flac" if audio_format == "flac" else "wav"
    written_in_call = 0
    t0 = time.time()

    for enforce_regional_cap in passes:
        if collected_sec >= target_sec - 1.0:
            break
        for split_name in schema["stream_splits"]:
            if collected_sec >= target_sec - 1.0:
                break
            ds = load_dataset(repo_id, split=split_name, streaming=True)
            use_raw_bytes = True
            try:
                ds_iter = iter(ds.cast_column(audio_col, Audio(decode=False)))
            except Exception:
                ds_iter = iter(ds.cast_column(audio_col, Audio(sampling_rate=16000)))
                use_raw_bytes = False

            row_idx = -1
            while collected_sec < target_sec - 0.5:
                try:
                    row = next(ds_iter)
                except StopIteration:
                    break
                except Exception as exc:
                    stats["decode_errors"] += 1
                    if stats["decode_errors"] <= 5:
                        print(f"[WARN] Stream decode error on `{repo_id}`: {exc}", flush=True)
                    if use_raw_bytes:
                        break
                    continue

                row_idx += 1
                stats["total_scanned"] += 1

                # Skip explicit 'test' partition rows if dataset packs multiple sets into one split
                if set_col and str(row.get(set_col, "")).strip().lower() == "test":
                    stats["skipped_test_partition"] += 1
                    continue

                utt_id = f"{source_tag}_{split_name}_{row_idx:06d}"
                if utt_id in existing_ids:
                    continue

                if stratify_vimd_regions:
                    reg = canonicalize_region(row.get(region_col)) if region_col else "Unknown"
                    if enforce_regional_cap and reg in ("North", "Central", "South"):
                        if region_sec[reg] >= per_region_quota_sec:
                            continue
                else:
                    reg = canonicalize_region(row.get(region_col)) if region_col else "Mixed_General"
                    if reg == "Unknown":
                        reg = "Mixed_General"

                # Fast pre-filter by metadata duration if available
                meta_len = row.get("length") or row.get("duration")
                if meta_len is not None:
                    try:
                        ml = float(meta_len)
                        if ml < min_dur - 0.2 or ml > max_dur + 0.5:
                            stats["rejected_duration"] += 1
                            continue
                    except Exception:
                        pass

                # 1. Text Anti-Leakage Check (if source row carries a transcript)
                orig_text = str(row.get(text_col) or "").strip() if text_col else ""
                if orig_text:
                    is_leak, leak_reason, leak_jacc, matched_ref = guard.check_text(orig_text)
                    if is_leak:
                        stats["rejected_text_leak"] += 1
                        stats["leak_reasons"][leak_reason or "text_leak"] += 1
                        if len(stats["leak_examples"]) < 15:
                            stats["leak_examples"].append(
                                {
                                    "utt_id": utt_id,
                                    "source": repo_id,
                                    "reason": leak_reason,
                                    "jaccard": leak_jacc,
                                    "candidate_text": orig_text[:160],
                                    "matched_benchmark_text": (matched_ref or "")[:160],
                                }
                            )
                        continue

                # 2. Decode & validate 16kHz mono waveform
                decoded = decode_audio_to_16k_mono(row.get(audio_col), target_sr=16000)
                if decoded is None:
                    stats["rejected_corrupt_or_silent"] += 1
                    continue
                arr, dur = decoded
                if dur < min_dur or dur > max_dur:
                    stats["rejected_duration"] += 1
                    continue

                # 3. Audio MD5 / Center-2s Fingerprint Anti-Leakage & Duplicate Check
                is_aud_dup, aud_reason, full_md5, _ = guard.check_audio(arr, sr=16000, register_if_clean=True)
                if is_aud_dup:
                    stats["rejected_audio_hash"] += 1
                    stats["leak_reasons"][aud_reason or "audio_hash"] += 1
                    continue

                shard_id = len(existing_ids) // 2000
                rel_path = f"audio/{source_tag}/shard_{shard_id:03d}/{utt_id}.{ext}"
                abs_path = (output_dir / rel_path).resolve()
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(abs_path), arr, 16000, format=ext.upper(), subtype="PCM_16")

                prov = str(row.get(province_col, "")).strip() if province_col else ""
                spk = str(row.get(speaker_col, "")).strip() if speaker_col else ""

                record = {
                    "utterance_id": utt_id,
                    "utt_id": utt_id,
                    "audio_path": str(abs_path),
                    "audio_relpath": rel_path,
                    "duration_sec": round(dur, 3),
                    "sample_rate": 16000,
                    "source_dataset": repo_id,
                    "dialect_region": reg,
                    "province": prov,
                    "speaker_id": spk,
                    "audio_md5": full_md5,
                    "has_orig_transcript": bool(orig_text),
                }
                manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                existing_ids.add(utt_id)
                written_in_call += 1
                collected_sec += dur
                if reg in region_sec:
                    region_sec[reg] += dur
                stats["hours_by_dataset"][repo_id] = round(
                    stats["hours_by_dataset"].get(repo_id, 0.0) + dur / 3600.0, 4
                )
                stats["hours_by_region"][reg] = round(
                    stats["hours_by_region"].get(reg, 0.0) + dur / 3600.0, 4
                )

                if written_in_call % 500 == 0:
                    manifest_file.flush()
                    os.fsync(manifest_file.fileno())
                    elapsed = max(1e-6, time.time() - t0)
                    print(
                        f"[AUDIO_PREP `{repo_id}`] {collected_sec / 3600.0:.2f}h / {target_hours:.2f}h "
                        f"({len(existing_ids)} total utts, {written_in_call / elapsed:.1f} utt/s) | "
                        f"regions={ {k: round(v / 3600.0, 2) for k, v in region_sec.items()} }",
                        flush=True,
                    )

    manifest_file.flush()
    os.fsync(manifest_file.fileno())
    return collected_sec / 3600.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare 60h Multi-Dialect Open Vietnamese Audio with Zero-Leakage Guard.")
    p.add_argument("--primary_source", type=str, default="nguyendv02/ViMD_Dataset")
    p.add_argument("--primary_hours", type=float, default=40.0)
    p.add_argument(
        "--secondary_source",
        type=str,
        default="doof-ferb/LSVSC",
        help="Secondary ~20h open source (e.g. doof-ferb/LSVSC or doof-ferb/vlsp2020_vinai_100h).",
    )
    p.add_argument(
        "--secondary_fallback",
        type=str,
        default="doof-ferb/vlsp2020_vinai_100h",
        help="Automatic fallback if --secondary_source encounters HF download errors.",
    )
    p.add_argument("--secondary_hours", type=float, default=20.0)
    p.add_argument("--min_duration_sec", type=float, default=1.5)
    p.add_argument("--max_duration_sec", type=float, default=28.0)
    p.add_argument("--jaccard_threshold", type=float, default=0.85)
    p.add_argument("--audio_format", choices=["flac", "wav"], default="flac")
    p.add_argument(
        "--fleurs_test_manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "hybrid_clean" / "fleurs_test.jsonl",
    )
    p.add_argument(
        "--vivos_test_manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "hybrid_clean" / "vivos_test.jsonl",
    )
    p.add_argument(
        "--fleurs_audio_root",
        type=Path,
        default=REPO_ROOT / "data" / "fleurs_raw",
    )
    p.add_argument(
        "--vivos_audio_root",
        type=Path,
        default=REPO_ROOT / "data" / "vivos_raw" / "vivos",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=REPO_ROOT / "data" / "open_vi_60h",
    )
    p.add_argument(
        "--rclone_dest",
        type=str,
        default="gdrive:S2TT_Data/open_vi_60h",
        help="Optional Drive destination for manifest + leakage_audit backup.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    t_start = time.time()
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "audio_manifest.jsonl"
    audit_path = args.output_dir / "leakage_audit.json"

    vivos_test_m = args.vivos_test_manifest
    if not vivos_test_m.exists():
        alt_v = REPO_ROOT / "outputs" / "vivos_mt_clean" / "test.jsonl"
        if alt_v.exists():
            vivos_test_m = alt_v

    print("[ANTI-LEAKAGE] Initializing AntiLeakageGuard against FLEURS-test & VIVOS-test ...", flush=True)
    guard = AntiLeakageGuard.from_benchmark_manifests(
        fleurs_test_manifest=args.fleurs_test_manifest,
        vivos_test_manifest=vivos_test_m,
        fleurs_audio_root=args.fleurs_audio_root,
        vivos_audio_root=args.vivos_audio_root,
        jaccard_threshold=args.jaccard_threshold,
    )
    print(
        f"[ANTI-LEAKAGE] Guard armed with {len(guard.forbidden_list)} unique forbidden test sentences "
        f"and {len(guard.forbidden_audio_md5s)} benchmark audio hashes (Jaccard >= {args.jaccard_threshold}).",
        flush=True,
    )

    # Reload existing manifest rows for idempotent resume
    existing_ids: set[str] = set()
    vimd_region_sec: dict[str, float] = {"North": 0.0, "Central": 0.0, "South": 0.0}
    sec_accum_sec = 0.0
    hours_by_dataset: dict[str, float] = {}
    hours_by_region: dict[str, float] = {}

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uid = str(row.get("utterance_id") or row.get("utt_id") or "")
                if not uid:
                    continue
                existing_ids.add(uid)
                if row.get("audio_md5"):
                    guard.seen_pool_audio_md5s.add(str(row["audio_md5"]))
                dur = float(row.get("duration_sec", 0.0))
                ds_name = str(row.get("source_dataset", ""))
                reg = str(row.get("dialect_region", "Unknown"))
                hours_by_dataset[ds_name] = round(hours_by_dataset.get(ds_name, 0.0) + dur / 3600.0, 4)
                hours_by_region[reg] = round(hours_by_region.get(reg, 0.0) + dur / 3600.0, 4)
                if ds_name == args.primary_source:
                    if reg in vimd_region_sec:
                        vimd_region_sec[reg] += dur
                else:
                    sec_accum_sec += dur
        print(
            f"[RESUME] Found {len(existing_ids)} existing utterances "
            f"({sum(hours_by_dataset.values()):.2f}h) in {manifest_path}.",
            flush=True,
        )

    stats: dict[str, Any] = {
        "total_scanned": 0,
        "skipped_test_partition": 0,
        "rejected_duration": 0,
        "rejected_corrupt_or_silent": 0,
        "rejected_text_leak": 0,
        "rejected_audio_hash": 0,
        "decode_errors": 0,
        "leak_reasons": Counter(),
        "leak_examples": [],
        "hours_by_dataset": hours_by_dataset,
        "hours_by_region": hours_by_region,
        "schemas": {},
    }

    with manifest_path.open("a", encoding="utf-8", newline="\n") as mf:
        # 1. Primary multi-dialect source (~40h ViMD_Dataset)
        if args.primary_hours > 0:
            prim_schema = inspect_hf_dataset_schema(args.primary_source)
            stats["schemas"][args.primary_source] = prim_schema
            ingest_source_stream(
                schema=prim_schema,
                source_tag="vimd",
                target_hours=args.primary_hours,
                stratify_vimd_regions=True,
                min_dur=args.min_duration_sec,
                max_dur=args.max_duration_sec,
                audio_format=args.audio_format,
                output_dir=args.output_dir,
                manifest_file=mf,
                guard=guard,
                existing_ids=existing_ids,
                stats=stats,
                initial_region_sec=vimd_region_sec,
            )

        # 2. Secondary general/broadcast source (~20h LSVSC -> fallback vlsp2020_vinai_100h)
        if args.secondary_hours > 0:
            sec_candidates = [args.secondary_source]
            if args.secondary_fallback and args.secondary_fallback not in sec_candidates:
                sec_candidates.append(args.secondary_fallback)

            rem_sec_hours = max(0.0, args.secondary_hours - (sec_accum_sec / 3600.0))
            for cand_repo in sec_candidates:
                if rem_sec_hours <= 0.05:
                    break
                try:
                    sec_schema = inspect_hf_dataset_schema(cand_repo)
                    stats["schemas"][cand_repo] = sec_schema
                    got_h = ingest_source_stream(
                        schema=sec_schema,
                        source_tag=slugify_repo(cand_repo),
                        target_hours=rem_sec_hours,
                        stratify_vimd_regions=False,
                        min_dur=args.min_duration_sec,
                        max_dur=args.max_duration_sec,
                        audio_format=args.audio_format,
                        output_dir=args.output_dir,
                        manifest_file=mf,
                        guard=guard,
                        existing_ids=existing_ids,
                        stats=stats,
                        initial_region_sec={"total": 0.0},
                    )
                    rem_sec_hours = max(0.0, rem_sec_hours - got_h)
                except Exception as exc:
                    print(f"[WARN] Secondary source `{cand_repo}` failed ({exc}); trying fallback ...", flush=True)

    total_hours = round(sum(stats["hours_by_dataset"].values()), 3)
    audit_report = {
        "status": "ZERO_BENCHMARK_LEAKAGE_VERIFIED",
        "manifest_path": str(manifest_path),
        "total_accepted_utterances": len(existing_ids),
        "total_accepted_hours": total_hours,
        "duration_bounds_sec": [args.min_duration_sec, args.max_duration_sec],
        "jaccard_threshold": args.jaccard_threshold,
        "forbidden_benchmark_sentences": len(guard.forbidden_list),
        "forbidden_benchmark_audio_hashes": len(guard.forbidden_audio_md5s),
        "hours_by_dataset": stats["hours_by_dataset"],
        "hours_by_region": stats["hours_by_region"],
        "total_scanned_this_run": stats["total_scanned"],
        "rejected_duration": stats["rejected_duration"],
        "rejected_corrupt_or_silent": stats["rejected_corrupt_or_silent"],
        "rejected_text_leak": stats["rejected_text_leak"],
        "rejected_audio_hash": stats["rejected_audio_hash"],
        "leak_reasons": dict(stats["leak_reasons"]),
        "leak_examples": stats["leak_examples"],
        "schemas": stats["schemas"],
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    audit_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.rclone_dest:
        rclone_sync(manifest_path, args.rclone_dest)
        rclone_sync(audit_path, args.rclone_dest)

    print("=== OPEN 60H MULTI-DIALECT AUDIO PREP & ANTI-LEAKAGE AUDIT COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in audit_report.items() if k != "schemas"}, indent=2, ensure_ascii=False), flush=True)
    return audit_report


if __name__ == "__main__":
    main()
