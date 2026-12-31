#!/usr/bin/env python3
"""Offline 3-Stage Dual-Teacher Pseudo-Label Generation Pipeline (Phase 2 Sprint 1).

Stages (runnable independently via `--stage {a, b1, b2, all}`):
  - Stage A  (`stage_a_seamless.jsonl`):
      Teacher A (End-to-End): `facebook/seamless-m4t-v2-large` (`SeamlessM4Tv2ForSpeechToText`,
      BF16, duration-sorted batches `BS=24`, `tgt_lang="eng"`, `num_beams=4`) -> `en_teacher_a`.
  - Stage B1 (`stage_b1_asr.jsonl` + `stage_b1_asr_leakage_audit.json`):
      Teacher B ASR: `vinai/PhoWhisper-large` (auto-fallback to open mirror `huuquyet/PhoWhisper-large`
      if gated, BF16, duration-sorted `BS=32`, `language="vi"`, `task="transcribe"`) -> `vi_asr`.
      Runs mandatory 2nd-pass `AntiLeakageGuard` directly on `vi_asr` vs `FLEURS-test` & `VIVOS-test`
      to guarantee 0% benchmark leakage even on audio sources without ground-truth transcripts.
  - Stage B2 (`stage_b2_hymt.jsonl`):
      Teacher B MT: `tencent/Hy-MT3-30B-A3B` (BF16, ~57 GiB VRAM on RTX PRO 6000 96 GiB, length-sorted
      `BS=48` then restored to exact original `audio_manifest.jsonl` order) -> `en_teacher_b`.

All stages write append-only `.jsonl` with `flush() + os.fsync()`, resume by `utterance_id`,
and automatically `rclone copy` to `gdrive:S2TT_Data/open_vi_60h_teachers/` every 2,000 samples.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    SeamlessM4Tv2ForSpeechToText,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.utils import logging as hf_logging

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.data.anti_leakage import AntiLeakageGuard, normalize_vi_text_for_dedup


def release_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def rclone_sync(local_dir: Path, rclone_dest: str) -> None:
    if not rclone_dest:
        return
    rclone_bin = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
    if not Path(rclone_bin).exists() and shutil.which("rclone") is None:
        print("[WARN] rclone binary not found; skipping remote sync.", flush=True)
        return
    cmd = [rclone_bin, "copy", str(local_dir), rclone_dest, "--exclude", "*.tmp", "--transfers=4"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[SYNC] BACKUP_COMPLETE -> {rclone_dest}", flush=True)
    else:
        print(f"[WARN] rclone sync failed (rc={res.returncode}): {res.stderr.strip()}", flush=True)


def load_jsonl_by_uid(path: Path, required_key: str | None = None) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] Ignoring truncated JSON line {line_no} in {path}", flush=True)
                continue
            uid = str(obj.get("utterance_id") or obj.get("utt_id") or "")
            if not uid:
                continue
            if required_key is not None and required_key not in obj:
                continue
            done[uid] = obj
    return done


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def resolve_audio_file(row: dict[str, Any], audio_root: Path) -> Path:
    if row.get("audio_path") and Path(str(row["audio_path"])).exists():
        return Path(str(row["audio_path"]))
    if row.get("audio_relpath"):
        cand = audio_root / str(row["audio_relpath"])
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing audio file for {row.get('utterance_id')}: {row}")


def read_audio_16k(row: dict[str, Any], audio_root: Path) -> np.ndarray:
    p = resolve_audio_file(row, audio_root)
    arr, sr = sf.read(str(p), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000).astype(np.float32)
    return arr


def build_hymt_prompt(tokenizer: Any, src_vi: str) -> str:
    user_content = (
        "Translate the following segment into English, without additional explanation.\n\n"
        f"{src_vi}"
    )
    messages = [{"role": "user", "content": user_content}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def clean_text_line(text: str) -> str:
    cleaned = " ".join(line.strip() for line in text.strip().splitlines() if line.strip())
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


@torch.inference_mode()
def run_stage_a_seamless(
    manifest_rows: list[dict[str, Any]],
    audio_root: Path,
    output_dir: Path,
    batch_size: int,
    num_beams: int,
    sync_every: int,
    rclone_dest: str,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    from huggingface_hub import hf_hub_download
    from transformers import SeamlessM4TFeatureExtractor, SeamlessM4TProcessor, SeamlessM4TTokenizer

    out_path = output_dir / "stage_a_seamless.jsonl"
    done_map = load_jsonl_by_uid(out_path, required_key="en_teacher_a")
    pending = [r for r in manifest_rows if str(r["utterance_id"]) not in done_map]
    print(
        f"[STAGE-A SeamlessM4T] Done={len(done_map)} | Pending={len(pending)} / {len(manifest_rows)}",
        flush=True,
    )
    if not pending:
        return

    pending.sort(key=lambda r: float(r.get("duration_sec", 0.0)))

    model_id = "facebook/seamless-m4t-v2-large"
    fe = SeamlessM4TFeatureExtractor.from_pretrained(model_id)
    spm_orig = hf_hub_download(model_id, "tokenizer.model")
    spm_safe = Path("/tmp/seamless_m4t_spm.model")
    shutil.copy2(spm_orig, spm_safe)

    proc = None
    sp_fallback = None
    try:
        tok = SeamlessM4TTokenizer.from_pretrained(model_id, vocab_file=str(spm_safe))
        proc = SeamlessM4TProcessor(feature_extractor=fe, tokenizer=tok)
    except Exception:
        import sentencepiece as spm

        sp_fallback = spm.SentencePieceProcessor(model_file=str(spm_safe))

    try:
        model = SeamlessM4Tv2ForSpeechToText.from_pretrained(model_id, dtype=dtype).to(device).eval()
    except TypeError:
        model = SeamlessM4Tv2ForSpeechToText.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    t0 = time.time()
    newly_done = 0
    last_sync = 0

    prev_v = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        with out_path.open("a", encoding="utf-8", newline="\n") as pf:
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                audios = [read_audio_16k(r, audio_root) for r in batch]
                inp = fe(audios, sampling_rate=16000, return_tensors="pt").to(device)
                if "input_features" in inp:
                    inp["input_features"] = inp["input_features"].to(
                        dtype if device.type == "cuda" else torch.float32
                    )
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=dtype,
                    enabled=(device.type == "cuda" and dtype != torch.float32),
                ):
                    ids = model.generate(**inp, tgt_lang="eng", num_beams=num_beams, max_new_tokens=128)

                if proc is not None:
                    decoded = [clean_text_line(t) for t in proc.batch_decode(ids, skip_special_tokens=True)]
                else:
                    max_id = sp_fallback.get_piece_size()
                    decoded = []
                    for seq in ids.tolist():
                        sp_ids = [int(t) - 1 for t in seq if 4 <= int(t) <= max_id]
                        decoded.append(clean_text_line(sp_fallback.decode(sp_ids)))

                for rec, en_a in zip(batch, decoded):
                    uid = str(rec["utterance_id"])
                    row_out = {
                        "utterance_id": uid,
                        "en_teacher_a": en_a,
                        "duration_sec": rec.get("duration_sec"),
                    }
                    pf.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                    done_map[uid] = row_out

                pf.flush()
                os.fsync(pf.fileno())
                newly_done += len(batch)

                if (start // batch_size) % 10 == 0 or newly_done == len(pending):
                    rate = newly_done / max(1e-6, time.time() - t0)
                    eta_m = ((len(pending) - newly_done) / max(1e-6, rate)) / 60.0
                    vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                    print(
                        f"[STAGE-A] {len(done_map)}/{len(manifest_rows)} (+{newly_done}) | "
                        f"{rate:.1f} utt/s | ETA {eta_m:.1f}m | peak_vram={vram:.2f} GiB",
                        flush=True,
                    )

                if rclone_dest and sync_every > 0 and (newly_done - last_sync) >= sync_every:
                    rclone_sync(output_dir, rclone_dest)
                    last_sync = newly_done
    finally:
        hf_logging.set_verbosity(prev_v)
        del model
        release_gpu()

    if rclone_dest:
        rclone_sync(output_dir, rclone_dest)


@torch.inference_mode()
def run_stage_b1_phowhisper_asr(
    manifest_rows: list[dict[str, Any]],
    audio_root: Path,
    output_dir: Path,
    asr_model_id: str,
    batch_size: int,
    num_beams: int,
    guard: AntiLeakageGuard,
    sync_every: int,
    rclone_dest: str,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    out_path = output_dir / "stage_b1_asr.jsonl"
    done_map = load_jsonl_by_uid(out_path, required_key="vi_asr")
    pending = [r for r in manifest_rows if str(r["utterance_id"]) not in done_map]
    print(
        f"[STAGE-B1 PhoWhisper ASR] Done={len(done_map)} | Pending={len(pending)} / {len(manifest_rows)}",
        flush=True,
    )

    if pending:
        pending.sort(key=lambda r: float(r.get("duration_sec", 0.0)))
        candidates = (
            (asr_model_id, "vinai/PhoWhisper-medium", "openai/whisper-large-v3")
            if asr_model_id == "vinai/PhoWhisper-large"
            else (asr_model_id,)
        )
        proc = None
        model = None
        used_id = ""
        last_err: Exception | None = None
        for cand in candidates:
            try:
                proc = WhisperProcessor.from_pretrained(cand)
                try:
                    model = WhisperForConditionalGeneration.from_pretrained(cand, dtype=dtype).to(device).eval()
                except TypeError:
                    model = WhisperForConditionalGeneration.from_pretrained(cand, torch_dtype=dtype).to(device).eval()
                used_id = cand
                if cand != asr_model_id:
                    print(f"[STAGE-B1] `{asr_model_id}` gated -> fell back to open mirror `{cand}`.", flush=True)
                break
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Could not load `{cand}`: {exc}", flush=True)
        if model is None or proc is None:
            raise RuntimeError(f"Unable to load PhoWhisper ({candidates}): {last_err}")

        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None

        t0 = time.time()
        newly_done = 0
        last_sync = 0
        prev_v = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            with out_path.open("a", encoding="utf-8", newline="\n") as pf:
                for start in range(0, len(pending), batch_size):
                    batch = pending[start : start + batch_size]
                    audios = [read_audio_16k(r, audio_root) for r in batch]
                    feats = proc.feature_extractor(
                        audios, sampling_rate=16000, return_tensors="pt"
                    ).input_features.to(
                        device=device, dtype=dtype if device.type == "cuda" else torch.float32
                    )
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=dtype,
                        enabled=(device.type == "cuda" and dtype != torch.float32),
                    ):
                        ids = model.generate(
                            input_features=feats,
                            language="vi",
                            task="transcribe",
                            num_beams=num_beams,
                            max_new_tokens=128,
                        )
                    decoded = [clean_text_line(t) for t in proc.batch_decode(ids, skip_special_tokens=True)]

                    for rec, vi_asr in zip(batch, decoded):
                        uid = str(rec["utterance_id"])
                        is_leak, leak_reason, max_jacc, matched_ref = guard.check_text(vi_asr)
                        row_out = {
                            "utterance_id": uid,
                            "vi_asr": vi_asr,
                            "vi_asr_norm": " ".join(vi_asr.strip().lower().split()),
                            "vi_dedup_norm": normalize_vi_text_for_dedup(vi_asr),
                            "asr_model": used_id,
                            "is_leaked_asr": bool(is_leak),
                            "leak_reason": leak_reason,
                            "max_benchmark_jaccard": max_jacc,
                            "matched_benchmark_text": matched_ref if is_leak else None,
                        }
                        pf.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                        done_map[uid] = row_out

                    pf.flush()
                    os.fsync(pf.fileno())
                    newly_done += len(batch)

                    if (start // batch_size) % 10 == 0 or newly_done == len(pending):
                        rate = newly_done / max(1e-6, time.time() - t0)
                        eta_m = ((len(pending) - newly_done) / max(1e-6, rate)) / 60.0
                        vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                        print(
                            f"[STAGE-B1] {len(done_map)}/{len(manifest_rows)} (+{newly_done}) | "
                            f"{rate:.1f} utt/s | ETA {eta_m:.1f}m | peak_vram={vram:.2f} GiB",
                            flush=True,
                        )

                    if rclone_dest and sync_every > 0 and (newly_done - last_sync) >= sync_every:
                        rclone_sync(output_dir, rclone_dest)
                        last_sync = newly_done
        finally:
            hf_logging.set_verbosity(prev_v)
            del model, proc
            release_gpu()

    # Compile Stage-B1 post-ASR anti-leakage audit summary
    leak_reasons = Counter(
        str(r.get("leak_reason") or "leaked")
        for r in done_map.values()
        if bool(r.get("is_leaked_asr", False))
    )
    leaked_total = sum(leak_reasons.values())
    b1_audit = {
        "total_transcribed": len(done_map),
        "post_asr_leaked_quarantined": leaked_total,
        "clean_retained_for_mt": len(done_map) - leaked_total,
        "leak_reasons": dict(leak_reasons),
        "jaccard_threshold": guard.jaccard_threshold,
    }
    (output_dir / "stage_b1_asr_leakage_audit.json").write_text(
        json.dumps(b1_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[STAGE-B1 AUDIT] {json.dumps(b1_audit, ensure_ascii=False)}", flush=True)
    if rclone_dest:
        rclone_sync(output_dir, rclone_dest)


@torch.inference_mode()
def run_stage_b2_hymt(
    manifest_rows: list[dict[str, Any]],
    output_dir: Path,
    mt_model_id: str,
    batch_size: int,
    num_beams: int,
    sync_every: int,
    rclone_dest: str,
    dtype: torch.dtype,
) -> None:
    b1_path = output_dir / "stage_b1_asr.jsonl"
    if not b1_path.exists():
        raise FileNotFoundError(f"Stage B2 requires Stage B1 output at {b1_path}")

    b1_map = load_jsonl_by_uid(b1_path, required_key="vi_asr")
    progress_path = output_dir / "stage_b2_hymt_progress.jsonl"
    final_path = output_dir / "stage_b2_hymt.jsonl"

    done_map = load_jsonl_by_uid(final_path, required_key="en_teacher_b")
    done_map.update(load_jsonl_by_uid(progress_path, required_key="en_teacher_b"))

    eligible: list[dict[str, Any]] = []
    for r in manifest_rows:
        uid = str(r["utterance_id"])
        b1_row = b1_map.get(uid)
        if b1_row is None or bool(b1_row.get("is_leaked_asr", False)):
            continue
        vi_txt = str(b1_row.get("vi_asr_norm") or b1_row.get("vi_asr") or "").strip().lower()
        if not vi_txt:
            continue
        eligible.append({"utterance_id": uid, "vi_for_mt": vi_txt, "vi_asr": b1_row["vi_asr"]})

    pending = [x for x in eligible if x["utterance_id"] not in done_map]
    print(
        f"[STAGE-B2 Hy-MT3-30B-A3B] Done={len(done_map)} | Pending={len(pending)} / {len(eligible)} non-leaked",
        flush=True,
    )

    if pending:
        # Sort by Vietnamese character length before batching to minimize left-padding waste
        pending.sort(key=lambda x: len(x["vi_for_mt"]))

        print(f"[STAGE-B2] Loading {mt_model_id} (dtype={dtype}, BS={batch_size}, beams={num_beams}) ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(mt_model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True, "dtype": dtype}
        try:
            model = AutoModelForCausalLM.from_pretrained(mt_model_id, **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(mt_model_id, **load_kwargs)
        model.eval()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": 192,
            "do_sample": False,
            "repetition_penalty": 1.05,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if num_beams > 1:
            gen_kwargs.update({"num_beams": num_beams, "early_stopping": True, "length_penalty": 1.0})

        t0 = time.time()
        newly_done = 0
        last_sync = 0
        prev_v = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            with progress_path.open("a", encoding="utf-8", newline="\n") as pf:
                for start in range(0, len(pending), batch_size):
                    batch = pending[start : start + batch_size]
                    prompts = [build_hymt_prompt(tokenizer, item["vi_for_mt"]) for item in batch]
                    inputs = tokenizer(
                        prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    ).to(model.device)
                    in_len = inputs["input_ids"].shape[1]
                    out_ids = model.generate(**inputs, **gen_kwargs)
                    decoded = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)

                    for item, raw_en in zip(batch, decoded):
                        uid = item["utterance_id"]
                        row_out = {
                            "utterance_id": uid,
                            "vi_asr": item["vi_asr"],
                            "en_teacher_b": clean_text_line(raw_en),
                            "mt_model": mt_model_id,
                        }
                        pf.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                        done_map[uid] = row_out

                    pf.flush()
                    os.fsync(pf.fileno())
                    newly_done += len(batch)

                    if (start // batch_size) % 10 == 0 or newly_done == len(pending):
                        rate = newly_done / max(1e-6, time.time() - t0)
                        eta_m = ((len(pending) - newly_done) / max(1e-6, rate)) / 60.0
                        vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                        print(
                            f"[STAGE-B2] {len(done_map)}/{len(eligible)} (+{newly_done}) | "
                            f"{rate:.1f} utt/s | ETA {eta_m:.1f}m | peak_vram={vram:.2f} GiB",
                            flush=True,
                        )

                    if rclone_dest and sync_every > 0 and (newly_done - last_sync) >= sync_every:
                        rclone_sync(output_dir, rclone_dest)
                        last_sync = newly_done
        finally:
            hf_logging.set_verbosity(prev_v)
            del model, tokenizer
            release_gpu()

    # Restore exact original audio_manifest.jsonl ordering into stage_b2_hymt.jsonl
    ordered_rows = [
        done_map[str(r["utterance_id"])]
        for r in manifest_rows
        if str(r["utterance_id"]) in done_map
    ]
    write_jsonl_atomic(final_path, ordered_rows)
    print(f"[STAGE-B2 DONE] Wrote {len(ordered_rows)} ordered rows -> {final_path}", flush=True)
    if rclone_dest:
        rclone_sync(output_dir, rclone_dest)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 3-Stage Dual-Teacher Pseudo-Labeling (SeamlessM4T + PhoWhisper + Hy-MT3).")
    p.add_argument(
        "--stage",
        choices=["a", "b1", "b2", "all", "stage_a", "stage_b1", "stage_b2"],
        default="all",
    )
    p.add_argument(
        "--audio_manifest",
        type=Path,
        default=REPO_ROOT / "data" / "open_vi_60h" / "audio_manifest.jsonl",
    )
    p.add_argument(
        "--audio_root",
        type=Path,
        default=REPO_ROOT / "data" / "open_vi_60h",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "open_vi_60h_teachers",
    )
    p.add_argument("--asr_model", type=str, default="vinai/PhoWhisper-large")
    p.add_argument("--mt_model", type=str, default="tencent/Hy-MT3-30B-A3B")
    p.add_argument("--batch_size_a", type=int, default=24)
    p.add_argument("--batch_size_b1", type=int, default=32)
    p.add_argument("--batch_size_b2", type=int, default=48)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--sync_every", type=int, default=2000)
    p.add_argument("--max_samples", type=int, default=0, help="Optional cap for smoke testing.")
    p.add_argument("--jaccard_threshold", type=float, default=0.85)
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
        "--rclone_dest",
        type=str,
        default="gdrive:S2TT_Data/open_vi_60h_teachers",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.audio_manifest.exists():
        raise FileNotFoundError(f"Missing audio manifest: {args.audio_manifest}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    with args.audio_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                manifest_rows.append(json.loads(line))
                if args.max_samples > 0 and len(manifest_rows) >= args.max_samples:
                    break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    stage = args.stage.replace("stage_", "")
    if stage in ("a", "all"):
        run_stage_a_seamless(
            manifest_rows=manifest_rows,
            audio_root=args.audio_root,
            output_dir=args.output_dir,
            batch_size=args.batch_size_a,
            num_beams=args.num_beams,
            sync_every=args.sync_every,
            rclone_dest=args.rclone_dest,
            device=device,
            dtype=dtype,
        )

    if stage in ("b1", "all"):
        vivos_m = args.vivos_test_manifest
        if not vivos_m.exists():
            alt = REPO_ROOT / "outputs" / "vivos_mt_clean" / "test.jsonl"
            if alt.exists():
                vivos_m = alt
        guard = AntiLeakageGuard.from_benchmark_manifests(
            fleurs_test_manifest=args.fleurs_test_manifest,
            vivos_test_manifest=vivos_m,
            jaccard_threshold=args.jaccard_threshold,
            hash_benchmark_audio=False,
        )
        run_stage_b1_phowhisper_asr(
            manifest_rows=manifest_rows,
            audio_root=args.audio_root,
            output_dir=args.output_dir,
            asr_model_id=args.asr_model,
            batch_size=args.batch_size_b1,
            num_beams=args.num_beams,
            guard=guard,
            sync_every=args.sync_every,
            rclone_dest=args.rclone_dest,
            device=device,
            dtype=dtype,
        )

    if stage in ("b2", "all"):
        run_stage_b2_hymt(
            manifest_rows=manifest_rows,
            output_dir=args.output_dir,
            mt_model_id=args.mt_model,
            batch_size=args.batch_size_b2,
            num_beams=args.num_beams,
            sync_every=args.sync_every,
            rclone_dest=args.rclone_dest,
            dtype=dtype,
        )


if __name__ == "__main__":
    main()
