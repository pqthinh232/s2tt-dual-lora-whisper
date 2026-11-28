#!/usr/bin/env python3
"""
Prepare VIVOS Vietnamese-to-English S2TT dataset using Tencent Hy-MT3 (7B or 30B-A3B).

Features:
- Loads VIVOS directly from HuggingFace Hub Parquet mirrors (no Zenodo 403 issues!),
  or reuses local extracted vivos/ (or vivos.tar.gz) if already present in --data_dir.
- Materializes clean standard WAV layout under <data_dir>/vivos/ so downstream Whisper
  training has fast local audio access with verified durations.
- Creates a deterministic speaker-disjoint val split from train speakers (zero leakage).
- Translates Vietnamese transcripts -> English in length-sorted batches in full BF16
  with Beam Search (default num_beams=4) for maximum silver translation quality.
- Saves progress incrementally to JSONL after every batch for exact resume after disconnect.
- Optionally syncs progress to Google Drive via rclone every N utterances.
- Includes --smoke_samples mode to verify GPU, output quality, and resume before full run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "tencent/Hy-MT3-7B"
HF_VIVOS_CANDIDATES: list[tuple[str, str | None]] = [
    ("HaniAI/vivos-vi-asr", None),
    ("Martha-987/vivos", None),
    ("AILAB-VNUHCM/vivos", "refs/convert/parquet"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build VIVOS Vi->En S2TT manifests using Tencent Hy-MT3."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Directory to store/read VIVOS audio & metadata (e.g. /home/marimo/.../data/vivos_raw).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory to save progress JSONL and final train/val/test manifests.",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default="",
        help="Optional specific HuggingFace VIVOS dataset repo ID (default: auto-try verified Parquet mirrors).",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="HuggingFace MT model ID (e.g. tencent/Hy-MT3-7B or flagship tencent/Hy-MT3-30B-A3B).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for MT generation (default: 32; 96GB GPU supports 32-64 even with beam search).",
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Beam search width for higher-quality translation when --do_sample is off (default: 4).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Max new tokens per translated utterance (default: 256).",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        choices=["auto", "none", "4bit", "8bit"],
        default="none",
        help="Quantization mode (default: none = full native BF16 for maximum translation quality).",
    )
    parser.add_argument(
        "--val_speakers",
        type=int,
        default=4,
        help="Number of train speakers held out for speaker-disjoint validation split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for speaker-disjoint split and generation.",
    )
    parser.add_argument(
        "--do_sample",
        action="store_true",
        help="Enable sampling (temperature=0.7, top_p=0.6, top_k=20). Default is deterministic beam search.",
    )
    parser.add_argument(
        "--keep_uppercase",
        action="store_true",
        help="Keep raw ALL-CAPS VIVOS transcript instead of lowercasing before translation.",
    )
    parser.add_argument(
        "--smoke_samples",
        type=int,
        default=0,
        help="If > 0, translate only N samples (half train, half test) to verify quality & resume.",
    )
    parser.add_argument(
        "--rclone_dest",
        type=str,
        default="",
        help="Optional rclone remote destination (e.g. gdrive:S2TT_Data/vivos_hy_mt3_30b) for periodic backup.",
    )
    parser.add_argument(
        "--sync_every",
        type=int,
        default=1000,
        help="Sync progress JSONL to --rclone_dest every N newly translated utterances.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_text_field(row: dict[str, Any]) -> str:
    for key in ("sentence", "text", "transcript", "transcription"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raise KeyError(f"Could not find transcript column in row keys: {list(row.keys())}")


def _extract_utt_and_speaker(
    row: dict[str, Any], orig_split: str, idx: int
) -> tuple[str, str]:
    audio_obj = row.get("audio")
    raw_path = ""
    if isinstance(audio_obj, dict) and audio_obj.get("path"):
        raw_path = str(audio_obj["path"])
    elif row.get("path"):
        raw_path = str(row["path"])

    stem = Path(raw_path).stem if raw_path else ""
    stem = re.sub(r"[^A-Za-z0-9_\-]", "", stem)
    utt_id = stem if stem else f"VIVOS_{orig_split.upper()}_{idx:05d}"

    spk = row.get("speaker_id")
    if isinstance(spk, str) and spk.strip():
        speaker_id = spk.strip()
    elif "_" in utt_id:
        speaker_id = utt_id.split("_")[0]
    else:
        speaker_id = f"SPK_{orig_split.upper()}"
    return utt_id, speaker_id


def materialize_vivos_from_hf(data_dir: Path, hf_dataset_override: str = "") -> tuple[Path, str]:
    """Download VIVOS from HuggingFace Hub Parquet mirrors and write standard vivos/ layout."""
    vivos_root = data_dir / "vivos"
    candidates = (
        [(hf_dataset_override, None)] if hf_dataset_override else HF_VIVOS_CANDIDATES
    )

    ds_dict = None
    used_source = ""
    last_err: Exception | None = None
    for repo_id, revision in candidates:
        try:
            rev_label = f" (revision={revision})" if revision else ""
            print(f"[DATA] Loading VIVOS from HuggingFace Hub: {repo_id}{rev_label}", flush=True)
            ds_dict = load_dataset(repo_id, revision=revision)
            if "train" in ds_dict and "test" in ds_dict:
                used_source = f"hf://{repo_id}" + (f"@{revision}" if revision else "")
                break
            raise ValueError(f"Missing train/test splits in {repo_id}: {list(ds_dict.keys())}")
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Could not load {repo_id}: {exc}", flush=True)
            ds_dict = None

    if ds_dict is None:
        raise RuntimeError(f"All HuggingFace VIVOS sources failed. Last error: {last_err}")

    print(
        f"[DATA] Loaded {used_source} | train={len(ds_dict['train'])}, test={len(ds_dict['test'])}",
        flush=True,
    )
    print(f"[DATA] Writing clean WAV files & prompts.txt into {vivos_root} ...", flush=True)
    t0 = time.time()

    for split_name in ("train", "test"):
        split_ds = ds_dict[split_name]
        if "audio" in split_ds.column_names:
            split_ds = split_ds.cast_column("audio", Audio(decode=False))

        split_dir = vivos_root / split_name
        waves_dir = split_dir / "waves"
        waves_dir.mkdir(parents=True, exist_ok=True)
        prompts_lines: list[str] = []
        seen_utts: set[str] = set()

        for idx, row in enumerate(split_ds):
            vi_raw = _extract_text_field(row)
            utt_id, speaker_id = _extract_utt_and_speaker(row, split_name, idx)
            if utt_id in seen_utts:
                utt_id = f"{utt_id}_{idx:05d}"
            seen_utts.add(utt_id)

            spk_dir = waves_dir / speaker_id
            spk_dir.mkdir(parents=True, exist_ok=True)
            wav_path = spk_dir / f"{utt_id}.wav"

            if not wav_path.exists():
                audio_obj = row["audio"]
                audio_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
                if audio_bytes is not None:
                    # Verify valid WAV or re-encode to PCM WAV if needed
                    try:
                        sf.info(io.BytesIO(audio_bytes))
                        wav_path.write_bytes(audio_bytes)
                    except Exception:
                        arr, sr = sf.read(io.BytesIO(audio_bytes))
                        sf.write(str(wav_path), arr, sr, subtype="PCM_16")
                elif isinstance(audio_obj, dict) and audio_obj.get("path") and Path(audio_obj["path"]).exists():
                    shutil.copy2(audio_obj["path"], wav_path)
                else:
                    raise RuntimeError(f"Audio bytes/path missing for {split_name}[{idx}] ({utt_id})")

            prompts_lines.append(f"{utt_id} {vi_raw}")

        prompts_file = split_dir / "prompts.txt"
        prompts_file.write_text("\n".join(prompts_lines) + "\n", encoding="utf-8")
        print(
            f"[DATA] Materialized {split_name}: {len(prompts_lines)} utterances",
            flush=True,
        )

    print(f"[DATA] Local VIVOS ready in {time.time() - t0:.1f}s -> {vivos_root}", flush=True)
    return vivos_root, used_source


def ensure_vivos_ready(data_dir: Path, hf_dataset_override: str = "") -> tuple[Path, str]:
    """Ensure VIVOS exists under data_dir/vivos, using local files if present else HF Hub."""
    data_dir.mkdir(parents=True, exist_ok=True)
    vivos_root = data_dir / "vivos"
    train_prompts = vivos_root / "train" / "prompts.txt"
    test_prompts = vivos_root / "test" / "prompts.txt"

    if train_prompts.exists() and test_prompts.exists():
        print(f"[DATA] Found extracted VIVOS at: {vivos_root}", flush=True)
        return vivos_root, f"local://{vivos_root}"

    archive_path = data_dir / "vivos.tar.gz"
    if archive_path.exists():
        print(f"[DATA] Extracting local archive {archive_path} ...", flush=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=data_dir)
        if train_prompts.exists() and test_prompts.exists():
            print(f"[DATA] Extraction verified at: {vivos_root}", flush=True)
            return vivos_root, f"archive://{archive_path}"

    return materialize_vivos_from_hf(data_dir, hf_dataset_override=hf_dataset_override)


def load_vivos_records(
    vivos_root: Path, val_speakers: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Parse VIVOS train & test splits and assign speaker-disjoint train/val/test."""
    raw_train: list[dict[str, Any]] = []
    raw_test: list[dict[str, Any]] = []

    for orig_split, bucket in [("train", raw_train), ("test", raw_test)]:
        prompts_file = vivos_root / orig_split / "prompts.txt"
        waves_dir = vivos_root / orig_split / "waves"
        with prompts_file.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    print(
                        f"[WARN] Skipping malformed line {line_no} in {prompts_file}: {line!r}",
                        flush=True,
                    )
                    continue
                utt_id, vi_raw = parts
                speaker_id = utt_id.split("_")[0] if "_" in utt_id else f"SPK_{orig_split.upper()}"
                wav_path = waves_dir / speaker_id / f"{utt_id}.wav"
                if not wav_path.exists():
                    # Fallback lookup if speaker dir name differed
                    matches = list(waves_dir.glob(f"*/{utt_id}.wav"))
                    if not matches:
                        raise FileNotFoundError(f"Missing audio file: {wav_path}")
                    wav_path = matches[0]
                    speaker_id = wav_path.parent.name
                info = sf.info(str(wav_path))
                bucket.append(
                    {
                        "utt_id": utt_id,
                        "speaker_id": speaker_id,
                        "orig_split": orig_split,
                        "audio_relpath": str(wav_path.relative_to(vivos_root)).replace("\\", "/"),
                        "sample_rate": int(info.samplerate),
                        "duration_sec": round(float(info.duration), 3),
                        "vi_raw": vi_raw.strip(),
                        "vi_norm": vi_raw.strip().lower(),
                    }
                )

    train_speakers_all = sorted({r["speaker_id"] for r in raw_train})
    test_speakers_all = sorted({r["speaker_id"] for r in raw_test})

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    if len(train_speakers_all) > val_speakers:
        shuffled_speakers = list(train_speakers_all)
        rng.shuffle(shuffled_speakers)
        val_speaker_set = set(shuffled_speakers[:val_speakers])
        final_train_speakers = sorted(s for s in train_speakers_all if s not in val_speaker_set)
        final_val_speakers = sorted(val_speaker_set)
        for r in raw_train:
            r["split"] = "val" if r["speaker_id"] in val_speaker_set else "train"
            records.append(r)
    else:
        print(
            f"[WARN] Only {len(train_speakers_all)} speaker IDs found in train; falling back to 8% utterance val split.",
            flush=True,
        )
        indices = list(range(len(raw_train)))
        rng.shuffle(indices)
        val_idx_set = set(indices[: max(1, int(0.08 * len(raw_train)))])
        for idx, r in enumerate(raw_train):
            r["split"] = "val" if idx in val_idx_set else "train"
            records.append(r)
        final_train_speakers = train_speakers_all
        final_val_speakers = train_speakers_all

    for r in raw_test:
        r["split"] = "test"
        records.append(r)

    split_speakers = {
        "train": final_train_speakers,
        "val": final_val_speakers,
        "test": test_speakers_all,
    }
    return records, split_speakers


def load_existing_translations(progress_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not progress_path.exists():
        return done
    with progress_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                utt_id = obj.get("utt_id")
                en_text = obj.get("en", "")
                if utt_id and isinstance(en_text, str) and en_text.strip():
                    done[utt_id] = obj
            except json.JSONDecodeError:
                print(
                    f"[WARN] Ignoring truncated JSON line {line_no} in {progress_path}",
                    flush=True,
                )
    return done


def resolve_quantization(quant_arg: str) -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run Tencent Hy-MT3 translation.")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU] Detected {gpu_name} ({vram_gb:.1f} GiB VRAM)", flush=True)

    if quant_arg != "auto":
        return quant_arg
    if vram_gb >= 20.0:
        print("[GPU] Auto quantization -> none (full native BF16/FP16)", flush=True)
        return "none"
    print("[GPU] Auto quantization -> 4bit (VRAM < 20 GiB; using NF4 via bitsandbytes)", flush=True)
    return "4bit"


def load_mt_model(model_id: str, quantization: str):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(
        f"[MODEL] Loading tokenizer & model: {model_id} (dtype={compute_dtype}, quant={quantization})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
    }

    if quantization == "4bit":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["dtype"] = compute_dtype

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        if "dtype" in load_kwargs:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return tokenizer, model


def build_prompt_text(tokenizer, src_vi: str) -> str:
    """Build official Hy-MT3 prompt for non-Chinese -> English translation."""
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


def clean_translation(text: str) -> str:
    cleaned = text.strip()
    cleaned = " ".join(line.strip() for line in cleaned.splitlines() if line.strip())
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def rclone_sync(local_dir: Path, rclone_dest: str) -> None:
    if not rclone_dest:
        return
    rclone_bin = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
    if not Path(rclone_bin).exists() and shutil.which("rclone") is None:
        print("[WARN] rclone binary not found; skipping remote sync.", flush=True)
        return
    cmd = [
        rclone_bin,
        "copy",
        str(local_dir),
        rclone_dest,
        "--exclude",
        "*.tmp",
        "--transfers=4",
    ]
    print(f"[SYNC] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[SYNC] BACKUP_COMPLETE -> {rclone_dest}", flush=True)
    else:
        print(f"[WARN] rclone sync failed (rc={res.returncode}): {res.stderr.strip()}", flush=True)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vivos_root, data_source = ensure_vivos_ready(
        args.data_dir, hf_dataset_override=args.hf_dataset
    )
    all_records, split_speakers = load_vivos_records(
        vivos_root, val_speakers=args.val_speakers, seed=args.seed
    )

    counts_by_split = {
        s: sum(1 for r in all_records if r["split"] == s) for s in ["train", "val", "test"]
    }
    print(
        f"[DATA] Loaded {len(all_records)} utterances ({data_source}) | "
        f"train={counts_by_split['train']} ({len(split_speakers['train'])} spk), "
        f"val={counts_by_split['val']} ({len(split_speakers['val'])} spk), "
        f"test={counts_by_split['test']} ({len(split_speakers['test'])} spk)",
        flush=True,
    )

    if args.smoke_samples > 0:
        half = max(1, args.smoke_samples // 2)
        train_sub = [r for r in all_records if r["split"] == "train"][:half]
        test_sub = [r for r in all_records if r["split"] == "test"][
            : args.smoke_samples - len(train_sub)
        ]
        target_records = train_sub + test_sub
        progress_path = args.output_dir / "vivos_mt_smoke_progress.jsonl"
        print(f"[SMOKE] Running smoke translation on {len(target_records)} samples.", flush=True)
    else:
        target_records = all_records
        progress_path = args.output_dir / "vivos_mt_progress.jsonl"

    done_map = load_existing_translations(progress_path)
    pending = [r for r in target_records if r["utt_id"] not in done_map]
    print(
        f"[RESUME] Already translated: {len(done_map)} | Remaining: {len(pending)} / {len(target_records)}",
        flush=True,
    )

    if pending:
        quant = resolve_quantization(args.quantization)
        tokenizer, model = load_mt_model(args.model_id, quant)

        pending.sort(key=lambda r: len(r["vi_norm"]))

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": 1.05,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if args.do_sample:
            gen_kwargs.update(
                {"do_sample": True, "temperature": 0.7, "top_p": 0.6, "top_k": 20}
            )
        else:
            gen_kwargs["do_sample"] = False
            if args.num_beams > 1:
                gen_kwargs.update(
                    {
                        "num_beams": args.num_beams,
                        "early_stopping": True,
                        "length_penalty": 1.0,
                    }
                )

        t0 = time.time()
        newly_done = 0
        last_sync_count = 0

        with progress_path.open("a", encoding="utf-8", newline="\n") as pf:
            for start_idx in range(0, len(pending), args.batch_size):
                batch = pending[start_idx : start_idx + args.batch_size]
                prompts = [
                    build_prompt_text(
                        tokenizer, r["vi_raw"] if args.keep_uppercase else r["vi_norm"]
                    )
                    for r in batch
                ]

                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                ).to(model.device)

                input_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    outputs = model.generate(**inputs, **gen_kwargs)

                gen_tokens = outputs[:, input_len:]
                decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

                for rec, raw_en in zip(batch, decoded):
                    en_clean = clean_translation(raw_en)
                    out_row = {
                        **rec,
                        "en": en_clean,
                        "mt_model": args.model_id,
                    }
                    pf.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    done_map[rec["utt_id"]] = out_row

                pf.flush()
                os.fsync(pf.fileno())
                newly_done += len(batch)

                elapsed = time.time() - t0
                rate = newly_done / max(elapsed, 1e-6)
                rem = len(pending) - newly_done
                eta_min = (rem / max(rate, 1e-6)) / 60.0
                vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

                if (
                    args.smoke_samples > 0
                    or newly_done == len(pending)
                    or (start_idx // args.batch_size) % 10 == 0
                ):
                    print(
                        f"[PROGRESS] {len(done_map)}/{len(target_records)} "
                        f"(+{newly_done} new) | {rate:.2f} utt/s | "
                        f"ETA {eta_min:.1f} min | peak_vram={vram_gb:.2f} GiB",
                        flush=True,
                    )

                if (
                    args.rclone_dest
                    and args.sync_every > 0
                    and (newly_done - last_sync_count) >= args.sync_every
                ):
                    rclone_sync(args.output_dir, args.rclone_dest)
                    last_sync_count = newly_done

        del model
        torch.cuda.empty_cache()

    if args.smoke_samples > 0:
        print("\n=== SMOKE TEST SAMPLES ===", flush=True)
        for r in target_records[:8]:
            item = done_map[r["utt_id"]]
            print(f"[{item['split']}] {item['utt_id']} ({item['duration_sec']}s)", flush=True)
            print(f"  VI_RAW : {item['vi_raw']}", flush=True)
            print(f"  VI_NORM: {item['vi_norm']}", flush=True)
            print(f"  EN_MT  : {item['en']}", flush=True)
        print("VIVOS_MT_SMOKE_PASS", flush=True)
        return

    missing = [r["utt_id"] for r in target_records if r["utt_id"] not in done_map]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} translations (first 5: {missing[:5]})")

    final_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    empty_count = 0
    for r in target_records:
        item = done_map[r["utt_id"]]
        if not item.get("en", "").strip():
            empty_count += 1
        final_by_split[item["split"]].append(item)

    for split_name, rows in final_by_split.items():
        rows.sort(key=lambda x: x["utt_id"])
        write_jsonl_atomic(args.output_dir / f"{split_name}.jsonl", rows)

    metadata = {
        "dataset": "VIVOS-ViEn-MT",
        "data_source": data_source,
        "mt_model": args.model_id,
        "quantization": args.quantization,
        "num_beams": 1 if args.do_sample else args.num_beams,
        "do_sample": args.do_sample,
        "keep_uppercase": args.keep_uppercase,
        "seed": args.seed,
        "val_speakers_count": args.val_speakers,
        "split_counts": {k: len(v) for k, v in final_by_split.items()},
        "split_speakers": split_speakers,
        "empty_translations": empty_count,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = args.output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ready_path = args.output_dir / "READY.json"
    ready_path.write_text(
        json.dumps({"status": "ready", "total": len(target_records), "empty": empty_count}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    print(
        f"[DONE] Saved manifests to {args.output_dir} | counts={metadata['split_counts']} | empty={empty_count}",
        flush=True,
    )
    if args.rclone_dest:
        rclone_sync(args.output_dir, args.rclone_dest)


if __name__ == "__main__":
    main()
