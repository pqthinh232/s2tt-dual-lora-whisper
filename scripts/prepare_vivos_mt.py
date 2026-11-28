#!/usr/bin/env python3
"""
Prepare VIVOS Vietnamese-to-English S2TT dataset using tencent/Hy-MT3-7B.

Features:
- Downloads official VIVOS archive (vivos.tar.gz) from Zenodo if missing.
- Parses train (11,660 utts) & test (760 utts) prompts + validates wav paths & durations.
- Creates a deterministic speaker-disjoint val split from train speakers.
- Translates Vietnamese transcripts -> English in length-sorted batches using tencent/Hy-MT3-7B.
- Supports automatic VRAM-aware loading (bf16 on >=20GB GPU, 4-bit NF4 on <20GB GPU).
- Saves progress incrementally to JSONL after every batch for exact resume after disconnect.
- Optionally syncs progress to Google Drive via rclone every N utterances.
- Includes a --smoke_samples mode to verify GPU, output quality, and resume before full run.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

VIVOS_ZENODO_URLS = [
    "https://zenodo.org/records/7068130/files/vivos.tar.gz?download=1",
    "https://zenodo.org/record/7068130/files/vivos.tar.gz?download=1",
]
DEFAULT_MODEL_ID = "tencent/Hy-MT3-7B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build VIVOS Vi->En S2TT manifests using tencent/Hy-MT3-7B."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Directory to download/extract raw VIVOS data (e.g. /home/marimo/.../data/vivos_raw).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory to save progress JSONL and final train/val/test manifests.",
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
        help="Enable sampling (temperature=0.7, top_p=0.6, top_k=20). Default is deterministic greedy.",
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
        help="Optional rclone remote destination (e.g. gdrive:S2TT_Data/vivos_mt) for periodic backup.",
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


def ensure_vivos_extracted(data_dir: Path) -> Path:
    """Download and extract vivos.tar.gz from Zenodo if not already present."""
    data_dir.mkdir(parents=True, exist_ok=True)
    vivos_root = data_dir / "vivos"
    train_prompts = vivos_root / "train" / "prompts.txt"
    test_prompts = vivos_root / "test" / "prompts.txt"

    if train_prompts.exists() and test_prompts.exists():
        print(f"[DATA] Found extracted VIVOS at: {vivos_root}", flush=True)
        return vivos_root

    archive_path = data_dir / "vivos.tar.gz"
    if not archive_path.exists():
        tmp_archive = data_dir / "vivos.tar.gz.tmp"
        last_err: Exception | None = None
        for url in VIVOS_ZENODO_URLS:
            try:
                print(f"[DATA] Downloading VIVOS from Zenodo: {url}", flush=True)
                start = time.time()
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, tmp_archive.open("wb") as out_f:
                    total_size = int(resp.headers.get("Content-Length", "0") or 0)
                    downloaded = 0
                    chunk_size = 1024 * 1024
                    chunk_idx = 0
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        chunk_idx += 1
                        if total_size > 0 and chunk_idx % 50 == 0:
                            pct = min(100.0, downloaded * 100.0 / total_size)
                            print(
                                f"[DATA] Download progress: {pct:5.1f}% "
                                f"({downloaded / (1024 * 1024):.1f}/{total_size / (1024 * 1024):.1f} MB)",
                                flush=True,
                            )
                tmp_archive.replace(archive_path)
                print(
                    f"[DATA] Download complete in {time.time() - start:.1f}s -> {archive_path}",
                    flush=True,
                )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"[WARN] Failed downloading from {url}: {exc}", flush=True)
                if tmp_archive.exists():
                    tmp_archive.unlink()
        if last_err is not None:
            raise last_err

    print(f"[DATA] Extracting {archive_path} ...", flush=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_dir)

    if not (train_prompts.exists() and test_prompts.exists()):
        raise FileNotFoundError(
            f"Expected VIVOS prompts.txt under {vivos_root}/train and {vivos_root}/test after extraction."
        )
    print(f"[DATA] Extraction verified at: {vivos_root}", flush=True)
    return vivos_root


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
                speaker_id = utt_id.split("_")[0]
                wav_path = waves_dir / speaker_id / f"{utt_id}.wav"
                if not wav_path.exists():
                    raise FileNotFoundError(f"Missing audio file: {wav_path}")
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
    shuffled_speakers = list(train_speakers_all)
    rng.shuffle(shuffled_speakers)
    val_speaker_set = set(shuffled_speakers[:val_speakers])
    final_train_speakers = sorted(s for s in train_speakers_all if s not in val_speaker_set)
    final_val_speakers = sorted(val_speaker_set)

    records: list[dict[str, Any]] = []
    for r in raw_train:
        r["split"] = "val" if r["speaker_id"] in val_speaker_set else "train"
        records.append(r)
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
        raise RuntimeError("CUDA GPU is required to run tencent/Hy-MT3-7B translation.")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[GPU] Detected {gpu_name} ({vram_gb:.1f} GiB VRAM)", flush=True)

    if quant_arg != "auto":
        return quant_arg
    if vram_gb >= 20.0:
        print("[GPU] Auto quantization -> none (bf16/fp16 fits comfortably)", flush=True)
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
    print(f"[MODEL] Loading tokenizer & model: {model_id} (dtype={compute_dtype}, quant={quantization})", flush=True)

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
    # Keep single-line clean translation; strip wrapping quotes if model added them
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
    vivos_root = ensure_vivos_extracted(args.data_dir)
    all_records, split_speakers = load_vivos_records(
        vivos_root, val_speakers=args.val_speakers, seed=args.seed
    )

    counts_by_split = {
        s: sum(1 for r in all_records if r["split"] == s) for s in ["train", "val", "test"]
    }
    print(
        f"[DATA] Loaded {len(all_records)} utterances | "
        f"train={counts_by_split['train']} ({len(split_speakers['train'])} spk), "
        f"val={counts_by_split['val']} ({len(split_speakers['val'])} spk), "
        f"test={counts_by_split['test']} ({len(split_speakers['test'])} spk)",
        flush=True,
    )

    if args.smoke_samples > 0:
        half = max(1, args.smoke_samples // 2)
        train_sub = [r for r in all_records if r["split"] == "train"][:half]
        test_sub = [r for r in all_records if r["split"] == "test"][: args.smoke_samples - len(train_sub)]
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

        # Sort pending by Vietnamese text length to minimize padding overhead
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

    # Assemble deterministic final manifests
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
        "source_url": VIVOS_ZENODO_URLS[0],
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

    # Write READY marker last for safe Drive restore verification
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
