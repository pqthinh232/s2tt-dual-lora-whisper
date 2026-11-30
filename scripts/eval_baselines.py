#!/usr/bin/env python3
"""Evaluate reference baselines on FLEURS (vi_vn -> en_us) and VIVOS-test:
  1. zero_shot_whisper: openai/whisper-large-v3
  2. seamless_m4t: facebook/seamless-m4t-v2-large
  3. cascaded: vinai/PhoWhisper-large (ASR) + facebook/nllb-200-distilled-600M (MT)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoProcessor,
    AutoTokenizer,
    SeamlessM4Tv2ForSpeechToText,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.utils import logging as hf_logging

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.data.fleurs_dataset import FleursViEnDataset
from s2tt.data.vivos_dataset import load_manifest_jsonl
from s2tt.training.metrics import compute_s2tt_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-shot / external S2TT baselines.")
    parser.add_argument(
        "--baseline",
        choices=["zero_shot_whisper", "seamless_m4t", "cascaded"],
        required=True,
    )
    parser.add_argument("--benchmark", choices=["fleurs_test", "vivos_test"], default="fleurs_test")
    parser.add_argument("--vivos_manifest", type=Path, default=None)
    parser.add_argument("--vivos_audio_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--compute_comet", action="store_true")
    return parser.parse_args()


def load_raw_items(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.benchmark == "fleurs_test":
        ds = FleursViEnDataset(feature_extractor=None, split="test", max_samples=args.max_samples)
        items = []
        for row in ds.rows:
            arr = np.asarray(row["audio"]["array"], dtype=np.float32)
            sr = int(row["audio"]["sampling_rate"])
            if sr != 16000:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            items.append(
                {
                    "utt_id": row["utt_id"],
                    "audio": arr,
                    "vi_norm": row["vi_raw"].lower(),
                    "en": row["en"],
                    "is_seen_in_train": False,
                }
            )
        return items

    assert args.vivos_manifest and args.vivos_audio_root, "vivos_test requires --vivos_manifest and --vivos_audio_root"
    rows = load_manifest_jsonl(args.vivos_manifest, max_samples=args.max_samples)
    items = []
    for r in rows:
        arr, sr = sf.read(str(args.vivos_audio_root / r["audio_relpath"]), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
        items.append(
            {
                "utt_id": r["utt_id"],
                "audio": arr,
                "vi_norm": r["vi_norm"],
                "en": r["en"],
                "is_seen_in_train": bool(r.get("is_seen_in_train", False)),
            }
        )
    return items


@torch.inference_mode()
def run_zero_shot_whisper(items: list[dict[str, Any]], batch_size: int, device: torch.device, dtype: torch.dtype) -> list[str]:
    model_id = "openai/whisper-large-v3"
    proc = WhisperProcessor.from_pretrained(model_id)
    try:
        model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
    except TypeError:
        model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    preds: list[str] = []
    for i in range(0, len(items), batch_size):
        batch_audio = [x["audio"] for x in items[i : i + batch_size]]
        feats = proc.feature_extractor(batch_audio, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        ids = model.generate(input_features=feats, language="vi", task="translate", num_beams=4, max_new_tokens=128)
        preds.extend(t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True))
    return preds


@torch.inference_mode()
def run_seamless_m4t(items: list[dict[str, Any]], batch_size: int, device: torch.device, dtype: torch.dtype) -> list[str]:
    import shutil
    from huggingface_hub import hf_hub_download
    from transformers import SeamlessM4TFeatureExtractor, SeamlessM4TProcessor, SeamlessM4TTokenizer

    model_id = "facebook/seamless-m4t-v2-large"
    fe = SeamlessM4TFeatureExtractor.from_pretrained(model_id)

    # Work around transformers 5.x bug where basename "tokenizer.model" is misrouted to TikTokenConverter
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

    preds: list[str] = []
    for i in range(0, len(items), batch_size):
        batch_audio = [x["audio"] for x in items[i : i + batch_size]]
        inp = fe(batch_audio, sampling_rate=16000, return_tensors="pt").to(device)
        if "input_features" in inp:
            inp["input_features"] = inp["input_features"].to(dtype)
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            ids = model.generate(**inp, tgt_lang="eng", num_beams=4, max_new_tokens=128)
        if proc is not None:
            preds.extend(t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True))
        else:
            # Fairseq offset=1: 0=<pad>, 1=<unk>, 2=<s>, 3=</s>; spm valid piece IDs are [3..piece_size-1] -> shifted +1
            max_id = sp_fallback.get_piece_size()
            for seq in ids.tolist():
                sp_ids = [int(t) - 1 for t in seq if 4 <= int(t) <= max_id]
                preds.append(sp_fallback.decode(sp_ids).strip())
    return preds


@torch.inference_mode()
def run_cascaded(items: list[dict[str, Any]], batch_size: int, device: torch.device, dtype: torch.dtype) -> list[str]:
    # Stage 1: PhoWhisper-large ASR (Vietnamese)
    asr_id = "vinai/PhoWhisper-large"
    asr_proc = WhisperProcessor.from_pretrained(asr_id)
    try:
        asr_model = WhisperForConditionalGeneration.from_pretrained(asr_id, dtype=dtype).to(device).eval()
    except TypeError:
        asr_model = WhisperForConditionalGeneration.from_pretrained(asr_id, torch_dtype=dtype).to(device).eval()

    asr_hyps: list[str] = []
    for i in range(0, len(items), batch_size):
        batch_audio = [x["audio"] for x in items[i : i + batch_size]]
        feats = asr_proc.feature_extractor(batch_audio, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        ids = asr_model.generate(input_features=feats, language="vi", task="transcribe", num_beams=4, max_new_tokens=128)
        asr_hyps.extend(t.strip() for t in asr_proc.batch_decode(ids, skip_special_tokens=True))
    del asr_model
    torch.cuda.empty_cache()

    # Stage 2: NLLB-200 MT (vie_Latn -> eng_Latn)
    mt_id = "facebook/nllb-200-distilled-600M"
    mt_tok = AutoTokenizer.from_pretrained(mt_id, src_lang="vie_Latn")
    mt_model = AutoModelForSeq2SeqLM.from_pretrained(mt_id).to(device).eval()
    bos_id = mt_tok.convert_tokens_to_ids("eng_Latn")

    preds: list[str] = []
    for i in range(0, len(asr_hyps), batch_size):
        inp = mt_tok(asr_hyps[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        ids = mt_model.generate(**inp, forced_bos_token_id=bos_id, num_beams=4, max_new_tokens=128)
        preds.extend(t.strip() for t in mt_tok.batch_decode(ids, skip_special_tokens=True))
    return preds


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    items = load_raw_items(args)
    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        if args.baseline == "zero_shot_whisper":
            preds = run_zero_shot_whisper(items, args.batch_size, device, dtype)
        elif args.baseline == "seamless_m4t":
            preds = run_seamless_m4t(items, args.batch_size, device, dtype)
        else:
            preds = run_cascaded(items, args.batch_size, device, dtype)
    finally:
        hf_logging.set_verbosity(prev_verbosity)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    refs = [x["en"] for x in items]
    vis = [x["vi_norm"] for x in items]
    seen = [bool(x.get("is_seen_in_train", False)) for x in items]
    metrics = compute_s2tt_metrics(preds, refs, sources=vis, compute_comet=args.compute_comet)
    out: dict[str, Any] = {"baseline": args.baseline, "benchmark": args.benchmark, "metrics": metrics}
    unseen_idx = [i for i, s in enumerate(seen) if not s]
    if unseen_idx and len(unseen_idx) < len(items):
        out["unseen_metrics"] = compute_s2tt_metrics(
            [preds[i] for i in unseen_idx],
            [refs[i] for i in unseen_idx],
            sources=[vis[i] for i in unseen_idx],
            compute_comet=args.compute_comet,
        )

    pred_file = args.output_dir / f"{args.baseline}_{args.benchmark}_preds.jsonl"
    with pred_file.open("w", encoding="utf-8", newline="\n") as f:
        for item, p in zip(items, preds):
            f.write(
                json.dumps(
                    {"utt_id": item["utt_id"], "vi_norm": item["vi_norm"], "ref": item["en"], "pred": p},
                    ensure_ascii=False,
                )
                + "\n"
            )
    (args.output_dir / f"{args.baseline}_{args.benchmark}_metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
