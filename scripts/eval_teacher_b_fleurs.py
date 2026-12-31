#!/usr/bin/env python3
"""Evaluate Strong Cascaded Teacher B (`PhoWhisper-large` -> `tencent/Hy-MT3-30B-A3B`) ceiling on:
  1. `FLEURS-test` (857 utterances — Human Gold Multi-Domain Benchmark)
  2. `VIVOS-test Unseen` (579 utterances) & `VIVOS-test Full` (760 utterances)

Uses the exact canonical Hy-MT3 prompt verified on VIVOS:
  `"Translate the following segment into English, without additional explanation.\\n\\n{src_vi}"`
Reports SacreBLEU, chrF, chrF++, WMT22-COMET-DA (`Unbabel/wmt22-comet-da`), and Repetition Rate.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor
from transformers.utils import logging as hf_logging

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from s2tt.data.fleurs_dataset import FleursViEnDataset
from s2tt.data.vivos_dataset import load_manifest_jsonl
from s2tt.training.metrics import compute_s2tt_metrics
from score_comet_and_sigtest import CometScorer

PHOWHISPER_CANDIDATES: tuple[str, ...] = (
    "vinai/PhoWhisper-large",
    "vinai/PhoWhisper-medium",
    "openai/whisper-large-v3",
)


def release_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def build_hymt_prompt(tokenizer: Any, src_vi: str) -> str:
    """Exact official Hy-MT3 Vi->En prompt verified on VIVOS (`scripts/prepare_vivos_mt.py`)."""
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


def load_eval_benchmark_items(
    benchmark: str,
    manifest_path: Path,
    audio_root: Path,
    max_samples: int = 0,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if manifest_path.exists():
        rows = load_manifest_jsonl(manifest_path, max_samples=max_samples)
        for r in rows:
            rel = Path(str(r["audio_relpath"]))
            root = Path(str(r.get("audio_root") or audio_root))
            wav_path = rel if rel.is_absolute() else (root / rel)
            if not wav_path.exists():
                wav_path = audio_root / rel
            arr, sr = sf.read(str(wav_path), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            items.append(
                {
                    "utt_id": str(r["utt_id"]),
                    "audio": arr,
                    "vi_src": str(r.get("vi_raw") or r.get("vi_norm") or "").strip(),
                    "vi_norm": str(r.get("vi_norm") or r.get("vi_raw") or "").strip().lower(),
                    "ref": str(r["en"]).strip(),
                    "is_seen_in_train": bool(r.get("is_seen_in_train", False)),
                }
            )
        return items

    if benchmark == "fleurs_test":
        ds = FleursViEnDataset(feature_extractor=None, split="test", max_samples=max_samples)
        for row in ds.rows:
            arr = np.asarray(row["audio"]["array"], dtype=np.float32)
            sr = int(row["audio"]["sampling_rate"])
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            items.append(
                {
                    "utt_id": str(row["utt_id"]),
                    "audio": arr,
                    "vi_src": str(row["vi_raw"]).strip(),
                    "vi_norm": str(row["vi_raw"]).strip().lower(),
                    "ref": str(row["en"]).strip(),
                    "is_seen_in_train": False,
                }
            )
        return items

    raise FileNotFoundError(f"Missing manifest for {benchmark}: {manifest_path}")


@torch.inference_mode()
def run_phowhisper_asr_all(
    benchmarks: dict[str, list[dict[str, Any]]],
    asr_model_id: str,
    batch_size: int,
    num_beams: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[str, dict[str, list[str]]]:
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
                print(f"[ASR] `{asr_model_id}` gated -> fell back to open mirror `{cand}`.", flush=True)
            break
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Could not load `{cand}`: {exc}", flush=True)
    if model is None or proc is None:
        raise RuntimeError(f"Failed to load PhoWhisper ASR ({candidates}): {last_err}")

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    asr_outputs: dict[str, list[str]] = {}
    for bm_name, items in benchmarks.items():
        print(f"[TEACHER-B ASR] Transcribing {bm_name} ({len(items)} utterances) with {used_id} ...", flush=True)
        hyps: list[str] = []
        for i in range(0, len(items), batch_size):
            batch_audio = [x["audio"] for x in items[i : i + batch_size]]
            feats = proc.feature_extractor(
                batch_audio, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device=device, dtype=dtype if device.type == "cuda" else torch.float32)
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
            hyps.extend(t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True))
        asr_outputs[bm_name] = hyps

    del model, proc
    release_gpu()
    return used_id, asr_outputs


@torch.inference_mode()
def run_hymt_translation_all(
    asr_by_benchmark: dict[str, list[str]],
    mt_model_id: str,
    batch_size: int,
    num_beams: int,
    dtype: torch.dtype,
) -> dict[str, list[str]]:
    print(f"[TEACHER-B MT] Loading {mt_model_id} (dtype={dtype}, num_beams={num_beams}) ...", flush=True)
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
        "max_new_tokens": 256,
        "do_sample": False,
        "repetition_penalty": 1.05,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if num_beams > 1:
        gen_kwargs.update({"num_beams": num_beams, "early_stopping": True, "length_penalty": 1.0})

    mt_outputs: dict[str, list[str]] = {}
    for bm_name, vi_list in asr_by_benchmark.items():
        print(f"[TEACHER-B MT] Translating {bm_name} ({len(vi_list)} utterances) ...", flush=True)
        # Length-sort before batching for efficiency, then restore exact original order
        indexed = list(enumerate(vi_list))
        indexed.sort(key=lambda pair: len(pair[1]))
        restored = [""] * len(vi_list)

        for start in range(0, len(indexed), batch_size):
            chunk = indexed[start : start + batch_size]
            prompts = [
                build_hymt_prompt(tokenizer, " ".join(vi_txt.strip().lower().split()) or ".")
                for _, vi_txt in chunk
            ]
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
            for (orig_idx, _), raw_en in zip(chunk, decoded):
                restored[orig_idx] = clean_translation(raw_en)
        mt_outputs[bm_name] = restored

    del model, tokenizer
    release_gpu()
    return mt_outputs


def render_teacher_b_markdown(report: dict[str, Any]) -> str:
    fl = report["fleurs_test"]["full"]
    vu = report["vivos_test"]["unseen"]
    vf = report["vivos_test"]["full"]

    def _f(d: dict[str, Any], k: str) -> str:
        return f"{float(d[k]):.2f}" if k in d and d[k] is not None else "—"

    lines = [
        "# Teacher B Ceiling Verification: `PhoWhisper-large` -> `tencent/Hy-MT3-30B-A3B`",
        "",
        f"- **ASR Backbone**: `{report['asr_model_used']}` (`BF16`, `num_beams={report['num_beams']}`)",
        f"- **MT Backbone**: `{report['mt_model']}` (`BF16`, `num_beams={report['num_beams']}`, canonical VIVOS prompt)",
        "",
        "| Benchmark | Samples | SacreBLEU ↑ | chrF ↑ | chrF++ ↑ | WMT22-COMET-DA ↑ | Repetition Rate (%) ↓ | Length Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **FLEURS-test (Human Gold Multi-Domain Benchmark)** | {fl['num_samples']} | **{_f(fl, 'bleu')}** | {_f(fl, 'chrf')} | **{_f(fl, 'chrfpp')}** | **{_f(fl, 'comet')}** | {_f(fl, 'repetition_rate')}% | {fl['length_ratio']:.4f} |",
        f"| **VIVOS-test Unseen** (Zero Prompt Overlap) | {vu['num_samples']} | **{_f(vu, 'bleu')}** | {_f(vu, 'chrf')} | **{_f(vu, 'chrfpp')}** | **{_f(vu, 'comet')}** | {_f(vu, 'repetition_rate')}% | {vu['length_ratio']:.4f} |",
        f"| VIVOS-test Full | {vf['num_samples']} | {_f(vf, 'bleu')} | {_f(vf, 'chrf')} | {_f(vf, 'chrfpp')} | {_f(vf, 'comet')} | {_f(vf, 'repetition_rate')}% | {vf['length_ratio']:.4f} |",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify Teacher B (PhoWhisper-large + Hy-MT3-30B-A3B) ceiling.")
    p.add_argument("--asr_model", type=str, default="vinai/PhoWhisper-large")
    p.add_argument("--mt_model", type=str, default="tencent/Hy-MT3-30B-A3B")
    p.add_argument(
        "--fleurs_manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "hybrid_clean" / "fleurs_test.jsonl",
    )
    p.add_argument(
        "--fleurs_audio_root",
        type=Path,
        default=REPO_ROOT / "data" / "fleurs_raw",
    )
    p.add_argument(
        "--vivos_manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "hybrid_clean" / "vivos_test.jsonl",
    )
    p.add_argument(
        "--vivos_audio_root",
        type=Path,
        default=REPO_ROOT / "data" / "vivos_raw" / "vivos",
    )
    p.add_argument("--asr_batch_size", type=int, default=32)
    p.add_argument("--mt_batch_size", type=int, default=32)
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--max_samples", type=int, default=0, help="Optional cap for smoke testing.")
    p.add_argument("--skip_comet", action="store_true")
    p.add_argument(
        "--output_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "teacher_b_eval",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    vivos_manifest = args.vivos_manifest
    if not vivos_manifest.exists():
        alt = REPO_ROOT / "outputs" / "vivos_mt_clean" / "test.jsonl"
        if alt.exists():
            vivos_manifest = alt

    benchmarks = {
        "fleurs_test": load_eval_benchmark_items(
            "fleurs_test", args.fleurs_manifest, args.fleurs_audio_root, max_samples=args.max_samples
        ),
        "vivos_test": load_eval_benchmark_items(
            "vivos_test", vivos_manifest, args.vivos_audio_root, max_samples=args.max_samples
        ),
    }

    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        asr_used, asr_hyps = run_phowhisper_asr_all(
            benchmarks=benchmarks,
            asr_model_id=args.asr_model,
            batch_size=args.asr_batch_size,
            num_beams=args.num_beams,
            device=device,
            dtype=dtype,
        )
        # Drop audio arrays before loading 30B MT model to keep host RAM lean
        for items in benchmarks.values():
            for x in items:
                x.pop("audio", None)

        mt_preds = run_hymt_translation_all(
            asr_by_benchmark=asr_hyps,
            mt_model_id=args.mt_model,
            batch_size=args.mt_batch_size,
            num_beams=args.num_beams,
            dtype=dtype,
        )
    finally:
        hf_logging.set_verbosity(prev_verbosity)
        release_gpu()

    comet_scorer = None if args.skip_comet else CometScorer("Unbabel/wmt22-comet-da", batch_size=64)

    report: dict[str, Any] = {
        "teacher": "teacher_b_phowhisper_hymt3_30b",
        "asr_model_requested": args.asr_model,
        "asr_model_used": asr_used,
        "mt_model": args.mt_model,
        "num_beams": args.num_beams,
    }

    for bm_name, items in benchmarks.items():
        preds = mt_preds[bm_name]
        vi_asrs = asr_hyps[bm_name]
        refs = [x["ref"] for x in items]
        srcs = [x["vi_src"] for x in items]
        seen_flags = [bool(x["is_seen_in_train"]) for x in items]

        pred_path = args.output_dir / f"teacher_b_{bm_name}_preds.jsonl"
        with pred_path.open("w", encoding="utf-8", newline="\n") as f:
            for item, vi_a, pred in zip(items, vi_asrs, preds):
                f.write(
                    json.dumps(
                        {
                            "utt_id": item["utt_id"],
                            "vi_norm": item["vi_norm"],
                            "vi_raw": item["vi_src"],
                            "vi_asr": vi_a,
                            "ref": item["ref"],
                            "pred": pred,
                            "is_seen_in_train": item["is_seen_in_train"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        full_m = compute_s2tt_metrics(preds, refs)
        if comet_scorer is not None:
            c_full, _ = comet_scorer.score(srcs, preds, refs)
            full_m["comet"] = round(c_full, 3)

        bm_entry: dict[str, Any] = {"full": full_m}
        unseen_idx = [i for i, s in enumerate(seen_flags) if not s]
        if unseen_idx and len(unseen_idx) < len(items):
            unseen_preds = [preds[i] for i in unseen_idx]
            unseen_refs = [refs[i] for i in unseen_idx]
            unseen_srcs = [srcs[i] for i in unseen_idx]
            unseen_m = compute_s2tt_metrics(unseen_preds, unseen_refs)
            if comet_scorer is not None:
                c_unseen, _ = comet_scorer.score(unseen_srcs, unseen_preds, unseen_refs)
                unseen_m["comet"] = round(c_unseen, 3)
            bm_entry["unseen"] = unseen_m
        else:
            bm_entry["unseen"] = full_m
        report[bm_name] = bm_entry

    out_json = args.output_dir / "teacher_b_metrics.json"
    out_md = args.output_dir / "teacher_b_metrics.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_teacher_b_markdown(report)
    out_md.write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print(f"[SAVED] JSON -> {out_json}", flush=True)
    print(f"[SAVED] MD   -> {out_md}", flush=True)
    return report


if __name__ == "__main__":
    main()
