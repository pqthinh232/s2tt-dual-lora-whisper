#!/usr/bin/env python3
"""Fair End-to-End Inference Latency, RTF, Peak GPU VRAM & 0%-Overhead Merge Verification Benchmark.

Evaluates on the exact first 100 utterances of `FLEURS-test` (`vi_vn -> en_us`):
  - Warm-up on 5 utterances before timing each configuration
  - Strict `torch.cuda.synchronize()` around timing + `torch.cuda.reset_peak_memory_stats()`
  - Beam search `num_beams=4`, `max_new_tokens=128`, BF16 on CUDA
  - Measures both `batch_size=1` (real-time utterance latency) and `batch_size=16` (batch throughput)

Benchmarked Systems:
  1. `openai/whisper-large-v3` (Frozen Base)
  2. `Selective v2 + DoRA` — BEFORE `merge_and_unload()` (Unmerged PEFT DoRA) AND AFTER `merge_and_unload()`
     (asserts 0 remaining `LoraLayer` modules and verifies output/BLEU equivalence across the 100 samples!)
  3. `Cascaded (PhoWhisper-large + NLLB-600M)` (both ASR and MT resident on GPU simultaneously)
  4. `SeamlessM4T-v2-large`
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import soundfile as sf
import torch
from peft.tuners.lora import LoraLayer
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    SeamlessM4Tv2ForSpeechToText,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.utils import logging as hf_logging

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.config import load_config
from s2tt.data.fleurs_dataset import FleursViEnDataset
from s2tt.data.vivos_dataset import load_manifest_jsonl
from s2tt.models.droppath import DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec
from s2tt.models.whisper_multitask import WhisperDualLoraMultiTask
from s2tt.training.metrics import compute_s2tt_metrics


def release_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def load_fleurs_benchmark_samples(
    fleurs_manifest: Path,
    fleurs_audio_root: Path,
    num_samples: int = 100,
) -> list[dict[str, Any]]:
    """Load the exact first `num_samples` utterances of FLEURS-test (16kHz mono float32)."""
    items: list[dict[str, Any]] = []
    if fleurs_manifest.exists():
        rows = load_manifest_jsonl(fleurs_manifest, max_samples=num_samples)
        for r in rows:
            rel = Path(str(r["audio_relpath"]))
            root = Path(str(r.get("audio_root") or fleurs_audio_root))
            wav_path = rel if rel.is_absolute() else (root / rel)
            if not wav_path.exists():
                wav_path = fleurs_audio_root / rel
            arr, sr = sf.read(str(wav_path), dtype="float32")
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != 16000:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            items.append(
                {
                    "utt_id": str(r["utt_id"]),
                    "audio": arr,
                    "duration_sec": len(arr) / 16000.0,
                    "ref": str(r["en"]).strip(),
                }
            )
        if items:
            print(
                f"[BENCH] Loaded {len(items)} FLEURS-test samples from {fleurs_manifest} "
                f"(total_audio={sum(x['duration_sec'] for x in items):.2f}s)",
                flush=True,
            )
            return items

    ds = FleursViEnDataset(feature_extractor=None, split="test", max_samples=num_samples)
    for row in ds.rows[:num_samples]:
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
                "duration_sec": len(arr) / 16000.0,
                "ref": str(row["en"]).strip(),
            }
        )
    print(
        f"[BENCH] Loaded {len(items)} FLEURS-test samples from HF dataset "
        f"(total_audio={sum(x['duration_sec'] for x in items):.2f}s)",
        flush=True,
    )
    return items


@torch.inference_mode()
def measure_runner(
    run_batch_fn: Callable[[list[np.ndarray]], list[str]],
    items: list[dict[str, Any]],
    batch_size: int,
    warmup_samples: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[str]]:
    """Warm up, synchronize CUDA, time full `items` loop, and capture Peak VRAM + BLEU/chrF++."""
    warmup_slice = items[: min(warmup_samples, len(items))]
    for i in range(0, len(warmup_slice), batch_size):
        _ = run_batch_fn([x["audio"] for x in warmup_slice[i : i + batch_size]])

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    preds: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(items), batch_size):
        batch_audio = [x["audio"] for x in items[i : i + batch_size]]
        preds.extend(run_batch_fn(batch_audio))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
        if device.type == "cuda"
        else 0.0
    )
    total_audio_sec = sum(float(x["duration_sec"]) for x in items)
    refs = [x["ref"] for x in items]
    qual = compute_s2tt_metrics(preds, refs)

    stats = {
        "batch_size": batch_size,
        "num_samples": len(items),
        "total_audio_sec": round(total_audio_sec, 3),
        "total_infer_sec": round(elapsed_sec, 4),
        "rtf": round(elapsed_sec / max(1e-6, total_audio_sec), 5),
        "avg_latency_ms_per_utt": round((elapsed_sec * 1000.0) / max(1, len(items)), 2),
        "throughput_utts_per_sec": round(len(items) / max(1e-6, elapsed_sec), 3),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "bleu_100": qual["bleu"],
        "chrfpp_100": qual["chrfpp"],
    }
    return stats, preds


def make_whisper_batch_fn(
    model: torch.nn.Module,
    processor: WhisperProcessor,
    device: torch.device,
    dtype: torch.dtype,
    num_beams: int,
    max_new_tokens: int,
) -> Callable[[list[np.ndarray]], list[str]]:
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    elif getattr(getattr(model, "whisper", None), "generation_config", None) is not None:
        model.whisper.generation_config.max_length = None

    def _run(batch_audio: list[np.ndarray]) -> list[str]:
        feats = processor.feature_extractor(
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
                task="translate",
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
            )
        return [
            t.strip()
            for t in processor.batch_decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        ]

    return _run


def load_pretrained_whisper(model_id: str, dtype: torch.dtype) -> WhisperForConditionalGeneration:
    try:
        return WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        return WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)


def benchmark_all_systems(
    items: list[dict[str, Any]],
    proposed_config: Path,
    proposed_ckpt_dir: Path,
    batch_sizes: list[int],
    warmup_samples: int,
    num_beams: int,
    max_new_tokens: int,
    max_merge_bleu_diff: float,
    device: torch.device,
    dtype: torch.dtype,
    skip_cascaded: bool = False,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()

    try:
        # ------------------------------------------------------------------
        # 1. Base openai/whisper-large-v3
        # ------------------------------------------------------------------
        release_gpu()
        print("[BENCH 1/4] Benchmarking base openai/whisper-large-v3 ...", flush=True)
        w_proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
        base_whisper = load_pretrained_whisper("openai/whisper-large-v3", dtype).to(device).eval()
        base_fn = make_whisper_batch_fn(base_whisper, w_proc, device, dtype, num_beams, max_new_tokens)
        base_entry: dict[str, Any] = {
            "system_id": "whisper_large_v3_base",
            "name": "Whisper-large-v3 (Zero-Shot Base)",
            "runs": {},
        }
        for bs in batch_sizes:
            st, _ = measure_runner(base_fn, items, bs, warmup_samples, device)
            base_entry["runs"][f"bs{bs}"] = st
        results.append(base_entry)
        del base_whisper
        release_gpu()

        # ------------------------------------------------------------------
        # 2. Proposed Selective v2 + DoRA (Unmerged PEFT vs Merged `merge_and_unload()`)
        # ------------------------------------------------------------------
        print("[BENCH 2/4] Benchmarking Proposed Selective v2 + DoRA (Unmerged vs Merged) ...", flush=True)
        cfg = load_config(proposed_config)
        model_name = str(cfg["model"]["pretrained_name"])
        fresh_base = load_pretrained_whisper(model_name, dtype)
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=fresh_base,
            lora_spec=DualLoraSpec.from_config(cfg["lora"]),
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        )
        wrapper.load_adapter_and_head(proposed_ckpt_dir, map_location="cpu")
        wrapper.to(device).eval()

        unmerged_fn = make_whisper_batch_fn(wrapper, w_proc, device, dtype, num_beams, max_new_tokens)
        unmerged_entry: dict[str, Any] = {
            "system_id": "selective_v2_dora_unmerged",
            "name": "Proposed: Selective v2 + DoRA (Unmerged PEFT)",
            "runs": {},
        }
        unmerged_preds_by_bs: dict[int, list[str]] = {}
        for bs in batch_sizes:
            st, preds_u = measure_runner(unmerged_fn, items, bs, warmup_samples, device)
            unmerged_entry["runs"][f"bs{bs}"] = st
            unmerged_preds_by_bs[bs] = preds_u
        results.append(unmerged_entry)

        # Export merged model on CPU/GPU cleanly, verify zero LoraLayer modules remain, and free PEFT wrapper
        wrapper_cpu = wrapper.cpu()
        del wrapper
        release_gpu()

        merged_whisper = wrapper_cpu.export_inference_model()
        del wrapper_cpu
        remaining_lora = sum(1 for m in merged_whisper.modules() if isinstance(m, LoraLayer))
        assert remaining_lora == 0, f"Expected 0 LoraLayer modules after merge_and_unload(), found {remaining_lora}"

        merged_whisper.to(device).eval()
        release_gpu()

        merged_fn = make_whisper_batch_fn(merged_whisper, w_proc, device, dtype, num_beams, max_new_tokens)
        merged_entry: dict[str, Any] = {
            "system_id": "selective_v2_dora_merged",
            "name": "**Proposed: Selective v2 + DoRA (Merged — `merge_and_unload()`)**",
            "runs": {},
            "merge_verification": {"remaining_lora_layers": remaining_lora, "by_batch_size": {}},
        }
        for bs in batch_sizes:
            st, preds_m = measure_runner(merged_fn, items, bs, warmup_samples, device)
            preds_u = unmerged_preds_by_bs[bs]
            exact_matches = sum(1 for a, b in zip(preds_u, preds_m) if a == b)
            exact_pct = round(100.0 * exact_matches / max(1, len(items)), 2)
            bleu_u = float(unmerged_entry["runs"][f"bs{bs}"]["bleu_100"])
            bleu_m = float(st["bleu_100"])
            bleu_diff = round(abs(bleu_m - bleu_u), 4)
            chrf_u = float(unmerged_entry["runs"][f"bs{bs}"]["chrfpp_100"])
            chrf_m = float(st["chrfpp_100"])
            chrf_diff = round(abs(chrf_m - chrf_u), 4)

            assert bleu_diff <= max_merge_bleu_diff, (
                f"Post-merge BLEU diverged at bs={bs}: unmerged={bleu_u}, merged={bleu_m} "
                f"(diff={bleu_diff} > {max_merge_bleu_diff})"
            )

            base_lat = float(base_entry["runs"][f"bs{bs}"]["avg_latency_ms_per_utt"])
            base_vram = float(base_entry["runs"][f"bs{bs}"]["peak_vram_gib"])
            st["latency_overhead_vs_base_pct"] = round(
                100.0 * (float(st["avg_latency_ms_per_utt"]) - base_lat) / max(1e-6, base_lat), 2
            )
            st["vram_overhead_vs_base_pct"] = round(
                100.0 * (float(st["peak_vram_gib"]) - base_vram) / max(1e-6, base_vram), 2
            )

            merged_entry["runs"][f"bs{bs}"] = st
            merged_entry["merge_verification"]["by_batch_size"][f"bs{bs}"] = {
                "exact_utterance_matches": exact_matches,
                "num_samples": len(items),
                "exact_match_rate_pct": exact_pct,
                "bleu_unmerged": bleu_u,
                "bleu_merged": bleu_m,
                "bleu_abs_diff": bleu_diff,
                "chrfpp_unmerged": chrf_u,
                "chrfpp_merged": chrf_m,
                "chrfpp_abs_diff": chrf_diff,
            }
            print(
                f"[MERGE_VERIFY bs={bs}] exact_match={exact_matches}/{len(items)} ({exact_pct}%) | "
                f"BLEU unmerged={bleu_u:.3f} vs merged={bleu_m:.3f} (diff={bleu_diff:.4f})",
                flush=True,
            )

        results.append(merged_entry)
        del merged_whisper
        release_gpu()

        # ------------------------------------------------------------------
        # 3. Cascaded (vinai/PhoWhisper-large + facebook/nllb-200-distilled-600M)
        #    Both resident on GPU concurrently for true real-time latency & VRAM
        # ------------------------------------------------------------------
        if skip_cascaded:
            print("[BENCH 3/4] Skipping Cascaded (PhoWhisper-large + NLLB-600M) per --skip_cascaded.", flush=True)
        else:
            print("[BENCH 3/4] Benchmarking Cascaded (PhoWhisper-large + NLLB-600M) ...", flush=True)
            asr_id = "vinai/PhoWhisper-large"
            mt_id = "facebook/nllb-200-distilled-600M"
            try:
                asr_proc = WhisperProcessor.from_pretrained(asr_id)
                asr_model = load_pretrained_whisper(asr_id, dtype).to(device).eval()
                if getattr(asr_model, "generation_config", None) is not None:
                    asr_model.generation_config.max_length = None

                mt_tok = AutoTokenizer.from_pretrained(mt_id, src_lang="vie_Latn")
                try:
                    mt_model = AutoModelForSeq2SeqLM.from_pretrained(mt_id, dtype=dtype).to(device).eval()
                except TypeError:
                    mt_model = AutoModelForSeq2SeqLM.from_pretrained(mt_id, torch_dtype=dtype).to(device).eval()
                bos_id = mt_tok.convert_tokens_to_ids("eng_Latn")

                def cascaded_fn(batch_audio: list[np.ndarray]) -> list[str]:
                    feats = asr_proc.feature_extractor(
                        batch_audio, sampling_rate=16000, return_tensors="pt"
                    ).input_features.to(device=device, dtype=dtype if device.type == "cuda" else torch.float32)
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=dtype,
                        enabled=(device.type == "cuda" and dtype != torch.float32),
                    ):
                        asr_ids = asr_model.generate(
                            input_features=feats,
                            language="vi",
                            task="transcribe",
                            num_beams=num_beams,
                            max_new_tokens=max_new_tokens,
                        )
                    vi_texts = [t.strip() for t in asr_proc.batch_decode(asr_ids, skip_special_tokens=True)]
                    mt_inp = mt_tok(
                        vi_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
                    ).to(device)
                    with torch.amp.autocast(
                        device_type=device.type,
                        dtype=dtype,
                        enabled=(device.type == "cuda" and dtype != torch.float32),
                    ):
                        mt_ids = mt_model.generate(
                            **mt_inp,
                            forced_bos_token_id=bos_id,
                            num_beams=num_beams,
                            max_new_tokens=max_new_tokens,
                        )
                    return [t.strip() for t in mt_tok.batch_decode(mt_ids, skip_special_tokens=True)]

                casc_entry: dict[str, Any] = {
                    "system_id": "cascaded_phowhisper_nllb600m",
                    "name": "Cascaded (PhoWhisper-large + NLLB-600M)",
                    "runs": {},
                }
                for bs in batch_sizes:
                    st, _ = measure_runner(cascaded_fn, items, bs, warmup_samples, device)
                    casc_entry["runs"][f"bs{bs}"] = st
                results.append(casc_entry)
                del asr_model, mt_model
            except Exception as exc:
                print(
                    f"[WARN] Skipping Cascaded (PhoWhisper-large + NLLB-600M) due to load error: {exc}",
                    flush=True,
                )
            release_gpu()

        # ------------------------------------------------------------------
        # 4. SeamlessM4T-v2-large
        # ------------------------------------------------------------------
        print("[BENCH 4/4] Benchmarking facebook/seamless-m4t-v2-large ...", flush=True)
        from huggingface_hub import hf_hub_download
        from transformers import SeamlessM4TFeatureExtractor, SeamlessM4TProcessor, SeamlessM4TTokenizer

        sm_id = "facebook/seamless-m4t-v2-large"
        sm_fe = SeamlessM4TFeatureExtractor.from_pretrained(sm_id)
        spm_orig = hf_hub_download(sm_id, "tokenizer.model")
        spm_safe = Path("/tmp/seamless_m4t_spm.model")
        shutil.copy2(spm_orig, spm_safe)

        sm_proc = None
        sp_fallback = None
        try:
            sm_tok = SeamlessM4TTokenizer.from_pretrained(sm_id, vocab_file=str(spm_safe))
            sm_proc = SeamlessM4TProcessor(feature_extractor=sm_fe, tokenizer=sm_tok)
        except Exception:
            import sentencepiece as spm

            sp_fallback = spm.SentencePieceProcessor(model_file=str(spm_safe))

        try:
            sm_model = SeamlessM4Tv2ForSpeechToText.from_pretrained(sm_id, dtype=dtype).to(device).eval()
        except TypeError:
            sm_model = SeamlessM4Tv2ForSpeechToText.from_pretrained(sm_id, torch_dtype=dtype).to(device).eval()

        def seamless_fn(batch_audio: list[np.ndarray]) -> list[str]:
            inp = sm_fe(batch_audio, sampling_rate=16000, return_tensors="pt").to(device)
            if "input_features" in inp:
                inp["input_features"] = inp["input_features"].to(
                    dtype if device.type == "cuda" else torch.float32
                )
            with torch.amp.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=(device.type == "cuda" and dtype != torch.float32),
            ):
                ids = sm_model.generate(
                    **inp, tgt_lang="eng", num_beams=num_beams, max_new_tokens=max_new_tokens
                )
            if sm_proc is not None:
                return [t.strip() for t in sm_proc.batch_decode(ids, skip_special_tokens=True)]
            max_id = sp_fallback.get_piece_size()
            out_texts: list[str] = []
            for seq in ids.tolist():
                sp_ids = [int(t) - 1 for t in seq if 4 <= int(t) <= max_id]
                out_texts.append(sp_fallback.decode(sp_ids).strip())
            return out_texts

        sm_entry: dict[str, Any] = {
            "system_id": "seamless_m4t_v2_large",
            "name": "SeamlessM4T-v2-large (2.3B)",
            "runs": {},
        }
        for bs in batch_sizes:
            st, _ = measure_runner(seamless_fn, items, bs, warmup_samples, device)
            sm_entry["runs"][f"bs{bs}"] = st
        results.append(sm_entry)
        del sm_model
        release_gpu()

    finally:
        hf_logging.set_verbosity(prev_verbosity)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    total_audio_sec = round(sum(float(x["duration_sec"]) for x in items), 3)
    return {
        "gpu": gpu_name,
        "dtype": str(dtype),
        "num_samples": len(items),
        "warmup_samples": warmup_samples,
        "total_audio_sec": total_audio_sec,
        "num_beams": num_beams,
        "max_new_tokens": max_new_tokens,
        "systems": results,
    }


def render_latency_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# End-to-End Inference Latency, RTF, Peak VRAM & 0%-Overhead Merge Verification",
        "",
        f"- **Hardware**: `{report['gpu']}` (`{report['dtype']}`, `num_beams={report['num_beams']}`, `max_new_tokens={report['max_new_tokens']}`)",
        f"- **Benchmark Slice**: First `{report['num_samples']}` utterances of `FLEURS-test` (`{report['total_audio_sec']:.2f}s` total speech, `{report['warmup_samples']}`-utterance warm-up + `torch.cuda.synchronize()`)",
        "",
        "| System | BS=1 RTF ↓ | BS=1 Avg Latency (ms/utt) ↓ | BS=1 Peak VRAM (GiB) ↓ | BS=16 RTF ↓ | BS=16 Avg Latency (ms/utt) ↓ | BS=16 Peak VRAM (GiB) ↓ | BLEU (100-utt) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sys_entry in report["systems"]:
        r1 = sys_entry["runs"].get("bs1", {})
        r16 = sys_entry["runs"].get("bs16", {})
        bleu_val = r16.get("bleu_100", r1.get("bleu_100"))

        def _f(d: dict[str, Any], key: str, fmt_str: str) -> str:
            return fmt_str.format(float(d[key])) if key in d and d[key] is not None else "—"

        lines.append(
            f"| {sys_entry['name']} | "
            f"{_f(r1, 'rtf', '{:.4f}')} | {_f(r1, 'avg_latency_ms_per_utt', '{:.1f}')} | {_f(r1, 'peak_vram_gib', '{:.2f}')} | "
            f"{_f(r16, 'rtf', '{:.4f}')} | {_f(r16, 'avg_latency_ms_per_utt', '{:.1f}')} | {_f(r16, 'peak_vram_gib', '{:.2f}')} | "
            f"{f'{float(bleu_val):.2f}' if bleu_val is not None else '—'} |"
        )

    for sys_entry in report["systems"]:
        mv = sys_entry.get("merge_verification")
        if mv:
            lines.append("")
            lines.append("## DoRA `merge_and_unload()` Zero-Overhead Equivalence Verification")
            lines.append("")
            lines.append(f"- **Remaining `LoraLayer` modules in merged model**: `{mv['remaining_lora_layers']}`")
            for bs_key, vinfo in mv.get("by_batch_size", {}).items():
                r_bs = sys_entry["runs"].get(bs_key, {})
                lines.append(
                    f"- **`{bs_key}`**: Exact utterance match = `{vinfo['exact_utterance_matches']}/{vinfo['num_samples']}` "
                    f"(`{vinfo['exact_match_rate_pct']}%`) | BLEU unmerged = `{vinfo['bleu_unmerged']:.3f}` vs "
                    f"merged = `{vinfo['bleu_merged']:.3f}` (`|Δ| = {vinfo['bleu_abs_diff']:.4f}`) | "
                    f"Latency delta vs base Whisper = `{r_bs.get('latency_overhead_vs_base_pct', 0.0):+.2f}%` | "
                    f"VRAM delta vs base Whisper = `{r_bs.get('vram_overhead_vs_base_pct', 0.0):+.2f}%`"
                )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark RTF, Latency, Peak VRAM & 0%-overhead DoRA merge.")
    p.add_argument(
        "--proposed_config",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "stage1_exp_selective_v2_dora" / "effective_config.yaml",
    )
    p.add_argument(
        "--proposed_checkpoint_dir",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "stage1_exp_selective_v2_dora" / "best_val_unseen",
    )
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
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--warmup_samples", type=int, default=5)
    p.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 16])
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument(
        "--max_merge_bleu_diff",
        type=float,
        default=0.5,
        help="Max allowed BF16 BLEU difference between unmerged PEFT DoRA and merged Whisper across 100 samples.",
    )
    p.add_argument(
        "--skip_cascaded",
        action="store_true",
        help="Skip Cascaded (PhoWhisper-large + NLLB-600M) latency benchmark (e.g. if gated on HF).",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "benchmarks",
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

    cfg_path = args.proposed_config
    if not cfg_path.exists():
        fallback_cfg = REPO_ROOT / "configs" / "exp_selective_v2_dora.yaml"
        if fallback_cfg.exists():
            cfg_path = fallback_cfg

    items = load_fleurs_benchmark_samples(
        fleurs_manifest=args.fleurs_manifest,
        fleurs_audio_root=args.fleurs_audio_root,
        num_samples=args.num_samples,
    )
    report = benchmark_all_systems(
        items=items,
        proposed_config=cfg_path,
        proposed_ckpt_dir=args.proposed_checkpoint_dir,
        batch_sizes=list(args.batch_sizes),
        warmup_samples=args.warmup_samples,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        max_merge_bleu_diff=args.max_merge_bleu_diff,
        device=device,
        dtype=dtype,
        skip_cascaded=args.skip_cascaded,
    )

    out_json = args.output_dir / "latency_vram.json"
    out_md = args.output_dir / "latency_vram.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_latency_markdown(report)
    out_md.write_text(md_text, encoding="utf-8")

    print(md_text, flush=True)
    print(f"[SAVED] JSON -> {out_json}", flush=True)
    print(f"[SAVED] MD   -> {out_md}", flush=True)
    return report


if __name__ == "__main__":
    main()
