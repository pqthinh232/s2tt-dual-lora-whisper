#!/usr/bin/env python3
"""Evaluate a trained Dual-LoRA checkpoint on VIVOS-test (Full + Unseen) and FLEURS (vi_vn -> en_us)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.utils import logging as hf_logging

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.config import load_config
from s2tt.data.fleurs_dataset import FleursViEnDataset, collate_eval_batch
from s2tt.data.vivos_dataset import VivosS2TTDataset
from s2tt.models.droppath import DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec
from s2tt.models.whisper_multitask import WhisperDualLoraMultiTask
from s2tt.training.metrics import compute_s2tt_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Dual-LoRA Whisper checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="Effective config YAML of the run.")
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        required=True,
        help="Checkpoint directory containing lora_adapter/ (e.g. best_val_unseen).",
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to write metrics & predictions.")
    parser.add_argument(
        "--eval_sets",
        nargs="+",
        choices=["vivos_test", "fleurs_test"],
        default=["vivos_test", "fleurs_test"],
        help="Benchmarks to evaluate.",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--merge_before_eval",
        "--merge_lora",
        dest="merge_before_eval",
        action="store_true",
        help="Export clean merged model before eval.",
    )
    parser.add_argument("--compute_comet", action="store_true", help="Also compute COMET (requires unbabel-comet).")
    parser.add_argument("--max_samples", type=int, default=0, help="Optional cap for quick debug.")
    return parser.parse_args()


@torch.inference_mode()
def run_generation_eval(
    model: torch.nn.Module,
    processor: Any,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    gen_cfg: dict[str, Any],
    out_pred_path: Path,
    compute_comet: bool = False,
) -> dict[str, Any]:
    model.eval()
    gen_kwargs: dict[str, Any] = {
        "language": str(gen_cfg.get("language", "vi")),
        "task": str(gen_cfg.get("task", "translate")),
        "num_beams": int(gen_cfg.get("num_beams", 4)),
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 128)),
    }
    no_rep = int(gen_cfg.get("no_repeat_ngram_size", 0))
    if no_rep > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_rep

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    elif getattr(getattr(model, "whisper", None), "generation_config", None) is not None:
        model.whisper.generation_config.max_length = None

    all_preds, all_refs, all_vis, all_utts, all_seen = [], [], [], [], []
    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        for batch in loader:
            feats = batch["input_features"].to(
                device=device, dtype=amp_dtype if device.type == "cuda" else torch.float32
            )
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda" and amp_dtype != torch.float32),
            ):
                pred_ids = model.generate(input_features=feats, **gen_kwargs)

            decoded = processor.batch_decode(
                pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            all_preds.extend(d.strip() for d in decoded)
            all_refs.extend(batch["en_refs"])
            all_vis.extend(batch["vi_norms"])
            all_utts.extend(batch["utt_ids"])
            all_seen.extend(batch["is_seen_in_train"])
    finally:
        hf_logging.set_verbosity(prev_verbosity)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    with out_pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for u, vi, ref, pred, seen in zip(all_utts, all_vis, all_refs, all_preds, all_seen):
            f.write(
                json.dumps(
                    {"utt_id": u, "vi_norm": vi, "ref": ref, "pred": pred, "is_seen_in_train": seen},
                    ensure_ascii=False,
                )
                + "\n"
            )

    full = compute_s2tt_metrics(all_preds, all_refs, sources=all_vis, compute_comet=compute_comet)
    result: dict[str, Any] = {"full": full}

    unseen_idx = [i for i, s in enumerate(all_seen) if not s]
    if unseen_idx and len(unseen_idx) < len(all_preds):
        result["unseen"] = compute_s2tt_metrics(
            [all_preds[i] for i in unseen_idx],
            [all_refs[i] for i in unseen_idx],
            sources=[all_vis[i] for i in unseen_idx],
            compute_comet=compute_comet,
        )
    return result


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    model_name = str(cfg["model"]["pretrained_name"])
    processor = WhisperProcessor.from_pretrained(model_name)
    try:
        base_model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=amp_dtype)
    except TypeError:
        base_model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=amp_dtype)

    wrapper = WhisperDualLoraMultiTask.from_base_model(
        base_model=base_model,
        lora_spec=DualLoraSpec.from_config(cfg["lora"]),
        droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
        ctc_vocab_size=0,
        ctc_weight=0.0,
    )
    wrapper.load_adapter_and_head(args.checkpoint_dir, map_location="cpu")

    param_summary = wrapper.parameter_summary()
    eval_model: torch.nn.Module = (
        wrapper.export_inference_model() if args.merge_before_eval else wrapper
    )
    eval_model.to(device).eval()

    all_results: dict[str, Any] = {
        "run_id": cfg["experiment"]["run_id"],
        "checkpoint_dir": str(args.checkpoint_dir),
        "merged_for_eval": args.merge_before_eval,
        "trainable_params": param_summary["total_trainable_params"],
        "trainable_pct": param_summary["total_trainable_pct"],
        "zones": param_summary.get("zones", {}),
    }

    if "vivos_test" in args.eval_sets:
        data_cfg = cfg["data"]
        vivos_test_ds = VivosS2TTDataset(
            manifest_path=Path(data_cfg["manifest_dir"]) / data_cfg.get("test_manifest", "test.jsonl"),
            audio_root=Path(data_cfg["vivos_audio_root"]),
            feature_extractor=processor.feature_extractor,
            tokenizer=processor.tokenizer,
            ctc_vocab=None,
            max_duration_sec=999.0,
            max_samples=args.max_samples,
        )
        vivos_loader = DataLoader(
            vivos_test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_eval_batch,
        )
        all_results["vivos_test"] = run_generation_eval(
            eval_model,
            processor,
            vivos_loader,
            device,
            amp_dtype,
            cfg.get("generation", {}),
            args.output_dir / "vivos_test_preds.jsonl",
            compute_comet=args.compute_comet,
        )

    if "fleurs_test" in args.eval_sets:
        data_cfg = cfg["data"]
        fleurs_manifest = Path(data_cfg["manifest_dir"]) / data_cfg.get(
            "fleurs_test_manifest", "fleurs_test.jsonl"
        )
        if fleurs_manifest.exists():
            fleurs_ds: torch.utils.data.Dataset = VivosS2TTDataset(
                manifest_path=fleurs_manifest,
                audio_root=Path(data_cfg.get("fleurs_audio_root", data_cfg["vivos_audio_root"])),
                feature_extractor=processor.feature_extractor,
                tokenizer=processor.tokenizer,
                ctc_vocab=None,
                max_duration_sec=999.0,
                max_samples=args.max_samples,
            )
        else:
            fleurs_ds = FleursViEnDataset(
                feature_extractor=processor.feature_extractor,
                split="test",
                max_samples=args.max_samples,
            )
        fleurs_loader = DataLoader(
            fleurs_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_eval_batch,
        )
        all_results["fleurs_test"] = run_generation_eval(
            eval_model,
            processor,
            fleurs_loader,
            device,
            amp_dtype,
            cfg.get("generation", {}),
            args.output_dir / "fleurs_test_preds.jsonl",
            compute_comet=args.compute_comet,
        )

    out_json = args.output_dir / "eval_metrics.json"
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=== EVALUATION RESULTS ===")
    print(json.dumps(all_results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
