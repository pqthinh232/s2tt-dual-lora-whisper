#!/usr/bin/env python3
"""Information Dynamics Analysis: CKA, Modality Gap L2, Encoder Drift vs Frozen Whisper, and t-SNE."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.analysis.info_dynamics import (
    compute_dynamics_summary,
    extract_pooled_representations,
    save_tsne_plot,
)
from s2tt.config import load_config
from s2tt.data.fleurs_dataset import FleursViEnDataset, collate_eval_batch
from s2tt.data.vivos_dataset import VivosS2TTDataset
from s2tt.models.droppath import DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec
from s2tt.models.whisper_multitask import WhisperDualLoraMultiTask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Modality Gap & Encoder Drift on FLEURS vi->en.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config.")
    parser.add_argument("--checkpoint_dir", type=Path, required=True, help="Checkpoint dir (best_val_unseen).")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory for JSON + PNG plots.")
    parser.add_argument("--max_samples", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    model_name = str(cfg["model"]["pretrained_name"])
    processor = WhisperProcessor.from_pretrained(model_name)

    data_cfg = cfg.get("data", {})
    fleurs_manifest = Path(data_cfg.get("manifest_dir", "")) / data_cfg.get(
        "fleurs_test_manifest", "fleurs_test.jsonl"
    )
    if fleurs_manifest.exists():
        fleurs_ds: torch.utils.data.Dataset = VivosS2TTDataset(
            manifest_path=fleurs_manifest,
            audio_root=Path(data_cfg.get("fleurs_audio_root", data_cfg.get("vivos_audio_root", "."))),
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
    loader = DataLoader(fleurs_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_eval_batch)

    # 1. Extract frozen Whisper-large-v3 baseline representations
    print("[DYNAMICS] Extracting Frozen Whisper-large-v3 representations...", flush=True)
    try:
        frozen_model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=dtype).to(device).eval()
    except TypeError:
        frozen_model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    frozen_enc, frozen_dec = extract_pooled_representations(
        frozen_model, processor, loader, device, max_samples=args.max_samples
    )
    frozen_summary = compute_dynamics_summary(frozen_enc, frozen_dec)
    save_tsne_plot(
        frozen_enc,
        frozen_dec,
        title="Frozen Whisper-large-v3 (Zero-Shot): Speech Encoder vs Text Decoder",
        out_png=args.output_dir / "tsne_frozen_whisper.png",
    )

    # 2. Load fine-tuned model & merge cleanly for representation analysis
    run_id = cfg["experiment"]["run_id"]
    print(f"[DYNAMICS] Extracting fine-tuned representations for {run_id}...", flush=True)
    wrapper = WhisperDualLoraMultiTask.from_base_model(
        base_model=frozen_model.cpu(),
        lora_spec=DualLoraSpec.from_config(cfg["lora"]),
        droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
        ctc_vocab_size=0,
        ctc_weight=0.0,
    )
    wrapper.load_adapter_and_head(args.checkpoint_dir, map_location="cpu")
    merged = wrapper.export_inference_model().to(device).eval()

    ft_enc, ft_dec = extract_pooled_representations(
        merged, processor, loader, device, max_samples=args.max_samples
    )
    ft_summary = compute_dynamics_summary(ft_enc, ft_dec, frozen_enc_reps=frozen_enc)
    save_tsne_plot(
        ft_enc,
        ft_dec,
        title=f"{run_id}: Speech Encoder vs Text Decoder (Modality Gap={ft_summary['modality_gap_l2']:.3f})",
        out_png=args.output_dir / f"tsne_{run_id}.png",
    )

    report = {
        "run_id": run_id,
        "frozen_whisper": frozen_summary,
        "finetuned": ft_summary,
        "modality_gap_reduction": round(frozen_summary["modality_gap_l2"] - ft_summary["modality_gap_l2"], 4),
        "cka_gain": round(ft_summary["cross_modal_cka"] - frozen_summary["cross_modal_cka"], 4),
    }
    (args.output_dir / f"dynamics_{run_id}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== INFORMATION DYNAMICS REPORT ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
