#!/usr/bin/env python3
"""Train / Smoke-test / Exact-Resume Asymmetric Dual-LoRA on Whisper-large-v3."""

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

from s2tt.config import apply_seed_override, load_config, save_effective_config
from s2tt.data.ctc_vocab import VietnameseCharCTCVocab
from s2tt.data.vivos_dataset import (
    VivosS2TTDataset,
    WhisperMultiTaskCollator,
    get_whisper_forced_prefix_ids,
    is_fleurs_manifest_row,
    load_manifest_jsonl,
)
from s2tt.models.droppath import DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec
from s2tt.models.whisper_multitask import SpecAugmentSpec, WhisperDualLoraMultiTask
from s2tt.training.trainer import DualLoraTrainer, set_global_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Asymmetric Dual-LoRA Whisper S2TT.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Run checkpoint & log output directory.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override; automatically appends `_s<seed>` to `experiment.run_id` and `backup.rclone_dest`.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint directory (e.g. <output_dir>/latest) for exact resume.",
    )
    parser.add_argument(
        "--init_from_checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint directory (e.g. Stage-1 best_val_unseen) to initialize adapter weights with a fresh optimizer/schedule.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Optional dotted YAML overrides, e.g. --override training.epochs=5",
    )
    parser.add_argument(
        "--verify_resume_smoke",
        action="store_true",
        help="After training finishes (smoke mode), reload saved `latest` checkpoint and verify 1 eval pass.",
    )
    return parser.parse_args(argv)


def prepare_train_config(
    config_path: Path,
    overrides: list[str] | None = None,
    seed: int | None = None,
) -> dict:
    """Load YAML config, apply dot overrides, and apply optional `--seed` run_id/rclone isolation."""
    cfg = load_config(config_path, overrides=overrides)
    return apply_seed_override(cfg, seed)


def build_train_dataset_from_config(
    cfg: dict,
    feature_extractor: object,
    tokenizer: object,
    ctc_vocab: VietnameseCharCTCVocab | None = None,
) -> VivosS2TTDataset:
    """Instantiate training dataset honoring `data.include_fleurs_train` (default True)."""
    data_cfg = cfg["data"]
    manifest_dir = Path(data_cfg["manifest_dir"])
    audio_root = Path(data_cfg["vivos_audio_root"])
    train_manifest = manifest_dir / data_cfg["train_manifest"]
    include_fleurs_train = bool(data_cfg.get("include_fleurs_train", True))
    ds = VivosS2TTDataset(
        manifest_path=train_manifest,
        audio_root=audio_root,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        ctc_vocab=ctc_vocab,
        max_duration_sec=float(data_cfg.get("max_duration_sec", 30.0)),
        max_samples=int(data_cfg.get("max_train_samples", 0)),
        include_fleurs=include_fleurs_train,
    )
    if not include_fleurs_train:
        print(
            f"[DATA] include_fleurs_train=False -> excluded {ds.excluded_fleurs_count} FLEURS rows; "
            f"kept {len(ds)} VIVOS-only training utterances.",
            flush=True,
        )
    return ds


def resolve_torch_dtype(dtype_str: str) -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    d = dtype_str.lower()
    if d == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if d in ("float16", "fp16", "bfloat16"):
        return torch.float16
    return torch.float32


def main() -> None:
    args = parse_args()
    cfg = prepare_train_config(args.config, overrides=args.override, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_effective_config(cfg, args.output_dir)

    seed = int(cfg["experiment"].get("seed", 42))
    set_global_seed(seed)
    print(
        f"[EXPERIMENT] run_id={cfg['experiment']['run_id']} | seed={seed} | "
        f"rclone_dest={cfg.get('backup', {}).get('rclone_dest', '')}",
        flush=True,
    )

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(
            f"[GPU] {torch.cuda.get_device_name(0)} | "
            f"VRAM={torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GiB",
            flush=True,
        )

    data_cfg = cfg["data"]
    manifest_dir = Path(data_cfg["manifest_dir"])
    audio_root = Path(data_cfg["vivos_audio_root"])
    train_manifest = manifest_dir / data_cfg["train_manifest"]
    val_manifest = manifest_dir / data_cfg["val_manifest"]
    include_fleurs_train = bool(data_cfg.get("include_fleurs_train", True))

    # Build CTC vocabulary strictly from active training rows (or reload existing vocab on resume)
    ctc_weight = float(cfg.get("multitask", {}).get("ctc_weight", 0.30))
    ctc_vocab: VietnameseCharCTCVocab | None = None
    vocab_path = args.output_dir / "ctc_vocab.json"
    if ctc_weight > 0.0:
        if vocab_path.exists():
            ctc_vocab = VietnameseCharCTCVocab.load(vocab_path)
            print(f"[CTC] Loaded existing CTC vocab ({len(ctc_vocab)} chars) from {vocab_path}", flush=True)
        elif (
            args.init_from_checkpoint is not None
            and (args.init_from_checkpoint.parent / "ctc_vocab.json").exists()
        ):
            init_vocab = args.init_from_checkpoint.parent / "ctc_vocab.json"
            ctc_vocab = VietnameseCharCTCVocab.load(init_vocab)
            ctc_vocab.save(vocab_path)
            print(
                f"[CTC] Inherited CTC vocab ({len(ctc_vocab)} chars) from {init_vocab}",
                flush=True,
            )
        else:
            if include_fleurs_train:
                ctc_vocab = VietnameseCharCTCVocab.build_from_train_manifest(train_manifest)
            else:
                vivos_only_texts = [
                    str(r.get("vi_norm") or r.get("vi_raw") or "")
                    for r in load_manifest_jsonl(train_manifest)
                    if not is_fleurs_manifest_row(r)
                ]
                ctc_vocab = VietnameseCharCTCVocab.build_from_texts(vivos_only_texts)
            ctc_vocab.save(vocab_path)
            print(
                f"[CTC] Built CTC vocab strictly from {train_manifest} "
                f"(include_fleurs_train={include_fleurs_train}, {len(ctc_vocab)} chars)",
                flush=True,
            )

    model_name = str(cfg["model"]["pretrained_name"])
    model_dtype = resolve_torch_dtype(str(cfg["model"].get("dtype", "bfloat16")))
    print(f"[MODEL] Loading processor & base Whisper: {model_name} (dtype={model_dtype})", flush=True)

    processor = WhisperProcessor.from_pretrained(model_name)
    try:
        base_model = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=model_dtype)
    except TypeError:
        base_model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=model_dtype)

    if bool(cfg["model"].get("gradient_checkpointing", False)):
        base_model.gradient_checkpointing_enable()
        base_model.config.use_cache = False

    lora_spec = DualLoraSpec.from_config(cfg["lora"])
    droppath_spec = DropPathSpec.from_config(cfg.get("droppath"))
    spec_augment_spec = SpecAugmentSpec.from_config(cfg.get("spec_augment"))
    mt_cfg = cfg.get("multitask", {})

    model = WhisperDualLoraMultiTask.from_base_model(
        base_model=base_model,
        lora_spec=lora_spec,
        droppath_spec=droppath_spec,
        ctc_vocab_size=len(ctc_vocab) if ctc_vocab is not None else 0,
        ctc_weight=ctc_weight,
        ctc_head_dropout=float(mt_cfg.get("ctc_head_dropout", 0.10)),
        ctc_zero_infinity=bool(mt_cfg.get("ctc_zero_infinity", True)),
        label_smoothing=float(mt_cfg.get("label_smoothing", 0.0)),
        spec_augment_spec=spec_augment_spec,
    )

    param_summary = model.parameter_summary()
    print("[MODEL] Parameter & 4-Zone LoRA/DoRA Verification Summary:", flush=True)
    for zname, zinfo in param_summary.get("zones", {}).items():
        print(
            f"  - {zname:20s}: r={zinfo['r']:2d} | alpha={zinfo['alpha']:3d} | "
            f"modules={zinfo['lora_modules']:3d} | params={zinfo['trainable_params']:,}",
            flush=True,
        )
    print(
        f"  - TOTAL TRAINABLE     : {param_summary['total_trainable_params']:,} / "
        f"{param_summary['total_params']:,} ({param_summary['total_trainable_pct']:.4f}%) | "
        f"use_dora={param_summary['use_dora']} | spec_augment={param_summary['spec_augment']['enabled']}",
        flush=True,
    )
    print(json.dumps(param_summary, indent=2), flush=True)
    (args.output_dir / "model_summary.json").write_text(
        json.dumps(param_summary, indent=2) + "\n", encoding="utf-8"
    )

    train_ds = build_train_dataset_from_config(
        cfg=cfg,
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        ctc_vocab=ctc_vocab,
    )
    val_ds = VivosS2TTDataset(
        manifest_path=val_manifest,
        audio_root=audio_root,
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        ctc_vocab=ctc_vocab,
        max_duration_sec=999.0,
        max_samples=int(data_cfg.get("max_val_samples", 0)),
    )

    fleurs_val_ds: VivosS2TTDataset | None = None
    fleurs_val_name = str(data_cfg.get("fleurs_val_manifest", "")).strip()
    if fleurs_val_name and (manifest_dir / fleurs_val_name).exists():
        fleurs_val_ds = VivosS2TTDataset(
            manifest_path=manifest_dir / fleurs_val_name,
            audio_root=Path(data_cfg.get("fleurs_audio_root", audio_root)),
            feature_extractor=processor.feature_extractor,
            tokenizer=processor.tokenizer,
            ctc_vocab=ctc_vocab,
            max_duration_sec=999.0,
            max_samples=int(data_cfg.get("max_val_samples", 0)),
        )
    print(
        f"[DATA] train={len(train_ds)} | vivos_val={len(val_ds)} | "
        f"fleurs_val={len(fleurs_val_ds) if fleurs_val_ds is not None else 0}",
        flush=True,
    )

    gen_cfg = cfg.get("generation", {})
    prefix_ids = get_whisper_forced_prefix_ids(
        processor,
        language=str(gen_cfg.get("language", "vi")),
        task=str(gen_cfg.get("task", "translate")),
    )
    collator = WhisperMultiTaskCollator(
        eos_token_id=int(processor.tokenizer.eos_token_id),
        prefix_token_ids=prefix_ids,
        mask_prefix_in_loss=True,
        include_ctc=(ctc_vocab is not None),
    )

    num_workers = int(data_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["per_device_train_batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["training"]["per_device_eval_batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
    )
    fleurs_val_loader = (
        DataLoader(
            fleurs_val_ds,
            batch_size=int(cfg["training"]["per_device_eval_batch_size"]),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collator,
        )
        if fleurs_val_ds is not None
        else None
    )

    trainer = DualLoraTrainer(
        model=model,
        processor=processor,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        output_dir=args.output_dir,
        fleurs_val_loader=fleurs_val_loader,
    )

    if args.resume_from_checkpoint is not None:
        trainer.load_checkpoint(args.resume_from_checkpoint)
    elif args.init_from_checkpoint is not None:
        model.load_adapter_and_head(args.init_from_checkpoint, map_location=trainer.device)
        print(
            f"[INIT] Initialized adapter & head weights from {args.init_from_checkpoint} (fresh optimizer/scheduler)",
            flush=True,
        )

    summary = trainer.train()
    print(
        f"[TRAIN_DONE] best_epoch={summary['best_epoch']} | "
        f"best_val_unseen_bleu={summary['best_val_unseen_bleu']:.3f} | "
        f"global_step={summary['global_step']}",
        flush=True,
    )

    if args.verify_resume_smoke:
        print("[SMOKE_RESUME] Reloading saved `latest` checkpoint to verify roundtrip...", flush=True)
        trainer.load_checkpoint(args.output_dir / "latest")
        res = trainer.evaluate()
        print(
            f"[SMOKE_RESUME_PASS] val_full_bleu={res['full']['bleu']:.2f} | "
            f"val_unseen_bleu={res['unseen']['bleu']:.2f} | "
            f"rep_rate={res['unseen']['repetition_rate']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
