#!/usr/bin/env python3
"""Weight-Space Ensembling / LoRA Scaling Analysis (WiSE-FT, Wortsman et al., CVPR 2022).

Calibrates gamma in W(gamma) = W_0 + gamma * Delta_W strictly on DEV splits:
  - In-domain dev: VIVOS `val_unseen`
  - Out-of-domain dev: FLEURS `validation` (vi_vn -> en_us)
with ZERO access to `vivos_test` or `fleurs_test` during selection.
Then evaluates standard gamma=0.5 and dev-optimal gamma* on `vivos_test` and `fleurs_test`.
"""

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
    parser = argparse.ArgumentParser(description="WiSE-FT LoRA scaling calibration on dev & test eval.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--gammas", nargs="+", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


def set_lora_scale(model: torch.nn.Module, orig_scales: dict[str, float], gamma: float) -> None:
    for name, mod in model.named_modules():
        if name in orig_scales:
            mod.scaling["default"] = orig_scales[name] * gamma


@torch.inference_mode()
def eval_loader_metrics(
    wrapper: WhisperDualLoraMultiTask,
    processor: Any,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    gen_cfg: dict[str, Any],
) -> dict[str, Any]:
    wrapper.eval()
    gen_kwargs: dict[str, Any] = {
        "language": str(gen_cfg.get("language", "vi")),
        "task": str(gen_cfg.get("task", "translate")),
        "num_beams": int(gen_cfg.get("num_beams", 4)),
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 128)),
    }
    if getattr(wrapper.whisper, "generation_config", None) is not None:
        wrapper.whisper.generation_config.max_length = None

    preds, refs, seen = [], [], []
    prev = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        for batch in loader:
            feats = batch["input_features"].to(device=device, dtype=dtype)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                ids = wrapper.generate(input_features=feats, **gen_kwargs)
            preds.extend(
                t.strip()
                for t in processor.batch_decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
            )
            refs.extend(batch["en_refs"])
            seen.extend(batch["is_seen_in_train"])
    finally:
        hf_logging.set_verbosity(prev)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    full = compute_s2tt_metrics(preds, refs)
    out: dict[str, Any] = {"full": full}
    unseen_idx = [i for i, s in enumerate(seen) if not s]
    if unseen_idx and len(unseen_idx) < len(preds):
        out["unseen"] = compute_s2tt_metrics(
            [preds[i] for i in unseen_idx], [refs[i] for i in unseen_idx]
        )
    return out


def harmonic_mean(a: float, b: float) -> float:
    return (2.0 * a * b / (a + b)) if (a + b) > 0 else 0.0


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
    try:
        base = WhisperForConditionalGeneration.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        base = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)

    wrapper = WhisperDualLoraMultiTask.from_base_model(
        base_model=base,
        lora_spec=DualLoraSpec.from_config(cfg["lora"]),
        droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
        ctc_vocab_size=0,
        ctc_weight=0.0,
    )
    wrapper.load_adapter_and_head(args.checkpoint_dir, map_location="cpu")
    wrapper.to(device).eval()

    orig_scales = {
        n: float(m.scaling["default"])
        for n, m in wrapper.whisper.named_modules()
        if isinstance(getattr(m, "scaling", None), dict) and "default" in m.scaling
    }

    data_cfg = cfg["data"]
    gen_cfg = cfg.get("generation", {})

    vivos_val = VivosS2TTDataset(
        manifest_path=Path(data_cfg["manifest_dir"]) / data_cfg.get("val_manifest", "val.jsonl"),
        audio_root=Path(data_cfg["vivos_audio_root"]),
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        ctc_vocab=None,
    )
    vivos_val_ld = DataLoader(
        vivos_val, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_eval_batch
    )

    fleurs_dev = FleursViEnDataset(processor.feature_extractor, split="validation")
    fleurs_dev_ld = DataLoader(
        fleurs_dev, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_eval_batch
    )

    dev_sweep: list[dict[str, Any]] = []
    best_gamma = 0.5
    best_hmean = -1.0

    for g in args.gammas:
        set_lora_scale(wrapper.whisper, orig_scales, g)
        vv = eval_loader_metrics(wrapper, processor, vivos_val_ld, device, dtype, gen_cfg)
        fd = eval_loader_metrics(wrapper, processor, fleurs_dev_ld, device, dtype, gen_cfg)
        id_bleu = float(vv.get("unseen", vv["full"])["bleu"])
        ood_bleu = float(fd["full"]["bleu"])
        hmean = round(harmonic_mean(id_bleu, ood_bleu), 3)
        entry = {
            "gamma": g,
            "vivos_val_unseen_bleu": id_bleu,
            "fleurs_dev_bleu": ood_bleu,
            "fleurs_dev_chrf2": fd["full"]["chrf2"],
            "dev_harmonic_bleu": hmean,
        }
        dev_sweep.append(entry)
        print(
            f"[WISE_FT_DEV] gamma={g:.2f} | vivos_val_unseen={id_bleu:.2f} | "
            f"fleurs_dev={ood_bleu:.2f} (chrF++={fd['full']['chrf2']:.2f}) | H-BLEU={hmean:.3f}",
            flush=True,
        )
        if hmean > best_hmean:
            best_hmean = hmean
            best_gamma = g

    # Evaluate standard gamma=0.5, dev-selected gamma*, and gamma=1.0 on held-out test sets
    vivos_test = VivosS2TTDataset(
        manifest_path=Path(data_cfg["manifest_dir"]) / data_cfg.get("test_manifest", "test.jsonl"),
        audio_root=Path(data_cfg["vivos_audio_root"]),
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        ctc_vocab=None,
    )
    vivos_test_ld = DataLoader(
        vivos_test, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_eval_batch
    )
    fleurs_test = FleursViEnDataset(processor.feature_extractor, split="test")
    fleurs_test_ld = DataLoader(
        fleurs_test, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_eval_batch
    )

    eval_gammas = sorted({round(best_gamma, 2), 0.5, 1.0})
    test_results: dict[str, Any] = {}
    for g in eval_gammas:
        set_lora_scale(wrapper.whisper, orig_scales, g)
        vt = eval_loader_metrics(wrapper, processor, vivos_test_ld, device, dtype, gen_cfg)
        ft = eval_loader_metrics(wrapper, processor, fleurs_test_ld, device, dtype, gen_cfg)
        test_results[f"gamma_{g:.2f}"] = {"gamma": g, "vivos_test": vt, "fleurs_test": ft}
        print(
            f"[WISE_FT_TEST] gamma={g:.2f} | vivos_test_unseen={vt['unseen']['bleu']:.2f} | "
            f"fleurs_test={ft['full']['bleu']:.2f} (chrF++={ft['full']['chrf2']:.2f}, rep={ft['full']['repetition_rate']:.2f}%)",
            flush=True,
        )

    summary = {
        "run_id": cfg["experiment"]["run_id"],
        "best_dev_gamma": best_gamma,
        "best_dev_harmonic_bleu": best_hmean,
        "dev_sweep": dev_sweep,
        "test_results": test_results,
    }
    (args.output_dir / "wise_ft_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== WISE-FT COMPLETE ===")


if __name__ == "__main__":
    main()
