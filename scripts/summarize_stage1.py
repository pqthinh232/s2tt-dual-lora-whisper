#!/usr/bin/env python3
"""Compile Stage-1 Clean PEFT & Function-Aware Selective LoRA results alongside Round-1 baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROUND1_ANCHOR_ROWS: list[dict[str, Any]] = [
    {
        "group": "Baseline",
        "run_id": "zero_shot_whisper",
        "name": "Zero-Shot Whisper-large-v3",
        "trainable_params": 0,
        "vivos_unseen_bleu": 18.65,
        "vivos_full_bleu": 17.99,
        "fleurs_bleu": 19.91,
        "fleurs_chrfpp": 45.45,
        "fleurs_rep": 3.03,
        "encoder_drift_l2": 0.0000,
        "cross_modal_cka": 0.2458,
    },
    {
        "group": "Baseline",
        "run_id": "cascaded",
        "name": "Cascaded (PhoWhisper-large + NLLB-600M)",
        "trainable_params": None,
        "vivos_unseen_bleu": 19.37,
        "vivos_full_bleu": 19.64,
        "fleurs_bleu": 23.02,
        "fleurs_chrfpp": 49.52,
        "fleurs_rep": 1.98,
        "encoder_drift_l2": None,
        "cross_modal_cka": None,
    },
    {
        "group": "Baseline",
        "run_id": "seamless_m4t",
        "name": "SeamlessM4T-v2-large (Zero-Shot)",
        "trainable_params": None,
        "vivos_unseen_bleu": 22.65,
        "vivos_full_bleu": 22.56,
        "fleurs_bleu": 25.49,
        "fleurs_chrfpp": 50.61,
        "fleurs_rep": 1.63,
        "encoder_drift_l2": None,
        "cross_modal_cka": None,
    },
    {
        "group": "Round1-Ref",
        "run_id": "abl_no_ctc_r16_r64_dp01",
        "name": "Round-1 Ref: r16/r64 w/o CTC (DP=0.1, alpha=r)",
        "trainable_params": 47_185_920,
        "vivos_unseen_bleu": 22.74,
        "vivos_full_bleu": 24.46,
        "fleurs_bleu": 21.77,
        "fleurs_chrfpp": 47.40,
        "fleurs_rep": 1.52,
        "encoder_drift_l2": None,
        "cross_modal_cka": None,
    },
]

STAGE1_RUN_SPECS: list[tuple[str, str, str]] = [
    ("Batch1", "clean_uniform_r16", "B1: Clean Uniform r16/r16"),
    ("Batch1", "clean_uniform_r48", "B1: Clean Uniform r48/r48 (Param-Matched)"),
    ("Batch1", "clean_reverse_r64_r16", "B1: Clean Reverse r64/r16 (Enc-Heavy)"),
    ("Batch1", "clean_asym_r32_r8", "B1: Clean Compact r32/r8 (Enc-Heavy)"),
    ("Batch1", "clean_asym_r16_r64", "B1: Clean Decoder-Heavy r16/r64 (Pure Ref)"),
    ("Batch2", "exp_selective_v1_freeze_self_specaug", "**B2: Selective v1 (0/32 | 32/0 + SpecAug)**"),
    ("Batch2", "exp_selective_v2_low_self_specaug", "**B2: Selective v2 (0/32 | 32/4 + SpecAug)**"),
    ("Batch2", "exp_selective_v3_enc_low4_self4_specaug", "**B2: Selective v3 (4/32 | 32/4 + SpecAug)**"),
    ("Batch2", "abl_selective_v2_no_specaug", "B2 Abl: Selective v2 w/o SpecAugment"),
    ("Batch3", "exp_selective_v2_dora", "**B3: Selective v2 + DoRA**"),
    ("Batch3", "exp_selective_v2_difflr", "**B3: Selective v2 + DiffLR (1e-4 / 5e-5)**"),
]


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except Exception:
        return str(val)


def fmt_params(val: Any) -> str:
    if val is None:
        return "—"
    n = int(val)
    if n == 0:
        return "0"
    return f"{n / 1e6:.2f}M"


def main() -> None:
    p = argparse.ArgumentParser(description="Compile Stage-1 master comparison Markdown & JSON table.")
    p.add_argument("--stage1_root", type=Path, required=True, help="Directory holding eval_<run_id> and dynamics/.")
    p.add_argument("--output_prefix", type=Path, required=True, help="Output file prefix (writes .md and .json).")
    args = p.parse_args()

    dynamics_dir = args.stage1_root / "dynamics"
    rows: list[dict[str, Any]] = [dict(r) for r in ROUND1_ANCHOR_ROWS]

    for batch_tag, run_id, label in STAGE1_RUN_SPECS:
        ev = load_json_if_exists(args.stage1_root / f"eval_{run_id}" / "eval_metrics.json")
        dyn = load_json_if_exists(dynamics_dir / f"dynamics_{run_id}.json")
        if not ev and not dyn:
            continue
        vu = (ev or {}).get("vivos_test", {}).get("unseen", {})
        vf = (ev or {}).get("vivos_test", {}).get("full", {})
        ff = (ev or {}).get("fleurs_test", {}).get("full", {})
        ft_d = (dyn or {}).get("finetuned", {})

        rows.append(
            {
                "group": batch_tag,
                "run_id": run_id,
                "name": label,
                "trainable_params": (ev or {}).get("trainable_params"),
                "vivos_unseen_bleu": vu.get("bleu"),
                "vivos_full_bleu": vf.get("bleu"),
                "fleurs_bleu": ff.get("bleu"),
                "fleurs_chrf": ff.get("chrf"),
                "fleurs_chrfpp": ff.get("chrfpp", ff.get("chrf2")),
                "fleurs_rep": ff.get("repetition_rate"),
                "encoder_drift_l2": ft_d.get("encoder_drift_l2"),
                "cross_modal_cka": ft_d.get("cross_modal_cka"),
            }
        )

    md_lines = [
        "# Stage-1 Results: Clean PEFT Ablation & Function-Aware Selective LoRA (Hybrid 22.3h)",
        "",
        "| System / Configuration | Trainable Params | VIVOS Unseen BLEU | VIVOS Full BLEU | FLEURS BLEU | FLEURS chrF++ | FLEURS Rep% | Encoder Drift L2 | Cross-Modal CKA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['name']} | {fmt_params(r['trainable_params'])} | "
            f"{fmt(r['vivos_unseen_bleu'])} | {fmt(r['vivos_full_bleu'])} | "
            f"{fmt(r['fleurs_bleu'])} | {fmt(r['fleurs_chrfpp'])} | "
            f"{fmt(r['fleurs_rep'])} | {fmt(r['encoder_drift_l2'], 4)} | "
            f"{fmt(r['cross_modal_cka'], 4)} |"
        )

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    md_text = "\n".join(md_lines) + "\n"
    args.output_prefix.with_suffix(".md").write_text(md_text, encoding="utf-8")
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps({"stage1_results": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
