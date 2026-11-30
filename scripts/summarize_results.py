#!/usr/bin/env python3
"""Aggregate all completed Baseline, Main, Ablation, and Information Dynamics JSONs into a clean Markdown & JSON table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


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


def main() -> None:
    p = argparse.ArgumentParser(description="Compile master S2TT evaluation & dynamics tables.")
    p.add_argument("--eval_root", type=Path, required=True, help="Directory holding eval_<run_id> folders.")
    p.add_argument("--baselines_dir", type=Path, required=True, help="Directory holding baseline JSONs.")
    p.add_argument("--dynamics_dir", type=Path, required=True, help="Directory holding dynamics JSONs.")
    p.add_argument("--output_prefix", type=Path, required=True, help="Output file prefix (writes .md and .json).")
    args = p.parse_args()

    rows: list[dict[str, Any]] = []

    # 1. External Baselines
    baseline_specs = [
        ("zero_shot_whisper", "Zero-Shot Whisper-large-v3"),
        ("seamless_m4t", "SeamlessM4T-v2-large (Zero-Shot)"),
        ("cascaded", "Cascaded (PhoWhisper-large + NLLB-600M)"),
    ]
    for key, label in baseline_specs:
        vt = load_json_if_exists(args.baselines_dir / f"{key}_vivos_test_metrics.json")
        ft = load_json_if_exists(args.baselines_dir / f"{key}_fleurs_test_metrics.json")
        if vt or ft:
            vu = (vt or {}).get("unseen_metrics") or (vt or {}).get("metrics") or {}
            vf = (vt or {}).get("metrics") or {}
            ff = (ft or {}).get("metrics") or {}
            rows.append(
                {
                    "group": "Baseline",
                    "name": label,
                    "vivos_unseen_bleu": vu.get("bleu"),
                    "vivos_unseen_chrfpp": vu.get("chrfpp", vu.get("chrf2")),
                    "vivos_full_bleu": vf.get("bleu"),
                    "fleurs_bleu": ff.get("bleu"),
                    "fleurs_chrf": ff.get("chrf"),
                    "fleurs_chrfpp": ff.get("chrfpp", ff.get("chrf2")),
                    "fleurs_rep": ff.get("repetition_rate"),
                }
            )

    # 2. Main Proposed + 7 Ceteris-Paribus Ablations
    run_specs = [
        ("exp_dual_lora_r16_r64_dp01_ctc01", "**Proposed Dual-LoRA (r16/r64 + DP0.1 + CTC0.1)**"),
        ("abl_uniform_r48_matched_dp01_ctc01", "Ablation: Uniform r48/r48 (47.19M Param-Matched)"),
        ("abl_uniform_r16_dp01_ctc01", "Ablation: Uniform Small r16/r16"),
        ("abl_uniform_r64_dp01_ctc01", "Ablation: Uniform Large r64/r64"),
        ("abl_reverse_r64_r16_dp01_ctc01", "Ablation: Reverse Asymmetric r64/r16"),
        ("abl_freeze_enc_r0_r64_dp01_ctc01", "Ablation: Frozen Encoder r0/r64"),
        ("abl_no_droppath_r16_r64_ctc01", "Ablation: w/o Decoder LoRA DropPath"),
        ("abl_no_ctc_r16_r64_dp01", "Ablation: w/o Multi-Task Vi-Char CTC"),
    ]
    for run_id, label in run_specs:
        ev = load_json_if_exists(args.eval_root / f"eval_{run_id}" / "eval_metrics.json")
        if ev:
            vu = ev.get("vivos_test", {}).get("unseen", {})
            vf = ev.get("vivos_test", {}).get("full", {})
            ff = ev.get("fleurs_test", {}).get("full", {})
            rows.append(
                {
                    "group": "LoRA",
                    "run_id": run_id,
                    "name": label,
                    "vivos_unseen_bleu": vu.get("bleu"),
                    "vivos_unseen_chrfpp": vu.get("chrfpp", vu.get("chrf2")),
                    "vivos_full_bleu": vf.get("bleu"),
                    "fleurs_bleu": ff.get("bleu"),
                    "fleurs_chrf": ff.get("chrf"),
                    "fleurs_chrfpp": ff.get("chrfpp", ff.get("chrf2")),
                    "fleurs_rep": ff.get("repetition_rate"),
                }
            )

    # 3. Information Dynamics
    dyn_rows: list[dict[str, Any]] = []
    frozen_added = False
    for run_id, label in run_specs[:6]:
        dj = load_json_if_exists(args.dynamics_dir / f"dynamics_{run_id}.json")
        if dj:
            if not frozen_added and "frozen_whisper" in dj:
                fw = dj["frozen_whisper"]
                dyn_rows.append(
                    {
                        "name": "Frozen Whisper-large-v3 (Zero-Shot)",
                        "cross_modal_cka": fw.get("cross_modal_cka"),
                        "modality_gap_l2": fw.get("modality_gap_l2"),
                        "encoder_retention_cka": 1.0,
                        "encoder_drift_l2": 0.0,
                    }
                )
                frozen_added = True
            ft_d = dj.get("finetuned", {})
            dyn_rows.append(
                {
                    "name": label,
                    "cross_modal_cka": ft_d.get("cross_modal_cka"),
                    "modality_gap_l2": ft_d.get("modality_gap_l2"),
                    "encoder_retention_cka": ft_d.get("encoder_retention_cka"),
                    "encoder_drift_l2": ft_d.get("encoder_drift_l2"),
                }
            )

    md_lines = [
        "# Master Experimental Results (Hybrid 22.3h Low-Resource Vi->En S2TT)",
        "",
        "## Table 1 & 2: Translation Quality & Anti-Hallucination",
        "",
        "| System / Configuration | VIVOS Unseen BLEU | VIVOS Unseen chrF++ | VIVOS Full BLEU | FLEURS BLEU | FLEURS chrF | FLEURS chrF++ | FLEURS Rep (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['name']} | {fmt(r['vivos_unseen_bleu'])} | {fmt(r['vivos_unseen_chrfpp'])} | "
            f"{fmt(r['vivos_full_bleu'])} | {fmt(r['fleurs_bleu'])} | {fmt(r['fleurs_chrf'])} | "
            f"{fmt(r['fleurs_chrfpp'])} | {fmt(r['fleurs_rep'])} |"
        )

    if dyn_rows:
        md_lines.extend(
            [
                "",
                "## Table 3: Information Dynamics on FLEURS (vi_vn -> en_us)",
                "",
                "| Configuration | Cross-Modal CKA (↑) | Modality Gap L2 (↓) | Encoder Retention CKA (↑) | Encoder Drift L2 (↓) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for d in dyn_rows:
            md_lines.append(
                f"| {d['name']} | {fmt(d['cross_modal_cka'], 4)} | {fmt(d['modality_gap_l2'], 4)} | "
                f"{fmt(d['encoder_retention_cka'], 4)} | {fmt(d['encoder_drift_l2'], 4)} |"
            )

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    md_text = "\n".join(md_lines) + "\n"
    args.output_prefix.with_suffix(".md").write_text(md_text, encoding="utf-8")
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps({"s2tt_results": rows, "information_dynamics": dyn_rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
