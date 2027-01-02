#!/usr/bin/env python3
"""Paper-grade post-hoc evaluation across saved prediction JSONLs (zero Whisper re-decoding):
  1. Neural semantic evaluation via `Unbabel/wmt22-comet-da` (exact Vietnamese `src`, predicted `mt`, gold `ref`)
     on `FLEURS-test` (857 human-translated utterances) and `VIVOS-test Unseen` (579 utterances).
  2. Paired Bootstrap Resampling (`sacrebleu.significance.PairedTest`, `test_type="bs"`, 1,000 resamples)
     for BLEU and chrF++ (plus segment-level COMET paired bootstrap p-value), comparing the proposed
     `Selective v2 + DoRA` (`exp_selective_v2_dora`) against:
       - `zero_shot_whisper` (`Zero-Shot Whisper-large-v3`)
       - `fair_uniform_r16_specaug_dora` (`Fair Uniform r16 + SpecAug + DoRA`)
       - `fair_uniform_r48_specaug_dora` (`Fair Uniform r48 + SpecAug + DoRA`)
       - `fair_reverse_r64_r16_specaug_dora` (`Fair Reverse r64/r16 + SpecAug + DoRA`)
       - `cascaded` (`Cascaded PhoWhisper-large + NLLB-600M`)
       - `seamless_m4t` (`SeamlessM4T-v2-large`)
     as well as all other discovered Stage-1 / OOD runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.training.metrics import compute_repetition_metrics

# Canonical display names and ordering for publication tables
KNOWN_SYSTEMS: list[tuple[str, str]] = [
    ("zero_shot_whisper", "Zero-Shot Whisper-large-v3"),
    ("cascaded", "Cascaded (PhoWhisper-large + NLLB-600M)"),
    ("seamless_m4t", "SeamlessM4T-v2-large (Zero-Shot)"),
    ("abl_no_ctc_r16_r64_dp01", "Round-1 Ref: r16/r64 w/o CTC (DP=0.1, alpha=r)"),
    ("clean_uniform_r16", "B1: Clean Uniform r16/r16"),
    ("clean_uniform_r48", "B1: Clean Uniform r48/r48"),
    ("clean_reverse_r64_r16", "B1: Clean Reverse r64/r16"),
    ("clean_asym_r32_r8", "B1: Clean Compact r32/r8"),
    ("clean_asym_r16_r64", "B1: Clean Decoder-Heavy r16/r64"),
    ("exp_selective_v1_freeze_self_specaug", "B2: Selective v1 (0/32, 32/0 + SpecAug)"),
    ("exp_selective_v2_low_self_specaug", "B2: Selective v2 (0/32, 32/4 + SpecAug)"),
    ("exp_selective_v3_enc_low4_self4_specaug", "B2: Selective v3 (4/32, 32/4 + SpecAug)"),
    ("abl_selective_v2_no_specaug", "B2 Abl: Selective v2 w/o SpecAugment"),
    ("exp_selective_v2_difflr", "B3: Selective v2 + DiffLR (1e-4 / 5e-5)"),
    ("fair_uniform_r16_specaug_dora", "Fair Uniform r16/r16 + SpecAug + DoRA"),
    ("fair_uniform_r48_specaug_dora", "Fair Uniform r48/r48 + SpecAug + DoRA"),
    ("fair_reverse_r64_r16_specaug_dora", "Fair Reverse r64/r16 + SpecAug + DoRA"),
    ("ood_selective_v2_dora_vivos_only", "True OOD (Stage-1): Selective v2 + DoRA (VIVOS-Only, 0% FLEURS)"),
    ("exp_selective_v2_dora", "Stage-1 Anchor: Selective v2 + DoRA (22.3h Constrained)"),
    ("s2_constrained_selective_dora_cka", "S2-Constrained: Selective v2 + DoRA + CAFE-CKA (22.3h Only)"),
    ("s2_kd1_e2e_naive", "S2-KD1: +60h Single-Teacher A (SeamlessM4T, Unweighted)"),
    ("s2_kd2_cascaded_naive", "S2-KD2: +60h Single-Teacher B (Cascaded+Hy-MT3, Unweighted)"),
    ("s2_kd3_cp_select_unweighted", "S2-KD3: +60h Cross-Paradigm Selection (Unweighted)"),
    ("s2_kd4_cpqwd", "S2-KD4: +60h CP-QWD Soft-Weighted Distillation"),
    ("s2_kd5_cpqwd_cafe_cka", "**S2-KD5 (Proposed): +60h CP-QWD + 50Hz CAFE-CKA (enc_high)**"),
    ("s2_kd5_true_ood_no_fleurs", "**S2-True-OOD: VIVOS + 60h CP-QWD + CAFE-CKA (0% FLEURS)**"),
    ("s2_diag_pure_open60h_ood", "**S2-Diag-1 (Pure True OOD): 53.3h CP-QWD Only (0% VIVOS, 0% FLEURS)**"),
    ("s2_diag_clean_mix_1x_fleurs_cpqwd", "**S2-Diag-2 (Balanced Mix): 1x FLEURS + 53.3h Mean-Norm CP-QWD**"),
    ("s2_diag_highcap_ffn_cpqwd", "**S2-Diag-3 (High-Cap DoRA+FFN): 1x FLEURS + 53.3h Mean-Norm CP-QWD**"),
]

PRIMARY_SIGTEST_TARGETS: list[str] = [
    "zero_shot_whisper",
    "fair_uniform_r16_specaug_dora",
    "fair_uniform_r48_specaug_dora",
    "fair_reverse_r64_r16_specaug_dora",
    "cascaded",
    "seamless_m4t",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def discover_prediction_files(
    stage1_root: Path,
    baselines_dirs: list[Path],
    extra_eval_roots: list[Path],
) -> dict[str, dict[str, Path]]:
    """
    Locate `fleurs_test` and `vivos_test` JSONL prediction files for every available baseline and run.
    Returns mapping: `run_id -> {"fleurs_test": Path, "vivos_test": Path}`.
    """
    found: dict[str, dict[str, Path]] = {}

    # 1. External baselines (`{baseline}_{benchmark}_preds.jsonl`)
    for bdir in baselines_dirs:
        if not bdir.exists():
            continue
        for bl in ("zero_shot_whisper", "cascaded", "seamless_m4t"):
            for bm in ("fleurs_test", "vivos_test"):
                cand = bdir / f"{bl}_{bm}_preds.jsonl"
                if cand.exists():
                    found.setdefault(bl, {})[bm] = cand

    # 2. Eval directories (`eval_<run_id>/{benchmark}_preds.jsonl`)
    # Search extra roots first so primary `stage1_root` takes precedence if duplicated
    for root in [*extra_eval_roots, stage1_root]:
        if not root.exists():
            continue
        for eval_dir in sorted(root.glob("eval_*")):
            if not eval_dir.is_dir() or eval_dir.name == "eval_baselines":
                continue
            run_id = eval_dir.name[len("eval_") :]
            for bm in ("fleurs_test", "vivos_test"):
                cand = eval_dir / f"{bm}_preds.jsonl"
                if cand.exists():
                    found.setdefault(run_id, {})[bm] = cand

    return found


def load_canonical_benchmark(
    benchmark: str,
    manifest_path: Path | None,
    fallback_pred_path: Path | None,
) -> list[dict[str, str]]:
    """
    Build ordered canonical list of `[{"utt_id": ..., "src": ..., "ref": ...}]`.
    - For `fleurs_test`: all utterances (857), preserving original Vietnamese `vi_raw` if manifest exists.
    - For `vivos_test_unseen`: strictly utterances with `is_seen_in_train == False` (579).
    """
    items: list[dict[str, str]] = []
    if manifest_path is not None and manifest_path.exists():
        for row in read_jsonl(manifest_path):
            if benchmark == "vivos_test_unseen" and bool(row.get("is_seen_in_train", False)):
                continue
            src = str(row.get("vi_raw") or row.get("vi_norm") or "").strip()
            ref = str(row.get("en") or row.get("ref") or "").strip()
            items.append({"utt_id": str(row["utt_id"]), "src": src, "ref": ref})
        return items

    if fallback_pred_path is not None and fallback_pred_path.exists():
        for row in read_jsonl(fallback_pred_path):
            if benchmark == "vivos_test_unseen" and bool(row.get("is_seen_in_train", False)):
                continue
            src = str(row.get("vi_raw") or row.get("vi_norm") or "").strip()
            ref = str(row.get("ref") or row.get("en") or "").strip()
            items.append({"utt_id": str(row["utt_id"]), "src": src, "ref": ref})
        return items

    raise FileNotFoundError(
        f"Cannot resolve canonical utterances for {benchmark}: manifest={manifest_path}, fallback={fallback_pred_path}"
    )


def load_preds_by_id(pred_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in read_jsonl(pred_path):
        uid = str(row["utt_id"])
        out[uid] = str(row.get("pred", "")).strip()
    return out


def _patch_comet_encoder_for_transformers5(comet_model: Any) -> None:
    """
    Fix `unbabel-comet` compatibility with `transformers>=5.0`:
    `XLMRobertaModel(add_pooling_layer=False, return_dict=False, output_hidden_states=True)`
    returns a 2-tuple `(last_hidden_state, hidden_states)` in transformers 5.x, whereas
    `comet/encoders/xlmr.py` unpacks 3 values: `last_hidden_states, _, all_layers = self.model(...)`.
    """
    enc = getattr(comet_model, "encoder", None)
    hf_backbone = getattr(enc, "model", None)
    if hf_backbone is None:
        return

    orig_forward = hf_backbone.forward

    def _compat_forward(*args: Any, **kwargs: Any) -> Any:
        out = orig_forward(*args, **kwargs)
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], tuple):
            return (out[0], None, out[1])
        return out

    hf_backbone.forward = _compat_forward


class CometScorer:
    """Loads `Unbabel/wmt22-comet-da` once and scores multiple runs efficiently."""

    def __init__(self, model_name: str = "Unbabel/wmt22-comet-da", batch_size: int = 64) -> None:
        import torch
        from comet import download_model, load_from_checkpoint

        self.model_name = model_name
        self.batch_size = batch_size
        self.gpus = 1 if torch.cuda.is_available() else 0
        if self.gpus > 0 and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        print(f"[COMET] Loading {model_name} (gpus={self.gpus}, batch_size={batch_size}) ...", flush=True)
        ckpt_path = download_model(model_name)
        try:
            self.model = load_from_checkpoint(ckpt_path)
        except Exception as exc:
            if "weights_only" not in str(exc) and "WeightsUnpickler" not in str(exc):
                raise
            # PyTorch 2.6+ defaults torch.load(weights_only=True); allow trusted HF COMET checkpoint loading
            orig_load = torch.load

            def _compat_load(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("weights_only", False)
                return orig_load(*args, **kwargs)

            torch.load = _compat_load  # type: ignore[assignment]
            try:
                self.model = load_from_checkpoint(ckpt_path)
            finally:
                torch.load = orig_load  # type: ignore[assignment]
        _patch_comet_encoder_for_transformers5(self.model)
        self.model.eval()

    def score(self, sources: list[str], predictions: list[str], references: list[str]) -> tuple[float, list[float]]:
        data = [{"src": s, "mt": p, "ref": r} for s, p, r in zip(sources, predictions, references)]
        try:
            out = self.model.predict(
                data,
                batch_size=self.batch_size,
                gpus=self.gpus,
                num_workers=0,
                progress_bar=False,
            )
        except TypeError:
            out = self.model.predict(data, batch_size=self.batch_size, gpus=self.gpus)

        if hasattr(out, "system_score"):
            seg_scores = [float(x) * 100.0 for x in out.scores]
            sys_score = float(out.system_score) * 100.0
        else:
            seg_raw, sys_raw = out
            seg_scores = [float(x) * 100.0 for x in seg_raw]
            sys_score = float(sys_raw) * 100.0
        return sys_score, seg_scores


def paired_bootstrap_scalar_mean(
    anchor_seg: list[float],
    cand_seg: list[float],
    n_samples: int = 1000,
    seed: int = 12345,
) -> tuple[float, float]:
    """
    Two-sided paired bootstrap resampling test on segment-level scores (e.g. COMET),
    replicating SacreBLEU `_paired_bs_test` statistics and 95% CI estimation.
    Returns `(p_value, ci95_cand)`.
    """
    a = np.asarray(anchor_seg, dtype=np.float64)
    b = np.asarray(cand_seg, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Segment length mismatch for scalar bootstrap: {len(a)} vs {len(b)}")

    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(a), size=(n_samples, len(a)), replace=True)
    scores_a = a[idxs].mean(axis=1)
    scores_b = b[idxs].mean(axis=1)

    sorted_b = np.sort(scores_b)
    low_i = n_samples // 40
    high_i = max(low_i, n_samples - low_i - 1)
    ci95 = float(0.5 * (sorted_b[high_i] - sorted_b[low_i]))

    if np.allclose(a, b):
        return 1.0, ci95

    real_diff = float(abs(a.mean() - b.mean()))
    sample_diffs = np.abs(scores_b - scores_a)
    centered = sample_diffs - sample_diffs.mean()
    c = int(np.sum(centered > real_diff))
    p_val = float((c + 1) / (n_samples + 1))
    return p_val, ci95


def run_sacrebleu_paired_bootstrap(
    anchor_id: str,
    ordered_preds: dict[str, list[str]],
    references: list[str],
    n_bootstrap: int = 1000,
    seed: int = 12345,
) -> dict[str, Any]:
    """
    Run SacreBLEU's official `PairedTest(..., test_type='bs')` (identical to `sacrebleu --paired-bs`)
    for BLEU and chrF++ (`word_order=2`), anchored on `anchor_id`.
    """
    if anchor_id not in ordered_preds:
        raise KeyError(f"Anchor system {anchor_id!r} missing from predictions: {list(ordered_preds)}")

    named_systems: list[tuple[str, list[str]]] = [(anchor_id, ordered_preds[anchor_id])]
    for rid, preds in ordered_preds.items():
        if rid != anchor_id:
            named_systems.append((rid, preds))

    prev_seed = os.environ.get("SACREBLEU_SEED")
    os.environ["SACREBLEU_SEED"] = str(seed)
    try:
        pt = PairedTest(
            named_systems=named_systems,
            metrics={"bleu": BLEU(), "chrfpp": CHRF(word_order=2)},
            references=[references],
            test_type="bs",
            n_samples=n_bootstrap,
            n_jobs=1,
        )
        signatures, scores = pt()
    finally:
        if prev_seed is None:
            os.environ.pop("SACREBLEU_SEED", None)
        else:
            os.environ["SACREBLEU_SEED"] = prev_seed

    bleu_key = next(k for k in scores if k.lower().startswith("bleu"))
    chrf_key = next(k for k in scores if "chrf" in k.lower())

    sys_names = list(scores["System"])
    bleu_results = scores[bleu_key]
    chrf_results = scores[chrf_key]

    by_system: dict[str, dict[str, Any]] = {}
    anchor_bleu = float(bleu_results[0].score)
    anchor_chrfpp = float(chrf_results[0].score)

    for idx, rid in enumerate(sys_names):
        rb = bleu_results[idx]
        rc = chrf_results[idx]
        b_score = float(rb.score)
        c_score = float(rc.score)
        is_identical_to_anchor = idx > 0 and ordered_preds[rid] == ordered_preds[anchor_id]
        p_b = None if rb.p_value is None else (1.0 if is_identical_to_anchor else float(rb.p_value))
        p_c = None if rc.p_value is None else (1.0 if is_identical_to_anchor else float(rc.p_value))
        by_system[rid] = {
            "bleu": round(b_score, 3),
            "bleu_mean_bs": None if rb.mean is None else round(float(rb.mean), 3),
            "bleu_ci95": None if rb.ci is None else round(float(rb.ci), 3),
            "delta_bleu_anchor_minus_sys": round(anchor_bleu - b_score, 3),
            "bleu_p_value": None if p_b is None else round(p_b, 6),
            "bleu_sig_p05": None if p_b is None else bool(p_b < 0.05),
            "bleu_sig_p01": None if p_b is None else bool(p_b < 0.01),
            "chrfpp": round(c_score, 3),
            "chrfpp_mean_bs": None if rc.mean is None else round(float(rc.mean), 3),
            "chrfpp_ci95": None if rc.ci is None else round(float(rc.ci), 3),
            "delta_chrfpp_anchor_minus_sys": round(anchor_chrfpp - c_score, 3),
            "chrfpp_p_value": None if p_c is None else round(p_c, 6),
            "chrfpp_sig_p05": None if p_c is None else bool(p_c < 0.05),
            "chrfpp_sig_p01": None if p_c is None else bool(p_c < 0.01),
        }

    return {
        "anchor_run_id": anchor_id,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "signatures": {k: str(v) for k, v in signatures.items()},
        "systems": by_system,
    }


def evaluate_benchmark_posthoc(
    benchmark_key: str,
    pred_file_key: str,
    manifest_path: Path | None,
    discovered: dict[str, dict[str, Path]],
    anchor_id: str,
    comet_scorer: CometScorer | None,
    n_bootstrap: int = 1000,
    seed: int = 12345,
) -> dict[str, Any]:
    available_runs = {rid: paths[pred_file_key] for rid, paths in discovered.items() if pred_file_key in paths}
    if not available_runs:
        return {"status": "no_predictions_found", "num_samples": 0, "systems": {}}

    fallback_path = available_runs.get(anchor_id) or next(iter(available_runs.values()))
    canonical = load_canonical_benchmark(benchmark_key, manifest_path, fallback_path)

    # Order systems cleanly: KNOWN_SYSTEMS first, then any additional discovered systems (e.g. multi-seed)
    known_map = dict(KNOWN_SYSTEMS)
    ordered_ids = [rid for rid, _ in KNOWN_SYSTEMS if rid in available_runs]
    for rid in sorted(available_runs):
        if rid not in ordered_ids:
            ordered_ids.append(rid)

    preds_by_run: dict[str, dict[str, str]] = {rid: load_preds_by_id(available_runs[rid]) for rid in ordered_ids}

    # Verify utterance alignment across systems; require 100% canonical match for included systems
    canonical_ids = [item["utt_id"] for item in canonical]
    aligned_preds: dict[str, list[str]] = {}
    skipped_runs: dict[str, str] = {}
    for rid, pmap in preds_by_run.items():
        missing = [u for u in canonical_ids if u not in pmap]
        if missing:
            skipped_runs[rid] = f"missing {len(missing)}/{len(canonical_ids)} canonical utt_ids"
            print(f"[WARN] Skipping {rid} on {benchmark_key}: {skipped_runs[rid]}", flush=True)
            continue
        aligned_preds[rid] = [pmap[u] for u in canonical_ids]

    sources = [item["src"] for item in canonical]
    references = [item["ref"] for item in canonical]

    effective_anchor = anchor_id if anchor_id in aligned_preds else next(iter(aligned_preds))
    bs_out = run_sacrebleu_paired_bootstrap(
        anchor_id=effective_anchor,
        ordered_preds=aligned_preds,
        references=references,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    # Compute standard chrF (word_order=0), repetition_rate, and optional COMET + COMET paired bootstrap
    comet_seg_by_run: dict[str, list[float]] = {}
    for rid, hyps in aligned_preds.items():
        entry = bs_out["systems"][rid]
        entry["display_name"] = known_map.get(rid, rid)
        entry["chrf"] = round(float(sacrebleu.corpus_chrf(hyps, [references], word_order=0).score), 3)
        entry["repetition_rate"] = compute_repetition_metrics(hyps)["repetition_rate"]
        if comet_scorer is not None:
            print(f"[COMET] Scoring {rid} on {benchmark_key} ({len(hyps)} utterances) ...", flush=True)
            sys_comet, seg_comet = comet_scorer.score(sources, hyps, references)
            entry["comet"] = round(sys_comet, 3)
            entry["comet_raw"] = round(sys_comet / 100.0, 5)
            comet_seg_by_run[rid] = seg_comet

    if comet_scorer is not None and effective_anchor in comet_seg_by_run:
        anchor_seg = comet_seg_by_run[effective_anchor]
        anchor_comet_val = float(np.mean(anchor_seg))
        _, anchor_ci = paired_bootstrap_scalar_mean(anchor_seg, anchor_seg, n_samples=n_bootstrap, seed=seed)
        bs_out["systems"][effective_anchor]["comet_ci95"] = round(anchor_ci, 3)
        bs_out["systems"][effective_anchor]["delta_comet_anchor_minus_sys"] = 0.0
        bs_out["systems"][effective_anchor]["comet_p_value"] = None
        for rid, seg in comet_seg_by_run.items():
            if rid == effective_anchor:
                continue
            p_c, ci_c = paired_bootstrap_scalar_mean(anchor_seg, seg, n_samples=n_bootstrap, seed=seed)
            entry = bs_out["systems"][rid]
            entry["comet_ci95"] = round(ci_c, 3)
            entry["delta_comet_anchor_minus_sys"] = round(anchor_comet_val - float(np.mean(seg)), 3)
            entry["comet_p_value"] = round(p_c, 6)
            entry["comet_sig_p05"] = bool(p_c < 0.05)
            entry["comet_sig_p01"] = bool(p_c < 0.01)

    return {
        "status": "ok",
        "benchmark": benchmark_key,
        "num_samples": len(canonical_ids),
        "anchor_run_id": effective_anchor,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "signatures": bs_out["signatures"],
        "skipped_runs": skipped_runs,
        "systems": {rid: bs_out["systems"][rid] for rid in aligned_preds},
    }


def fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
    if p < 0.001:
        return f"<0.001{star}"
    return f"{p:.4f}{star}"


def fmt_num(v: Any, digits: int = 2, signed: bool = False) -> str:
    if v is None:
        return "—"
    f = float(v)
    return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Paper-Grade COMET (`wmt22-comet-da`) & Paired Bootstrap Significance (`n=1,000`)",
        "",
        f"- **Anchor Proposed System**: `{report['anchor_run_id']}`",
        f"- **Bootstrap Resamples**: `{report['n_bootstrap']}` (`sacrebleu` Paired Bootstrap `--paired-bs`, `seed={report['seed']}`)",
        "- **Significance Markers**: `*` indicates `p < 0.05`, `**` indicates `p < 0.01`; `Δ = Proposed - Comparator`.",
        "",
    ]

    for bm_key, bm_title in [
        ("fleurs_test", "FLEURS-test (`vi_vn -> en_us`, Human Gold Multi-Domain Benchmark)"),
        ("vivos_test_unseen", "VIVOS-test Unseen (Zero Prompt Overlap)"),
    ]:
        bm = report.get("benchmarks", {}).get(bm_key, {})
        if bm.get("status") != "ok":
            continue
        systems: dict[str, dict[str, Any]] = bm["systems"]
        anchor_id = bm["anchor_run_id"]
        anchor = systems.get(anchor_id, {})

        lines.append(f"## {bm_title} (`N = {bm['num_samples']}`)")
        lines.append("")
        lines.append(f"### A. Primary Paired Bootstrap Comparisons vs `{anchor_id}`")
        lines.append("")
        lines.append(
            "| Comparator System | BLEU (±95% CI) | ΔBLEU | p (BLEU) | chrF++ (±95% CI) | ΔchrF++ | p (chrF++) | COMET | ΔCOMET | p (COMET) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        # Put Anchor row at top for clear reference
        lines.append(
            f"| {anchor.get('display_name', anchor_id)} *(Anchor)* | "
            f"{fmt_num(anchor.get('bleu'))} (±{fmt_num(anchor.get('bleu_ci95'))}) | — | — | "
            f"{fmt_num(anchor.get('chrfpp'))} (±{fmt_num(anchor.get('chrfpp_ci95'))}) | — | — | "
            f"{fmt_num(anchor.get('comet'))} | — | — |"
        )

        for tid in PRIMARY_SIGTEST_TARGETS:
            if tid not in systems:
                continue
            s = systems[tid]
            lines.append(
                f"| {s.get('display_name', tid)} | "
                f"{fmt_num(s.get('bleu'))} (±{fmt_num(s.get('bleu_ci95'))}) | "
                f"{fmt_num(s.get('delta_bleu_anchor_minus_sys'), signed=True)} | {fmt_p(s.get('bleu_p_value'))} | "
                f"{fmt_num(s.get('chrfpp'))} (±{fmt_num(s.get('chrfpp_ci95'))}) | "
                f"{fmt_num(s.get('delta_chrfpp_anchor_minus_sys'), signed=True)} | {fmt_p(s.get('chrfpp_p_value'))} | "
                f"{fmt_num(s.get('comet'))} | "
                f"{fmt_num(s.get('delta_comet_anchor_minus_sys'), signed=True)} | {fmt_p(s.get('comet_p_value'))} |"
            )

        lines.append("")
        lines.append("### B. All Evaluated Systems (BLEU, chrF++, COMET & Paired Bootstrap p-values)")
        lines.append("")
        lines.append(
            "| System / Configuration | BLEU | p (BLEU) | chrF++ | p (chrF++) | COMET | p (COMET) | Rep% |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for rid, s in systems.items():
            lines.append(
                f"| {s.get('display_name', rid)} | "
                f"{fmt_num(s.get('bleu'))} | {fmt_p(s.get('bleu_p_value'))} | "
                f"{fmt_num(s.get('chrfpp'))} | {fmt_p(s.get('chrfpp_p_value'))} | "
                f"{fmt_num(s.get('comet'))} | {fmt_p(s.get('comet_p_value'))} | "
                f"{fmt_num(s.get('repetition_rate'))} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute COMET (wmt22-comet-da) & Paired Bootstrap p-values from saved JSONLs.")
    p.add_argument(
        "--stage1_root",
        type=Path,
        default=REPO_ROOT / "outputs" / "stage1",
        help="Primary directory containing `eval_<run_id>/{fleurs,vivos}_test_preds.jsonl`.",
    )
    p.add_argument(
        "--baselines_dirs",
        type=Path,
        nargs="*",
        default=[
            REPO_ROOT / "outputs" / "hybrid_v3" / "eval_baselines",
            REPO_ROOT / "outputs" / "stage1" / "eval_baselines",
            REPO_ROOT / "outputs" / "eval_baselines",
        ],
        help="Directories searched for `{zero_shot_whisper,cascaded,seamless_m4t}_{benchmark}_preds.jsonl`.",
    )
    p.add_argument(
        "--extra_eval_roots",
        type=Path,
        nargs="*",
        default=[REPO_ROOT / "outputs" / "hybrid_v3"],
        help="Optional extra roots containing Round-1 `eval_<run_id>` directories.",
    )
    p.add_argument(
        "--fleurs_manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "hybrid_clean" / "fleurs_test.jsonl",
        help="Canonical FLEURS-test manifest with original Vietnamese `vi_raw` and human `en`.",
    )
    p.add_argument(
        "--vivos_manifest",
        type=Path,
        default=REPO_ROOT / "outputs" / "hybrid_clean" / "vivos_test.jsonl",
        help="Canonical VIVOS-test manifest with `vi_raw`/`vi_norm`, `en`, and `is_seen_in_train`.",
    )
    p.add_argument("--anchor_run_id", type=str, default="exp_selective_v2_dora")
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt22-comet-da")
    p.add_argument("--comet_batch_size", type=int, default=64)
    p.add_argument("--skip_comet", action="store_true", help="Run SacreBLEU paired bootstrap only (skip COMET download).")
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument(
        "--output_json",
        type=Path,
        default=REPO_ROOT / "outputs" / "stage1" / "comet_sigtest" / "comet_and_sigtest.json",
    )
    p.add_argument(
        "--output_md",
        type=Path,
        default=REPO_ROOT / "outputs" / "stage1" / "comet_sigtest" / "COMET_AND_SIGTEST_SUMMARY.md",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    discovered = discover_prediction_files(
        stage1_root=args.stage1_root,
        baselines_dirs=list(args.baselines_dirs),
        extra_eval_roots=list(args.extra_eval_roots),
    )
    if not discovered:
        raise FileNotFoundError(
            f"No prediction JSONL files found under stage1_root={args.stage1_root} or baselines_dirs={args.baselines_dirs}"
        )
    print(f"[DISCOVER] Found prediction JSONLs for {len(discovered)} systems: {sorted(discovered)}", flush=True)

    vivos_manifest = args.vivos_manifest
    if not vivos_manifest.exists():
        alt = REPO_ROOT / "outputs" / "vivos_mt_clean" / "test.jsonl"
        if alt.exists():
            vivos_manifest = alt

    comet_scorer = None if args.skip_comet else CometScorer(args.comet_model, batch_size=args.comet_batch_size)

    fleurs_res = evaluate_benchmark_posthoc(
        benchmark_key="fleurs_test",
        pred_file_key="fleurs_test",
        manifest_path=args.fleurs_manifest if args.fleurs_manifest.exists() else None,
        discovered=discovered,
        anchor_id=args.anchor_run_id,
        comet_scorer=comet_scorer,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    vivos_res = evaluate_benchmark_posthoc(
        benchmark_key="vivos_test_unseen",
        pred_file_key="vivos_test",
        manifest_path=vivos_manifest if vivos_manifest.exists() else None,
        discovered=discovered,
        anchor_id=args.anchor_run_id,
        comet_scorer=comet_scorer,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    report: dict[str, Any] = {
        "anchor_run_id": args.anchor_run_id,
        "comet_model": None if args.skip_comet else args.comet_model,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "benchmarks": {
            "fleurs_test": fleurs_res,
            "vivos_test_unseen": vivos_res,
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    args.output_md.write_text(md_text, encoding="utf-8")

    print(md_text, flush=True)
    print(f"[SAVED] JSON -> {args.output_json}", flush=True)
    print(f"[SAVED] MD   -> {args.output_md}", flush=True)
    return report


if __name__ == "__main__":
    main()
