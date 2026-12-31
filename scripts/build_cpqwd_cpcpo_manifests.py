#!/usr/bin/env python3
"""Build Faithfulness-Aware `CP-QWD` and `CP-CPO` Manifests + 20-Sample Qualitative Audit (Sprint 1 Part 4).

Inputs:
  - `data/open_vi_60h/audio_manifest.jsonl`
  - `outputs/open_vi_60h_teachers/stage_a_seamless.jsonl`
  - `outputs/open_vi_60h_teachers/stage_b1_asr.jsonl`
  - `outputs/open_vi_60h_teachers/stage_b2_hymt.jsonl`

Outputs (`outputs/kd_manifests/`):
  1. `cpqwd_60h.jsonl`      : Full CP-QWD manifest with exact Spec Section 2.1 schema + soft weights `sample_weight`
                              (retains both `en_teacher_a` and `en_teacher_b` to power KD-1..KD-4 ablations).
  2. `cpcpo_pairs_60h.jsonl`: Top <= 20,000 high-confidence cross-paradigm preference pairs
                              (`|S(A) - S(B)| >= 0.06`, `S(y_w) >= 0.65`, both passing hard filter).
  3. `manifest_stats.json` & `manifest_stats.md`: Teacher A vs Teacher B win rates (overall & per dialect),
                              `sample_weight` distribution, anti-reward-hacking flip rate (`winner != winner_qe_only`).
  4. `qualitative_20_samples.md` & `qualitative_20_samples.jsonl`: 20 curated side-by-side examples
                              (10 strong Teacher A/B disagreements + 10 stratified consensus/flip samples).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.data.cpqwd_scoring import (
    CometKiwiQEScorer,
    MetricX24QEScorer,
    check_candidate_hard_filter,
    evaluate_dual_teacher_sample,
    filter_and_rank_cpo_pairs,
)


def load_jsonl_list(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_by_uid(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for r in load_jsonl_list(path):
        uid = str(r.get("utterance_id") or r.get("utt_id") or "")
        if uid:
            out[uid] = r
    return out


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def rclone_sync(local_dir: Path, rclone_dest: str) -> None:
    if not rclone_dest:
        return
    rclone_bin = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
    if not Path(rclone_bin).exists() and shutil.which("rclone") is None:
        return
    subprocess.run(
        [rclone_bin, "copy", str(local_dir), rclone_dest, "--exclude", "*.tmp", "--transfers=4"],
        check=False,
    )


def quantile_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "min": 0.0, "p10": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0, "max": 0.0}
    s = sorted(vals)

    def _p(q: float) -> float:
        idx = (len(s) - 1) * q
        lo, hi = math.floor(idx), math.ceil(idx)
        return s[lo] if lo == hi else (s[lo] * (hi - idx) + s[hi] * (idx - lo))

    return {
        "count": len(s),
        "mean": round(sum(s) / len(s), 4),
        "min": round(s[0], 4),
        "p10": round(_p(0.10), 4),
        "p25": round(_p(0.25), 4),
        "median": round(_p(0.50), 4),
        "p75": round(_p(0.75), 4),
        "p90": round(_p(0.90), 4),
        "max": round(s[-1], 4),
    }


def select_qualitative_20(
    cpqwd_rows: list[dict[str, Any]],
    ranked_cpo_pairs: list[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Curate 20 informative samples for manual inspection:
      - 5 top high-disagreement CPO pairs where Teacher A wins (`A_over_B`)
      - 5 top high-disagreement CPO pairs where Teacher B wins (`B_over_A`)
      - Up to 5 anti-reward-hacking flips (`winner != winner_qe_only`)
      - Remaining slots up to 20: stratified consensus / medium-weight CP-QWD samples
    """
    by_uid = {r["utterance_id"]: r for r in cpqwd_rows}
    chosen: list[dict[str, Any]] = []
    used_uids: set[str] = set()

    def _add(uid: str, bucket: str) -> None:
        if uid in by_uid and uid not in used_uids:
            item = dict(by_uid[uid])
            item["inspection_bucket"] = bucket
            chosen.append(item)
            used_uids.add(uid)

    a_wins_cpo = [p for p in ranked_cpo_pairs if p["source_pair"] == "A_over_B"]
    b_wins_cpo = [p for p in ranked_cpo_pairs if p["source_pair"] == "B_over_A"]
    for p in a_wins_cpo[:5]:
        _add(p["utterance_id"], "High-Disagreement CPO (Teacher A SeamlessM4T Wins)")
    for p in b_wins_cpo[:5]:
        _add(p["utterance_id"], "High-Disagreement CPO (Teacher B PhoWhisper+Hy-MT3 Wins)")

    flips = [r for r in cpqwd_rows if r["winner"] != r["winner_qe_only"] and r["utterance_id"] not in used_uids]
    flips.sort(key=lambda r: abs(r["score_a"] - r["score_b"]), reverse=True)
    for r in flips[:5]:
        _add(r["utterance_id"], "Faithfulness Penalty Flip (winner != winner_qe_only)")

    rng = random.Random(seed)
    rem_pool = [r for r in cpqwd_rows if r["utterance_id"] not in used_uids]
    rng.shuffle(rem_pool)
    for r in rem_pool:
        if len(chosen) >= 20:
            break
        _add(r["utterance_id"], "Stratified Consensus / General CP-QWD")

    return chosen


def render_qualitative_markdown(samples: list[dict[str, Any]], qe_backend: str) -> str:
    lines = [
        f"# Qualitative 20-Sample Dual-Teacher Audit (`qe_backend={qe_backend}`)",
        "",
    ]
    for idx, s in enumerate(samples, start=1):
        lines.extend(
            [
                f"### [{idx:02d}] `{s['utterance_id']}` — *{s['inspection_bucket']}*",
                f"- **Source / Dialect**: `{s['source_dataset']}` (`{s['dialect_region']}`, `{s['duration_sec']}s`)",
                f"- **Vietnamese ASR**: {s['vi_asr']}",
                f"- **Teacher A (`SeamlessM4T-v2`)** `[q_a={s['q_a']:.3f}, S_a={s['score_a']:.3f}, rep={s['rep_a']:.2f}, len_pen={s['len_pen_a']:.2f}]`: {s['en_teacher_a']}",
                f"- **Teacher B (`Cascaded ASR + Hy-MT3-30B`)** `[q_b={s['q_b']:.3f}, S_b={s['score_b']:.3f}, rep={s['rep_b']:.2f}, len_pen={s['len_pen_b']:.2f}]`: {s['en_teacher_b']}",
                f"- **Decision**: **Winner = `{s['winner']}`** (`qe_only={s['winner_qe_only']}`) | `s_agree={s['s_agree']:.3f}` | `w_i={s['sample_weight']:.3f}`",
                "",
            ]
        )
    return "\n".join(lines)


def render_stats_markdown(stats: dict[str, Any]) -> str:
    w_dist = stats["sample_weight_distribution"]
    lines = [
        "# Sprint 1 Dual-Teacher CP-QWD & CP-CPO Manifest Summary",
        "",
        f"- **QE Backend**: `{stats['qe_backend']}` (`tau = {stats['tau']}`)",
        f"- **Input Joined Utterances**: `{stats['total_joined_utterances']}` (`{stats['total_joined_hours']:.2f}h`)",
        f"- **Retained `cpqwd_60h.jsonl`**: **`{stats['cpqwd_retained_count']}` utterances (`{stats['cpqwd_retained_hours']:.2f}h`)**",
        f"- **Retained `cpcpo_pairs_60h.jsonl`**: **`{stats['cpcpo_retained_count']}` preference pairs** (out of `{stats['cpcpo_eligible_before_cap']}` eligible with `margin >= {stats['cpo_min_margin']}` and `S(y_w) >= {stats['cpo_min_winner_score']}`)",
        f"- **Teacher Win Split (`CP-QWD`)**: Teacher A (`SeamlessM4T-v2`) = **`{stats['teacher_a_win_pct']:.2f}%`** (`{stats['teacher_a_wins']}`) vs Teacher B (`Cascaded ASR + Hy-MT3-30B`) = **`{stats['teacher_b_win_pct']:.2f}%`** (`{stats['teacher_b_wins']}`)",
        f"- **ASR Hallucination & Anchor-Mismatch Guard Quarantined**: `{stats.get('quarantined_asr_hallucinations', 0)}` utterances (`{stats.get('quarantined_asr_hallucinations_pct', 0.0):.2f}%` of joined pool)",
        f"- **Anti-Reward-Hacking Flip Rate (`winner != winner_qe_only`)**: `{stats['faithfulness_flip_count']}` utterances (`{stats['faithfulness_flip_pct']:.2f}%`)",
        f"- **Soft Weight `w_i` Distribution**: `mean={w_dist['mean']:.3f}`, `p10={w_dist['p10']:.3f}`, `p25={w_dist['p25']:.3f}`, `median={w_dist['median']:.3f}`, `p75={w_dist['p75']:.3f}`, `p90={w_dist['p90']:.3f}`",
        "",
        "## Teacher Selection Breakdown by Dialect Region",
        "",
        "| Dialect Region | Retained Utterances | Hours | Teacher A Wins (%) | Teacher B Wins (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for reg, rinfo in sorted(stats["by_dialect_region"].items()):
        cnt = max(1, int(rinfo["count"]))
        lines.append(
            f"| {reg} | {rinfo['count']} | {rinfo['hours']:.2f}h | "
            f"{100.0 * rinfo['a_wins'] / cnt:.1f}% | {100.0 * rinfo['b_wins'] / cnt:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score Dual-Teacher candidates and export CP-QWD & CP-CPO manifests.")
    p.add_argument(
        "--qe_backend",
        choices=["metricx24_qe", "cometkiwi"],
        default="metricx24_qe",
        help="Reference-free QE scorer (`metricx24_qe` is Apache-2.0 non-gated; `cometkiwi` uses Unbabel/wmt22-cometkiwi-da).",
    )
    p.add_argument(
        "--audio_manifest",
        type=Path,
        default=REPO_ROOT / "data" / "open_vi_60h" / "audio_manifest.jsonl",
    )
    p.add_argument(
        "--teachers_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "open_vi_60h_teachers",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "kd_manifests",
    )
    p.add_argument("--tau", type=float, default=0.45)
    p.add_argument("--single_rescue_min_qe", type=float, default=0.70)
    p.add_argument("--cpo_min_margin", type=float, default=0.06)
    p.add_argument("--cpo_min_winner_score", type=float, default=0.65)
    p.add_argument("--max_cpo_pairs", type=int, default=20000)
    p.add_argument("--qe_batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--rclone_dest",
        type=str,
        default="gdrive:S2TT_Data/kd_manifests",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    t0 = time.time()
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    audio_rows = load_jsonl_list(args.audio_manifest)
    map_a = load_by_uid(args.teachers_dir / "stage_a_seamless.jsonl")
    map_b1 = load_by_uid(args.teachers_dir / "stage_b1_asr.jsonl")
    map_b2 = load_by_uid(args.teachers_dir / "stage_b2_hymt.jsonl")
    if not map_b2 and (args.teachers_dir / "stage_b2_hymt_progress.jsonl").exists():
        map_b2 = load_by_uid(args.teachers_dir / "stage_b2_hymt_progress.jsonl")

    joined: list[dict[str, Any]] = []
    skipped_leaked_asr = 0
    skipped_missing_teacher = 0

    for r in audio_rows:
        uid = str(r["utterance_id"])
        b1 = map_b1.get(uid)
        if b1 is not None and bool(b1.get("is_leaked_asr", False)):
            skipped_leaked_asr += 1
            continue
        ra = map_a.get(uid)
        rb = map_b2.get(uid)
        if b1 is None or ra is None or rb is None:
            skipped_missing_teacher += 1
            continue
        joined.append(
            {
                "meta": r,
                "utterance_id": uid,
                "vi_asr": str(b1.get("vi_asr", "")).strip(),
                "y_a": str(ra.get("en_teacher_a", "")).strip(),
                "y_b": str(rb.get("en_teacher_b", "")).strip(),
            }
        )

    print(
        f"[JOIN] Joined {len(joined)} complete dual-teacher utterances "
        f"(quarantined_asr_leaks={skipped_leaked_asr}, missing_teacher={skipped_missing_teacher})",
        flush=True,
    )

    # Load or compute cached QE scores for all hard-filter-passing candidates
    cache_path = args.output_dir / f"qe_cache_{args.qe_backend}.jsonl"
    qe_cache = load_by_uid(cache_path)

    need_qe_items = [x for x in joined if x["utterance_id"] not in qe_cache]
    if need_qe_items:
        scorer: Any = (
            MetricX24QEScorer(batch_size=args.qe_batch_size)
            if args.qe_backend == "metricx24_qe"
            else CometKiwiQEScorer(batch_size=args.qe_batch_size)
        )

        # Only invoke neural QE on candidates that pass the fast CPU hard filter
        src_batch: list[str] = []
        hyp_batch: list[str] = []
        slot_refs: list[tuple[str, str]] = []
        pending_records: dict[str, dict[str, Any]] = {}

        for item in need_qe_items:
            uid = item["utterance_id"]
            vi_asr = item["vi_asr"]
            pa, _ = check_candidate_hard_filter(vi_asr, item["y_a"])
            pb, _ = check_candidate_hard_filter(vi_asr, item["y_b"])
            pending_records[uid] = {"utterance_id": uid, "q_a": 0.0, "q_b": 0.0}
            if pa:
                src_batch.append(vi_asr)
                hyp_batch.append(item["y_a"])
                slot_refs.append((uid, "q_a"))
            if pb:
                src_batch.append(vi_asr)
                hyp_batch.append(item["y_b"])
                slot_refs.append((uid, "q_b"))

        print(
            f"[QE `{args.qe_backend}`] Scoring {len(src_batch)} valid candidate translations across {len(need_qe_items)} utterances ...",
            flush=True,
        )
        if src_batch:
            q_scores, raw_scores = scorer.score_qe(src_batch, hyp_batch)
            for (uid, key), q_val, r_val in zip(slot_refs, q_scores, raw_scores):
                pending_records[uid][key] = round(float(q_val), 5)
                pending_records[uid][f"{key}_raw"] = round(float(r_val), 5)

        with cache_path.open("a", encoding="utf-8", newline="\n") as cf:
            for uid, rec in pending_records.items():
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                qe_cache[uid] = rec

    cpqwd_rows: list[dict[str, Any]] = []
    cpo_eligible: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    by_dialect: dict[str, dict[str, Any]] = {}

    for item in joined:
        uid = item["utterance_id"]
        q_rec = qe_cache[uid]
        cpqwd_row, cpo_row, status = evaluate_dual_teacher_sample(
            meta=item["meta"],
            vi_asr=item["vi_asr"],
            y_a=item["y_a"],
            y_b=item["y_b"],
            q_a=float(q_rec.get("q_a", 0.0)),
            q_b=float(q_rec.get("q_b", 0.0)),
            tau=args.tau,
            single_rescue_min_qe=args.single_rescue_min_qe,
            cpo_min_margin=args.cpo_min_margin,
            cpo_min_winner_score=args.cpo_min_winner_score,
        )
        status_counts[status] += 1
        if cpqwd_row is not None:
            cpqwd_rows.append(cpqwd_row)
            reg = cpqwd_row["dialect_region"]
            d_entry = by_dialect.setdefault(reg, {"count": 0, "hours": 0.0, "a_wins": 0, "b_wins": 0})
            d_entry["count"] += 1
            d_entry["hours"] += float(cpqwd_row["duration_sec"]) / 3600.0
            if cpqwd_row["winner"] == "A":
                d_entry["a_wins"] += 1
            else:
                d_entry["b_wins"] += 1
        if cpo_row is not None:
            cpo_eligible.append(cpo_row)

    ranked_cpo = filter_and_rank_cpo_pairs(cpo_eligible, max_pairs=args.max_cpo_pairs)

    cpqwd_path = args.output_dir / "cpqwd_60h.jsonl"
    cpcpo_path = args.output_dir / "cpcpo_pairs_60h.jsonl"
    write_jsonl_atomic(cpqwd_path, cpqwd_rows)
    write_jsonl_atomic(cpcpo_path, ranked_cpo)

    a_wins = sum(1 for r in cpqwd_rows if r["winner"] == "A")
    b_wins = sum(1 for r in cpqwd_rows if r["winner"] == "B")
    flips = sum(1 for r in cpqwd_rows if r["winner"] != r["winner_qe_only"])
    n_ret = max(1, len(cpqwd_rows))
    halluc_q = sum(
        cnt
        for k, cnt in status_counts.items()
        if k.startswith("rejected_asr_boilerplate") or k == "rejected_asr_anchor_mismatch"
    )
    n_joined = max(1, len(joined))

    for reg_val in by_dialect.values():
        reg_val["hours"] = round(float(reg_val["hours"]), 3)

    stats = {
        "qe_backend": args.qe_backend,
        "tau": args.tau,
        "single_rescue_min_qe": args.single_rescue_min_qe,
        "cpo_min_margin": args.cpo_min_margin,
        "cpo_min_winner_score": args.cpo_min_winner_score,
        "max_cpo_pairs": args.max_cpo_pairs,
        "total_audio_manifest_rows": len(audio_rows),
        "quarantined_post_asr_leaks": skipped_leaked_asr,
        "missing_teacher_rows": skipped_missing_teacher,
        "total_joined_utterances": len(joined),
        "total_joined_hours": round(sum(float(x["meta"]["duration_sec"]) for x in joined) / 3600.0, 3),
        "cpqwd_retained_count": len(cpqwd_rows),
        "cpqwd_retained_hours": round(sum(float(r["duration_sec"]) for r in cpqwd_rows) / 3600.0, 3),
        "teacher_a_wins": a_wins,
        "teacher_b_wins": b_wins,
        "teacher_a_win_pct": round(100.0 * a_wins / n_ret, 2),
        "teacher_b_win_pct": round(100.0 * b_wins / n_ret, 2),
        "faithfulness_flip_count": flips,
        "faithfulness_flip_pct": round(100.0 * flips / n_ret, 2),
        "quarantined_asr_hallucinations": halluc_q,
        "quarantined_asr_hallucinations_pct": round(100.0 * halluc_q / n_joined, 2),
        "cpcpo_eligible_before_cap": len(cpo_eligible),
        "cpcpo_retained_count": len(ranked_cpo),
        "cpcpo_a_over_b_count": sum(1 for p in ranked_cpo if p["source_pair"] == "A_over_B"),
        "cpcpo_b_over_a_count": sum(1 for p in ranked_cpo if p["source_pair"] == "B_over_A"),
        "sample_weight_distribution": quantile_summary([float(r["sample_weight"]) for r in cpqwd_rows]),
        "s_agree_distribution": quantile_summary([float(r["s_agree"]) for r in cpqwd_rows]),
        "cpo_margin_distribution": quantile_summary([float(p["margin"]) for p in ranked_cpo]),
        "status_breakdown": dict(status_counts),
        "by_dialect_region": by_dialect,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    (args.output_dir / "manifest_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    stats_md = render_stats_markdown(stats)
    (args.output_dir / "manifest_stats.md").write_text(stats_md, encoding="utf-8")

    qual_20 = select_qualitative_20(cpqwd_rows, ranked_cpo, seed=args.seed)
    write_jsonl_atomic(args.output_dir / "qualitative_20_samples.jsonl", qual_20)
    qual_md = render_qualitative_markdown(qual_20, qe_backend=args.qe_backend)
    (args.output_dir / "qualitative_20_samples.md").write_text(qual_md, encoding="utf-8")

    if args.rclone_dest:
        rclone_sync(args.output_dir, args.rclone_dest)

    print("\n" + stats_md, flush=True)
    print(f"[SAVED] CP-QWD Manifest -> {cpqwd_path} ({len(cpqwd_rows)} rows)", flush=True)
    print(f"[SAVED] CP-CPO Manifest -> {cpcpo_path} ({len(ranked_cpo)} pairs)", flush=True)
    print(f"[SAVED] Qualitative 20  -> {args.output_dir / 'qualitative_20_samples.md'}", flush=True)
    return stats


if __name__ == "__main__":
    main()
