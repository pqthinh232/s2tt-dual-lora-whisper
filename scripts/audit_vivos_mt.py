#!/usr/bin/env python3
"""
Audit & quality-check synthetic VIVOS Vietnamese-to-English S2TT manifests.

Tier 1 (CPU, ~2 seconds, pure Python stdlib):
- Split integrity, duplicate utt_id, speaker leakage, and text overlap across splits.
- Empty translations, audio duration bounds (>30s Whisper limit or <0.5s).
- LLM/MT artifact detection:
  * Chinese character or fullwidth punctuation leakage (important for Tencent Hy-MT3).
  * Residual Vietnamese diacritics inside English translations.
  * Chatty / prompt leakage ("Translation:", "Note:", "Here is", etc.).
  * Word/n-gram repetition loops.
  * Extreme EN/VI length ratio anomalies (truncation or hallucination).
- Exports:
  * audit_report.json (full summary statistics)
  * suspicious_samples.tsv (every flagged utterance with reason tags)
  * random_spotcheck_50.tsv (50 stratified random samples for quick human review)

Tier 2 (Optional --run_labse, GPU recommended, ~15s on RTX 6000):
- Computes cross-lingual semantic similarity between (vi_norm, en) using
  sentence-transformers/LaBSE (open, non-gated) to catch semantic mistranslations
  (e.g. idioms/dialects) and exports the lowest-scoring tail for review/filtering.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

# Vietnamese-specific characters that almost never belong in clean English text
VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    r"ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬÈÉẺẼẸỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢÙÚỦŨỤỪỨỬỮỰỲÝỶỸỴ]"
)

# CJK characters and CJK fullwidth punctuation
CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")

# Typical LLM prompt/instruction leakage markers
PROMPT_LEAK_RE = re.compile(
    r"(translate the following|here is the translation|here's the translation|"
    r"translation:|translated text:|without additional explanation|"
    r"\bnote:\b|\bexplanation:\b|sure, here)",
    re.IGNORECASE,
)

# Consecutive repeated word or 2-3 word phrase (3+ times)
REPEAT_LOOP_RE = re.compile(r"\b(\w+(?:\s+\w+){0,2})(?:\s+\1){2,}\b", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit VIVOS-ViEn-MT manifests for leakage, MT artifacts, and semantic quality."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing train.jsonl, val.jsonl, test.jsonl.",
    )
    parser.add_argument(
        "--report_dir",
        type=Path,
        default=None,
        help="Directory to write audit_report.json and TSV review files (default: <input_dir>/audit).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified human spot-check sampling.",
    )
    parser.add_argument(
        "--min_ratio",
        type=float,
        default=0.35,
        help="Flag EN/VI word-count ratio below this threshold (for VI >= 5 words).",
    )
    parser.add_argument(
        "--max_ratio",
        type=float,
        default=2.30,
        help="Flag EN/VI word-count ratio above this threshold (for VI >= 5 words).",
    )
    parser.add_argument(
        "--run_labse",
        action="store_true",
        help="Run Tier-2 LaBSE cross-lingual semantic similarity scoring (needs torch + transformers).",
    )
    parser.add_argument(
        "--labse_batch_size",
        type=int,
        default=128,
        help="Batch size for LaBSE encoding.",
    )
    parser.add_argument(
        "--labse_threshold",
        type=float,
        default=0.65,
        help="Flag pairs with LaBSE cosine similarity below this threshold.",
    )
    return parser.parse_args()


def load_split(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted JSON at {path}:{line_no}: {exc}") from exc
    return rows


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - idx) + sorted_vals[hi] * (idx - lo)


def check_row_flags(
    row: dict[str, Any], min_ratio: float, max_ratio: float
) -> list[str]:
    flags: list[str] = []
    vi = str(row.get("vi_norm") or row.get("vi_raw") or "").strip()
    en = str(row.get("en") or "").strip()
    dur = float(row.get("duration_sec") or 0.0)

    if not en:
        flags.append("empty_en")
        return flags

    if dur <= 0.3:
        flags.append("audio_too_short")
    elif dur > 30.0:
        flags.append("audio_over_30s")

    if CJK_RE.search(en):
        flags.append("cjk_leak")

    if VI_DIACRITIC_RE.search(en):
        flags.append("vi_diacritic_in_en")

    if PROMPT_LEAK_RE.search(en):
        flags.append("prompt_leak")

    if REPEAT_LOOP_RE.search(en):
        flags.append("repetition_loop")

    if en.lower() == vi.lower() and word_count(vi) >= 3:
        flags.append("untranslated_copy")

    vi_wc = word_count(vi)
    en_wc = word_count(en)
    if vi_wc >= 5:
        ratio = en_wc / max(1, vi_wc)
        if ratio < min_ratio:
            flags.append(f"too_short_ratio({ratio:.2f})")
        elif ratio > max_ratio:
            flags.append(f"too_long_ratio({ratio:.2f})")

    return flags


def compute_labse_scores(
    rows: list[dict[str, Any]], batch_size: int
) -> list[float]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "sentence-transformers/LaBSE"
    print(f"[LABSE] Loading {model_id} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    def encode_texts(texts: list[str]) -> torch.Tensor:
        embs: list[torch.Tensor] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                inp = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                out = model(**inp)
                # LaBSE uses pooler_output (CLS + dense + tanh) normalized to unit L2
                emb = F.normalize(out.pooler_output, p=2, dim=-1)
                embs.append(emb.cpu())
        return torch.cat(embs, dim=0)

    vi_texts = [str(r.get("vi_norm") or r.get("vi_raw") or "") for r in rows]
    en_texts = [str(r.get("en") or "") for r in rows]
    print(f"[LABSE] Encoding {len(rows)} VI-EN pairs ...", flush=True)
    vi_emb = encode_texts(vi_texts)
    en_emb = encode_texts(en_texts)
    sims = (vi_emb * en_emb).sum(dim=-1).tolist()
    return [round(float(s), 4) for s in sims]


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    args = parse_args()
    report_dir = args.report_dir or (args.input_dir / "audit")
    report_dir.mkdir(parents=True, exist_ok=True)

    splits = {name: load_split(args.input_dir / f"{name}.jsonl") for name in ("train", "val", "test")}
    all_rows = [r for name in ("train", "val", "test") for r in splits[name]]

    # 1. Integrity & leakage checks
    utt_ids = [r["utt_id"] for r in all_rows]
    dup_utts = [u for u, c in Counter(utt_ids).items() if c > 1]

    spk_sets = {name: {r["speaker_id"] for r in rows} for name, rows in splits.items()}
    speaker_overlap = {
        "train_val": sorted(spk_sets["train"] & spk_sets["val"]),
        "train_test": sorted(spk_sets["train"] & spk_sets["test"]),
        "val_test": sorted(spk_sets["val"] & spk_sets["test"]),
    }

    text_sets = {name: {r["vi_norm"] for r in rows} for name, rows in splits.items()}
    text_overlap_counts = {
        "train_val_unique_prompts": len(text_sets["train"] & text_sets["val"]),
        "train_test_unique_prompts": len(text_sets["train"] & text_sets["test"]),
        "val_test_unique_prompts": len(text_sets["val"] & text_sets["test"]),
        "val_utts_seen_in_train": sum(1 for r in splits["val"] if r["vi_norm"] in text_sets["train"]),
        "test_utts_seen_in_train": sum(1 for r in splits["test"] if r["vi_norm"] in text_sets["train"]),
    }

    # 2. Optional Tier-2 LaBSE semantic QE
    labse_summary: dict[str, Any] = {}
    if args.run_labse:
        sims = compute_labse_scores(all_rows, batch_size=args.labse_batch_size)
        for row, sim in zip(all_rows, sims):
            row["labse_sim"] = sim
        sorted_sims = sorted(sims)
        labse_summary = {
            "mean": round(statistics.mean(sims), 4),
            "median": round(statistics.median(sims), 4),
            "p01": round(percentile(sorted_sims, 1), 4),
            "p05": round(percentile(sorted_sims, 5), 4),
            "p10": round(percentile(sorted_sims, 10), 4),
            "min": round(sorted_sims[0], 4),
            "below_threshold_count": sum(1 for s in sims if s < args.labse_threshold),
            "threshold": args.labse_threshold,
        }

    # 3. Rule-based artifact checks + stats
    flag_counter: Counter[str] = Counter()
    suspicious_rows: list[dict[str, Any]] = []
    ratios: list[float] = []
    durations: list[float] = []

    for row in all_rows:
        flags = check_row_flags(row, min_ratio=args.min_ratio, max_ratio=args.max_ratio)
        if args.run_labse and row.get("labse_sim", 1.0) < args.labse_threshold:
            flags.append(f"low_labse({row['labse_sim']:.3f})")

        vi_wc = word_count(str(row.get("vi_norm") or ""))
        en_wc = word_count(str(row.get("en") or ""))
        if vi_wc > 0:
            ratios.append(en_wc / vi_wc)
        durations.append(float(row.get("duration_sec") or 0.0))

        if flags:
            for fl in flags:
                base_fl = fl.split("(")[0]
                flag_counter[base_fl] += 1
            suspicious_rows.append(
                {
                    "split": row["split"],
                    "utt_id": row["utt_id"],
                    "duration_sec": row.get("duration_sec", ""),
                    "labse_sim": row.get("labse_sim", ""),
                    "flags": ",".join(flags),
                    "vi_norm": row.get("vi_norm", ""),
                    "en": row.get("en", ""),
                }
            )

    if args.run_labse:
        suspicious_rows.sort(key=lambda x: float(x["labse_sim"]) if x["labse_sim"] != "" else 1.0)

    # 4. Stratified random spot-check (50 samples: 30 train, 10 val, 10 test)
    rng = random.Random(args.seed)
    spotcheck_rows: list[dict[str, Any]] = []
    for s_name, k in (("train", 30), ("val", 10), ("test", 10)):
        sample_pool = list(splits[s_name])
        rng.shuffle(sample_pool)
        for r in sample_pool[:k]:
            spotcheck_rows.append(
                {
                    "split": r["split"],
                    "utt_id": r["utt_id"],
                    "duration_sec": r.get("duration_sec", ""),
                    "labse_sim": r.get("labse_sim", ""),
                    "vi_norm": r.get("vi_norm", ""),
                    "en": r.get("en", ""),
                }
            )

    sorted_durs = sorted(durations)
    sorted_ratios = sorted(ratios)

    report = {
        "total_utterances": len(all_rows),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "speaker_counts": {k: len(v) for k, v in spk_sets.items()},
        "duplicate_utt_ids": len(dup_utts),
        "speaker_overlap": speaker_overlap,
        "text_overlap_across_splits": text_overlap_counts,
        "duration_sec_stats": {
            "total_hours": round(sum(durations) / 3600.0, 2),
            "min": round(sorted_durs[0], 3),
            "median": round(statistics.median(durations), 3),
            "p95": round(percentile(sorted_durs, 95), 3),
            "max": round(sorted_durs[-1], 3),
        },
        "en_vi_word_ratio_stats": {
            "mean": round(statistics.mean(ratios), 3),
            "median": round(statistics.median(ratios), 3),
            "p05": round(percentile(sorted_ratios, 5), 3),
            "p95": round(percentile(sorted_ratios, 95), 3),
        },
        "suspicious_total_rows": len(suspicious_rows),
        "suspicious_pct": round(100.0 * len(suspicious_rows) / max(1, len(all_rows)), 3),
        "flag_breakdown": dict(flag_counter.most_common()),
        "labse_semantic_qe": labse_summary,
    }

    (report_dir / "audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_tsv(
        report_dir / "suspicious_samples.tsv",
        ["split", "utt_id", "duration_sec", "labse_sim", "flags", "vi_norm", "en"],
        suspicious_rows,
    )
    write_tsv(
        report_dir / "random_spotcheck_50.tsv",
        ["split", "utt_id", "duration_sec", "labse_sim", "vi_norm", "en"],
        spotcheck_rows,
    )

    print("=== VIVOS-ViEn-MT AUDIT SUMMARY ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if suspicious_rows:
        print(f"\n=== TOP 10 FLAGGED SAMPLES (out of {len(suspicious_rows)}) ===")
        for item in suspicious_rows[:10]:
            sim_str = f" | labse={item['labse_sim']}" if item["labse_sim"] != "" else ""
            print(f"[{item['split']}] {item['utt_id']} | flags={item['flags']}{sim_str}")
            print(f"  VI: {item['vi_norm']}")
            print(f"  EN: {item['en']}")
    print(f"\nSaved full reports to: {report_dir}")


if __name__ == "__main__":
    main()
