"""Standard S2TT evaluation metrics: SacreBLEU, chrF++, hallucination repetition_rate, optional COMET."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import sacrebleu

WORD_RE = re.compile(r"\S+")
CONSEC_REPEAT_RE = re.compile(r"\b(\w+(?:\s+\w+){0,3})(?:\s+\1){2,}\b", re.IGNORECASE)


def compute_repetition_metrics(predictions: list[str], ngram_n: int = 4) -> dict[str, float]:
    """
    Quantify hallucination / degeneration loops objectively (critical for Ablation C: DropPath!).
    - `repetition_rate`: % of utterances containing either a repeated 4-gram OR a 3x consecutive phrase loop.
    - `ngram_rep_ratio`: fraction of duplicate n-grams across all generated n-grams.
    - `empty_pred_rate`: % of empty predictions.
    """
    if not predictions:
        return {
            "repetition_rate": 0.0,
            "ngram_rep_ratio": 0.0,
            "empty_pred_rate": 0.0,
        }

    flagged_utts = 0
    empty_utts = 0
    total_ngrams = 0
    dup_ngrams = 0

    for pred in predictions:
        text = pred.strip()
        if not text:
            empty_utts += 1
            continue

        tokens = [t.lower() for t in WORD_RE.findall(text)]
        has_rep = bool(CONSEC_REPEAT_RE.search(text))

        if len(tokens) >= ngram_n:
            ngrams = [tuple(tokens[i : i + ngram_n]) for i in range(len(tokens) - ngram_n + 1)]
            counts = Counter(ngrams)
            total_ngrams += len(ngrams)
            extra = sum(c - 1 for c in counts.values() if c > 1)
            dup_ngrams += extra
            if extra > 0:
                has_rep = True

        if has_rep:
            flagged_utts += 1

    n = len(predictions)
    return {
        "repetition_rate": round(100.0 * flagged_utts / n, 3),
        "ngram_rep_ratio": round(100.0 * dup_ngrams / max(1, total_ngrams), 3),
        "empty_pred_rate": round(100.0 * empty_utts / n, 3),
    }


def compute_s2tt_metrics(
    predictions: list[str],
    references: list[str],
    sources: list[str] | None = None,
    compute_comet: bool = False,
    comet_model_name: str = "Unbabel/wmt22-comet-da",
) -> dict[str, Any]:
    """Compute SacreBLEU, chrF++, length ratio, repetition_rate, and optional COMET."""
    if len(predictions) != len(references):
        raise ValueError(f"Length mismatch: {len(predictions)} preds vs {len(references)} refs")
    if not predictions:
        return {
            "num_samples": 0,
            "bleu": 0.0,
            "chrf": 0.0,
            "chrfpp": 0.0,
            "chrf2": 0.0,
            "repetition_rate": 0.0,
        }

    clean_preds = [p.strip() for p in predictions]
    clean_refs = [r.strip() for r in references]

    bleu_res = sacrebleu.corpus_bleu(clean_preds, [clean_refs])
    # Standard character-only chrF (word_order=0) — matches "Benchmarking Open-Source Vi-En S2TT"
    chrf_std_res = sacrebleu.corpus_chrf(clean_preds, [clean_refs], word_order=0)
    # chrF++ (word_order=2, character + word 1/2-grams) — per GEMINI.md reporting standard
    chrf_pp_res = sacrebleu.corpus_chrf(clean_preds, [clean_refs], word_order=2)

    pred_words = sum(len(WORD_RE.findall(p)) for p in clean_preds)
    ref_words = sum(len(WORD_RE.findall(r)) for r in clean_refs)
    len_ratio = pred_words / max(1, ref_words)

    rep = compute_repetition_metrics(clean_preds, ngram_n=4)

    metrics: dict[str, Any] = {
        "num_samples": len(clean_preds),
        "bleu": round(float(bleu_res.score), 3),
        "bleu_signature": str(bleu_res.format()),
        "chrf": round(float(chrf_std_res.score), 3),
        "chrfpp": round(float(chrf_pp_res.score), 3),
        "chrf2": round(float(chrf_pp_res.score), 3),  # backward-compatible alias for chrF++
        "length_ratio": round(float(len_ratio), 4),
        **rep,
    }

    if compute_comet:
        if sources is None or len(sources) != len(clean_preds):
            raise ValueError("`sources` (Vietnamese text) required when compute_comet=True")
        try:
            from comet import download_model, load_from_checkpoint
            import torch

            ckpt_path = download_model(comet_model_name)
            comet_model = load_from_checkpoint(ckpt_path)
            data = [
                {"src": s, "mt": p, "ref": r}
                for s, p, r in zip(sources, clean_preds, clean_refs)
            ]
            gpus = 1 if torch.cuda.is_available() else 0
            out = comet_model.predict(data, batch_size=32, gpus=gpus)
            metrics["comet"] = round(float(out.system_score) * 100.0, 3)
        except Exception as exc:
            metrics["comet_error"] = str(exc)

    return metrics
