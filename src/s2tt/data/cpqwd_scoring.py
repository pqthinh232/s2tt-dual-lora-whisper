"""Closed-Form Faithfulness-Aware CP-QWD / CP-CPO Scoring & MetricX-24 / COMETKiwi QE Wrappers.

Implements exact equations and constraints from `docs/PHASE2_TRISIGNAL_SPEC.md` Section 2.1–2.3:
  - Hard Filter: empty / <2 words, CJK leak `[\\u4e00-\\u9fff]`, 4-gram repeat >= 3,
    word length ratio outside `[0.35, 2.80]`. Single-survivor rescue requires `q_qe >= 0.70`
    and is excluded from CPO pairs.
  - `rep_penalty(y)`: n=4 (or n=3 if len(words)<6), `1 - len(set(ngrams)) / len(ngrams)`.
  - `len_anomaly(vi_asr, y)`: 0 in `[0.60, 1.50]`, linear ramp to 1.0 at `0.35` and `2.80`.
  - `s_agree`: symmetric sentence chrF++ (`word_order=2`) / 100 in `[0, 1]`.
  - `S(y_k) = clip(0.65 * q_qe + 0.25 * s_agree - 0.10 * rep_penalty - 0.10 * len_anomaly, 0, 1)`.
  - `sample_weight = clip((S_star - tau) / (1 - tau), 0, 1)` (`tau=0.45`, drop `<= 0`).
  - `CP-CPO`: both pass hard filter, `|S(y_A) - S(y_B)| >= 0.06`, `S(y_w) >= 0.65`, top 20,000 by margin.
  - `MetricX-24`: `MT5ForConditionalGeneration` regression on `<extra_id_10>` (`token_id=250089`)
    with `decoder_input_ids=zeros((B, 1))`, clamped `[0, 25]`, inverted `q = clip(1 - score / 25, 0, 1)`,
    plus mandatory live 3-pair sanity assertion `raw_score(good) < raw_score(bad) - 5.0`.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import sacrebleu

CJK_CHAR_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
WORD_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)

WHISPER_VI_HALLUCINATION_RE = re.compile(
    r"(đăng\s*k[ýí]\s*(cho\s*)?kênh|ủng\s*hộ\s*kênh|bỏ\s*lỡ\s*(những|các)\s*video|"
    r"lalaschool|ghiền\s*mì\s*gõ|amara\.org|"
    r"nhấn\s*(vào\s*)?(nút\s*)?chuông|bật\s*chuông\s*thông\s*báo|"
    r"hãy\s*like\s*(và|,)?\s*(share|chia\s*sẻ|subscribe|đăng\s*k[ýí])|"
    r"cảm\s*ơn\s*các\s*bạn\s*đã\s*(xem|theo\s*dõi)\s*video|"
    r"người\s*dịch\s*:|phụ\s*đề\s*(bởi|được\s*thực\s*hiện)|\bsub\s*by\b)",
    flags=re.IGNORECASE,
)

WHISPER_EN_HALLUCINATION_RE = re.compile(
    r"(subscribe\s+to\s+(the\s+|my\s+|our\s+|your\s+)?channel|"
    r"support\s+(my|our|the|your)\s+channel|"
    r"lalaschool|amara\.org|subtitles\s+by|captioned\s+by|"
    r"miss\s+any\s+of\s+the\s+exciting\s+videos)",
    flags=re.IGNORECASE,
)

METRICX_EXTRA_ID_10_TOKEN = "<extra_id_10>"
METRICX_EXTRA_ID_10_ID = 250089


def check_asr_hallucination(vi_asr: str | None, y_a: str | None = None, y_b: str | None = None) -> tuple[bool, str | None]:
    """
    Detect classic Whisper YouTube/subtitle boilerplate hallucinations that poison
    text-anchored QE (where Whisper ASR hallucinates 'Hãy đăng ký kênh...' on real speech
    and Teacher B faithfully translates it, causing MetricX-24 to score B~0.97 vs A~0.00).
    Returns `(is_hallucinated, reason)`.
    """
    if vi_asr and WHISPER_VI_HALLUCINATION_RE.search(vi_asr):
        return True, "vi_asr_youtube_boilerplate"
    if y_b and WHISPER_EN_HALLUCINATION_RE.search(y_b):
        return True, "en_teacher_b_youtube_boilerplate"
    if y_a and WHISPER_EN_HALLUCINATION_RE.search(y_a):
        return True, "en_teacher_a_youtube_boilerplate"
    return False, None


def extract_words(text: str | None) -> list[str]:
    if not text:
        return []
    return [w.lower() for w in WORD_TOKEN_RE.findall(str(text))]


def check_candidate_hard_filter(
    vi_asr: str | None,
    y_cand: str | None,
    min_ratio: float = 0.35,
    max_ratio: float = 2.80,
) -> tuple[bool, str | None]:
    """
    Evaluate hard technical filter on English candidate `y_cand` given `vi_asr`.
    Returns `(passed, failure_reason)`.
    """
    text = (y_cand or "").strip()
    if not text:
        return False, "empty"

    en_words = extract_words(text)
    if len(en_words) < 2:
        return False, "under_2_words"

    if CJK_CHAR_RE.search(text):
        return False, "cjk_leak"

    if len(en_words) >= 4:
        ngrams_4 = [tuple(en_words[i : i + 4]) for i in range(len(en_words) - 3)]
        if max(Counter(ngrams_4).values()) >= 3:
            return False, "4gram_repeat>=3"

    vi_words = extract_words(vi_asr)
    word_ratio = len(en_words) / float(max(len(vi_words), 1))
    if word_ratio < min_ratio or word_ratio > max_ratio:
        return False, f"word_ratio_out_of_bounds({word_ratio:.2f})"

    return True, None


def compute_rep_penalty(y: str | None) -> float:
    """
    Spec Section 2.2:
      n = 3 if len(words) < 6 else 4
      rep_penalty(y) = 1.0 - (len(set(ngrams)) / len(ngrams)) if len(ngrams) > 0 else 0.0
    """
    words = extract_words(y)
    n = 3 if len(words) < 6 else 4
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not ngrams:
        return 0.0
    pen = 1.0 - (len(set(ngrams)) / float(len(ngrams)))
    return float(np.clip(pen, 0.0, 1.0))


def compute_len_anomaly(vi_asr: str | None, y: str | None) -> float:
    """
    Spec Section 2.2:
      r = len(en_words) / max(len(vi_words), 1)
      [0.60, 1.50] -> 0.0
      r < 0.60     -> clip((0.60 - r) / (0.60 - 0.35), 0.0, 1.0)
      r > 1.50     -> clip((r - 1.50) / (2.80 - 1.50), 0.0, 1.0)
    """
    en_words = extract_words(y)
    vi_words = extract_words(vi_asr)
    r = len(en_words) / float(max(len(vi_words), 1))
    if 0.60 <= r <= 1.50:
        return 0.0
    if r < 0.60:
        return float(np.clip((0.60 - r) / (0.60 - 0.35), 0.0, 1.0))
    return float(np.clip((r - 1.50) / (2.80 - 1.50), 0.0, 1.0))


def compute_cross_paradigm_agreement(y_a: str | None, y_b: str | None) -> float:
    """Symmetric sentence-level chrF++ (`word_order=2`) scaled to `[0.0, 1.0]`."""
    a = (y_a or "").strip()
    b = (y_b or "").strip()
    if not a or not b:
        return 0.0
    c_ab = float(sacrebleu.sentence_chrf(a, [b], word_order=2).score)
    c_ba = float(sacrebleu.sentence_chrf(b, [a], word_order=2).score)
    return float(np.clip((c_ab + c_ba) / 200.0, 0.0, 1.0))


def compute_composite_score(
    q_qe: float,
    s_agree: float,
    rep_pen: float,
    len_pen: float,
) -> float:
    """
    Faithfulness-Aware Composite Score (Spec Section 2.2):
      S(y_k) = clip(0.65 * q_qe + 0.25 * s_agree - 0.10 * rep_pen - 0.10 * len_pen, 0.0, 1.0)
    """
    raw = 0.65 * float(q_qe) + 0.25 * float(s_agree) - 0.10 * float(rep_pen) - 0.10 * float(len_pen)
    return float(np.clip(raw, 0.0, 1.0))


def compute_cpqwd_soft_weight(score_star: float, tau: float = 0.45) -> float:
    """`w_i = clip((S(y_star) - tau) / (1.0 - tau), 0.0, 1.0)`."""
    if tau >= 1.0:
        raise ValueError(f"tau must be < 1.0, got {tau}")
    if float(score_star) <= float(tau):
        return 0.0
    return float(np.clip((float(score_star) - float(tau)) / (1.0 - float(tau)), 0.0, 1.0))


def metricx_error_to_quality(raw_error_score: float | np.ndarray) -> float | np.ndarray:
    """
    Invert MetricX-24 MQM error prediction (`0.0 = perfect` .. `25.0 = worst`) into `[0.0, 1.0]` quality:
      `q_qe = clip(1.0 - clip(raw_error_score, 0.0, 25.0) / 25.0, 0.0, 1.0)`
    """
    if isinstance(raw_error_score, np.ndarray):
        clamped = np.clip(raw_error_score.astype(np.float64), 0.0, 25.0)
        return np.clip(1.0 - clamped / 25.0, 0.0, 1.0)
    clamped_f = float(np.clip(float(raw_error_score), 0.0, 25.0))
    return float(np.clip(1.0 - clamped_f / 25.0, 0.0, 1.0))


def format_metricx24_input(source: str, hypothesis: str, reference: str | None = None) -> str:
    """Official Google MetricX-24 hybrid prompt formatting (Spec Section 2.3)."""
    src = " ".join(str(source).strip().split())
    hyp = " ".join(str(hypothesis).strip().split())
    if reference is None:
        return f"source: {src} candidate: {hyp}"
    ref = " ".join(str(reference).strip().split())
    return f"source: {src} candidate: {hyp} reference: {ref}"


def evaluate_dual_teacher_sample(
    meta: dict[str, Any],
    vi_asr: str,
    y_a: str,
    y_b: str,
    q_a: float,
    q_b: float,
    tau: float = 0.45,
    single_rescue_min_qe: float = 0.70,
    cpo_min_margin: float = 0.06,
    cpo_min_winner_score: float = 0.65,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """
    Apply full Spec Section 2.1 & 2.2 decision logic to one utterance `(x_i, vi_asr, y_A, y_B)`.
    Returns `(cpqwd_record_or_None, cpcpo_pair_or_None, status_tag)`.
    """
    vi_clean = (vi_asr or "").strip()
    if len(extract_words(vi_clean)) < 2:
        return None, None, "rejected_short_vi_asr"

    is_halluc, halluc_reason = check_asr_hallucination(vi_clean, y_a, y_b)
    if is_halluc:
        return None, None, f"rejected_asr_boilerplate({halluc_reason})"

    pass_a, reason_a = check_candidate_hard_filter(vi_clean, y_a)
    pass_b, reason_b = check_candidate_hard_filter(vi_clean, y_b)

    if not pass_a and not pass_b:
        return None, None, f"rejected_both_hard({reason_a}|{reason_b})"

    s_agree = compute_cross_paradigm_agreement(y_a, y_b) if (pass_a and pass_b) else 0.0
    rep_a = compute_rep_penalty(y_a) if pass_a else 1.0
    rep_b = compute_rep_penalty(y_b) if pass_b else 1.0
    len_a = compute_len_anomaly(vi_clean, y_a) if pass_a else 1.0
    len_b = compute_len_anomaly(vi_clean, y_b) if pass_b else 1.0

    score_a = compute_composite_score(q_a, s_agree, rep_a, len_a) if pass_a else 0.0
    score_b = compute_composite_score(q_b, s_agree, rep_b, len_b) if pass_b else 0.0

    both_passed = pass_a and pass_b
    if both_passed:
        winner = "A" if score_a >= score_b else "B"
        winner_qe_only = "A" if q_a >= q_b else "B"
        # ASR-Anchor Mismatch Guard: if E2E Teacher A and ASR+MT Teacher B have near-zero
        # cross-paradigm agreement (s_agree < 0.15) AND text-anchored QE scores A near zero
        # (q_a < 0.15) while favoring B, vi_asr likely hallucinated off-audio.
        if winner == "B" and s_agree < 0.15 and float(q_a) < 0.15:
            return None, None, "rejected_asr_anchor_mismatch"
    elif pass_a:
        if float(q_a) < single_rescue_min_qe:
            return None, None, "rejected_single_a_low_qe"
        winner = "A"
        winner_qe_only = "A"
    else:
        if float(q_b) < single_rescue_min_qe:
            return None, None, "rejected_single_b_low_qe"
        winner = "B"
        winner_qe_only = "B"

    en_target = y_a.strip() if winner == "A" else y_b.strip()
    s_star = score_a if winner == "A" else score_b
    w_i = compute_cpqwd_soft_weight(s_star, tau=tau)

    uid = str(meta["utterance_id"])
    audio_path = str(meta["audio_path"])
    dur = float(meta["duration_sec"])
    src_ds = str(meta.get("source_dataset", ""))
    dialect = str(meta.get("dialect_region", "Unknown"))

    cpqwd_row: dict[str, Any] | None = None
    if w_i > 0.0:
        cpqwd_row = {
            # Exact schema per docs/PHASE2_TRISIGNAL_SPEC.md Section 2.1
            "utterance_id": uid,
            "audio_path": audio_path,
            "duration_sec": round(dur, 3),
            "source_dataset": src_ds,
            "dialect_region": dialect,
            "vi_asr": vi_clean,
            "en_teacher_a": (y_a or "").strip(),
            "en_teacher_b": (y_b or "").strip(),
            "en_target": en_target,
            "winner": winner,
            "winner_qe_only": winner_qe_only,
            "q_a": round(float(q_a), 4),
            "q_b": round(float(q_b), 4),
            "s_agree": round(float(s_agree), 4),
            "rep_a": round(float(rep_a), 4),
            "rep_b": round(float(rep_b), 4),
            "len_pen_a": round(float(len_a), 4),
            "len_pen_b": round(float(len_b), 4),
            "score_a": round(float(score_a), 4),
            "score_b": round(float(score_b), 4),
            "sample_weight": round(float(w_i), 4),
            # Compatibility aliases for Stage-1/2 VivosS2TTDataset & prompt inspection
            "utt_id": uid,
            "audio_abspath": audio_path,
            "vi_norm": vi_clean.lower(),
            "en": en_target,
            "w_i": round(float(w_i), 4),
        }

    cpcpo_row: dict[str, Any] | None = None
    margin = abs(score_a - score_b)
    if both_passed and margin >= cpo_min_margin and s_star >= cpo_min_winner_score:
        if score_a >= score_b:
            y_w, y_l = y_a.strip(), y_b.strip()
            score_w, score_l = score_a, score_b
            q_w, q_l = q_a, q_b
            source_pair = "A_over_B"
        else:
            y_w, y_l = y_b.strip(), y_a.strip()
            score_w, score_l = score_b, score_a
            q_w, q_l = q_b, q_a
            source_pair = "B_over_A"

        cpcpo_row = {
            "utterance_id": uid,
            "utt_id": uid,
            "audio_path": audio_path,
            "duration_sec": round(dur, 3),
            "source_dataset": src_ds,
            "dialect_region": dialect,
            "vi_asr": vi_clean,
            "y_w": y_w,
            "y_l": y_l,
            "score_w": round(float(score_w), 4),
            "score_l": round(float(score_l), 4),
            "q_w": round(float(q_w), 4),
            "q_l": round(float(q_l), 4),
            "margin": round(float(margin), 4),
            "s_agree": round(float(s_agree), 4),
            "source_pair": source_pair,
            "winner_qe_only": winner_qe_only,
        }

    status = "accepted_cpqwd" if cpqwd_row is not None else "rejected_below_tau"
    return cpqwd_row, cpcpo_row, status


def filter_and_rank_cpo_pairs(
    pairs: list[dict[str, Any]],
    max_pairs: int = 20000,
) -> list[dict[str, Any]]:
    """Sort eligible CPO pairs descending by `margin` (tie-break by `score_w`) and cap at `max_pairs`."""
    ranked = sorted(
        pairs,
        key=lambda r: (float(r["margin"]), float(r.get("score_w", 0.0))),
        reverse=True,
    )
    return ranked[:max_pairs] if max_pairs > 0 else ranked


class _DirectMT5SentencePieceTokenizer:
    """
    Lightweight native C++ SentencePiece wrapper for mT5 (`spiece.model`).

    Bypasses `transformers>=5.x`'s Python protobuf `SpmConverter`, which fails on
    containers where `sentencepiece`'s generated protobuf version is newer than
    the installed `protobuf` runtime. Uses `sentencepiece.SentencePieceProcessor`
    directly in C++ and preserves exact mT5 vocab/sentinel IDs (`<extra_id_10> = 250089`).
    """

    def __init__(self, sp_processor: Any, extra_ids: int = 100) -> None:
        self.sp = sp_processor
        self.extra_ids = int(extra_ids)
        self.sp_size = int(self.sp.get_piece_size())
        self.vocab_size = self.sp_size + self.extra_ids if self.sp_size == 250000 else self.sp_size
        self.pad_token_id = int(self.sp.pad_id()) if int(self.sp.pad_id()) >= 0 else 0
        self.eos_token_id = int(self.sp.eos_id()) if int(self.sp.eos_id()) >= 0 else 1
        self.unk_token_id = int(self.sp.unk_id()) if int(self.sp.unk_id()) >= 0 else 2

    @classmethod
    def from_hf_repo(
        cls,
        repo_id: str,
        filename: str = "spiece.model",
        extra_ids: int = 100,
    ) -> "_DirectMT5SentencePieceTokenizer":
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download

        spiece_path = hf_hub_download(repo_id=repo_id, filename=filename)
        sp = spm.SentencePieceProcessor(model_file=spiece_path)
        return cls(sp, extra_ids=extra_ids)

    def __len__(self) -> int:
        return self.vocab_size

    def convert_tokens_to_ids(self, token: str) -> int:
        tid = int(self.sp.piece_to_id(token))
        if tid != self.unk_token_id:
            return tid
        m = re.fullmatch(r"<extra_id_(\d+)>", token)
        if m:
            idx = int(m.group(1))
            if 0 <= idx < self.extra_ids:
                return int(self.vocab_size - 1 - idx)
        return self.unk_token_id

    def __call__(
        self,
        texts: list[str] | str,
        max_length: int | None = None,
        truncation: bool = True,
        padding: bool = False,
    ) -> dict[str, Any]:
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        out_ids: list[list[int]] = []
        for txt in batch:
            ids = list(self.sp.encode(str(txt), out_type=int))
            if truncation and max_length is not None and max_length > 0 and len(ids) >= max_length:
                ids = ids[: max(max_length - 1, 0)]
            ids.append(self.eos_token_id)
            out_ids.append(ids)
        if padding:
            return self.pad({"input_ids": out_ids}, padding=True, return_tensors="pt")
        return {"input_ids": out_ids[0] if single else out_ids}

    def pad(
        self,
        encoded_inputs: dict[str, list[list[int]]],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        import torch

        seqs = encoded_inputs["input_ids"]
        max_len = max((len(s) for s in seqs), default=1)
        padded_ids: list[list[int]] = []
        attn_masks: list[list[int]] = []
        for s in seqs:
            seq_list = list(s)
            pad_n = max_len - len(seq_list)
            padded_ids.append(seq_list + [self.pad_token_id] * pad_n)
            attn_masks.append([1] * len(seq_list) + [0] * pad_n)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            }
        return {"input_ids": padded_ids, "attention_mask": attn_masks}


class MetricX24QEScorer:
    """
    Google MetricX-24 (`google/metricx-24-hybrid-large-v2p6-bfloat16`) Regression Wrapper (Spec Section 2.3).
    Strictly extracts `logits[:, 0, 250089]` (`<extra_id_10>`) from `MT5ForConditionalGeneration`
    with `decoder_input_ids = zeros((B, 1))`, clamps to `[0.0, 25.0]`, and runs mandatory 3-pair sanity test.
    """

    def __init__(
        self,
        model_name: str = "google/metricx-24-hybrid-large-v2p6-bfloat16",
        tokenizer_name: str = "google/mt5-xl",
        batch_size: int = 64,
        max_input_length: int = 1024,
        run_sanity: bool = True,
    ) -> None:
        import torch
        from transformers import AutoTokenizer, MT5ForConditionalGeneration

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_input_length = max_input_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )

        tok = None
        tok_errors: list[str] = []
        # Always prioritize official mT5 SentencePiece tokenizers (`google/mt5-xl`, `google/mt5-large`)
        # before the MetricX repo, because MetricX checkpoints often omit full `spiece.model` (250,100 vocab).
        # If transformers' protobuf-based SpmConverter fails, fall back directly to C++ SentencePieceProcessor.
        for tok_cand in (tokenizer_name, "google/mt5-large", model_name):
            for use_fast in (True, False):
                try:
                    cand_tok = AutoTokenizer.from_pretrained(tok_cand, use_fast=use_fast)
                    cand_extra_10 = int(cand_tok.convert_tokens_to_ids(METRICX_EXTRA_ID_10_TOKEN))
                    cand_vocab = int(getattr(cand_tok, "vocab_size", 0) or len(cand_tok))
                    if cand_vocab >= 250000 and cand_extra_10 == METRICX_EXTRA_ID_10_ID:
                        tok = cand_tok
                        self.tokenizer_used = f"{tok_cand} (use_fast={use_fast})"
                        break
                    tok_errors.append(
                        f"{tok_cand}(fast={use_fast}): vocab={cand_vocab}, extra_id_10={cand_extra_10}"
                    )
                except Exception as exc:
                    tok_errors.append(f"{tok_cand}(fast={use_fast}): {exc}")
            if tok is not None:
                break
            try:
                cand_tok = _DirectMT5SentencePieceTokenizer.from_hf_repo(tok_cand)
                cand_extra_10 = int(cand_tok.convert_tokens_to_ids(METRICX_EXTRA_ID_10_TOKEN))
                if cand_tok.vocab_size >= 250000 and cand_extra_10 == METRICX_EXTRA_ID_10_ID:
                    tok = cand_tok
                    self.tokenizer_used = (
                        f"{tok_cand} (direct-sentencepiece, sp_size={cand_tok.sp_size}, vocab={cand_tok.vocab_size})"
                    )
                    break
                tok_errors.append(
                    f"{tok_cand}(direct-spm): sp_size={cand_tok.sp_size}, vocab={cand_tok.vocab_size}, extra_id_10={cand_extra_10}"
                )
            except Exception as exc:
                tok_errors.append(f"{tok_cand}(direct-spm): {exc}")
        if tok is None:
            raise RuntimeError(
                f"Could not load valid 250k-vocab mT5 tokenizer mapping {METRICX_EXTRA_ID_10_TOKEN} -> "
                f"{METRICX_EXTRA_ID_10_ID}. Attempts: {tok_errors}"
            )
        self.tokenizer = tok

        extra_10_id = int(self.tokenizer.convert_tokens_to_ids(METRICX_EXTRA_ID_10_TOKEN))
        assert extra_10_id == METRICX_EXTRA_ID_10_ID, (
            f"Tokenizer {self.tokenizer_used} mapped {METRICX_EXTRA_ID_10_TOKEN} -> {extra_10_id}, "
            f"expected {METRICX_EXTRA_ID_10_ID}!"
        )

        print(
            f"[METRICX-24] Loading {model_name} (tokenizer={self.tokenizer_used}, dtype={self.dtype}) ...",
            flush=True,
        )
        try:
            self.model = MT5ForConditionalGeneration.from_pretrained(model_name, dtype=self.dtype).to(self.device).eval()
        except TypeError:
            self.model = MT5ForConditionalGeneration.from_pretrained(model_name, torch_dtype=self.dtype).to(self.device).eval()

        self.strip_eos = True
        if run_sanity:
            self.run_sanity_check()

    def _predict_raw_batch(self, formatted_texts: list[str], strip_eos: bool) -> list[float]:
        import torch

        enc = self.tokenizer(
            formatted_texts,
            max_length=self.max_input_length,
            truncation=True,
            padding=False,
        )
        eos_id = self.tokenizer.eos_token_id
        input_ids_list: list[list[int]] = []
        for ids in enc["input_ids"]:
            seq = list(ids)
            if strip_eos and eos_id is not None and len(seq) > 1 and seq[-1] == eos_id:
                seq = seq[:-1]
            input_ids_list.append(seq)

        padded = self.tokenizer.pad({"input_ids": input_ids_list}, padding=True, return_tensors="pt")
        input_ids = padded["input_ids"].to(self.device)
        attention_mask = padded["attention_mask"].to(self.device)
        decoder_input_ids = torch.zeros((input_ids.size(0), 1), dtype=torch.long, device=self.device)

        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.dtype,
                enabled=(self.device.type == "cuda" and self.dtype != torch.float32),
            ):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    return_dict=True,
                )
            raw_scores = outputs.logits[:, 0, METRICX_EXTRA_ID_10_ID].float()
            clamped = torch.clamp(raw_scores, 0.0, 25.0)
        return [float(x) for x in clamped.cpu().tolist()]

    def run_sanity_check(self) -> dict[str, float]:
        """
        Mandatory Spec Section 2.3 sanity check before full 60h run:
        Tests 3 pairs (good translation, wrong meaning, severe repetition) and asserts
        `raw_score(good) < raw_score(bad) - 5.0`.
        """
        src = "Hôm nay thời tiết ở Hà Nội rất đẹp, trời nắng nhẹ và mát mẻ."
        hyp_good = "Today the weather in Hanoi is very nice, lightly sunny and cool."
        hyp_bad_meaning = "Submarine diesel engines exploded inside the medieval cathedral."
        hyp_bad_repeat = "weather weather weather weather in Hanoi weather weather weather weather"

        prompts = [
            format_metricx24_input(src, hyp_good),
            format_metricx24_input(src, hyp_bad_meaning),
            format_metricx24_input(src, hyp_bad_repeat),
        ]

        scores = self._predict_raw_batch(prompts, strip_eos=True)
        if not (scores[0] < scores[1] - 5.0 and scores[0] < scores[2] - 5.0):
            alt_scores = self._predict_raw_batch(prompts, strip_eos=False)
            if alt_scores[0] < alt_scores[1] - 5.0 and alt_scores[0] < alt_scores[2] - 5.0:
                self.strip_eos = False
                scores = alt_scores

        s_good, s_wrong, s_rep = scores
        print(
            f"[METRICX-24 SANITY] raw_error(good)={s_good:.3f} | raw_error(wrong)={s_wrong:.3f} | "
            f"raw_error(repeat)={s_rep:.3f} (strip_eos={self.strip_eos})",
            flush=True,
        )
        assert s_good < s_wrong - 5.0 and s_good < s_rep - 5.0, (
            f"MetricX-24 sanity test FAILED! Expected raw_score(good) < raw_score(bad) - 5.0, "
            f"got good={s_good:.3f}, wrong={s_wrong:.3f}, repeat={s_rep:.3f}"
        )
        return {"good_error": s_good, "wrong_error": s_wrong, "repeat_error": s_rep}

    def score_qe(
        self,
        sources: list[str],
        hypotheses: list[str],
        references: list[str] | None = None,
    ) -> tuple[list[float], list[float]]:
        """Return `(quality_scores_0_to_1, raw_error_scores_0_to_25)`."""
        if references is None:
            formatted = [format_metricx24_input(s, h) for s, h in zip(sources, hypotheses)]
        else:
            formatted = [
                format_metricx24_input(s, h, r) for s, h, r in zip(sources, hypotheses, references)
            ]

        raw_all: list[float] = []
        for i in range(0, len(formatted), self.batch_size):
            raw_all.extend(
                self._predict_raw_batch(formatted[i : i + self.batch_size], strip_eos=self.strip_eos)
            )
        qual_arr = metricx_error_to_quality(np.asarray(raw_all, dtype=np.float64))
        return [float(x) for x in qual_arr.tolist()], raw_all


class CometKiwiQEScorer:
    """Reference-free `Unbabel/wmt22-cometkiwi-da` QE wrapper normalized to `[0.0, 1.0]`."""

    def __init__(
        self,
        model_name: str = "Unbabel/wmt22-cometkiwi-da",
        batch_size: int = 64,
        run_sanity: bool = True,
    ) -> None:
        import sys
        from pathlib import Path

        import torch
        from comet import download_model, load_from_checkpoint

        scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from score_comet_and_sigtest import _patch_comet_encoder_for_transformers5

        self.model_name = model_name
        self.batch_size = batch_size
        self.gpus = 1 if torch.cuda.is_available() else 0
        if self.gpus > 0 and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

        print(f"[COMETKIWI] Loading {model_name} (gpus={self.gpus}, batch_size={batch_size}) ...", flush=True)
        ckpt_path = download_model(model_name)
        try:
            self.model = load_from_checkpoint(ckpt_path)
        except Exception as exc:
            if "weights_only" not in str(exc) and "WeightsUnpickler" not in str(exc):
                raise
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
        if run_sanity:
            self.run_sanity_check()

    def score_qe(self, sources: list[str], hypotheses: list[str]) -> tuple[list[float], list[float]]:
        data = [{"src": s, "mt": h} for s, h in zip(sources, hypotheses)]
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

        raw = [float(x) for x in (out.scores if hasattr(out, "scores") else out[0])]
        clipped = [float(np.clip(x, 0.0, 1.0)) for x in raw]
        return clipped, raw

    def run_sanity_check(self) -> None:
        src = "Hôm nay thời tiết ở Hà Nội rất đẹp, trời nắng nhẹ và mát mẻ."
        q_vals, _ = self.score_qe(
            [src, src],
            [
                "Today the weather in Hanoi is very nice, lightly sunny and cool.",
                "Submarine diesel engines exploded inside the medieval cathedral.",
            ],
        )
        print(f"[COMETKIWI SANITY] q(good)={q_vals[0]:.3f} vs q(wrong)={q_vals[1]:.3f}", flush=True)
        assert q_vals[0] > q_vals[1] + 0.15, f"COMETKiwi sanity check failed: {q_vals}"
