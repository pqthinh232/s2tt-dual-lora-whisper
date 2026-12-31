"""Mandatory Anti-Leakage Guard for Open Vietnamese Speech Distillation (Phase 2 Sprint 1).

Enforces zero evaluation leakage against `FLEURS-test` and `VIVOS-test` via:
  1. Unicode NFC + lowercase + punctuation-stripped Vietnamese text normalization
  2. Exact normalized text match rejection
  3. High-overlap fuzzy n-gram Jaccard rejection (`>= 0.85` default, checking both word n-grams & char n-grams)
  4. Audio PCM16 MD5 + 2-second center-window acoustic fingerprint deduplication
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf


def normalize_vi_text_for_dedup(text: str | None) -> str:
    """Lowercase NFC Vietnamese normalization stripping punctuation and collapsing whitespace."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = s.replace("\u200b", " ").replace("\ufeff", " ").replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _word_ngrams(norm_text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = norm_text.split()
    if not words:
        return set()
    eff_n = min(n, len(words))
    return {tuple(words[i : i + eff_n]) for i in range(len(words) - eff_n + 1)}


def _char_ngrams(norm_text: str, n: int = 4) -> set[str]:
    if not norm_text:
        return set()
    eff_n = min(n, len(norm_text))
    return {norm_text[i : i + eff_n] for i in range(len(norm_text) - eff_n + 1)}


def compute_ngram_jaccard(
    text_a: str | None,
    text_b: str | None,
    word_n: int = 3,
    char_n: int = 4,
) -> float:
    """
    Compute maximum of word n-gram Jaccard and character n-gram Jaccard on normalized Vietnamese text.
    Returns value in `[0.0, 1.0]`.
    """
    na = normalize_vi_text_for_dedup(text_a)
    nb = normalize_vi_text_for_dedup(text_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    wa, wb = _word_ngrams(na, n=word_n), _word_ngrams(nb, n=word_n)
    w_union = len(wa | wb)
    w_jacc = (len(wa & wb) / w_union) if w_union > 0 else 0.0

    ca, cb = _char_ngrams(na, n=char_n), _char_ngrams(nb, n=char_n)
    c_union = len(ca | cb)
    c_jacc = (len(ca & cb) / c_union) if c_union > 0 else 0.0

    return float(max(w_jacc, c_jacc))


def compute_audio_fingerprints(audio_16k: np.ndarray, sr: int = 16000) -> tuple[str, str]:
    """
    Return `(full_pcm16_md5, center_2s_int8_md5)` for 16kHz mono float32 waveform.
    - `full_pcm16_md5`: exact 16-bit PCM MD5 digest.
    - `center_2s_int8_md5`: coarse 8-bit center 2.0s slice digest (for clips >= 1.5s) catching trimmed duplicates.
    """
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.round(arr * 32767.0), -32768.0, 32767.0).astype("<i2")
    full_md5 = hashlib.md5(pcm16.tobytes()).hexdigest()

    win = min(len(pcm16), 2 * sr)
    start = max(0, (len(pcm16) - win) // 2)
    center_slice = (pcm16[start : start + win] // 256).astype("i1")
    center_md5 = hashlib.md5(center_slice.tobytes()).hexdigest()
    return full_md5, center_md5


class AntiLeakageGuard:
    """Fast inverted-index text & audio anti-leakage firewall against FLEURS-test and VIVOS-test."""

    def __init__(
        self,
        forbidden_texts: Iterable[str],
        forbidden_audio_md5s: Iterable[str] = (),
        forbidden_center_md5s: Iterable[str] = (),
        jaccard_threshold: float = 0.85,
        word_n: int = 3,
        char_n: int = 4,
    ) -> None:
        self.jaccard_threshold = float(jaccard_threshold)
        self.word_n = int(word_n)
        self.char_n = int(char_n)

        unique_norm: list[str] = []
        seen_norm: set[str] = set()
        for raw in forbidden_texts:
            nt = normalize_vi_text_for_dedup(raw)
            if nt and nt not in seen_norm:
                seen_norm.add(nt)
                unique_norm.append(nt)

        self.forbidden_exact: set[str] = seen_norm
        self.forbidden_list: list[str] = unique_norm
        self._ref_word_ngrams: list[set[tuple[str, ...]]] = [
            _word_ngrams(t, n=self.word_n) for t in self.forbidden_list
        ]
        self._ref_char_ngrams: list[set[str]] = [
            _char_ngrams(t, n=self.char_n) for t in self.forbidden_list
        ]

        # Build inverted index over char shingles & words so candidate lookup is sub-millisecond
        self._char_inv: dict[str, list[int]] = defaultdict(list)
        self._word_inv: dict[str, list[int]] = defaultdict(list)
        for idx, nt in enumerate(self.forbidden_list):
            for sh in self._ref_char_ngrams[idx]:
                self._char_inv[sh].append(idx)
            for w in set(nt.split()):
                self._word_inv[w].append(idx)

        self.forbidden_audio_md5s: set[str] = {str(h) for h in forbidden_audio_md5s if h}
        self.forbidden_center_md5s: set[str] = {str(h) for h in forbidden_center_md5s if h}
        self.seen_pool_audio_md5s: set[str] = set()
        self.seen_pool_center_md5s: set[str] = set()

    @classmethod
    def from_benchmark_manifests(
        cls,
        fleurs_test_manifest: Path | None = None,
        vivos_test_manifest: Path | None = None,
        fleurs_audio_root: Path | None = None,
        vivos_audio_root: Path | None = None,
        jaccard_threshold: float = 0.85,
        hash_benchmark_audio: bool = True,
    ) -> "AntiLeakageGuard":
        texts: list[str] = []
        full_md5s: list[str] = []
        center_md5s: list[str] = []

        def _ingest_manifest(mpath: Path | None, default_root: Path | None) -> int:
            if mpath is None or not mpath.exists():
                return 0
            count = 0
            with mpath.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    txt = str(row.get("vi_raw") or row.get("vi_norm") or "").strip()
                    if txt:
                        texts.append(txt)
                        count += 1
                    if hash_benchmark_audio and row.get("audio_relpath"):
                        rel = Path(str(row["audio_relpath"]))
                        root = Path(str(row.get("audio_root") or default_root or "."))
                        wav_p = rel if rel.is_absolute() else (root / rel)
                        if not wav_p.exists() and default_root is not None:
                            wav_p = default_root / rel
                        if wav_p.exists():
                            try:
                                arr, sr = sf.read(str(wav_p), dtype="float32")
                                if arr.ndim > 1:
                                    arr = arr.mean(axis=1)
                                if sr == 16000:
                                    fm, cm = compute_audio_fingerprints(arr, sr=16000)
                                    full_md5s.append(fm)
                                    center_md5s.append(cm)
                            except Exception:
                                pass
            return count

        n_fleurs = _ingest_manifest(fleurs_test_manifest, fleurs_audio_root)
        n_vivos = _ingest_manifest(vivos_test_manifest, vivos_audio_root)

        if n_fleurs == 0:
            # Fallback to HF google/fleurs vi_vn test split if local manifest isn't materialized yet
            try:
                from datasets import load_dataset

                vi_ds = load_dataset("google/fleurs", "vi_vn", split="test", trust_remote_code=True)
                for row in vi_ds:
                    txt = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
                    if txt:
                        texts.append(txt)
            except Exception:
                pass

        return cls(
            forbidden_texts=texts,
            forbidden_audio_md5s=full_md5s,
            forbidden_center_md5s=center_md5s,
            jaccard_threshold=jaccard_threshold,
        )

    def check_text(self, text: str | None) -> tuple[bool, str | None, float, str | None]:
        """
        Check candidate Vietnamese transcript against forbidden evaluation sets.
        Returns `(is_leaked, reason, max_jaccard, matched_forbidden_text)`.
        """
        norm = normalize_vi_text_for_dedup(text)
        if not norm:
            return False, None, 0.0, None

        if norm in self.forbidden_exact:
            return True, "exact_text_match", 1.0, norm

        c_shingles = _char_ngrams(norm, n=self.char_n)
        w_ngrams = _word_ngrams(norm, n=self.word_n)

        candidate_indices: set[int] = set()
        for sh in c_shingles:
            if sh in self._char_inv:
                candidate_indices.update(self._char_inv[sh])
        for w in set(norm.split()):
            if w in self._word_inv:
                candidate_indices.update(self._word_inv[w])

        best_jacc = 0.0
        best_ref: str | None = None
        for idx in candidate_indices:
            ref_w = self._ref_word_ngrams[idx]
            w_u = len(w_ngrams | ref_w)
            wj = (len(w_ngrams & ref_w) / w_u) if w_u > 0 else 0.0

            ref_c = self._ref_char_ngrams[idx]
            c_u = len(c_shingles | ref_c)
            cj = (len(c_shingles & ref_c) / c_u) if c_u > 0 else 0.0

            score = wj if wj >= cj else cj
            if score > best_jacc:
                best_jacc = score
                best_ref = self.forbidden_list[idx]
                if best_jacc >= self.jaccard_threshold:
                    return (
                        True,
                        f"ngram_jaccard>={self.jaccard_threshold:.2f}",
                        round(float(best_jacc), 4),
                        best_ref,
                    )

        return False, None, round(float(best_jacc), 4), best_ref

    def check_audio(
        self,
        audio_16k: np.ndarray,
        sr: int = 16000,
        register_if_clean: bool = True,
    ) -> tuple[bool, str | None, str, str]:
        """
        Check 16kHz audio waveform against forbidden test hashes and within-corpus duplicate hashes.
        Returns `(is_rejected, reason, full_md5, center_md5)`.
        """
        full_md5, center_md5 = compute_audio_fingerprints(audio_16k, sr=sr)
        if full_md5 in self.forbidden_audio_md5s or center_md5 in self.forbidden_center_md5s:
            return True, "benchmark_audio_fingerprint_match", full_md5, center_md5
        if full_md5 in self.seen_pool_audio_md5s or center_md5 in self.seen_pool_center_md5s:
            return True, "duplicate_pool_audio_fingerprint", full_md5, center_md5
        if register_if_clean:
            self.seen_pool_audio_md5s.add(full_md5)
            self.seen_pool_center_md5s.add(center_md5)
        return False, None, full_md5, center_md5
