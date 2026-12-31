"""CPU Unit Tests for Phase 2 Sprint 1: Anti-Leakage, MetricX-24 QE Inversion, CP-QWD/CP-CPO, & FP32->BF16 DoRA Merge."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from peft.tuners.lora import LoraLayer
from transformers import WhisperConfig, WhisperForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.data.anti_leakage import (
    AntiLeakageGuard,
    compute_ngram_jaccard,
    normalize_vi_text_for_dedup,
)
from s2tt.data.cpqwd_scoring import (
    METRICX_EXTRA_ID_10_ID,
    _DirectMT5SentencePieceTokenizer,
    check_asr_hallucination,
    check_candidate_hard_filter,
    compute_composite_score,
    compute_cpqwd_soft_weight,
    compute_cross_paradigm_agreement,
    compute_len_anomaly,
    compute_rep_penalty,
    evaluate_dual_teacher_sample,
    filter_and_rank_cpo_pairs,
    format_metricx24_input,
    metricx_error_to_quality,
)
from s2tt.models.droppath import DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec
from s2tt.models.whisper_multitask import WhisperDualLoraMultiTask


class TestSprint1KDDataPipeline(unittest.TestCase):
    def test_anti_leakage_exact_fuzzy_and_audio_fingerprint(self) -> None:
        forbidden = [
            "Châu Âu là một lục địa tương đối nhỏ, nhưng có nhiều quốc gia độc lập!",
            "Số lượng người có mặt quá đông nên không phải ai cũng vào được quảng trường.",
        ]
        rng = np.random.default_rng(42)
        bench_wave = (0.3 * rng.standard_normal(16000 * 3)).astype(np.float32)

        guard = AntiLeakageGuard(forbidden_texts=forbidden, jaccard_threshold=0.85)
        # Register benchmark audio hash as forbidden
        _, _, bm_full_md5, bm_center_md5 = guard.check_audio(bench_wave, register_if_clean=False)
        guard.forbidden_audio_md5s.add(bm_full_md5)
        guard.forbidden_center_md5s.add(bm_center_md5)

        # 1. Exact match after punctuation/case/whitespace normalization
        is_leak, reason, jacc, _ = guard.check_text(
            "  châu âu là một lục địa tương đối nhỏ   nhưng có nhiều quốc gia độc lập "
        )
        self.assertTrue(is_leak)
        self.assertEqual(reason, "exact_text_match")
        self.assertAlmostEqual(jacc, 1.0)

        # 2. Near-duplicate ASR variant (1 minor char/word variation -> Jaccard >= 0.85)
        near_dup = "châu âu là một lục địa tương đối nhỏ nhưng có nhiều quốc gia độc lập."
        self.assertEqual(normalize_vi_text_for_dedup(near_dup), normalize_vi_text_for_dedup(forbidden[0]))

        near_asr_typo = "số lượng người có mặt quá đông nên không phải ai cũng vào được quảng trường lớn"
        jacc_val = compute_ngram_jaccard(near_asr_typo, forbidden[1])
        self.assertGreaterEqual(jacc_val, 0.85)
        is_leak_fuzzy, reason_fuzzy, _, _ = guard.check_text(near_asr_typo)
        self.assertTrue(is_leak_fuzzy)
        self.assertEqual(reason_fuzzy, "ngram_jaccard>=0.85")

        # 3. Clean unrelated multi-dialect news sentence passes
        clean_news = "Dự báo thời tiết khu vực miền Trung ngày mai có mưa rào rải rác vào chiều tối."
        is_leak_clean, reason_clean, jacc_clean, _ = guard.check_text(clean_news)
        self.assertFalse(is_leak_clean)
        self.assertIsNone(reason_clean)
        self.assertLess(jacc_clean, 0.30)

        # 4. Audio fingerprint catches both benchmark leak and within-pool duplicate
        aud_leak, aud_reason, _, _ = guard.check_audio(bench_wave)
        self.assertTrue(aud_leak)
        self.assertEqual(aud_reason, "benchmark_audio_fingerprint_match")

        novel_wave = (0.25 * rng.standard_normal(16000 * 4)).astype(np.float32)
        dup_first, reason_first, _, _ = guard.check_audio(novel_wave, register_if_clean=True)
        self.assertFalse(dup_first)
        self.assertIsNone(reason_first)

        dup_second, reason_second, _, _ = guard.check_audio(novel_wave, register_if_clean=True)
        self.assertTrue(dup_second)
        self.assertEqual(reason_second, "duplicate_pool_audio_fingerprint")

    def test_metricx24_score_inversion_and_prompt_format(self) -> None:
        self.assertEqual(METRICX_EXTRA_ID_10_ID, 250089)

        qe_str = format_metricx24_input("xin chào việt nam", "Hello Vietnam.")
        self.assertEqual(qe_str, "source: xin chào việt nam candidate: Hello Vietnam.")

        ref_str = format_metricx24_input("xin chào việt nam", "Hello Vietnam.", "Greetings, Vietnam.")
        self.assertEqual(
            ref_str,
            "source: xin chào việt nam candidate: Hello Vietnam. reference: Greetings, Vietnam.",
        )

        # MetricX outputs error scores in [0, 25] where 0 = perfect, 25 = worst -> must invert!
        self.assertAlmostEqual(float(metricx_error_to_quality(0.0)), 1.0)
        self.assertAlmostEqual(float(metricx_error_to_quality(25.0)), 0.0)
        self.assertAlmostEqual(float(metricx_error_to_quality(12.5)), 0.5)
        self.assertAlmostEqual(float(metricx_error_to_quality(-3.0)), 1.0)
        self.assertAlmostEqual(float(metricx_error_to_quality(40.0)), 0.0)

        arr_err = np.array([1.25, 5.0, 20.0], dtype=np.float32)
        arr_q = metricx_error_to_quality(arr_err)
        self.assertTrue(np.allclose(arr_q, np.array([0.95, 0.80, 0.20])))
        self.assertGreater(arr_q[0], arr_q[1])
        self.assertGreater(arr_q[1], arr_q[2])

    def test_hard_filters_and_closed_form_penalties(self) -> None:
        vi_src = "hôm nay hội nghị kinh tế quốc tế diễn ra tại thành phố đà nẵng"  # 14 words

        ok, reason = check_candidate_hard_filter(
            vi_src, "Today the international economic conference takes place in Da Nang city."
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)

        # Empty & 1-word rejections
        self.assertEqual(check_candidate_hard_filter(vi_src, "   "), (False, "empty"))
        self.assertEqual(check_candidate_hard_filter(vi_src, "Today."), (False, "under_2_words"))

        # CJK leakage rejection
        ok_cjk, r_cjk = check_candidate_hard_filter(
            vi_src, "Today the international 经济 conference takes place in Da Nang."
        )
        self.assertFalse(ok_cjk)
        self.assertEqual(r_cjk, "cjk_leak")

        # 4-gram repeated >= 3 times rejection
        ok_rep, r_rep = check_candidate_hard_filter(
            vi_src,
            "in da nang city in da nang city in da nang city today",
        )
        self.assertFalse(ok_rep)
        self.assertEqual(r_rep, "4gram_repeat>=3")

        # Word length ratio outside [0.35, 2.80] rejection (14 Vi words -> 3 En words = 0.214 < 0.35)
        ok_short, r_short = check_candidate_hard_filter(vi_src, "Today in Danang.")
        self.assertFalse(ok_short)
        self.assertTrue(str(r_short).startswith("word_ratio_out_of_bounds"))

        # Closed-form rep_penalty: 8 words with one repeated 4-gram ("in da nang city" x2 -> 5 total 4-grams, 4 unique -> 1 - 4/5 = 0.20)
        self.assertAlmostEqual(
            compute_rep_penalty("in da nang city in da nang city"),
            1.0 - (4.0 / 5.0),
            places=6,
        )
        self.assertAlmostEqual(compute_rep_penalty("Today the weather is very nice."), 0.0)

        # Closed-form len_anomaly: [0.60, 1.50] -> 0.0; r=0.475 -> (0.60 - 0.475)/0.25 = 0.50; r=2.15 -> (2.15 - 1.50)/1.30 = 0.50
        vi_20 = " ".join(["từ"] * 20)
        self.assertAlmostEqual(compute_len_anomaly(vi_20, " ".join(["word"] * 20)), 0.0)
        self.assertAlmostEqual(compute_len_anomaly(" ".join(["từ"] * 40), " ".join(["word"] * 19)), 0.5, places=5)
        self.assertAlmostEqual(compute_len_anomaly(" ".join(["từ"] * 20), " ".join(["word"] * 43)), 0.5, places=5)

    def test_composite_score_soft_weights_and_cpo_filtering(self) -> None:
        meta = {
            "utterance_id": "vimd_train_000001",
            "audio_path": "/tmp/vimd_train_000001.flac",
            "duration_sec": 6.4,
            "source_dataset": "nguyendv02/ViMD_Dataset",
            "dialect_region": "Central",
        }
        vi_asr = "chính quyền địa phương đang triển khai nhiều giải pháp hỗ trợ người dân vùng lũ"  # 16 words

        # Anti-Reward-Hacking scenario:
        # Teacher A has slightly higher raw QE (0.83 vs 0.82), BUT bloats length & repeats a 4-gram twice!
        # Teacher B is concise and clean -> composite score S(y_B) must beat S(y_A) (`winner != winner_qe_only`)!
        y_a_bloated = (
            "Local authorities are deploying many solutions to support people in flood areas "
            "to support people in flood areas across the entire central province region today indeed."
        )  # 26 words (r = 26/16 = 1.625 > 1.50 -> len_pen > 0, plus repeated 4-grams -> rep_pen > 0)
        y_b_clean = "Local authorities are implementing various measures to assist residents in flood-affected areas."

        cpqwd_row, cpo_row, status = evaluate_dual_teacher_sample(
            meta=meta,
            vi_asr=vi_asr,
            y_a=y_a_bloated,
            y_b=y_b_clean,
            q_a=0.83,
            q_b=0.82,
            tau=0.45,
        )
        self.assertEqual(status, "accepted_cpqwd")
        assert cpqwd_row is not None
        self.assertEqual(cpqwd_row["winner_qe_only"], "A")
        self.assertEqual(cpqwd_row["winner"], "B")
        self.assertEqual(cpqwd_row["en_target"], y_b_clean)

        # Verify exact Spec Section 2.1 schema keys are all present
        required_spec_keys = {
            "utterance_id",
            "audio_path",
            "duration_sec",
            "source_dataset",
            "dialect_region",
            "vi_asr",
            "en_teacher_a",
            "en_teacher_b",
            "en_target",
            "winner",
            "q_a",
            "q_b",
            "s_agree",
            "rep_a",
            "rep_b",
            "len_pen_a",
            "len_pen_b",
            "score_a",
            "score_b",
            "sample_weight",
        }
        self.assertTrue(required_spec_keys.issubset(cpqwd_row.keys()))

        # Verify exact soft weight formula w_i = clip((S_star - 0.45) / 0.55, 0, 1)
        s_agree_expected = compute_cross_paradigm_agreement(y_a_bloated, y_b_clean)
        s_b_expected = compute_composite_score(0.82, s_agree_expected, 0.0, 0.0)
        w_expected = compute_cpqwd_soft_weight(s_b_expected, tau=0.45)
        self.assertAlmostEqual(cpqwd_row["score_b"], round(s_b_expected, 4), places=4)
        self.assertAlmostEqual(cpqwd_row["sample_weight"], round(w_expected, 4), places=4)

        # Single-survivor rule (Spec Section 2.2): A has CJK leak (hard fail), B passes:
        # 1) q_b = 0.65 (< 0.70) -> rejected!
        r_low, cpo_low, st_low = evaluate_dual_teacher_sample(
            meta=meta,
            vi_asr=vi_asr,
            y_a="Local authorities 政府 are deploying solutions.",
            y_b=y_b_clean,
            q_a=0.80,
            q_b=0.65,
            tau=0.45,
        )
        self.assertIsNone(r_low)
        self.assertIsNone(cpo_low)
        self.assertEqual(st_low, "rejected_single_b_low_qe")

        # 2) q_b = 0.85 (>= 0.70) -> rescued for CP-QWD, but strictly EXCLUDED from CPO pairs!
        r_high, cpo_high, st_high = evaluate_dual_teacher_sample(
            meta=meta,
            vi_asr=vi_asr,
            y_a="Local authorities 政府 are deploying solutions.",
            y_b=y_b_clean,
            q_a=0.80,
            q_b=0.85,
            tau=0.45,
        )
        self.assertIsNotNone(r_high)
        self.assertIsNone(cpo_high)
        self.assertEqual(st_high, "accepted_cpqwd")

        # High-disagreement CPO pair check (`margin >= 0.06` and `S(y_w) >= 0.65`)
        # Realistic weaker teacher translation shares topic overlap (`s_agree ~ 0.45`) so S(y_w) > 0.65
        y_weak = "Local authorities are taking some measures to help people in the flood."
        _, cpo_valid, _ = evaluate_dual_teacher_sample(
            meta=meta,
            vi_asr=vi_asr,
            y_a=y_weak,
            y_b=y_b_clean,
            q_a=0.55,
            q_b=0.92,
            tau=0.45,
            cpo_min_margin=0.06,
            cpo_min_winner_score=0.65,
        )
        assert cpo_valid is not None
        self.assertEqual(cpo_valid["y_w"], y_b_clean)
        self.assertEqual(cpo_valid["y_l"], y_weak)
        self.assertEqual(cpo_valid["source_pair"], "B_over_A")
        self.assertGreaterEqual(cpo_valid["margin"], 0.06)
        self.assertGreaterEqual(cpo_valid["score_w"], 0.65)

        ranked = filter_and_rank_cpo_pairs(
            [
                {**cpo_valid, "utterance_id": "u1", "margin": 0.09},
                {**cpo_valid, "utterance_id": "u2", "margin": 0.24},
                {**cpo_valid, "utterance_id": "u3", "margin": 0.15},
            ],
            max_pairs=2,
        )
        self.assertEqual([p["utterance_id"] for p in ranked], ["u2", "u3"])

    def test_dora_fp32_upcast_then_bf16_merge_clean(self) -> None:
        torch.manual_seed(2027)
        cfg = WhisperConfig(
            vocab_size=128,
            num_mel_bins=16,
            encoder_layers=4,
            decoder_layers=4,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=128,
            decoder_ffn_dim=128,
            d_model=64,
            max_source_positions=50,
            max_target_positions=32,
            pad_token_id=2,
            eos_token_id=2,
            bos_token_id=1,
            decoder_start_token_id=1,
        )
        base_bf16 = WhisperForConditionalGeneration(cfg).to(torch.bfloat16)
        spec = DualLoraSpec(
            encoder_split_layer=2,
            enc_low_r=0,
            enc_low_alpha=0,
            enc_high_r=16,
            enc_high_alpha=32,
            dec_cross_r=16,
            dec_cross_alpha=32,
            dec_self_r=4,
            dec_self_alpha=8,
            use_dora=True,
        )
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base_bf16,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        ).to(torch.bfloat16)

        gen = torch.Generator().manual_seed(77)
        for name, mod in wrapper.whisper.named_modules():
            if isinstance(mod, LoraLayer) and "default" in mod.lora_B:
                with torch.no_grad():
                    w_noise = torch.randn(mod.lora_B["default"].weight.shape, generator=gen) * 0.08
                    mod.lora_B["default"].weight.copy_(w_noise.to(torch.bfloat16))
        for name, param in wrapper.whisper.named_parameters():
            if "lora_magnitude_vector" in name:
                with torch.no_grad():
                    m_noise = 1.0 + 0.12 * torch.randn(param.shape, generator=gen)
                    param.mul_(m_noise.to(param.dtype))

        # Reference exact FP32 merge -> cast BF16
        ref_fp32_copy = copy.deepcopy(wrapper.whisper).cpu().float()
        ref_merged = ref_fp32_copy.merge_and_unload().to(torch.bfloat16).eval()

        # Production export_inference_model() on BF16 wrapper
        prod_merged = wrapper.export_inference_model()
        self.assertEqual(sum(1 for m in prod_merged.modules() if isinstance(m, LoraLayer)), 0)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in prod_merged.parameters()))

        for (n1, p1), (n2, p2) in zip(ref_merged.named_parameters(), prod_merged.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.equal(p1, p2), f"Parameter mismatch on {n1} vs exact FP32->BF16 merge")

    def test_direct_mt5_sentencepiece_tokenizer_fallback(self) -> None:
        class _FakeSP:
            def __init__(self, piece_size: int) -> None:
                self._size = piece_size

            def get_piece_size(self) -> int:
                return self._size

            def pad_id(self) -> int:
                return 0

            def eos_id(self) -> int:
                return 1

            def unk_id(self) -> int:
                return 2

            def piece_to_id(self, tok: str) -> int:
                return 2  # mimic SPM without sentinel strings in vocab

            def encode(self, text: str, out_type: type = int) -> list[int]:
                return [10 + i for i in range(len(text.split()))]

        for sp_size in (250000, 250100):
            tok = _DirectMT5SentencePieceTokenizer(_FakeSP(sp_size), extra_ids=100)
            self.assertEqual(tok.vocab_size, 250100)
            self.assertEqual(tok.convert_tokens_to_ids("<extra_id_10>"), METRICX_EXTRA_ID_10_ID)
            self.assertEqual(tok.convert_tokens_to_ids("<extra_id_0>"), 250099)
            self.assertEqual(tok.convert_tokens_to_ids("<extra_id_99>"), 250000)

        tok = _DirectMT5SentencePieceTokenizer(_FakeSP(250100), extra_ids=100)
        enc = tok(["a b", "a b c d e f"], max_length=5, truncation=True, padding=False)
        self.assertEqual(enc["input_ids"], [[10, 11, 1], [10, 11, 12, 13, 1]])

        # Simulate MetricX strip_eos=True then pad
        stripped = [seq[:-1] for seq in enc["input_ids"]]
        padded = tok.pad({"input_ids": stripped}, padding=True, return_tensors="pt")
        self.assertEqual(padded["input_ids"].shape, (2, 4))
        self.assertEqual(padded["input_ids"][0].tolist(), [10, 11, 0, 0])
        self.assertEqual(padded["attention_mask"][0].tolist(), [1, 1, 0, 0])
        self.assertEqual(padded["input_ids"][1].tolist(), [10, 11, 12, 13])
        self.assertEqual(padded["attention_mask"][1].tolist(), [1, 1, 1, 1])

    def test_asr_hallucination_and_anchor_mismatch_guard(self) -> None:
        meta = {
            "utterance_id": "doof_ferb_lsvsc_train_009342",
            "audio_path": "/tmp/sample.flac",
            "duration_sec": 8.94,
            "source_dataset": "doof-ferb/LSVSC",
            "dialect_region": "North",
        }
        # 1. Whisper YouTube boilerplate hallucination in vi_asr must be rejected from both CP-QWD & CP-CPO
        is_h, r_h = check_asr_hallucination("Hãy đăng ký kênh để ủng hộ kênh của mình nhé.")
        self.assertTrue(is_h)
        self.assertEqual(r_h, "vi_asr_youtube_boilerplate")

        cpqwd_yt, cpo_yt, st_yt = evaluate_dual_teacher_sample(
            meta=meta,
            vi_asr="Hãy đăng ký kênh để ủng hộ kênh của mình nhé.",
            y_a="This morning, a suspected explosion of a gas pipeline occurred at the industrial complex.",
            y_b="Please subscribe to the channel to support my channel.",
            q_a=0.0,
            q_b=0.976,
        )
        self.assertIsNone(cpqwd_yt)
        self.assertIsNone(cpo_yt)
        self.assertTrue(st_yt.startswith("rejected_asr_boilerplate"))

        # 2. Unseen off-audio ASR hallucination (non-YouTube) caught by ASR-anchor mismatch guard
        cpqwd_mm, cpo_mm, st_mm = evaluate_dual_teacher_sample(
            meta=meta,
            vi_asr="Xin chào tất cả mọi người đến với chương trình hôm nay.",
            y_a="The provincial agricultural department announced severe flood damage across six coastal districts.",
            y_b="Hello everyone and welcome to today's program.",
            q_a=0.05,
            q_b=0.95,
        )
        self.assertIsNone(cpqwd_mm)
        self.assertIsNone(cpo_mm)
        self.assertEqual(st_mm, "rejected_asr_anchor_mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
