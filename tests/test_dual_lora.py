"""Comprehensive unit tests for Asymmetric Dual-LoRA Whisper S2TT (runs fast on CPU)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from peft.tuners.lora import LoraLayer
from transformers import WhisperConfig, WhisperForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.config import load_config
from s2tt.data.ctc_vocab import VietnameseCharCTCVocab
from s2tt.data.vivos_dataset import WhisperMultiTaskCollator
from s2tt.models.droppath import DropPathSpec, apply_drop_path
from s2tt.models.dual_lora import DualLoraSpec, verify_dual_lora_ranks
from s2tt.models.whisper_multitask import WhisperDualLoraMultiTask
from s2tt.training.metrics import compute_repetition_metrics, compute_s2tt_metrics


def make_tiny_whisper(num_layers: int = 4, d_model: int = 64) -> WhisperForConditionalGeneration:
    torch.manual_seed(123)
    cfg = WhisperConfig(
        vocab_size=256,
        num_mel_bins=16,
        encoder_layers=num_layers,
        decoder_layers=num_layers,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=d_model * 2,
        decoder_ffn_dim=d_model * 2,
        d_model=d_model,
        max_source_positions=50,
        max_target_positions=32,
        pad_token_id=2,
        eos_token_id=2,  # Intentionally match Whisper's pad_token_id == eos_token_id!
        bos_token_id=1,
        decoder_start_token_id=1,
    )
    return WhisperForConditionalGeneration(cfg)


def init_nonzero_lora_b(model: nn.Module, std: float = 0.05) -> None:
    """Initialize all lora_B weights to non-zero values so DropPath / merge tests cannot false-pass."""
    gen = torch.Generator().manual_seed(999)
    for name, mod in model.named_modules():
        if isinstance(mod, LoraLayer) and "default" in mod.lora_B:
            with torch.no_grad():
                mod.lora_B["default"].weight.normal_(mean=0.0, std=std, generator=gen)


class TestDualLoraWhisper(unittest.TestCase):
    def test_asymmetric_ranks_and_alphas(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
        spec = DualLoraSpec(enc_r=8, enc_alpha=16, dec_r=32, dec_alpha=64)
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=20,
            ctc_weight=0.3,
        )
        stats = verify_dual_lora_ranks(wrapper.whisper, spec)
        # 4 layers * 4 attn projs in encoder = 16; 4 layers * 8 attn projs in decoder = 32
        self.assertEqual(stats["enc_lora_modules"], 16)
        self.assertEqual(stats["dec_lora_modules"], 32)
        self.assertEqual(stats["dec_cross_attn_lora_modules"], 16)

        # Verify base Whisper parameters are 100% frozen
        for name, param in wrapper.whisper.named_parameters():
            if "lora_" in name:
                self.assertTrue(param.requires_grad, f"LoRA param should be trainable: {name}")
            else:
                self.assertFalse(param.requires_grad, f"Base param should be frozen: {name}")

    def test_parameter_matched_r48_equals_r16_r64(self) -> None:
        base_asym = make_tiny_whisper(num_layers=4, d_model=64)
        spec_asym = DualLoraSpec(enc_r=16, enc_alpha=32, dec_r=64, dec_alpha=128)
        m_asym = WhisperDualLoraMultiTask.from_base_model(
            base_asym, spec_asym, DropPathSpec(enabled=False), ctc_weight=0.0
        )

        base_unif = make_tiny_whisper(num_layers=4, d_model=64)
        spec_unif = DualLoraSpec(enc_r=48, enc_alpha=96, dec_r=48, dec_alpha=96)
        m_unif = WhisperDualLoraMultiTask.from_base_model(
            base_unif, spec_unif, DropPathSpec(enabled=False), ctc_weight=0.0
        )

        s_asym = m_asym.parameter_summary()
        s_unif = m_unif.parameter_summary()
        self.assertEqual(
            s_asym["total_lora_trainable_params"],
            s_unif["total_lora_trainable_params"],
            "Uniform r=48 must match Asymmetric (16, 64) trainable LoRA param count 100% exactly!",
        )

    def test_frozen_encoder_r0_and_reverse_r64_r16(self) -> None:
        # 1. Frozen encoder (r_enc=0, r_dec=32)
        base_f = make_tiny_whisper(num_layers=4, d_model=64)
        spec_f = DualLoraSpec(enc_r=0, enc_alpha=0, dec_r=32, dec_alpha=64)
        m_f = WhisperDualLoraMultiTask.from_base_model(
            base_f, spec_f, DropPathSpec(enabled=True, drop_prob=0.1), ctc_vocab_size=20, ctc_weight=0.3
        )
        stats_f = m_f.parameter_summary()
        self.assertEqual(stats_f["enc_lora_modules"], 0)
        self.assertEqual(stats_f["enc_trainable_params"], 0)
        self.assertEqual(stats_f["dec_lora_modules"], 32)
        # Forward + backward works cleanly with frozen encoder + CTC head
        feats = torch.randn(2, 16, 100)
        labels = torch.tensor([[1, 10, 11, 2, -100], [1, 12, 13, 14, 2]])
        out = m_f(
            input_features=feats,
            labels=labels,
            ctc_labels=torch.tensor([3, 4, 5, 6, 7]),
            ctc_label_lengths=torch.tensor([2, 3]),
            encoder_input_lengths=torch.tensor([20, 25]),
        )
        out["loss"].backward()
        self.assertTrue(torch.isfinite(out["loss"]))

        # 2. Reverse asymmetric (r_enc=32, r_dec=8)
        base_rev = make_tiny_whisper(num_layers=4, d_model=64)
        spec_rev = DualLoraSpec(enc_r=32, enc_alpha=64, dec_r=8, dec_alpha=16)
        m_rev = WhisperDualLoraMultiTask.from_base_model(
            base_rev, spec_rev, DropPathSpec(enabled=True, drop_prob=0.1), ctc_weight=0.0
        )
        stats_rev = verify_dual_lora_ranks(m_rev.whisper, spec_rev)
        self.assertEqual(stats_rev["enc_lora_modules"], 16)
        self.assertEqual(stats_rev["dec_lora_modules"], 32)

    def test_droppath_behavior_train_vs_eval(self) -> None:
        # Direct edge-case test: p >= 1.0 returns exact zeros with no division by zero
        x = torch.ones(3, 5, 8)
        dropped = apply_drop_path(x, drop_prob=1.0, training=True)
        self.assertTrue(torch.all(dropped == 0.0))
        self.assertTrue(torch.isfinite(dropped).all())

        # Full model test with NON-ZERO lora_B weights to prevent false passes!
        base_ref = make_tiny_whisper(num_layers=4, d_model=64)
        base_ref.eval()
        feats = torch.randn(2, 16, 100)
        labels = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, -100]])

        with torch.no_grad():
            ref_logits = base_ref(input_features=feats, labels=labels).logits

        # Build decoder-only LoRA (enc_r=0) with drop_prob=1.0 constant + NON-ZERO lora_B
        base_dp = make_tiny_whisper(num_layers=4, d_model=64)
        base_dp.load_state_dict(base_ref.state_dict())
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base_dp,
            lora_spec=DualLoraSpec(enc_r=0, enc_alpha=0, dec_r=16, dec_alpha=32, dec_dropout=0.0),
            droppath_spec=DropPathSpec(
                enabled=True, scope="decoder_lora", drop_prob=1.0, schedule="constant"
            ),
            ctc_weight=0.0,
        )
        init_nonzero_lora_b(wrapper.whisper, std=0.1)

        # In eval() mode, DropPath is OFF -> non-zero lora_B MUST change logits vs frozen base!
        wrapper.eval()
        with torch.no_grad():
            eval_logits_1 = wrapper(input_features=feats, labels=labels)["logits"]
            eval_logits_2 = wrapper(input_features=feats, labels=labels)["logits"]
        self.assertTrue(torch.allclose(eval_logits_1, eval_logits_2, atol=1e-6))
        max_diff_vs_base = (eval_logits_1 - ref_logits).abs().max().item()
        self.assertGreater(
            max_diff_vs_base,
            1e-3,
            "Non-zero lora_B should measurably shift logits in eval() mode!",
        )

        # In train() mode with drop_prob=1.0 (and Whisper dropout=0), DropPath zeroes lora_B -> matches frozen base!
        wrapper.whisper.config.dropout = 0.0
        wrapper.whisper.config.attention_dropout = 0.0
        wrapper.whisper.config.activation_dropout = 0.0
        for m in wrapper.whisper.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        wrapper.train()
        with torch.no_grad():
            train_dropped_logits = wrapper(input_features=feats, labels=labels)["logits"]
        self.assertTrue(
            torch.allclose(train_dropped_logits, ref_logits, atol=1e-5),
            "With drop_prob=1.0 on decoder_lora in train(), output must fall back to frozen Whisper base!",
        )

        # Verify linear schedule strictly increases with decoder depth
        wrapper_lin = WhisperDualLoraMultiTask.from_base_model(
            base_model=make_tiny_whisper(num_layers=4, d_model=64),
            lora_spec=DualLoraSpec(enc_r=8, enc_alpha=16, dec_r=16, dec_alpha=32),
            droppath_spec=DropPathSpec(enabled=True, scope="decoder_lora", drop_prob=0.15, schedule="linear"),
            ctc_weight=0.0,
        )
        probs = wrapper_lin.droppath_controller.layer_probs
        self.assertAlmostEqual(probs[0], 0.0)
        self.assertAlmostEqual(probs[3], 0.15)
        self.assertTrue(probs[0] < probs[1] < probs[2] < probs[3])

    def test_merge_and_unload_equivalence(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=DualLoraSpec(enc_r=8, enc_alpha=16, dec_r=32, dec_alpha=64),
            droppath_spec=DropPathSpec(enabled=True, scope="decoder_lora", drop_prob=0.1, schedule="linear"),
            ctc_vocab_size=25,
            ctc_weight=0.3,
        )
        init_nonzero_lora_b(wrapper.whisper, std=0.08)
        wrapper.eval()

        feats = torch.randn(2, 16, 100)
        labels = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, -100]])

        with torch.no_grad():
            unmerged_logits = wrapper(input_features=feats, labels=labels)["logits"]

        merged = wrapper.export_inference_model()
        self.assertIsInstance(merged, WhisperForConditionalGeneration)
        self.assertFalse(hasattr(merged, "ctc_head"))
        self.assertEqual(sum(1 for m in merged.modules() if isinstance(m, LoraLayer)), 0)

        with torch.no_grad():
            merged_logits = merged(input_features=feats, labels=labels).logits

        self.assertTrue(
            torch.allclose(unmerged_logits, merged_logits, atol=1e-4, rtol=1e-4),
            f"Max diff after merge_and_unload: {(unmerged_logits - merged_logits).abs().max().item()}",
        )

    def test_multitask_ctc_and_ce_gradients(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=DualLoraSpec(enc_r=8, enc_alpha=16, dec_r=16, dec_alpha=32),
            droppath_spec=DropPathSpec(enabled=True, drop_prob=0.1),
            ctc_vocab_size=30,
            ctc_weight=0.3,
        )
        feats = torch.randn(2, 16, 100)
        labels = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, -100]])
        out = wrapper(
            input_features=feats,
            labels=labels,
            ctc_labels=torch.tensor([2, 3, 4, 5, 6, 7, 8]),
            ctc_label_lengths=torch.tensor([3, 4]),
            encoder_input_lengths=torch.tensor([30, 40]),
        )
        expected_total = 0.3 * out["ctc_loss"] + 0.7 * out["ce_loss"]
        self.assertTrue(torch.allclose(out["loss"], expected_total, atol=1e-5))
        out["loss"].backward()

        self.assertIsNotNone(wrapper.ctc_head.weight.grad)
        enc_has_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for n, p in wrapper.whisper.named_parameters()
            if p.requires_grad and ".encoder." in n
        )
        dec_has_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for n, p in wrapper.whisper.named_parameters()
            if p.requires_grad and ".decoder." in n
        )
        self.assertTrue(enc_has_grad, "Encoder LoRA must receive gradients")
        self.assertTrue(dec_has_grad, "Decoder LoRA must receive gradients")

        # Ablation D (ctc_weight=0.0)
        wrapper_no_ctc = WhisperDualLoraMultiTask.from_base_model(
            base_model=make_tiny_whisper(num_layers=4, d_model=64),
            lora_spec=DualLoraSpec(enc_r=8, enc_alpha=16, dec_r=16, dec_alpha=32),
            droppath_spec=DropPathSpec(enabled=False),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        )
        self.assertIsNone(wrapper_no_ctc.ctc_head)
        out_no_ctc = wrapper_no_ctc(input_features=feats, labels=labels)
        self.assertEqual(out_no_ctc["ctc_loss"].item(), 0.0)
        self.assertTrue(torch.allclose(out_no_ctc["loss"], out_no_ctc["ce_loss"]))

    def test_collator_preserves_eos_token(self) -> None:
        eos_id = 50257  # Whisper pad_token_id == eos_token_id == 50257
        prefix = (50258, 50278, 50359, 50364)  # [<|sot|>, <|vi|>, <|translate|>, <|notimestamps|>]
        collator = WhisperMultiTaskCollator(
            eos_token_id=eos_id,
            prefix_token_ids=prefix,
            mask_prefix_in_loss=True,
            include_ctc=True,
        )
        features = [
            {
                "utt_id": "u1",
                "input_features": torch.zeros(16, 100),
                "label_ids": [100, 200, eos_id],
                "encoder_input_length": 25,
                "vi_norm": "xin chào",
                "en": "hello",
                "is_seen_in_train": False,
                "ctc_label_ids": [2, 3, 4],
            },
            {
                "utt_id": "u2",
                "input_features": torch.zeros(16, 100),
                "label_ids": [300, 400, 500, 600, eos_id],
                "encoder_input_length": 40,
                "vi_norm": "xin chào thế giới",
                "en": "hello world today",
                "is_seen_in_train": True,
                "ctc_label_ids": [2, 3, 4, 5, 6],
            },
        ]
        batch = collator(features)
        labels = batch["labels"]
        dec_in = batch["decoder_input_ids"]
        # Sequence length = len(prefix) + len(tgt) - 1 = 4 + 5 - 1 = 8
        self.assertEqual(tuple(labels.shape), (2, len(prefix) + 5 - 1))
        self.assertEqual(tuple(dec_in.shape), tuple(labels.shape))

        for row_idx, tgt_tokens in [(0, [100, 200, eos_id]), (1, [300, 400, 500, 600, eos_id])]:
            lbl_row = labels[row_idx].tolist()
            din_row = dec_in[row_idx].tolist()
            # 1. decoder_input_ids MUST start with exact uncorrupted Whisper prefix (NEVER pad_token_id!)
            self.assertEqual(din_row[: len(prefix)], list(prefix))
            # 2. Position len(prefix)-1 (<|notimestamps|>) must predict tgt_tokens[0]
            self.assertEqual(lbl_row[: len(prefix) - 1], [-100] * (len(prefix) - 1))
            self.assertEqual(lbl_row[len(prefix) - 1], tgt_tokens[0])
            # 3. Causal alignment: dec_in[len(prefix) + j] == tgt_tokens[j] predicts lbl[len(prefix) + j] == tgt_tokens[j+1]
            for j in range(len(tgt_tokens) - 1):
                self.assertEqual(din_row[len(prefix) + j], tgt_tokens[j])
                self.assertEqual(lbl_row[len(prefix) + j], tgt_tokens[j + 1])
            # 4. Final non-(-100) token in labels MUST be true eos_token_id
            eos_pos = len(prefix) - 1 + len(tgt_tokens) - 1
            self.assertEqual(lbl_row[eos_pos], eos_id, f"Row {row_idx} lost its true EOS token!")
            # 5. All padding strictly after EOS is -100 in labels and eos_id in decoder_input_ids
            self.assertEqual(lbl_row[eos_pos + 1 :], [-100] * (len(lbl_row) - eos_pos - 1))
            self.assertEqual(din_row[eos_pos + 1 :], [eos_id] * (len(din_row) - eos_pos - 1))

        # Check CTC flat concatenation & lengths
        self.assertEqual(batch["ctc_label_lengths"].tolist(), [3, 5])
        self.assertEqual(batch["ctc_labels"].tolist(), [2, 3, 4, 2, 3, 4, 5, 6])

    def test_ctc_vocab_train_only_and_unk(self) -> None:
        vocab = VietnameseCharCTCVocab.build_from_texts(["xin chào", "việt nam"])
        self.assertEqual(vocab.blank_id, 0)
        enc_seen = vocab.encode("xin chào")
        self.assertTrue(all(tid >= 2 for tid in enc_seen))
        # Unseen character 'z' maps safely to unk_id (1)
        enc_unseen = vocab.encode("z")
        self.assertEqual(enc_unseen, [vocab.unk_id])

    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        base1 = make_tiny_whisper(num_layers=4, d_model=64)
        spec = DualLoraSpec(enc_r=8, enc_alpha=16, dec_r=16, dec_alpha=32)
        dp = DropPathSpec(enabled=False)
        m1 = WhisperDualLoraMultiTask.from_base_model(base1, spec, dp, ctc_vocab_size=20, ctc_weight=0.3)
        init_nonzero_lora_b(m1.whisper, std=0.05)
        m1.eval()

        feats = torch.randn(2, 16, 100)
        labels = torch.tensor([[1, 5, 6, 2], [1, 7, 8, 2]])
        with torch.no_grad():
            out1 = m1(input_features=feats, labels=labels)

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = Path(tmp) / "ckpt"
            m1.save_adapter_and_head(save_dir)

            base2 = make_tiny_whisper(num_layers=4, d_model=64)
            m2 = WhisperDualLoraMultiTask.from_base_model(base2, spec, dp, ctc_vocab_size=20, ctc_weight=0.3)
            m2.load_adapter_and_head(save_dir)
            m2.eval()
            with torch.no_grad():
                out2 = m2(input_features=feats, labels=labels)

            self.assertTrue(torch.allclose(out1["logits"], out2["logits"], atol=1e-5))
            self.assertTrue(torch.allclose(m1.ctc_head.weight, m2.ctc_head.weight))

    def test_all_yaml_configs_ceteris_paribus_and_metrics(self) -> None:
        cfg_dir = REPO_ROOT / "configs"
        rank_configs = [
            "exp_dual_lora_main.yaml",
            "abl_uniform_r16.yaml",
            "abl_uniform_r48_matched.yaml",
            "abl_uniform_r64.yaml",
            "abl_reverse_r64_r16.yaml",
            "abl_freeze_enc_r64.yaml",
        ]
        for fname in rank_configs:
            c = load_config(cfg_dir / fname)
            self.assertEqual(c["lora"]["encoder"]["alpha"], c["lora"]["encoder"]["r"])
            self.assertEqual(c["lora"]["decoder"]["alpha"], c["lora"]["decoder"]["r"])
            self.assertEqual(c["training"]["epochs"], 4)
            self.assertAlmostEqual(c["training"]["learning_rate"], 3.5e-5)
            self.assertEqual(c["training"]["per_device_eval_batch_size"], 16)
            self.assertEqual(c["data"]["train_manifest"], "hybrid_train.jsonl")
            self.assertEqual(c["data"]["fleurs_val_manifest"], "fleurs_val.jsonl")
            self.assertTrue(c["droppath"]["enabled"], f"{fname} must keep droppath enabled")
            self.assertAlmostEqual(c["droppath"]["drop_prob"], 0.10)
            self.assertEqual(c["droppath"]["scope"], "decoder_lora")
            self.assertAlmostEqual(c["multitask"]["ctc_weight"], 0.10)
            self.assertEqual(c["generation"]["no_repeat_ngram_size"], 0)

        c_no_dp = load_config(cfg_dir / "abl_no_droppath.yaml")
        self.assertFalse(c_no_dp["droppath"]["enabled"])
        self.assertAlmostEqual(c_no_dp["multitask"]["ctc_weight"], 0.10)

        c_no_ctc = load_config(cfg_dir / "abl_no_ctc.yaml")
        self.assertTrue(c_no_ctc["droppath"]["enabled"])
        self.assertAlmostEqual(c_no_ctc["multitask"]["ctc_weight"], 0.0)

        # Verify repetition_rate catches hallucination loops accurately
        rep = compute_repetition_metrics(
            [
                "The weather is nice today.",
                "the cat sat on the mat the cat sat on the mat the cat sat on the mat",
            ]
        )
        self.assertAlmostEqual(rep["repetition_rate"], 50.0)
        self.assertGreater(rep["ngram_rep_ratio"], 0.0)

        m = compute_s2tt_metrics(
            ["The weather is very nice today.", "Good morning to everyone in the room."],
            ["The weather is very nice today.", "Good morning to everyone in the room."],
        )
        self.assertAlmostEqual(m["bleu"], 100.0, places=1)
        self.assertAlmostEqual(m["chrf"], 100.0, places=1)
        self.assertAlmostEqual(m["chrfpp"], 100.0, places=1)
        self.assertAlmostEqual(m["chrf2"], 100.0, places=1)
        self.assertEqual(m["repetition_rate"], 0.0)

        m_partial = compute_s2tt_metrics(
            ["St. Peter Square had too many people today."],
            ["The number of people in St. Peter's Square was too large."],
        )
        self.assertGreater(m_partial["chrf"], m_partial["chrfpp"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
