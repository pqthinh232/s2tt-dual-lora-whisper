"""Comprehensive unit tests for Asymmetric Dual-LoRA Whisper S2TT (runs fast on CPU)."""

from __future__ import annotations

import json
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
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from s2tt.config import apply_seed_override, load_config
from s2tt.data.ctc_vocab import VietnameseCharCTCVocab
from s2tt.data.vivos_dataset import (
    VivosS2TTDataset,
    WhisperMultiTaskCollator,
    is_fleurs_manifest_row,
)
from s2tt.models.droppath import DropPathSpec, apply_drop_path
from s2tt.models.dual_lora import DualLoraSpec, verify_dual_lora_ranks
from s2tt.models.whisper_multitask import SpecAugmentSpec, WhisperDualLoraMultiTask
from s2tt.training.metrics import compute_repetition_metrics, compute_s2tt_metrics
from s2tt.training.trainer import DualLoraTrainer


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

    def test_four_zone_selective_lora_ranks(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
        spec = DualLoraSpec(
            encoder_split_layer=2,
            enc_low_r=0,
            enc_low_alpha=0,
            enc_high_r=32,
            enc_high_alpha=64,
            dec_cross_r=32,
            dec_cross_alpha=64,
            dec_self_r=4,
            dec_self_alpha=8,
        )
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        )
        stats = verify_dual_lora_ranks(wrapper.whisper, spec)
        zones = stats["zones"]

        # Mini-Whisper: 4 enc layers split at 2 -> low=2*4=8 (frozen), high=2*4=8; dec: 4*4=16 self, 4*4=16 cross
        self.assertEqual(zones["encoder_low"]["lora_modules"], 0)
        self.assertEqual(zones["encoder_low"]["trainable_params"], 0)
        self.assertEqual(zones["encoder_high"]["lora_modules"], 8)
        self.assertEqual(zones["decoder_cross_attn"]["lora_modules"], 16)
        self.assertEqual(zones["decoder_self_attn"]["lora_modules"], 16)

        # Exact parameter formula: 2 * d_model * r per square (64x64) Linear projection
        exp_enc_high = 8 * (2 * 64 * 32)
        exp_dec_cross = 16 * (2 * 64 * 32)
        exp_dec_self = 16 * (2 * 64 * 4)
        self.assertEqual(zones["encoder_high"]["trainable_params"], exp_enc_high)
        self.assertEqual(zones["decoder_cross_attn"]["trainable_params"], exp_dec_cross)
        self.assertEqual(zones["decoder_self_attn"]["trainable_params"], exp_dec_self)
        self.assertEqual(
            stats["total_lora_trainable_params"],
            exp_enc_high + exp_dec_cross + exp_dec_self,
        )

        # Double-check layers 0 and 1 in encoder have zero trainable params
        for name, param in wrapper.whisper.named_parameters():
            if ".encoder.layers.0." in name or ".encoder.layers.1." in name:
                self.assertFalse(param.requires_grad, f"encoder_low param must be frozen: {name}")

    def test_spec_augment_train_vs_eval(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
        spec = DualLoraSpec(
            encoder_split_layer=2,
            enc_low_r=0,
            enc_low_alpha=0,
            enc_high_r=8,
            enc_high_alpha=16,
            dec_cross_r=8,
            dec_cross_alpha=16,
            dec_self_r=4,
            dec_self_alpha=8,
        )
        spec_aug = SpecAugmentSpec(
            enabled=True,
            mask_time_prob=0.30,
            mask_time_length=4,
            mask_time_min_masks=2,
            mask_feature_prob=0.30,
            mask_feature_length=4,
            mask_feature_min_masks=1,
        )
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
            spec_augment_spec=spec_aug,
        )
        torch.manual_seed(7)
        feats = torch.randn(2, 16, 100)
        dec_in = torch.tensor([[1, 10, 11], [1, 12, 13]], dtype=torch.long)

        # In train(), two forwards on the exact same input must differ due to random SpecAugment masks
        wrapper.train()
        out_tr1 = wrapper(input_features=feats, decoder_input_ids=dec_in)["encoder_last_hidden_state"].detach()
        out_tr2 = wrapper(input_features=feats, decoder_input_ids=dec_in)["encoder_last_hidden_state"].detach()
        train_diff = float((out_tr1 - out_tr2).abs().max().item())
        self.assertGreater(train_diff, 1e-4, "SpecAugment in train() must produce stochastic encoder outputs")

        # In eval(), SpecAugment must be completely off -> deterministic identical outputs
        wrapper.eval()
        with torch.inference_mode():
            out_ev1 = wrapper(input_features=feats, decoder_input_ids=dec_in)["encoder_last_hidden_state"]
            out_ev2 = wrapper(input_features=feats, decoder_input_ids=dec_in)["encoder_last_hidden_state"]
        eval_diff = float((out_ev1 - out_ev2).abs().max().item())
        self.assertEqual(eval_diff, 0.0, "SpecAugment must be disabled in eval()")

    def test_dora_and_merge_equivalence(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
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
            base_model=base,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        )
        init_nonzero_lora_b(wrapper.whisper, std=0.05)

        torch.manual_seed(11)
        feats = torch.randn(2, 16, 100)
        dec_in = torch.tensor([[1, 5, 6, 7], [1, 8, 9, 10]], dtype=torch.long)
        labels = torch.tensor([[5, 6, 7, 2], [8, 9, 10, 2]], dtype=torch.long)

        # Verify forward + backward work cleanly with DoRA (including magnitude vectors)
        wrapper.train()
        out = wrapper(input_features=feats, decoder_input_ids=dec_in, labels=labels)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()

        has_dora_mag_grad = any(
            "lora_magnitude_vector" in n and p.grad is not None and torch.isfinite(p.grad).all()
            for n, p in wrapper.whisper.named_parameters()
            if p.requires_grad
        )
        self.assertTrue(has_dora_mag_grad, "Expected finite gradients on DoRA lora_magnitude_vector")

        # Verify eval equivalence before vs after merge_and_unload() in FP32 (< 1e-4)
        wrapper.eval()
        with torch.inference_mode():
            logits_peft = wrapper(input_features=feats, decoder_input_ids=dec_in)["logits"]
        merged = wrapper.export_inference_model()
        merged.eval()
        with torch.inference_mode():
            logits_merged = merged(input_features=feats, decoder_input_ids=dec_in).logits

        max_diff = float((logits_peft - logits_merged).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"DoRA merge_and_unload drift too large: {max_diff}")

    def test_differential_lr_param_groups(self) -> None:
        base = make_tiny_whisper(num_layers=4, d_model=64)
        spec = DualLoraSpec(
            encoder_split_layer=2,
            enc_low_r=0,
            enc_low_alpha=0,
            enc_high_r=8,
            enc_high_alpha=16,
            dec_cross_r=8,
            dec_cross_alpha=16,
            dec_self_r=4,
            dec_self_alpha=8,
        )
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        )
        dummy_loader = [1]  # Only len() is used during DualLoraTrainer.__init__

        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: Explicit differential LR (encoder_lr=1e-4, decoder_lr=5e-5)
            cfg_diff = {
                "model": {"dtype": "float32"},
                "training": {
                    "epochs": 1,
                    "learning_rate": 3.5e-5,
                    "encoder_lr": 1.0e-4,
                    "decoder_lr": 5.0e-5,
                    "weight_decay": 0.02,
                    "warmup_ratio": 0.0,
                },
            }
            trainer_diff = DualLoraTrainer(
                model=wrapper,
                processor=None,
                train_loader=dummy_loader,  # type: ignore[arg-type]
                val_loader=dummy_loader,  # type: ignore[arg-type]
                cfg=cfg_diff,
                output_dir=Path(tmp) / "diff",
                device=torch.device("cpu"),
            )
            lr_by_group = {g["name"]: g["lr"] for g in trainer_diff.optimizer.param_groups}
            self.assertAlmostEqual(lr_by_group["encoder"], 1.0e-4)
            self.assertAlmostEqual(lr_by_group["decoder"], 5.0e-5)

            # Case 2: encoder_lr=None, decoder_lr=None -> fall back cleanly to learning_rate
            cfg_shared = {
                "model": {"dtype": "float32"},
                "training": {
                    "epochs": 1,
                    "learning_rate": 3.5e-5,
                    "encoder_lr": None,
                    "decoder_lr": None,
                    "weight_decay": 0.02,
                    "warmup_ratio": 0.0,
                },
            }
            trainer_shared = DualLoraTrainer(
                model=wrapper,
                processor=None,
                train_loader=dummy_loader,  # type: ignore[arg-type]
                val_loader=dummy_loader,  # type: ignore[arg-type]
                cfg=cfg_shared,
                output_dir=Path(tmp) / "shared",
                device=torch.device("cpu"),
            )
            lr_shared = {g["name"]: g["lr"] for g in trainer_shared.optimizer.param_groups}
            self.assertAlmostEqual(lr_shared["encoder"], 3.5e-5)
            self.assertAlmostEqual(lr_shared["decoder"], 3.5e-5)

    def test_stage1_yaml_configs_clean_and_valid(self) -> None:
        cfg_dir = REPO_ROOT / "configs"
        stage1_files = [
            "clean_uniform_r16.yaml",
            "clean_uniform_r48.yaml",
            "clean_reverse_r64_r16.yaml",
            "clean_asym_r32_r8.yaml",
            "clean_asym_r16_r64.yaml",
            "exp_selective_v1_freeze_self_specaug.yaml",
            "exp_selective_v2_low_self_specaug.yaml",
            "exp_selective_v3_enc_low4_self4_specaug.yaml",
            "abl_selective_v2_no_specaug.yaml",
            "exp_selective_v2_dora.yaml",
            "exp_selective_v2_difflr.yaml",
        ]
        seen_run_ids: set[str] = set()
        seen_dests: set[str] = set()
        for fname in stage1_files:
            c = load_config(cfg_dir / fname)
            rid = c["experiment"]["run_id"]
            dest = c["backup"]["rclone_dest"]
            self.assertNotIn(rid, seen_run_ids, f"Duplicate run_id: {rid}")
            self.assertNotIn(dest, seen_dests, f"Duplicate rclone_dest: {dest}")
            seen_run_ids.add(rid)
            seen_dests.add(dest)

            self.assertAlmostEqual(c["multitask"]["ctc_weight"], 0.0, msg=f"{fname} must disable CTC")
            self.assertFalse(c["droppath"]["enabled"], f"{fname} must disable DropPath")
            spec = DualLoraSpec.from_config(c["lora"])
            for zname, (zr, za) in spec.resolved_zones().items():
                self.assertEqual(za, 2 * zr, f"{fname} zone {zname}: expected alpha=2*r, got {za} vs {zr}")

        self.assertTrue(load_config(cfg_dir / "exp_selective_v2_dora.yaml")["lora"]["use_dora"])
        c_diff = load_config(cfg_dir / "exp_selective_v2_difflr.yaml")
        self.assertAlmostEqual(c_diff["training"]["encoder_lr"], 1.0e-4)
        self.assertAlmostEqual(c_diff["training"]["decoder_lr"], 5.0e-5)
        self.assertFalse(load_config(cfg_dir / "abl_selective_v2_no_specaug.yaml")["spec_augment"]["enabled"])
        self.assertTrue(load_config(cfg_dir / "exp_selective_v2_low_self_specaug.yaml")["spec_augment"]["enabled"])

    def test_vivos_only_excludes_fleurs(self) -> None:
        import train as train_script

        ood_cfg = load_config(REPO_ROOT / "configs" / "ood_selective_v2_dora_vivos_only.yaml")
        self.assertFalse(ood_cfg["data"]["include_fleurs_train"])
        self.assertEqual(ood_cfg["data"]["fleurs_val_manifest"], "")

        mixed_rows = [
            {
                "utt_id": "VIVOSSPK01_001",
                "dataset": "vivos_silver",
                "audio_relpath": "train/waves/VIVOSSPK01/VIVOSSPK01_001.wav",
                "duration_sec": 4.2,
                "vi_norm": "xin chào thế giới",
                "en": "Hello world.",
            },
            {
                "utt_id": "FLEURS_train_105_0",
                "fleurs_id": 105,
                "dataset": "fleurs_gold",
                "audio_root": "/home/marimo/s2tt-dual-lora-whisper/data/fleurs_raw",
                "audio_relpath": "waves/train/FLEURS_train_105_0.wav",
                "duration_sec": 6.5,
                "vi_norm": "châu âu là một lục địa nhỏ",
                "en": "Europe is a small continent.",
            },
            {
                "utt_id": "VIVOSSPK02_019",
                "dataset": "vivos_silver",
                "audio_relpath": "train/waves/VIVOSSPK02/VIVOSSPK02_019.wav",
                "duration_sec": 5.1,
                "vi_norm": "hôm nay trời rất đẹp",
                "en": "The weather is very nice today.",
            },
            {
                "utt_id": "FLEURS_train_105_0_rep1",
                "fleurs_id": 105,
                "dataset": "fleurs_gold",
                "audio_relpath": "waves/train/FLEURS_train_105_0.wav",
                "duration_sec": 6.5,
                "vi_norm": "châu âu là một lục địa nhỏ",
                "en": "Europe is a small continent.",
            },
            {
                "utt_id": "FLEURS_train_208_4",
                "audio_relpath": "waves/train/FLEURS_train_208_4.wav",
                "duration_sec": 7.0,
                "vi_norm": "một câu kiểm thử khác từ fleurs",
                "en": "Another test sentence from FLEURS.",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            manifest_path = tmp_dir / "hybrid_train.jsonl"
            with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
                for r in mixed_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            ood_cfg["data"]["manifest_dir"] = str(tmp_dir)
            ood_cfg["data"]["vivos_audio_root"] = str(tmp_dir)
            ood_cfg["data"]["train_manifest"] = "hybrid_train.jsonl"

            vivos_only_ds = train_script.build_train_dataset_from_config(
                ood_cfg, feature_extractor=None, tokenizer=None
            )
            self.assertEqual(len(vivos_only_ds), 2)
            self.assertEqual(vivos_only_ds.excluded_fleurs_count, 3)
            self.assertTrue(all(not is_fleurs_manifest_row(r) for r in vivos_only_ds.rows))
            self.assertEqual(
                [r["utt_id"] for r in vivos_only_ds.rows],
                ["VIVOSSPK01_001", "VIVOSSPK02_019"],
            )

            # Verify default include_fleurs=True preserves all 5 rows
            hybrid_ds = VivosS2TTDataset(
                manifest_path=manifest_path,
                audio_root=tmp_dir,
                feature_extractor=None,
                tokenizer=None,
                include_fleurs=True,
            )
            self.assertEqual(len(hybrid_ds), 5)

    def test_seed_cli_override_isolation(self) -> None:
        import train as train_script

        cfg_path = REPO_ROOT / "configs" / "exp_selective_v2_dora.yaml"
        base_cfg = load_config(cfg_path)
        base_run_id = base_cfg["experiment"]["run_id"]
        base_dest = base_cfg["backup"]["rclone_dest"]

        parsed = train_script.parse_args(
            ["--config", str(cfg_path), "--output_dir", "/tmp/ckpt_s123", "--seed", "123"]
        )
        self.assertEqual(parsed.seed, 123)

        isolated_123 = train_script.prepare_train_config(
            parsed.config, overrides=parsed.override, seed=parsed.seed
        )
        self.assertEqual(isolated_123["experiment"]["seed"], 123)
        self.assertEqual(isolated_123["experiment"]["run_id"], f"{base_run_id}_s123")
        self.assertEqual(isolated_123["backup"]["rclone_dest"], f"{base_dest}_s123")
        self.assertNotEqual(isolated_123["experiment"]["run_id"], base_run_id)
        self.assertNotEqual(isolated_123["backup"]["rclone_dest"], base_dest)

        # Verify 3-seed sweep (42, 123, 2026) produces 3 mutually isolated run_ids and rclone_dests
        run_ids = {base_run_id}
        dests = {base_dest}
        for s in (42, 123, 2026):
            c_s = apply_seed_override(base_cfg, s)
            self.assertEqual(c_s["experiment"]["seed"], s)
            self.assertNotIn(c_s["experiment"]["run_id"], run_ids)
            self.assertNotIn(c_s["backup"]["rclone_dest"], dests)
            run_ids.add(c_s["experiment"]["run_id"])
            dests.add(c_s["backup"]["rclone_dest"])

        # Omitting --seed leaves run_id and rclone_dest completely untouched
        untouched = train_script.prepare_train_config(cfg_path, overrides=[], seed=None)
        self.assertEqual(untouched["experiment"]["run_id"], base_run_id)
        self.assertEqual(untouched["backup"]["rclone_dest"], base_dest)

    def test_dora_merge_and_unload_exact(self) -> None:
        dora_cfg = load_config(REPO_ROOT / "configs" / "exp_selective_v2_dora.yaml")
        lora_dict = dict(dora_cfg["lora"])
        lora_dict["encoder_split_layer"] = 2  # Map 32-layer split=16 proportionally onto 4-layer CPU mini-Whisper
        spec = DualLoraSpec.from_config(lora_dict)
        self.assertTrue(spec.use_dora)
        self.assertEqual(
            spec.resolved_zones(),
            {
                "encoder_low": (0, 0),
                "encoder_high": (32, 64),
                "decoder_self_attn": (4, 8),
                "decoder_cross_attn": (32, 64),
            },
        )

        base = make_tiny_whisper(num_layers=4, d_model=64).float()
        wrapper = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        ).float()

        # Perturb BOTH lora_B and DoRA magnitude vectors so directional + magnitude updates are non-trivial
        init_nonzero_lora_b(wrapper.whisper, std=0.08)
        gen = torch.Generator().manual_seed(2026)
        perturbed_mag_count = 0
        for name, param in wrapper.whisper.named_parameters():
            if "lora_magnitude_vector" in name:
                with torch.no_grad():
                    noise = 1.0 + 0.15 * torch.randn(param.shape, generator=gen, dtype=param.dtype)
                    param.mul_(noise)
                perturbed_mag_count += 1
        self.assertGreater(perturbed_mag_count, 0, "Expected DoRA magnitude vectors in Selective v2 + DoRA")

        wrapper.eval()
        torch.manual_seed(77)
        feats = torch.randn(3, 16, 100, dtype=torch.float32)
        dec_in = torch.tensor([[1, 9, 14, 21, 5], [1, 4, 8, 12, 2], [1, 31, 7, 2, 2]], dtype=torch.long)

        with torch.inference_mode():
            logits_before = wrapper(input_features=feats, decoder_input_ids=dec_in)["logits"]

        merged = wrapper.export_inference_model()
        merged.eval()

        # Assert zero LoRA/DoRA modules or parameters remain anywhere in the merged model tree
        self.assertIsInstance(merged, WhisperForConditionalGeneration)
        remaining_lora_layers = [n for n, m in merged.named_modules() if isinstance(m, LoraLayer)]
        remaining_lora_names = [
            n for n, _ in list(merged.named_modules()) + list(merged.named_parameters()) + list(merged.named_buffers())
            if "lora" in n.lower()
        ]
        self.assertEqual(remaining_lora_layers, [])
        self.assertEqual(remaining_lora_names, [])

        with torch.inference_mode():
            logits_after = merged(input_features=feats, decoder_input_ids=dec_in).logits

        self.assertTrue(
            torch.allclose(logits_before, logits_after, atol=1e-4),
            f"Max FP32 logit diff after DoRA merge_and_unload: {(logits_before - logits_after).abs().max().item()}",
        )

    def test_fair_closure_configs_and_paired_bootstrap_pipeline(self) -> None:
        import score_comet_and_sigtest as sig_script

        cfg_dir = REPO_ROOT / "configs"
        prior_files = [
            "clean_uniform_r16.yaml",
            "clean_uniform_r48.yaml",
            "clean_reverse_r64_r16.yaml",
            "clean_asym_r32_r8.yaml",
            "clean_asym_r16_r64.yaml",
            "exp_selective_v1_freeze_self_specaug.yaml",
            "exp_selective_v2_low_self_specaug.yaml",
            "exp_selective_v3_enc_low4_self4_specaug.yaml",
            "abl_selective_v2_no_specaug.yaml",
            "exp_selective_v2_dora.yaml",
            "exp_selective_v2_difflr.yaml",
        ]
        new_files = [
            "fair_uniform_r16_specaug_dora.yaml",
            "fair_uniform_r48_specaug_dora.yaml",
            "fair_reverse_r64_r16_specaug_dora.yaml",
            "ood_selective_v2_dora_vivos_only.yaml",
        ]

        seen_ids = {load_config(cfg_dir / f)["experiment"]["run_id"] for f in prior_files}
        seen_dests = {load_config(cfg_dir / f)["backup"]["rclone_dest"] for f in prior_files}

        expected_ranks = {
            "fair_uniform_r16_specaug_dora.yaml": (16, 16, 16, 16),
            "fair_uniform_r48_specaug_dora.yaml": (48, 48, 48, 48),
            "fair_reverse_r64_r16_specaug_dora.yaml": (64, 64, 16, 16),
            "ood_selective_v2_dora_vivos_only.yaml": (0, 32, 4, 32),
        }
        for fname in new_files:
            c = load_config(cfg_dir / fname)
            rid = c["experiment"]["run_id"]
            dest = c["backup"]["rclone_dest"]
            self.assertNotIn(rid, seen_ids, f"Collision on run_id: {rid}")
            self.assertNotIn(dest, seen_dests, f"Collision on rclone_dest: {dest}")
            seen_ids.add(rid)
            seen_dests.add(dest)

            self.assertAlmostEqual(c["multitask"]["ctc_weight"], 0.0)
            self.assertFalse(c["droppath"]["enabled"])
            self.assertTrue(c["spec_augment"]["enabled"])
            self.assertTrue(c["lora"]["use_dora"])
            spec = DualLoraSpec.from_config(c["lora"])
            zones = spec.resolved_zones()
            exp_r = expected_ranks[fname]
            self.assertEqual(
                (
                    zones["encoder_low"][0],
                    zones["encoder_high"][0],
                    zones["decoder_self_attn"][0],
                    zones["decoder_cross_attn"][0],
                ),
                exp_r,
            )
            for zname, (zr, za) in zones.items():
                self.assertEqual(za, 2 * zr, f"{fname} zone {zname}: expected alpha=2*r")

        # End-to-end CPU check of `score_comet_and_sigtest.py` (--skip_comet)
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            s1_dir = troot / "stage1"
            bl_dir = troot / "baselines"
            mf_dir = troot / "manifests"
            s1_dir.mkdir()
            bl_dir.mkdir()
            mf_dir.mkdir()

            fleurs_rows = [
                {"utt_id": f"FLEURS_test_{i}_0", "vi_raw": f"Câu tiếng Việt số {i}.", "en": f"This is English reference sentence number {i}."}
                for i in range(6)
            ]
            vivos_rows = [
                {
                    "utt_id": f"VIVOS_test_{i}",
                    "vi_raw": f"Câu VIVOS số {i}",
                    "en": f"VIVOS English sentence number {i}.",
                    "is_seen_in_train": (i == 0),  # i=0 is seen -> must be excluded from Unseen (5 unseen remain)
                }
                for i in range(6)
            ]
            for path, rows in [(mf_dir / "fleurs_test.jsonl", fleurs_rows), (mf_dir / "vivos_test.jsonl", vivos_rows)]:
                with path.open("w", encoding="utf-8", newline="\n") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

            # Anchor (`exp_selective_v2_dora`) matches reference closely; `zero_shot_whisper` is weaker
            anchor_eval = s1_dir / "eval_exp_selective_v2_dora"
            anchor_eval.mkdir()
            fair_eval = s1_dir / "eval_fair_uniform_r16_specaug_dora"
            fair_eval.mkdir()

            for bm, rows in [("fleurs_test", fleurs_rows), ("vivos_test", vivos_rows)]:
                with (anchor_eval / f"{bm}_preds.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                    for r in rows:
                        f.write(json.dumps({"utt_id": r["utt_id"], "vi_norm": r["vi_raw"].lower(), "ref": r["en"], "pred": r["en"]}) + "\n")
                with (fair_eval / f"{bm}_preds.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                    for r in rows:
                        f.write(json.dumps({"utt_id": r["utt_id"], "vi_norm": r["vi_raw"].lower(), "ref": r["en"], "pred": r["en"].replace("reference ", "")}) + "\n")
                # Note: eval_baselines intentionally omits `is_seen_in_train`, testing canonical manifest filtering!
                with (bl_dir / f"zero_shot_whisper_{bm}_preds.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                    for r in rows:
                        f.write(json.dumps({"utt_id": r["utt_id"], "vi_norm": r["vi_raw"].lower(), "ref": r["en"], "pred": "wrong translation output"}) + "\n")

            out_json = troot / "out" / "sig.json"
            out_md = troot / "out" / "sig.md"
            rep = sig_script.main(
                [
                    "--stage1_root",
                    str(s1_dir),
                    "--baselines_dirs",
                    str(bl_dir),
                    "--extra_eval_roots",
                    "--fleurs_manifest",
                    str(mf_dir / "fleurs_test.jsonl"),
                    "--vivos_manifest",
                    str(mf_dir / "vivos_test.jsonl"),
                    "--skip_comet",
                    "--n_bootstrap",
                    "100",
                    "--output_json",
                    str(out_json),
                    "--output_md",
                    str(out_md),
                ]
            )
            self.assertEqual(rep["benchmarks"]["fleurs_test"]["num_samples"], 6)
            self.assertEqual(rep["benchmarks"]["vivos_test_unseen"]["num_samples"], 5)
            zs_fleurs = rep["benchmarks"]["fleurs_test"]["systems"]["zero_shot_whisper"]
            self.assertIsNotNone(zs_fleurs["bleu_p_value"])
            self.assertGreater(zs_fleurs["delta_bleu_anchor_minus_sys"], 50.0)
            self.assertTrue(out_json.exists() and out_md.exists())

        # Verify transformers 5.x COMET 2-tuple -> 3-tuple compatibility shim
        class _DummyBackbone:
            def forward(self, *args, **kwargs):
                return (torch.zeros(2, 4, 8), (torch.zeros(2, 4, 8), torch.ones(2, 4, 8)))

        class _DummyEnc:
            def __init__(self) -> None:
                self.model = _DummyBackbone()

        class _DummyComet:
            def __init__(self) -> None:
                self.encoder = _DummyEnc()

        dummy = _DummyComet()
        sig_script._patch_comet_encoder_for_transformers5(dummy)
        last_h, pooled, all_layers = dummy.encoder.model.forward(output_hidden_states=True, return_dict=False)
        self.assertEqual(tuple(last_h.shape), (2, 4, 8))
        self.assertIsNone(pooled)
        self.assertEqual(len(all_layers), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
