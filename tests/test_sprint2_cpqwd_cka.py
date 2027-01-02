"""CPU Unit Tests for Phase 2 Sprint 2: CP-QWD Weighted Loss, 50 Hz Linear CKA, & CAFE Gradient Confinement."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from peft.tuners.lora import LoraLayer
from transformers import WhisperConfig, WhisperForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from s2tt.config import load_config
from s2tt.data.vivos_dataset import VivosS2TTDataset, WhisperMultiTaskCollator
from s2tt.models.confined_cka import (
    ConfinedCKASpec,
    ConfinedEncoderCKADistiller,
    compute_linear_cka,
    slice_and_concat_50hz_frames,
)
from s2tt.models.droppath import DropPathSpec
from s2tt.models.dual_lora import DualLoraSpec, classify_whisper_zone
from s2tt.models.whisper_multitask import (
    WhisperDualLoraMultiTask,
    compute_weighted_sequence_ce_loss,
)


def _make_mini_whisper(
    encoder_layers: int = 4,
    decoder_layers: int = 4,
    d_model: int = 64,
    max_source_positions: int = 50,
) -> WhisperForConditionalGeneration:
    cfg = WhisperConfig(
        vocab_size=128,
        num_mel_bins=16,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        d_model=d_model,
        max_source_positions=max_source_positions,
        max_target_positions=32,
        pad_token_id=2,
        eos_token_id=2,
        bos_token_id=1,
        decoder_start_token_id=1,
    )
    return WhisperForConditionalGeneration(cfg)


def _init_nonzero_lora_b(peft_model: nn.Module, seed: int = 123, std: float = 0.05) -> None:
    gen = torch.Generator().manual_seed(seed)
    for _, mod in peft_model.named_modules():
        if isinstance(mod, LoraLayer) and "default" in mod.lora_B:
            with torch.no_grad():
                w = torch.randn(mod.lora_B["default"].weight.shape, generator=gen) * std
                mod.lora_B["default"].weight.copy_(w.to(mod.lora_B["default"].weight.dtype))


class _Mock50HzConformerTeacher(nn.Module):
    """Lightweight 50 Hz pre-adapter Conformer mock (`feature_projection` + `encoder.layers`)."""

    def __init__(self, in_dim: int = 32, hidden_dim: int = 48, num_layers: int = 4) -> None:
        super().__init__()
        self.feature_projection = nn.Linear(in_dim, hidden_dim)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(num_layers)
            ]
        )

        def _enc_forward(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            h = hidden_states
            if attention_mask is not None:
                h = h * attention_mask.unsqueeze(-1).to(h.dtype)
            for layer in self.encoder.layers:
                h = h + 0.5 * layer(h)
            return h

        self.encoder.forward = _enc_forward  # type: ignore[method-assign]


class TestSprint2CPQWDAndCAFECKA(unittest.TestCase):
    def test_weighted_ce_loss_equivalence_and_zero_mask(self) -> None:
        torch.manual_seed(42)
        bsz, seq_len, vocab = 3, 7, 64
        # Different valid lengths per row, preserving true EOS (id=2) and -100 padding
        labels = torch.tensor(
            [
                [-100, -100, 11, 12, 2, -100, -100],
                [-100, -100, 21, 22, 23, 24, 2],
                [-100, -100, 31, 2, -100, -100, -100],
            ],
            dtype=torch.long,
        )

        logits_unw = torch.randn(bsz, seq_len, vocab, requires_grad=True)
        logits_ones = logits_unw.detach().clone().requires_grad_(True)

        loss_unw = compute_weighted_sequence_ce_loss(
            logits_unw, labels, sample_weights=None, label_smoothing=0.05
        )
        loss_ones = compute_weighted_sequence_ce_loss(
            logits_ones, labels, sample_weights=torch.ones(bsz), label_smoothing=0.05
        )
        self.assertTrue(torch.allclose(loss_unw, loss_ones, atol=1e-6))

        loss_unw.backward()
        loss_ones.backward()
        assert logits_unw.grad is not None and logits_ones.grad is not None
        self.assertTrue(torch.allclose(logits_unw.grad, logits_ones.grad, atol=1e-6))

        # Sample 1 has w_1 = 0.0 -> gradient wrt sample 1 logits MUST be strictly 0.0,
        # and weighted loss must match computing on [sample 0, sample 2] with weights [0.8, 0.4].
        logits_masked = logits_unw.detach().clone().requires_grad_(True)
        weights = torch.tensor([0.8, 0.0, 0.4], dtype=torch.float32)
        loss_masked = compute_weighted_sequence_ce_loss(
            logits_masked, labels, sample_weights=weights, label_smoothing=0.05
        )
        loss_masked.backward()
        assert logits_masked.grad is not None
        self.assertEqual(float(logits_masked.grad[1].abs().max().item()), 0.0)
        self.assertGreater(float(logits_masked.grad[0].abs().max().item()), 0.0)
        self.assertGreater(float(logits_masked.grad[2].abs().max().item()), 0.0)

        logits_sub = logits_unw.detach()[[0, 2]].clone().requires_grad_(True)
        loss_sub = compute_weighted_sequence_ce_loss(
            logits_sub,
            labels[[0, 2]],
            sample_weights=torch.tensor([0.8, 0.4], dtype=torch.float32),
            label_smoothing=0.05,
        )
        self.assertTrue(torch.allclose(loss_masked, loss_sub, atol=1e-6))

    def test_linear_cka_properties(self) -> None:
        torch.manual_seed(2027)
        n_frames = 128

        # 1. Orthogonal rotation & positive isotropic scaling invariance: CKA(X, c * X @ Q) == 1.0
        x_base = torch.randn(n_frames, 96)
        q_orth, _ = torch.linalg.qr(torch.randn(96, 96))
        y_rot_scaled = 3.75 * (x_base @ q_orth) + 1.25  # shift + scale + orthogonal rotation
        cka_same = compute_linear_cka(x_base, y_rot_scaled)
        self.assertAlmostEqual(float(cka_same.item()), 1.0, places=5)

        # 2. Cross-dimensional invariance without projection matrix: d_s=1280 vs d_t=1024
        z_latent = torch.randn(n_frames, 1024)
        # Orthonormal rows embedding 1024 -> 1280 (`Q_tall.T @ Q_tall = I_1024`)
        q_tall, _ = torch.linalg.qr(torch.randn(1280, 1024))  # (1280, 1024) with orthonormal columns
        x_1280 = z_latent @ q_tall.T  # (N, 1280)
        cka_cross_dim = compute_linear_cka(x_1280, z_latent)
        self.assertAlmostEqual(float(cka_cross_dim.item()), 1.0, places=5)

        # 3. BF16 -> FP32 numerical stability & finite backward gradients at Whisper/w2v-BERT dims
        x_bf16 = (torch.randn(n_frames, 1280) * 8.0).to(torch.bfloat16).detach().requires_grad_(True)
        y_bf16 = (torch.randn(n_frames, 1024) * 8.0).to(torch.bfloat16)
        cka_rand = compute_linear_cka(x_bf16, y_bf16)
        self.assertTrue(torch.isfinite(cka_rand))
        self.assertGreaterEqual(float(cka_rand.item()), 0.0)
        self.assertLessEqual(float(cka_rand.item()), 1.0001)

        loss_cka = 1.0 - cka_rand
        loss_cka.backward()
        assert x_bf16.grad is not None
        self.assertTrue(torch.isfinite(x_bf16.grad).all())
        self.assertGreater(float(x_bf16.grad.float().norm().item()), 0.0)

    def test_cafe_cka_gradient_confinement(self) -> None:
        torch.manual_seed(99)
        base = _make_mini_whisper(encoder_layers=4, decoder_layers=4, d_model=64, max_source_positions=50)
        lora_spec = DualLoraSpec(
            encoder_split_layer=2,
            enc_low_r=0,
            enc_low_alpha=0,
            enc_high_r=8,
            enc_high_alpha=16,
            dec_cross_r=8,
            dec_cross_alpha=16,
            dec_self_r=4,
            dec_self_alpha=8,
            use_dora=True,
        )
        student = WhisperDualLoraMultiTask.from_base_model(
            base_model=base,
            lora_spec=lora_spec,
            droppath_spec=DropPathSpec(enabled=False, drop_prob=0.0),
            ctc_vocab_size=0,
            ctc_weight=0.0,
        )
        _init_nonzero_lora_b(student.whisper, seed=77, std=0.08)
        teacher = _Mock50HzConformerTeacher(in_dim=32, hidden_dim=48, num_layers=4)

        # Verify confinement guard rejects hooking frozen encoder_low (< split=2)
        with self.assertRaises(ValueError):
            ConfinedEncoderCKADistiller(
                student_model=student,
                teacher_encoder=teacher,
                spec=ConfinedCKASpec(
                    enabled=True,
                    lambda_cka=0.15,
                    student_layers=(1, 3),
                    teacher_layers=(1, 3),
                ),
            )

        cka_spec = ConfinedCKASpec(
            enabled=True,
            lambda_cka=0.15,
            student_layers=(2, 3),
            teacher_layers=(2, 3),
        )
        distiller = ConfinedEncoderCKADistiller(
            student_model=student,
            teacher_encoder=teacher,
            spec=cka_spec,
        )

        student.train()
        student.zero_grad(set_to_none=True)

        # max_source_positions=50 -> conv stride 2 -> mel input length 100, encoder output 50 frames (1.0s @ 50Hz)
        mel_feats = torch.randn(2, 16, 100)
        dec_in = torch.tensor([[1, 10, 11, 12], [1, 13, 14, 15]], dtype=torch.long)
        teacher_feats = torch.randn(2, 50, 32)
        teacher_mask = torch.ones((2, 50), dtype=torch.long)
        teacher_mask[0, 35:] = 0
        durations = torch.tensor([0.70, 0.96], dtype=torch.float32)

        _ = student(input_features=mel_feats, decoder_input_ids=dec_in)
        cka_res = distiller.compute_distillation_loss(
            teacher_input_features=teacher_feats,
            durations_sec=durations,
            teacher_attention_mask=teacher_mask,
        )
        self.assertTrue(torch.isfinite(cka_res["cka_loss"]))
        # Backward ONLY L_CKA to verify strict CAFE zone gradient isolation
        cka_res["cka_loss"].backward()

        zone_grad_norms = {
            "encoder_low": 0.0,
            "encoder_high": 0.0,
            "decoder_self_attn": 0.0,
            "decoder_cross_attn": 0.0,
        }
        for name, param in student.whisper.named_parameters():
            zone = classify_whisper_zone(name, lora_spec.encoder_split_layer)
            if zone is None:
                if param.grad is not None:
                    self.assertEqual(float(param.grad.abs().max().item()), 0.0)
                continue
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad at {name}")
                zone_grad_norms[zone] += float(param.grad.float().norm().item())

        self.assertEqual(zone_grad_norms["encoder_low"], 0.0)
        self.assertEqual(zone_grad_norms["decoder_self_attn"], 0.0)
        self.assertEqual(zone_grad_norms["decoder_cross_attn"], 0.0)
        self.assertGreater(zone_grad_norms["encoder_high"], 1e-5)

        # Teacher parameters must remain completely frozen with zero gradients
        for t_param in teacher.parameters():
            self.assertFalse(t_param.requires_grad)
            self.assertIsNone(t_param.grad)

        distiller.close()

    def test_tvalid_slicing_matches_50hz(self) -> None:
        torch.manual_seed(17)
        # Simulate Whisper 30s padded encoder output (1500 frames @ 50Hz) vs dynamic Teacher batch (220 frames)
        student_h = torch.randn(2, 1500, 64)
        teacher_h = torch.randn(2, 220, 48)
        durations = [1.24, 3.60]  # round(1.24*50)=62, round(3.60*50)=180 -> total N = 242 frames

        x1, y1, t_valids = slice_and_concat_50hz_frames(student_h, teacher_h, durations)
        self.assertEqual(t_valids, [62, 180])
        self.assertEqual(tuple(x1.shape), (242, 64))
        self.assertEqual(tuple(y1.shape), (242, 48))

        # Corrupt all 30s padding frames strictly beyond T_valid with massive values -> CKA must not change at all!
        student_corrupted = student_h.clone()
        student_corrupted[0, 62:, :] = 1.0e6
        student_corrupted[1, 180:, :] = -1.0e6
        teacher_corrupted = teacher_h.clone()
        teacher_corrupted[0, 62:, :] = -5.0e5
        teacher_corrupted[1, 180:, :] = 5.0e5

        x2, y2, _ = slice_and_concat_50hz_frames(student_corrupted, teacher_corrupted, durations)
        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(y1, y2))
        self.assertTrue(torch.equal(compute_linear_cka(x1, y1), compute_linear_cka(x2, y2)))

        # Verify teacher_attention_mask cap is also respected when shorter than round(duration * 50)
        t_mask = torch.ones((2, 220), dtype=torch.long)
        t_mask[1, 150:] = 0
        _, _, t_valids_masked = slice_and_concat_50hz_frames(
            student_h, teacher_h, durations, teacher_attention_mask=t_mask
        )
        self.assertEqual(t_valids_masked, [62, 150])

    def test_sprint2_yaml_configs_and_dataset_mixing(self) -> None:
        cfg_dir = REPO_ROOT / "configs"
        s2_configs = [
            "s2_constrained_selective_dora_cka.yaml",
            "s2_kd1_e2e_naive.yaml",
            "s2_kd2_cascaded_naive.yaml",
            "s2_kd3_cp_select_unweighted.yaml",
            "s2_kd4_cpqwd.yaml",
            "s2_kd5_cpqwd_cafe_cka.yaml",
            "s2_kd5_true_ood_no_fleurs.yaml",
        ]
        seen_ids: set[str] = set()
        seen_dests: set[str] = set()

        for fname in s2_configs:
            c = load_config(cfg_dir / fname)
            rid = c["experiment"]["run_id"]
            dest = c["backup"]["rclone_dest"]
            self.assertNotIn(rid, seen_ids)
            self.assertNotIn(dest, seen_dests)
            self.assertTrue(dest.startswith("gdrive:S2TT_Runs/sprint2/"))
            seen_ids.add(rid)
            seen_dests.add(dest)

            self.assertEqual(c["experiment"]["seed"], 42)
            self.assertTrue(c["lora"]["use_dora"])
            self.assertTrue(c["spec_augment"]["enabled"])
            self.assertFalse(c["droppath"]["enabled"])
            self.assertAlmostEqual(c["multitask"]["ctc_weight"], 0.0)
            zones = DualLoraSpec.from_config(c["lora"]).resolved_zones()
            self.assertEqual(zones["encoder_low"], (0, 0))
            self.assertEqual(zones["encoder_high"], (32, 64))
            self.assertEqual(zones["decoder_cross_attn"], (32, 64))
            self.assertEqual(zones["decoder_self_attn"], (4, 8))

        c_con = load_config(cfg_dir / "s2_constrained_selective_dora_cka.yaml")
        self.assertEqual(c_con["training"]["epochs"], 10)
        self.assertTrue(ConfinedCKASpec.from_config(c_con["cka"]).is_active)

        c_kd5 = load_config(cfg_dir / "s2_kd5_cpqwd_cafe_cka.yaml")
        self.assertEqual(c_kd5["training"]["epochs"], 5)
        self.assertEqual(c_kd5["data"]["target_field"], "en_target")
        self.assertTrue(c_kd5["data"]["use_sample_weights"])
        self.assertEqual(c_kd5["data"]["fleurs_upsample_factor"], 2)
        self.assertTrue(ConfinedCKASpec.from_config(c_kd5["cka"]).is_active)

        c_ood = load_config(cfg_dir / "s2_kd5_true_ood_no_fleurs.yaml")
        self.assertFalse(c_ood["data"]["include_fleurs_train"])
        self.assertEqual(c_ood["data"]["fleurs_upsample_factor"], 0)
        self.assertEqual(c_ood["data"]["fleurs_val_manifest"], "")

        # Dataset target_field + sample_weight + fleurs_upsample_factor end-to-end check
        class _DummyFE:
            def __call__(self, audio: np.ndarray, sampling_rate: int = 16000, return_tensors: str = "pt") -> object:
                class _Out:
                    input_features = torch.zeros((1, 16, 100), dtype=torch.float32)

                return _Out()

        class _DummyTeacherFE:
            def __call__(self, audio: np.ndarray, sampling_rate: int = 16000, return_tensors: str = "pt") -> dict:
                t_frames = max(2, int(round((len(audio) / float(sampling_rate)) * 50.0)))
                return {
                    "input_features": torch.ones((1, t_frames, 32), dtype=torch.float32),
                    "attention_mask": torch.ones((1, t_frames), dtype=torch.long),
                }

        class _DummyTok:
            eos_token_id = 2

            def __call__(self, text: str, add_special_tokens: bool = False) -> object:
                class _Out:
                    input_ids = [10 + (len(w) % 20) for w in text.split()]

                return _Out()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_path = root / "sample.wav"
            sf.write(str(wav_path), np.zeros(16000 * 2, dtype=np.float32), 16000)

            base_m = root / "hybrid_train.jsonl"
            kd_m = root / "cpqwd_60h.jsonl"
            base_rows = [
                {"utt_id": "VIVOS_1", "dataset": "vivos", "audio_abspath": str(wav_path), "duration_sec": 2.0, "en": "Gold VIVOS sentence."},
                {"utt_id": "FLEURS_1", "dataset": "fleurs_gold", "fleurs_id": 1, "audio_abspath": str(wav_path), "duration_sec": 2.0, "en": "Gold FLEURS sentence."},
            ]
            kd_rows = [
                {
                    "utterance_id": "OPEN_1",
                    "audio_path": str(wav_path),
                    "duration_sec": 2.0,
                    "vi_asr": "hôm nay thời tiết rất đẹp tại hà nội",
                    "en_teacher_a": "Today the weather is very nice in Hanoi.",
                    "en_teacher_b": "Today weather in Hanoi is beautiful.",
                    "en_target": "Today the weather is very nice in Hanoi.",
                    "sample_weight": 0.42,
                }
            ]
            base_m.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
            kd_m.write_text("\n".join(json.dumps(r) for r in kd_rows) + "\n", encoding="utf-8")

            ds_kd5 = VivosS2TTDataset(
                manifest_path=base_m,
                audio_root=root,
                feature_extractor=_DummyFE(),
                tokenizer=_DummyTok(),
                include_fleurs=True,
                extra_manifest_paths=[kd_m],
                target_field="en_teacher_b",
                use_sample_weights=True,
                fleurs_upsample_factor=2,
                teacher_feature_extractor=_DummyTeacherFE(),
            )
            # 1 VIVOS + 2x FLEURS + 1 KD = 4 items
            self.assertEqual(len(ds_kd5), 4)
            items = [ds_kd5[i] for i in range(4)]
            self.assertEqual([it["sample_weight"] for it in items], [1.0, 1.0, 1.0, 0.42])
            self.assertEqual(items[0]["en"], "Gold VIVOS sentence.")
            self.assertEqual(items[3]["en"], "Today weather in Hanoi is beautiful.")

            collator = WhisperMultiTaskCollator(eos_token_id=2, prefix_token_ids=(1, 3, 4, 5), include_ctc=False)
            batch = collator(items)
            self.assertTrue(torch.allclose(batch["sample_weights"], torch.tensor([1.0, 1.0, 1.0, 0.42])))
            self.assertEqual(tuple(batch["teacher_input_features"].shape), (4, 100, 32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
