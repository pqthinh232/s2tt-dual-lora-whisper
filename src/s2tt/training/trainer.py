"""Reproducible BF16/FP16 trainer with atomic checkpointing, exact resume, and Drive sync."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

from s2tt.models.confined_cka import ConfinedEncoderCKADistiller
from s2tt.models.whisper_multitask import WhisperDualLoraMultiTask
from s2tt.training.metrics import compute_s2tt_metrics


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def rclone_sync_dir(local_dir: Path, remote_dest: str) -> bool:
    if not remote_dest:
        return False
    rclone_bin = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
    if not Path(rclone_bin).exists() and shutil.which("rclone") is None:
        print("[WARN] rclone not found; skipping remote backup.", flush=True)
        return False
    cmd = [
        rclone_bin,
        "copy",
        str(local_dir),
        remote_dest,
        "--exclude",
        "*.tmp/**",
        "--exclude",
        "*.tmp",
        "--exclude",
        "*.pid",
        "--transfers=4",
    ]
    print(f"[BACKUP] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[BACKUP] BACKUP_COMPLETE -> {remote_dest}", flush=True)
        return True
    print(f"[WARN] Backup failed (rc={res.returncode}): {res.stderr.strip()}", flush=True)
    return False


class DualLoraTrainer:
    """Clean PyTorch trainer for WhisperDualLoraMultiTask with atomic checkpoints & exact resume."""

    def __init__(
        self,
        model: WhisperDualLoraMultiTask,
        processor: Any,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict[str, Any],
        output_dir: Path,
        device: torch.device | None = None,
        fleurs_val_loader: DataLoader | None = None,
        cka_distiller: ConfinedEncoderCKADistiller | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.fleurs_val_loader = fleurs_val_loader
        self.cka_distiller = cka_distiller
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_cfg = cfg["training"]
        self.epochs = int(train_cfg["epochs"])
        self.grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        self.eval_every_epochs = int(train_cfg.get("eval_every_epochs", 1))
        self.max_steps = int(train_cfg.get("max_steps", 0))  # Optional cap for smoke tests

        dtype_str = str(cfg.get("model", {}).get("dtype", "bfloat16")).lower()
        if self.device.type == "cuda":
            if dtype_str == "bfloat16" and torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
            elif dtype_str in ("float16", "fp16", "bfloat16"):
                self.amp_dtype = torch.float16
            else:
                self.amp_dtype = torch.float32
        else:
            self.amp_dtype = torch.float32

        self.use_scaler = self.device.type == "cuda" and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        self.model.to(self.device)
        self.optimizer = self._build_optimizer(train_cfg)

        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.grad_accum))
        self.total_optimizer_steps = (
            self.max_steps if self.max_steps > 0 else steps_per_epoch * self.epochs
        )
        warmup_steps = int(self.total_optimizer_steps * float(train_cfg.get("warmup_ratio", 0.08)))
        sched_name = str(train_cfg.get("lr_scheduler", "cosine")).lower()
        if sched_name == "linear":
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer, warmup_steps, self.total_optimizer_steps
            )
        else:
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer, warmup_steps, self.total_optimizer_steps
            )

        self.start_epoch = 0
        self.global_step = 0
        self.best_val_unseen_bleu = -1.0
        self.best_epoch = -1
        self.history: list[dict[str, Any]] = []

    def _build_optimizer(self, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
        base_lr = float(train_cfg["learning_rate"])
        raw_enc_lr = train_cfg.get("encoder_lr")
        raw_dec_lr = train_cfg.get("decoder_lr")
        raw_ctc_lr = train_cfg.get("ctc_head_lr")
        enc_lr = base_lr if raw_enc_lr is None else float(raw_enc_lr)
        dec_lr = base_lr if raw_dec_lr is None else float(raw_dec_lr)
        ctc_lr = (base_lr * 5.0) if raw_ctc_lr is None else float(raw_ctc_lr)
        wd = float(train_cfg.get("weight_decay", 0.01))

        enc_params, dec_params, ctc_params, other_params = [], [], [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("ctc_head."):
                ctc_params.append(param)
            elif ".encoder." in name:
                enc_params.append(param)
            elif ".decoder." in name:
                dec_params.append(param)
            else:
                other_params.append(param)

        param_groups = []
        if enc_params:
            param_groups.append({"params": enc_params, "lr": enc_lr, "weight_decay": wd, "name": "encoder"})
        if dec_params:
            param_groups.append({"params": dec_params, "lr": dec_lr, "weight_decay": wd, "name": "decoder"})
        if ctc_params:
            param_groups.append({"params": ctc_params, "lr": ctc_lr, "weight_decay": 0.0, "name": "ctc_head"})
        if other_params:
            param_groups.append({"params": other_params, "lr": base_lr, "weight_decay": wd, "name": "other"})

        group_desc = ", ".join(
            f"{g['name']}={g['lr']:.2e} ({sum(p.numel() for p in g['params']):,} params)"
            for g in param_groups
        )
        print(f"[OPTIMIZER] AdamW groups: {group_desc}", flush=True)
        return torch.optim.AdamW(param_groups)

    def save_checkpoint(self, tag: str, epoch: int, extra_metrics: dict[str, Any] | None = None) -> Path:
        """Atomically save adapter, ctc_head, optimizer, scheduler, RNG state, and trainer metadata."""
        final_dir = self.output_dir / tag
        tmp_dir = self.output_dir / f".{tag}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_adapter_and_head(tmp_dir)
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict() if self.use_scaler else None,
                "epoch": epoch,
                "global_step": self.global_step,
                "best_val_unseen_bleu": self.best_val_unseen_bleu,
                "best_epoch": self.best_epoch,
            },
            tmp_dir / "trainer_state.pt",
        )
        torch.save(capture_rng_state(), tmp_dir / "rng_state.pt")
        state_json = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_unseen_bleu": self.best_val_unseen_bleu,
            "best_epoch": self.best_epoch,
            "metrics": extra_metrics or {},
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (tmp_dir / "trainer_state.json").write_text(
            json.dumps(state_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        # Atomic directory swap
        backup_old = self.output_dir / f".{tag}.old"
        if backup_old.exists():
            shutil.rmtree(backup_old)
        if final_dir.exists():
            final_dir.rename(backup_old)
        tmp_dir.rename(final_dir)
        if backup_old.exists():
            shutil.rmtree(backup_old)
        return final_dir

    def load_checkpoint(self, ckpt_dir: Path) -> None:
        ckpt_dir = Path(ckpt_dir)
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
        self.model.load_adapter_and_head(ckpt_dir, map_location=self.device)
        state = torch.load(ckpt_dir / "trainer_state.pt", map_location=self.device, weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if self.use_scaler and state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = int(state["epoch"]) + 1
        self.global_step = int(state["global_step"])
        self.best_val_unseen_bleu = float(state["best_val_unseen_bleu"])
        self.best_epoch = int(state["best_epoch"])

        rng_path = ckpt_dir / "rng_state.pt"
        if rng_path.exists():
            restore_rng_state(torch.load(rng_path, map_location="cpu", weights_only=False))

        hist_path = self.output_dir / "history.json"
        if hist_path.exists():
            self.history = json.loads(hist_path.read_text(encoding="utf-8"))

        print(
            f"[RESUME] Loaded checkpoint {ckpt_dir} | resume_epoch={self.start_epoch} "
            f"| global_step={self.global_step} | best_val_unseen_bleu={self.best_val_unseen_bleu:.3f}",
            flush=True,
        )

    @torch.inference_mode()
    def evaluate(self, loader: DataLoader | None = None, save_preds_path: Path | None = None) -> dict[str, Any]:
        eval_loader = loader or self.val_loader
        self.model.eval()

        gen_cfg = self.cfg.get("generation", {})
        language = str(gen_cfg.get("language", "vi"))
        task = str(gen_cfg.get("task", "translate"))
        num_beams = int(gen_cfg.get("num_beams", 4))
        max_new_tokens = int(gen_cfg.get("max_new_tokens", 128))
        no_repeat_ngram_size = int(gen_cfg.get("no_repeat_ngram_size", 0))

        gen_kwargs: dict[str, Any] = {
            "language": language,
            "task": task,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
        }
        if no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

        # Avoid noisy transformers warning when max_new_tokens overrides default max_length=448
        if getattr(self.model.whisper, "generation_config", None) is not None:
            self.model.whisper.generation_config.max_length = None

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        all_preds: list[str] = []
        all_refs: list[str] = []
        all_utts: list[str] = []
        all_vis: list[str] = []
        all_seen: list[bool] = []

        prev_verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        if self.cka_distiller is not None:
            self.cka_distiller.set_active(False)
        try:
            for batch in eval_loader:
                feats = batch["input_features"].to(
                    device=self.device,
                    dtype=self.amp_dtype if self.device.type == "cuda" else torch.float32,
                )
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=(self.device.type == "cuda" and self.amp_dtype != torch.float32),
                ):
                    pred_ids = self.model.generate(input_features=feats, **gen_kwargs)

                decoded = self.processor.batch_decode(
                    pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                all_preds.extend(d.strip() for d in decoded)
                all_refs.extend(batch["en_refs"])
                all_utts.extend(batch["utt_ids"])
                all_vis.extend(batch["vi_norms"])
                all_seen.extend(batch["is_seen_in_train"])
        finally:
            if self.cka_distiller is not None:
                self.cka_distiller.set_active(True)
            hf_logging.set_verbosity(prev_verbosity)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        full_metrics = compute_s2tt_metrics(all_preds, all_refs)
        unseen_indices = [i for i, seen in enumerate(all_seen) if not seen]
        if unseen_indices and len(unseen_indices) < len(all_preds):
            unseen_metrics = compute_s2tt_metrics(
                [all_preds[i] for i in unseen_indices],
                [all_refs[i] for i in unseen_indices],
            )
        else:
            unseen_metrics = full_metrics

        if save_preds_path is not None:
            save_preds_path.parent.mkdir(parents=True, exist_ok=True)
            with save_preds_path.open("w", encoding="utf-8", newline="\n") as f:
                for u, vi, ref, pred, seen in zip(all_utts, all_vis, all_refs, all_preds, all_seen):
                    f.write(
                        json.dumps(
                            {
                                "utt_id": u,
                                "vi_norm": vi,
                                "ref": ref,
                                "pred": pred,
                                "is_seen_in_train": seen,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        return {"full": full_metrics, "unseen": unseen_metrics}

    def train(self) -> dict[str, Any]:
        log_interval = int(self.cfg["training"].get("log_every_steps", 20))
        backup_cfg = self.cfg.get("backup", {})
        rclone_dest = str(backup_cfg.get("rclone_dest", ""))
        sync_after_eval = bool(backup_cfg.get("sync_after_eval", False))

        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            t_ep = time.time()
            running_loss = 0.0
            running_ce = 0.0
            running_ctc = 0.0
            running_cka_loss = 0.0
            running_cka_sim = 0.0
            micro_steps = 0
            self.optimizer.zero_grad(set_to_none=True)

            print(f"[EPOCH_START] epoch={epoch}/{self.epochs - 1} | global_step={self.global_step}", flush=True)

            for step_idx, batch in enumerate(self.train_loader):
                feats = batch["input_features"].to(self.device)
                labels = batch["labels"].to(self.device)
                dec_in = (
                    batch["decoder_input_ids"].to(self.device)
                    if "decoder_input_ids" in batch
                    else None
                )
                sample_weights = (
                    batch["sample_weights"].to(self.device)
                    if "sample_weights" in batch
                    else None
                )
                enc_lens = batch["encoder_input_lengths"].to(self.device)
                ctc_labels = batch["ctc_labels"].to(self.device) if "ctc_labels" in batch else None
                ctc_lens = batch["ctc_label_lengths"].to(self.device) if "ctc_label_lengths" in batch else None

                if self.cka_distiller is not None:
                    self.cka_distiller.set_active(True)
                    self.cka_distiller.clear_caches()

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=(self.device.type == "cuda" and self.amp_dtype != torch.float32),
                ):
                    out = self.model(
                        input_features=feats,
                        decoder_input_ids=dec_in,
                        labels=labels,
                        sample_weights=sample_weights,
                        ctc_labels=ctc_labels,
                        ctc_label_lengths=ctc_lens,
                        encoder_input_lengths=enc_lens,
                    )
                    step_total_loss = out["loss"]

                cka_loss_val = 0.0
                cka_sim_val = 0.0
                if self.cka_distiller is not None and self.cka_distiller.lambda_cka > 0.0:
                    if "teacher_input_features" not in batch:
                        raise KeyError(
                            "CAFE-CKA is enabled (`lambda_cka > 0`), but batch is missing `teacher_input_features`!"
                        )
                    cka_out = self.cka_distiller.compute_distillation_loss(
                        teacher_input_features=batch["teacher_input_features"],
                        durations_sec=batch["durations_sec"],
                        teacher_attention_mask=batch.get("teacher_attention_mask"),
                    )
                    step_total_loss = step_total_loss + self.cka_distiller.lambda_cka * cka_out["cka_loss"]
                    cka_loss_val = float(cka_out["cka_loss"].detach().item())
                    cka_sim_val = float(cka_out["mean_cka"].detach().item())

                loss = step_total_loss / self.grad_accum

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss detected at epoch={epoch}, step={step_idx}: "
                        f"total={float(step_total_loss.detach().item())}, "
                        f"ce={out['ce_loss'].item()}, ctc={out['ctc_loss'].item()}, cka_loss={cka_loss_val}"
                    )

                if self.use_scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                running_loss += float(step_total_loss.detach().item())
                running_ce += float(out["ce_loss"].item())
                running_ctc += float(out["ctc_loss"].item())
                running_cka_loss += cka_loss_val
                running_cka_sim += cka_sim_val
                micro_steps += 1

                is_accum_boundary = ((step_idx + 1) % self.grad_accum == 0) or (
                    (step_idx + 1) == len(self.train_loader)
                )
                if is_accum_boundary:
                    if self.use_scaler:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    if self.use_scaler:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1

                    if self.global_step % log_interval == 0 or self.global_step == 1:
                        lr_desc = ", ".join(
                            f"{g.get('name', 'g')}={g['lr']:.2e}"
                            for g in self.optimizer.param_groups
                        )
                        vram_gb = (
                            torch.cuda.max_memory_allocated() / (1024**3)
                            if self.device.type == "cuda"
                            else 0.0
                        )
                        cka_str = (
                            f", cka_loss={running_cka_loss / micro_steps:.4f}, cka_sim={running_cka_sim / micro_steps:.4f}"
                            if self.cka_distiller is not None and self.cka_distiller.lambda_cka > 0.0
                            else ""
                        )
                        print(
                            f"[PROGRESS] ep={epoch} step={self.global_step}/{self.total_optimizer_steps} | "
                            f"loss={running_loss / micro_steps:.4f} (ce={running_ce / micro_steps:.4f}, "
                            f"ctc={running_ctc / micro_steps:.4f}{cka_str}) | lr=[{lr_desc}] | peak_vram={vram_gb:.2f} GiB",
                            flush=True,
                        )

                    if self.max_steps > 0 and self.global_step >= self.max_steps:
                        break

            ep_metrics: dict[str, Any] = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": round(running_loss / max(1, micro_steps), 4),
                "train_ce_loss": round(running_ce / max(1, micro_steps), 4),
                "train_ctc_loss": round(running_ctc / max(1, micro_steps), 4),
                "train_cka_loss": round(running_cka_loss / max(1, micro_steps), 4),
                "train_cka_sim": round(running_cka_sim / max(1, micro_steps), 4),
                "epoch_time_sec": round(time.time() - t_ep, 1),
            }

            if (epoch + 1) % self.eval_every_epochs == 0 or (epoch + 1) == self.epochs or (
                self.max_steps > 0 and self.global_step >= self.max_steps
            ):
                val_res = self.evaluate(
                    loader=self.val_loader,
                    save_preds_path=self.output_dir / "predictions" / f"val_epoch_{epoch:02d}.jsonl",
                )
                ep_metrics["val_full"] = val_res["full"]
                ep_metrics["val_unseen"] = val_res["unseen"]

                unseen_bleu = float(val_res["unseen"]["bleu"])
                if self.fleurs_val_loader is not None:
                    fleurs_res = self.evaluate(
                        loader=self.fleurs_val_loader,
                        save_preds_path=self.output_dir / "predictions" / f"fleurs_val_epoch_{epoch:02d}.jsonl",
                    )
                    ep_metrics["fleurs_val"] = fleurs_res["full"]
                    fleurs_bleu = float(fleurs_res["full"]["bleu"])
                    harmonic_bleu = (2.0 * unseen_bleu * fleurs_bleu) / max(1e-6, unseen_bleu + fleurs_bleu)
                    ep_metrics["val_harmonic_bleu"] = round(harmonic_bleu, 3)
                    sel_mode = str(self.cfg["training"].get("checkpoint_selection_metric", "harmonic")).lower()
                    if sel_mode == "fleurs_chrfpp":
                        selection_score = float(fleurs_res["full"]["chrfpp"])
                    elif sel_mode == "fleurs_bleu":
                        selection_score = fleurs_bleu
                    else:
                        selection_score = harmonic_bleu
                    print(
                        f"[EPOCH_COMPLETE] ep={epoch} | train_loss={ep_metrics['train_loss']:.4f} | "
                        f"vivos_unseen_bleu={unseen_bleu:.2f} | "
                        f"fleurs_dev_bleu={fleurs_bleu:.2f} (chrF={fleurs_res['full']['chrf']:.2f}, "
                        f"chrF++={fleurs_res['full']['chrfpp']:.2f}) | "
                        f"H_bleu={harmonic_bleu:.2f} | sel({sel_mode})={selection_score:.2f} | "
                        f"fleurs_rep={fleurs_res['full']['repetition_rate']:.2f}%",
                        flush=True,
                    )
                else:
                    selection_score = unseen_bleu
                    print(
                        f"[EPOCH_COMPLETE] ep={epoch} | train_loss={ep_metrics['train_loss']:.4f} | "
                        f"val_full_bleu={val_res['full']['bleu']:.2f} | "
                        f"val_unseen_bleu={unseen_bleu:.2f} | "
                        f"val_unseen_chrf={val_res['unseen']['chrf2']:.2f} | "
                        f"val_unseen_rep={val_res['unseen']['repetition_rate']:.2f}%",
                        flush=True,
                    )

                if selection_score > self.best_val_unseen_bleu:
                    self.best_val_unseen_bleu = selection_score
                    self.best_epoch = epoch
                    self.save_checkpoint("best_val_unseen", epoch=epoch, extra_metrics=ep_metrics)
                    print(
                        f"[BEST] New best_val_unseen checkpoint at epoch={epoch} (score={selection_score:.3f})",
                        flush=True,
                    )

            self.save_checkpoint("latest", epoch=epoch, extra_metrics=ep_metrics)
            self.history.append(ep_metrics)
            (self.output_dir / "history.json").write_text(
                json.dumps(self.history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (self.output_dir / "READY.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "last_epoch": epoch,
                        "global_step": self.global_step,
                        "best_epoch": self.best_epoch,
                        "best_val_unseen_bleu": self.best_val_unseen_bleu,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            if sync_after_eval and rclone_dest:
                rclone_sync_dir(self.output_dir, rclone_dest)

            if self.max_steps > 0 and self.global_step >= self.max_steps:
                break

        return {
            "best_epoch": self.best_epoch,
            "best_val_unseen_bleu": self.best_val_unseen_bleu,
            "global_step": self.global_step,
            "history": self.history,
        }
