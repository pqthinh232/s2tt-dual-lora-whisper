"""Information Dynamics Analysis: Linear CKA, Modality Gap, Encoder Drift, and t-SNE plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """
    Unbiased/standard Linear Centered Kernel Alignment (Kornblith et al., ICML 2019).
    x: [N, D1], y: [N, D2]
    Returns scalar similarity in [0, 1].
    """
    x_c = x - x.mean(axis=0, keepdims=True)
    y_c = y - y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(x_c.T @ y_c, ord="fro") ** 2
    norm_x = np.linalg.norm(x_c.T @ x_c, ord="fro")
    norm_y = np.linalg.norm(y_c.T @ y_c, ord="fro")
    denom = float(norm_x * norm_y)
    return float(hsic / denom) if denom > 1e-12 else 0.0


def modality_gap_l2(enc_vecs: np.ndarray, dec_vecs: np.ndarray) -> float:
    """
    Modality Gap L2 centroid distance (Liang et al., NeurIPS 2022) on L2-normalized embeddings.
    Lower values indicate tighter cross-modal alignment between Vietnamese speech & English text.
    """
    enc_n = enc_vecs / np.maximum(np.linalg.norm(enc_vecs, axis=1, keepdims=True), 1e-12)
    dec_n = dec_vecs / np.maximum(np.linalg.norm(dec_vecs, axis=1, keepdims=True), 1e-12)
    return float(np.linalg.norm(enc_n.mean(axis=0) - dec_n.mean(axis=0), ord=2))


def mean_pairwise_cosine(x: np.ndarray, y: np.ndarray) -> float:
    x_n = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    y_n = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    return float(np.mean(np.sum(x_n * y_n, axis=1)))


@torch.inference_mode()
def extract_pooled_representations(
    whisper_model: torch.nn.Module,
    processor: Any,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract utterance-level mean-pooled final hidden states from:
      - Whisper Speech Encoder (masked by true audio duration)
      - Whisper Text Decoder (teacher-forced on reference English tokens)
    Returns: (enc_reps [N, D], dec_reps [N, D]) in float32 numpy arrays.
    """
    whisper_model.eval()
    if hasattr(processor.tokenizer, "set_prefix_tokens"):
        processor.tokenizer.set_prefix_tokens(
            language="vi", task="translate", predict_timestamps=False
        )
    enc_list: list[np.ndarray] = []
    dec_list: list[np.ndarray] = []
    collected = 0

    for batch in loader:
        feats = batch["input_features"].to(device)
        refs = batch["en_refs"]
        tok_out = processor.tokenizer(
            refs, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        labels = tok_out.input_ids.to(device)
        # Keep real EOS intact, mask only padding via attention_mask
        attn_mask = tok_out.attention_mask.to(device)
        labels = labels.masked_fill(attn_mask == 0, -100)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
            enabled=(device.type == "cuda"),
        ):
            out = whisper_model(
                input_features=feats,
                labels=labels,
                output_hidden_states=True,
                return_dict=True,
            )

        enc_h = out.encoder_last_hidden_state.float()  # [B, 1500, D]
        dec_h = out.decoder_hidden_states[-1].float()  # [B, L, D]

        # Mean-pool encoder over valid speech frames (first enc_len frames)
        enc_lens = batch.get("encoder_input_lengths")
        for i in range(enc_h.size(0)):
            t_valid = int(enc_lens[i].item()) if enc_lens is not None else 250
            t_valid = max(1, min(enc_h.size(1), t_valid))
            enc_vec = enc_h[i, :t_valid].mean(dim=0).cpu().numpy()

            dec_mask = attn_mask[i].bool()
            dec_vec = (
                dec_h[i, dec_mask].mean(dim=0).cpu().numpy()
                if dec_mask.any()
                else dec_h[i].mean(dim=0).cpu().numpy()
            )
            enc_list.append(enc_vec)
            dec_list.append(dec_vec)
            collected += 1
            if collected >= max_samples:
                break

        if collected >= max_samples:
            break

    return np.stack(enc_list, axis=0), np.stack(dec_list, axis=0)


def compute_dynamics_summary(
    enc_reps: np.ndarray,
    dec_reps: np.ndarray,
    frozen_enc_reps: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute quantitative Information Dynamics metrics for the paper."""
    summary: dict[str, float] = {
        "num_samples": int(enc_reps.shape[0]),
        "cross_modal_cka": round(linear_cka(enc_reps, dec_reps), 4),
        "modality_gap_l2": round(modality_gap_l2(enc_reps, dec_reps), 4),
        "cross_modal_cosine": round(mean_pairwise_cosine(enc_reps, dec_reps), 4),
    }
    if frozen_enc_reps is not None:
        # Measures how much the Encoder drifted from frozen Whisper-large-v3 (catastrophic forgetting check!)
        summary["encoder_retention_cka"] = round(linear_cka(enc_reps, frozen_enc_reps), 4)
        summary["encoder_retention_cosine"] = round(mean_pairwise_cosine(enc_reps, frozen_enc_reps), 4)
        summary["encoder_drift_l2"] = round(modality_gap_l2(enc_reps, frozen_enc_reps), 4)
    return summary


def save_tsne_plot(
    enc_reps: np.ndarray,
    dec_reps: np.ndarray,
    title: str,
    out_png: Path,
    seed: int = 42,
) -> None:
    """Save publication-ready t-SNE plot comparing Encoder (Vi Speech) vs Decoder (En Text) hidden states."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    enc_n = enc_reps / np.maximum(np.linalg.norm(enc_reps, axis=1, keepdims=True), 1e-12)
    dec_n = dec_reps / np.maximum(np.linalg.norm(dec_reps, axis=1, keepdims=True), 1e-12)
    combined = np.concatenate([enc_n, dec_n], axis=0)
    n = enc_n.shape[0]
    perplexity = min(30, max(5, (2 * n - 1) // 6))

    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca", learning_rate="auto")
    coords = tsne.fit_transform(combined)
    enc_2d = coords[:n]
    dec_2d = coords[n:]

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
    ax.scatter(enc_2d[:, 0], enc_2d[:, 1], c="#1f77b4", alpha=0.65, s=18, label="Speech Encoder (Vi)")
    ax.scatter(dec_2d[:, 0], dec_2d[:, 1], c="#d62728", alpha=0.65, s=18, marker="^", label="Text Decoder (En)")
    ax.set_title(title, fontsize=12)
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
