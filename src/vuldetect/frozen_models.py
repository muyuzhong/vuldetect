"""Frozen pre-trained code language model feature extractors and lightweight neural classifiers.

Designed for Experiment 1 of the vulnerability detection thesis:
- Frozen feature extraction from CodeBERT, GraphCodeBERT, and UniXcoder.
  Note: GraphCodeBERT has uninitialized ``pooler_output`` weights, so all pooled
  representations are computed strictly from ``last_hidden_state`` + ``attention_mask``.
- Extraction of:
  1) ``cls`` vector (``last_hidden_state[:, 0, :]``)
  2) ``mean`` vector (masked average over valid tokens)
  3) ``seq16`` sequence summary (adaptive average pooling into 16 ordered code segments)
  4) ``chunk3_mean_max`` & ``chunk3_seq32`` (sliding-window 3x512 with stride=256 for long functions)
- Lightweight downstream classifiers:
  1) L2-regularized Logistic Regression (with train-fitted StandardScaler)
  2) ``FrozenMLPClassifier`` (``input_dim -> 256 -> 2``, LayerNorm + GELU + Dropout(0.3))
  3) ``FrozenGatedResMLP`` (GEGLU gated residual MLP classifier)
  4) ``FrozenBiGRUAttnClassifier`` (1D-Conv + BiGRU + Gated Attention Pooling over segment tokens)
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer


ENCODER_REGISTRY: dict[str, str] = {
    "codebert": "microsoft/codebert-base",
    "graphcodebert": "microsoft/graphcodebert-base",
    "unixcoder": "microsoft/unixcoder-base",
}


def set_global_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for deterministic runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_amp_dtype(device: torch.device) -> torch.dtype:
    """Select BF16 when supported on modern GPUs (A100/L4/H100), else FP16 on CUDA, FP32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute masked mean pooling over non-padding tokens in FP32."""
    mask = attention_mask.unsqueeze(-1).to(torch.float32)
    hidden = last_hidden_state.to(torch.float32)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def adaptive_segment_pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    num_segments: int = 16,
) -> torch.Tensor:
    """Pool variable-length valid token sequences into ``num_segments`` ordered segments.

    Args:
        last_hidden_state: Tensor of shape ``(B, L, D)``.
        attention_mask: Tensor of shape ``(B, L)`` with 1 for valid tokens and 0 for padding.
        num_segments: Fixed number of ordered code segments per function.

    Returns:
        Float32 tensor of shape ``(B, num_segments, D)``.
    """
    bsz, _, dim = last_hidden_state.shape
    hidden_fp32 = last_hidden_state.to(torch.float32)
    lengths = attention_mask.sum(dim=1).clamp(min=1).tolist()
    pooled_list: list[torch.Tensor] = []
    for i, valid_len in enumerate(lengths):
        # Slice strictly valid tokens [0 : valid_len] -> (1, D, valid_len)
        seq_i = hidden_fp32[i, : int(valid_len), :].transpose(0, 1).unsqueeze(0)
        seg_i = F.adaptive_avg_pool1d(seq_i, output_size=num_segments).squeeze(0).transpose(0, 1)
        pooled_list.append(seg_i)
    return torch.stack(pooled_list, dim=0).view(bsz, num_segments, dim)


class FrozenFeatureExtractor:
    """Batch extractor for frozen CodeBERT / GraphCodeBERT / UniXcoder representations."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str | torch.device = "cuda",
        max_length: int = 512,
        num_segments: int = 16,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = torch.device(device)
        self.max_length = max_length
        self.num_segments = num_segments
        self.amp_dtype = resolve_amp_dtype(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        # Prevent false-alarm warning when measuring full pre-truncation token lengths;
        # all model forward calls pass explicit truncation=True, max_length=self.max_length.
        self.tokenizer.model_max_length = 10_000_000
        # Load base encoder only; never use pooler_output (GraphCodeBERT has uninitialized pooler)
        self.model = AutoModel.from_pretrained(model_name_or_path, add_pooling_layer=False)
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.to(self.device)
        self.model.eval()
        self.hidden_size: int = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def extract_single_window(
        self,
        codes: list[str],
        batch_size: int = 64,
        extract_segments: bool = True,
    ) -> dict[str, Any]:
        """Extract ``cls``, ``mean``, optional ``seq16`` (FP16 CPU), and token lengths.

        Uses length-sorted dynamic batching to minimize padding overhead on GPU while
        restoring the exact input ordering.
        """
        n_samples = len(codes)
        if n_samples == 0:
            raise ValueError("codes list must be non-empty.")

        t0 = time.perf_counter()
        clean_codes = [c if isinstance(c, str) else "" for c in codes]
        # Rust fast-tokenizer parallel batch encoding for exact pre-truncation token counts
        all_ids = self.tokenizer(clean_codes, add_special_tokens=True, truncation=False)["input_ids"]
        raw_lengths = np.array([len(ids) for ids in all_ids], dtype=np.int32)
        del all_ids

        order = np.argsort(raw_lengths)
        cls_out = np.empty((n_samples, self.hidden_size), dtype=np.float32)
        mean_out = np.empty((n_samples, self.hidden_size), dtype=np.float32)
        seq_out = (
            np.empty((n_samples, self.num_segments, self.hidden_size), dtype=np.float16)
            if extract_segments
            else None
        )

        use_amp = self.device.type == "cuda"
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_gpu_start = time.perf_counter()

        for start in range(0, n_samples, batch_size):
            batch_indices = order[start : start + batch_size]
            batch_codes = [codes[int(i)] if isinstance(codes[int(i)], str) else "" for i in batch_indices]
            encoded = self.tokenizer(
                batch_codes,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(self.device, non_blocking=True)
            attention_mask = encoded["attention_mask"].to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                hidden = outputs.last_hidden_state

            cls_vec = hidden[:, 0, :].to(torch.float32).cpu().numpy()
            mean_vec = masked_mean_pool(hidden, attention_mask).cpu().numpy()
            cls_out[batch_indices] = cls_vec
            mean_out[batch_indices] = mean_vec

            if seq_out is not None:
                seg_vec = adaptive_segment_pool(hidden, attention_mask, num_segments=self.num_segments)
                seq_out[batch_indices] = seg_vec.to(torch.float16).cpu().numpy()

            done = min(start + batch_size, n_samples)
            if done % (batch_size * 50) == 0 or done == n_samples:
                print(f"    [extract_single] {done}/{n_samples} functions encoded...", flush=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        gpu_elapsed = max(time.perf_counter() - t_gpu_start, 1e-6)
        total_elapsed = max(time.perf_counter() - t0, 1e-6)

        return {
            "cls": cls_out,
            "mean": mean_out,
            "seq16": seq_out,
            "token_lengths": raw_lengths,
            "gpu_elapsed_sec": gpu_elapsed,
            "total_elapsed_sec": total_elapsed,
            "samples_per_sec": float(n_samples / total_elapsed),
            "gpu_forward_samples_per_sec": float(n_samples / gpu_elapsed),
        }

    @torch.inference_mode()
    def extract_sliding_chunks(
        self,
        codes: list[str],
        max_chunks: int = 3,
        stride: int = 256,
        batch_size: int = 64,
        out_seq_segments: int = 32,
    ) -> dict[str, Any]:
        """Extract multi-chunk representations (up to ``max_chunks x 512``, ``stride=256``).

        For each function:
        - Tokenizes without special tokens, slices up to ``max_chunks`` overlapping windows of
          ``max_length - 2 = 510`` content tokens with ``stride``, wrapping each window with
          ``[bos_token_id] + chunk + [eos_token_id]``.
        - Computes masked mean pooling per chunk -> aggregates across valid chunks via
          concatenated ``[mean_over_chunks, max_over_chunks]`` (dim ``2 * H = 1536``).
        - Concatenates valid token hidden states across chunks (deduplicating overlap by taking
          non-overlapping continuation slices after chunk 0) and adaptive-pools into
          ``out_seq_segments`` (default 32) sequence tokens of dim ``H = 768``.
        """
        n_samples = len(codes)
        window_content = self.max_length - 2
        bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.cls_token_id
        eos_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 1

        t0 = time.perf_counter()
        flat_chunk_ids: list[list[int]] = []
        sample_chunk_ranges: list[tuple[int, int]] = []
        num_chunks_arr = np.empty(n_samples, dtype=np.int32)

        clean_codes = [c if isinstance(c, str) else "" for c in codes]
        all_content_ids = self.tokenizer(clean_codes, add_special_tokens=False, truncation=False)["input_ids"]

        for content_ids in all_content_ids:
            chunks_for_code: list[list[int]] = []
            if len(content_ids) <= window_content:
                chunks_for_code.append([bos_id] + content_ids + [eos_id])
            else:
                for c_idx in range(max_chunks):
                    start_tok = c_idx * stride
                    if start_tok >= len(content_ids):
                        break
                    sub = content_ids[start_tok : start_tok + window_content]
                    if not sub:
                        break
                    chunks_for_code.append([bos_id] + sub + [eos_id])
                    if start_tok + window_content >= len(content_ids):
                        break

            c_start = len(flat_chunk_ids)
            flat_chunk_ids.extend(chunks_for_code)
            c_end = len(flat_chunk_ids)
            sample_chunk_ranges.append((c_start, c_end))
            num_chunks_arr[len(sample_chunk_ranges) - 1] = c_end - c_start

        total_chunks = len(flat_chunk_ids)
        chunk_lengths = np.array([len(x) for x in flat_chunk_ids], dtype=np.int32)
        chunk_order = np.argsort(chunk_lengths)

        chunk_means = np.empty((total_chunks, self.hidden_size), dtype=np.float32)
        chunk_seg16 = np.empty((total_chunks, 16, self.hidden_size), dtype=np.float16)

        use_amp = self.device.type == "cuda"
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        for start in range(0, total_chunks, batch_size):
            b_idx = chunk_order[start : start + batch_size]
            max_l = int(chunk_lengths[b_idx].max())
            input_ids_np = np.full((len(b_idx), max_l), pad_id, dtype=np.int64)
            attn_mask_np = np.zeros((len(b_idx), max_l), dtype=np.int64)
            for row_i, flat_i in enumerate(b_idx):
                seq_ids = flat_chunk_ids[int(flat_i)]
                l_seq = len(seq_ids)
                input_ids_np[row_i, :l_seq] = seq_ids
                attn_mask_np[row_i, :l_seq] = 1

            input_ids = torch.from_numpy(input_ids_np).to(self.device, non_blocking=True)
            attention_mask = torch.from_numpy(attn_mask_np).to(self.device, non_blocking=True)

            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                hidden = outputs.last_hidden_state

            chunk_means[b_idx] = masked_mean_pool(hidden, attention_mask).cpu().numpy()
            chunk_seg16[b_idx] = (
                adaptive_segment_pool(hidden, attention_mask, num_segments=16).to(torch.float16).cpu().numpy()
            )

            done_c = min(start + batch_size, total_chunks)
            if done_c % (batch_size * 80) == 0 or done_c == total_chunks:
                print(f"    [extract_chunks] {done_c}/{total_chunks} chunks encoded...", flush=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        chunk_mean_max = np.empty((n_samples, self.hidden_size * 2), dtype=np.float32)
        chunk_seq_out = np.empty((n_samples, out_seq_segments, self.hidden_size), dtype=np.float16)

        for i, (c_start, c_end) in enumerate(sample_chunk_ranges):
            vecs = chunk_means[c_start:c_end]  # (C_i, H)
            c_mean = vecs.mean(axis=0)
            c_max = vecs.max(axis=0)
            chunk_mean_max[i] = np.concatenate([c_mean, c_max], axis=0)

            segs = torch.from_numpy(chunk_seg16[c_start:c_end].astype(np.float32))  # (C_i, 16, H)
            merged_segs = segs.reshape(-1, self.hidden_size).transpose(0, 1).unsqueeze(0)  # (1, H, C_i*16)
            pooled_segs = F.adaptive_avg_pool1d(merged_segs, output_size=out_seq_segments)
            chunk_seq_out[i] = pooled_segs.squeeze(0).transpose(0, 1).to(torch.float16).numpy()

        total_elapsed = max(time.perf_counter() - t0, 1e-6)
        return {
            "chunk3_mean_max": chunk_mean_max,
            "chunk3_seq32": chunk_seq_out,
            "num_chunks": num_chunks_arr,
            "total_chunks_encoded": total_chunks,
            "total_elapsed_sec": total_elapsed,
            "samples_per_sec": float(n_samples / total_elapsed),
        }


class FrozenMLPClassifier(nn.Module):
    """Lightweight 2-layer neural classifier: LayerNorm -> Linear -> LayerNorm -> GELU -> Dropout -> Linear."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout

        self.input_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(x)
        h = self.fc1(h)
        h = self.hidden_norm(h)
        h = self.act(h)
        h = self.drop(h)
        return self.fc2(h)


class FrozenGatedResMLP(nn.Module):
    """Gated Residual MLP (GEGLU + residual projection) over pooled frozen code vectors."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.shortcut = nn.Linear(input_dim, hidden_dim)
        self.gate_proj = nn.Linear(input_dim, hidden_dim * 2)
        self.drop1 = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.drop2 = nn.Dropout(dropout * 0.5)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.input_norm(x)
        u, v = self.gate_proj(x_norm).chunk(2, dim=-1)
        gated = F.gelu(u) * torch.sigmoid(v)
        h = self.out_norm(self.shortcut(x_norm) + self.drop1(gated))
        return self.head(self.drop2(h))


class FrozenBiGRUAttnClassifier(nn.Module):
    """Lightweight sequence head (1D-Conv + BiGRU + Gated Attention Pooling) over segment tokens."""

    def __init__(
        self,
        input_dim: int = 768,
        proj_dim: int = 192,
        gru_hidden: int = 96,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout(dropout * 0.5)
        self.in_proj = nn.Linear(input_dim, proj_dim)

        self.local_conv = nn.Conv1d(proj_dim, proj_dim, kernel_size=3, padding=1)
        self.bigru = nn.GRU(
            input_size=proj_dim,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        seq_out_dim = gru_hidden * 2  # 192 when gru_hidden=96
        self.seq_norm = nn.LayerNorm(seq_out_dim)
        self.seq_drop = nn.Dropout(dropout)

        self.attn_v = nn.Linear(seq_out_dim, gru_hidden)
        self.attn_u = nn.Linear(seq_out_dim, gru_hidden)
        self.attn_w = nn.Linear(gru_hidden, 1)

        self.head_norm = nn.LayerNorm(seq_out_dim * 2)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(seq_out_dim * 2, num_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, S, D)
        h_in = F.gelu(self.in_proj(self.in_drop(self.input_norm(x_seq))))
        h_conv = F.gelu(self.local_conv(h_in.transpose(1, 2)).transpose(1, 2))
        h_gru, _ = self.bigru(h_in)
        h = self.seq_drop(self.seq_norm(h_in + 0.5 * h_conv + h_gru))

        # Gated Ilse-style attention pooling + global mean pooling
        gated_attn = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        attn_weights = torch.softmax(self.attn_w(gated_attn), dim=1)  # (B, S, 1)
        attn_pooled = (h * attn_weights).sum(dim=1)
        mean_pooled = h.mean(dim=1)
        combined = torch.cat([attn_pooled, mean_pooled], dim=-1)
        return self.head(self.head_drop(self.head_norm(combined)))


def count_trainable_params(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full classification metrics, ROC/PR AUCs, and confusion matrix counts."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_flt = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob_flt >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_true_int, y_pred))
    prec = float(precision_score(y_true_int, y_pred, zero_division=0))
    rec = float(recall_score(y_true_int, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_int, y_pred, zero_division=0))

    if len(np.unique(y_true_int)) > 1:
        roc_auc = float(roc_auc_score(y_true_int, y_prob_flt))
        pr_auc = float(average_precision_score(y_true_int, y_prob_flt))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true_int, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def compute_curve_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_points: int = 200,
) -> dict[str, list[float]]:
    """Compute downsampled ROC and Precision-Recall curve points for thesis plotting."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_flt = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_true_int)) < 2:
        return {"fpr": [], "tpr": [], "recall_curve": [], "precision_curve": []}

    fpr, tpr, _ = roc_curve(y_true_int, y_prob_flt)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points).round().astype(int)
        fpr, tpr = fpr[idx], tpr[idx]

    prec_c, rec_c, _ = precision_recall_curve(y_true_int, y_prob_flt)
    if len(prec_c) > max_points:
        idx = np.linspace(0, len(prec_c) - 1, max_points).round().astype(int)
        prec_c, rec_c = prec_c[idx], rec_c[idx]

    return {
        "fpr": [round(float(x), 6) for x in fpr],
        "tpr": [round(float(x), 6) for x in tpr],
        "recall_curve": [round(float(x), 6) for x in rec_c],
        "precision_curve": [round(float(x), 6) for x in prec_c],
    }


def compute_pairwise_metrics(
    pair_ids: list[Any] | np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute PrimeVul official Pairwise Metrics (P-C, P-V, P-B, P-R).

    Each valid pair consists of one vulnerable version (target == 1) and one patched
    benign version (target == 0) sharing the same ``pair_id``.
    """
    groups: dict[Any, dict[int, list[int]]] = {}
    for pid, yt, yp in zip(pair_ids, y_true, y_pred):
        if pid is None or (isinstance(pid, float) and math.isnan(pid)):
            continue
        entry = groups.setdefault(pid, {0: [], 1: []})
        entry[int(yt)].append(int(yp))

    pc = pv = pb = pr = 0
    valid_pairs = 0
    for _, by_label in groups.items():
        if not by_label[1] or not by_label[0]:
            continue
        valid_pairs += 1
        vul_pred = by_label[1][0]
        ben_pred = by_label[0][0]
        if vul_pred == 1 and ben_pred == 0:
            pc += 1
        elif vul_pred == 1 and ben_pred == 1:
            pv += 1
        elif vul_pred == 0 and ben_pred == 0:
            pb += 1
        else:
            pr += 1

    denom = max(valid_pairs, 1)
    return {
        "num_pairs": valid_pairs,
        "P-C_count": pc,
        "P-V_count": pv,
        "P-B_count": pb,
        "P-R_count": pr,
        "P-C": float(pc / denom),
        "P-V": float(pv / denom),
        "P-B": float(pb / denom),
        "P-R": float(pr / denom),
    }


@dataclass
class ClassifierRunResult:
    """Container for trained classifier metrics, curves, predictions, and state."""

    val_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    test_probs: np.ndarray
    val_probs: np.ndarray
    best_epoch: int
    num_params: int
    train_time_sec: float
    classifier_samples_per_sec: float
    history: dict[str, list[float]] | None = None
    best_state_dict: dict[str, torch.Tensor] | None = None
    extra_info: dict[str, Any] | None = None


def train_logistic_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0),
) -> ClassifierRunResult:
    """Train L2-regularized LogisticRegression with train-only StandardScaler & val F1 selection."""
    t0 = time.perf_counter()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train.astype(np.float32))
    X_va_s = scaler.transform(X_val.astype(np.float32))
    X_te_s = scaler.transform(X_test.astype(np.float32))

    best_c = c_grid[0]
    best_val_f1 = -1.0
    best_clf: LogisticRegression | None = None
    best_val_probs: np.ndarray | None = None

    for c_val in c_grid:
        clf = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        clf.fit(X_tr_s, y_train)
        val_probs = clf.predict_proba(X_va_s)[:, 1]
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(np.int64), zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_c = c_val
            best_clf = clf
            best_val_probs = val_probs

    assert best_clf is not None and best_val_probs is not None
    train_time = time.perf_counter() - t0

    t_inf = time.perf_counter()
    X_te_s_inf = scaler.transform(X_test.astype(np.float32))
    test_probs = best_clf.predict_proba(X_te_s_inf)[:, 1]
    inf_elapsed = max(time.perf_counter() - t_inf, 1e-6)

    val_metrics = compute_binary_metrics(y_val, best_val_probs)
    test_metrics = compute_binary_metrics(y_test, test_probs)
    num_params = int(best_clf.coef_.size + best_clf.intercept_.size)

    return ClassifierRunResult(
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_probs=test_probs.astype(np.float32),
        val_probs=best_val_probs.astype(np.float32),
        best_epoch=0,
        num_params=num_params,
        train_time_sec=float(train_time),
        classifier_samples_per_sec=float(len(X_test) / inf_elapsed),
        history=None,
        best_state_dict=None,
        extra_info={"best_C": best_c},
    )


def _predict_neural_probs(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, float]:
    """Run batched forward pass on pre-extracted features and return positive probabilities + loss-ready time."""
    model.eval()
    probs_chunks: list[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size].astype(np.float32, copy=False)).to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_chunks.append(probs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return np.concatenate(probs_chunks, axis=0).astype(np.float32), elapsed


def train_neural_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str | torch.device = "cuda",
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 256,
    max_epochs: int = 40,
    patience: int = 10,
    seed: int = 42,
) -> ClassifierRunResult:
    """Train a neural classifier head with AdamW, cosine LR schedule, and val-F1 early stopping."""
    set_global_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)
    num_params = count_trainable_params(model)

    # Balanced inverse-prior class weights so standard argmax (prob >= 0.5) is centered fairly
    neg_cnt = max(int((y_train == 0).sum()), 1)
    pos_cnt = max(int((y_train == 1).sum()), 1)
    tot_cnt = neg_cnt + pos_cnt
    class_weights = torch.tensor(
        [tot_cnt / (2.0 * neg_cnt), tot_cnt / (2.0 * pos_cnt)],
        dtype=torch.float32,
        device=dev,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.01)

    # Pre-stage features & labels onto target device once to avoid Python DataLoader overhead
    X_tr_dev = torch.as_tensor(X_train, dtype=torch.float32, device=dev)
    y_tr_dev = torch.as_tensor(y_train, dtype=torch.int64, device=dev)
    val_x_tensor = torch.as_tensor(X_val, dtype=torch.float32, device=dev)
    val_y_tensor = torch.as_tensor(y_val, dtype=torch.int64, device=dev)
    n_train = X_tr_dev.size(0)

    gen = torch.Generator()
    gen.manual_seed(seed)

    history: dict[str, list[float]] = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_f1": [],
        "val_f1": [],
        "val_roc_auc": [],
    }

    best_val_f1 = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss_gpu = torch.zeros((), dtype=torch.float32, device=dev)
        tr_preds_gpu: list[torch.Tensor] = []
        perm = torch.randperm(n_train, generator=gen).to(dev)

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_dev[idx]
            yb = y_tr_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss_gpu += loss.detach() * xb.size(0)
            tr_preds_gpu.append(logits.detach().argmax(dim=-1))

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = float(running_loss_gpu.item()) / max(n_train, 1)
        tr_preds_cat = torch.cat(tr_preds_gpu, dim=0).cpu().numpy()
        tr_labels_cat = y_tr_dev[perm].cpu().numpy()
        train_acc = float(accuracy_score(tr_labels_cat, tr_preds_cat))
        train_f1 = float(f1_score(tr_labels_cat, tr_preds_cat, zero_division=0))

        model.eval()
        with torch.inference_mode():
            val_logits = model(val_x_tensor)
            val_loss = float(criterion(val_logits, val_y_tensor).item())
            val_probs = torch.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()

        val_m = compute_binary_metrics(y_val, val_probs)
        history["epoch"].append(epoch)
        history["lr"].append(round(current_lr, 8))
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["val_acc"].append(round(val_m["accuracy"], 6))
        history["train_f1"].append(round(train_f1, 6))
        history["val_f1"].append(round(val_m["f1"], 6))
        history["val_roc_auc"].append(round(val_m["roc_auc"], 6))

        if val_m["f1"] > best_val_f1 + 1e-6:
            best_val_f1 = val_m["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)

    best_val_probs, _ = _predict_neural_probs(model, X_val, dev, batch_size=512)
    test_probs, inf_elapsed = _predict_neural_probs(model, X_test, dev, batch_size=512)
    val_metrics = compute_binary_metrics(y_val, best_val_probs)
    test_metrics = compute_binary_metrics(y_test, test_probs)

    return ClassifierRunResult(
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_probs=test_probs,
        val_probs=best_val_probs,
        best_epoch=best_epoch,
        num_params=num_params,
        train_time_sec=float(train_time),
        classifier_samples_per_sec=float(len(X_test) / inf_elapsed),
        history=history,
        best_state_dict=copy.deepcopy(best_state),
    )


def save_frozen_mlp_checkpoint(
    checkpoint_dir: str | Path,
    state_dict: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> tuple[Path, Path]:
    """Save best frozen MLP ``state_dict`` and metadata config for portable CPU/GPU loading."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "best_frozen_mlp.pt"
    cfg_path = out_dir / "config.json"
    torch.save(state_dict, pt_path)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    return pt_path, cfg_path


def load_frozen_mlp_checkpoint(
    checkpoint_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[FrozenMLPClassifier, dict[str, Any]]:
    """Load saved ``FrozenMLPClassifier`` and its configuration dictionary."""
    ckpt_dir = Path(checkpoint_dir)
    with (ckpt_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    mlp = FrozenMLPClassifier(
        input_dim=int(cfg.get("input_dim", 768)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        num_classes=int(cfg.get("num_classes", 2)),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    state_dict = torch.load(ckpt_dir / "best_frozen_mlp.pt", map_location=device, weights_only=True)
    mlp.load_state_dict(state_dict)
    mlp.to(device)
    mlp.eval()
    return mlp, cfg
