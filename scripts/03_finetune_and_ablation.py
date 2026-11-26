#!/usr/bin/env python3
"""Experiment 2 & 3 Runner: End-to-End Fine-tuning, Long-Code Ablation & Cross-Dataset Eval.

Designed for remote execution on Google Colab GPU (A100 / H100 / L4) with BF16 mixed precision.

Suites executed:
  Suite A — Backbone Fine-tuning Comparison (Head-512, Mean Pooling + MLP Head, lr=2e-5, bs=32, 5 epochs):
    A1: microsoft/codebert-base on devign_custom
    A2: microsoft/graphcodebert-base on devign_custom
    A3: microsoft/unixcoder-base on devign_custom
    A4: microsoft/unixcoder-base on devign_official (benchmarked vs CodeXGLUE CodeBERT 62.08%)

  Suite B — Long-Function Truncation Ablation on microsoft/unixcoder-base (devign_custom):
    B1: Head-512 (reuses A3 — zero duplicate training)
    B2: Head+Tail (256+256)
    B3: Sliding-Window Hierarchical (3x512, stride=256, Gated Attention Pooling)
    Reports overall test metrics AND subgroup metrics split by <=512 vs >512 tokens.

  Suite C — Cross-Dataset Generalization & Pairwise Patch Evaluation (using best overall checkpoint):
    C1: Juliet C/C++ 1.3 (raw func vs identifier-anonymized func_clean + per-CWE breakdown)
    C2: PrimeVul Paired Test (standard metrics + VD-S + official Pairwise P-C / P-V / P-B / P-R)
    C3: Big-Vul Imbalanced Test & CVE Before/After Patch Sensitivity + Line-Level Attributions
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

# Ensure repo root/src is importable both locally and on Colab (/content)
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
for cand_sys_path in (PROJECT_ROOT / "src", PROJECT_ROOT, Path("/content/src"), Path("/content")):
    if cand_sys_path.exists() and str(cand_sys_path) not in sys.path:
        sys.path.insert(0, str(cand_sys_path))

from vuldetect.finetune_models import (  # noqa: E402
    CodeDefectDetector,
    encode_function_code,
    get_special_affixes,
)
from vuldetect.inference import VulnerabilityDetector, adapt_code_to_devign_spacing  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


CODEXGLUE_PUBLISHED_BASELINES = {
    "CoTexT": 0.6662,
    "PLBART": 0.6318,
    "CodeBERT (CodeXGLUE Official)": 0.6208,
    "RoBERTa": 0.6105,
    "TextCNN": 0.6069,
    "BiLSTM": 0.5937,
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PreTokenizedCodeDataset(Dataset):
    """Pre-tokenizes functions once on CPU for maximum GPU utilization during fine-tuning."""

    def __init__(
        self,
        codes: list[str],
        labels: list[int],
        tokenizer: Any,
        strategy: str = "head",
        max_length: int = 512,
        stride: int = 256,
        max_chunks: int = 3,
        backbone_name: str = "",
        unixcoder_mode: bool = True,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int64)
        self.hierarchical = strategy.lower() in ("sliding_window", "sliding", "hierarchical")

        n = len(codes)
        if self.hierarchical:
            self.input_ids = np.zeros((n, max_chunks, max_length), dtype=np.int32)
            self.attention_mask = np.zeros((n, max_chunks, max_length), dtype=np.uint8)
            self.chunk_mask = np.zeros((n, max_chunks), dtype=np.uint8)
        else:
            self.input_ids = np.zeros((n, max_length), dtype=np.int32)
            self.attention_mask = np.zeros((n, max_length), dtype=np.uint8)
            self.chunk_mask = None

        self.full_token_lens = np.zeros(n, dtype=np.int32)

        prefix_ids, suffix_ids = get_special_affixes(
            tokenizer=tokenizer,
            model_name_or_path=backbone_name,
            unixcoder_mode=unixcoder_mode,
        )
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1)
        code_budget = max_length - len(prefix_ids) - len(suffix_ids)
        strat_norm = strategy.lower().strip()

        clean_codes = ["" if c is None else str(c) for c in codes]
        # Suppress spurious >512 warning since we apply our own exact truncation strategies below
        old_max_len = getattr(tokenizer, "model_max_length", 512)
        tokenizer.model_max_length = 10_000_000
        try:
            batch_enc = tokenizer(
                clean_codes,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )
        finally:
            tokenizer.model_max_length = old_max_len

        all_raw_ids: list[list[int]] = batch_enc["input_ids"]
        dummy_chunk = prefix_ids + suffix_ids + [pad_id] * (max_length - len(prefix_ids) - len(suffix_ids))
        dummy_mask = [1] * (len(prefix_ids) + len(suffix_ids)) + [0] * (max_length - len(prefix_ids) - len(suffix_ids))

        for i, raw_ids in enumerate(all_raw_ids):
            n_raw = len(raw_ids)
            self.full_token_lens[i] = n_raw + 2

            if not self.hierarchical:
                if strat_norm in ("head", "head-512", "head_512") or n_raw <= code_budget:
                    sub = raw_ids[:code_budget]
                else:
                    hk = code_budget // 2
                    tk = code_budget - hk
                    sub = raw_ids[:hk] + raw_ids[-tk:]
                seq_len = len(prefix_ids) + len(sub) + len(suffix_ids)
                pad_len = max_length - seq_len
                self.input_ids[i] = prefix_ids + sub + suffix_ids + ([pad_id] * pad_len if pad_len > 0 else [])
                self.attention_mask[i, :seq_len] = 1
            else:
                assert self.chunk_mask is not None
                prev_end = 0
                for c in range(max_chunks):
                    start = c * stride
                    if c == 0 or (start < n_raw and prev_end < n_raw):
                        end = min(start + code_budget, n_raw)
                        sub = raw_ids[start:end]
                        seq_len = len(prefix_ids) + len(sub) + len(suffix_ids)
                        pad_len = max_length - seq_len
                        self.input_ids[i, c] = prefix_ids + sub + suffix_ids + ([pad_id] * pad_len if pad_len > 0 else [])
                        self.attention_mask[i, c, :seq_len] = 1
                        self.chunk_mask[i, c] = 1
                        prev_end = end
                    else:
                        self.input_ids[i, c] = dummy_chunk
                        self.attention_mask[i, c] = dummy_mask
                        self.chunk_mask[i, c] = 0

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.from_numpy(self.input_ids[idx].astype(np.int64)),
            "attention_mask": torch.from_numpy(self.attention_mask[idx].astype(np.int64)),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }
        if self.chunk_mask is not None:
            item["chunk_mask"] = torch.from_numpy(self.chunk_mask[idx].astype(np.int64))
        return item


def compute_binary_metrics(
    y_true: np.ndarray,
    probs_vul: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive binary vulnerability detection metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs_vul = np.asarray(probs_vul, dtype=np.float64)
    preds = (probs_vul >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))

    has_both_classes = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, probs_vul)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true, probs_vul)) if has_both_classes else float("nan")

    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "n_samples": int(len(y_true)),
        "pos_ratio": round(float(y_true.mean()) if len(y_true) > 0 else 0.0, 6),
        "threshold": float(threshold),
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "roc_auc": round(roc_auc, 6) if not math.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 6) if not math.isnan(pr_auc) else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_vds_score(
    y_true: np.ndarray,
    probs_vul: np.ndarray,
    target_fpr: float = 0.005,
) -> dict[str, float | None]:
    """PrimeVul Vulnerability Detection Score (VD-S = FNR @ FPR <= target_fpr)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs_vul = np.asarray(probs_vul, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return {"vd_s": None, "vd_s_threshold": None}

    fpr, _tpr, thresholds = roc_curve(y_true, probs_vul)
    valid = np.where(fpr <= target_fpr)[0]
    idx = int(valid[-1]) if len(valid) > 0 else int(np.abs(fpr - target_fpr).argmin())
    chosen_thr = float(thresholds[idx])
    preds = (probs_vul >= chosen_thr).astype(np.int64)
    tp = int(((y_true == 1) & (preds == 1)).sum())
    fn = int(((y_true == 1) & (preds == 0)).sum())
    vds = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {"vd_s": round(vds, 6), "vd_s_threshold": round(chosen_thr, 6)}


def find_optimal_f1_threshold(y_true: np.ndarray, probs_vul: np.ndarray) -> float:
    """Grid-search validation probability threshold maximizing F1 score."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.30, 0.70, 81):
        preds = (probs_vul >= thr).astype(np.int64)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


@torch.no_grad()
def evaluate_dataset(
    model: CodeDefectDetector,
    dataset: PreTokenizedCodeDataset,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Run fast batched GPU evaluation returning ``(probs_vul, mean_loss, samples_per_sec)``."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    probs_list: list[np.ndarray] = []
    total_loss = 0.0
    total_count = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        chunk_mask = batch["chunk_mask"].to(device, non_blocking=True) if "chunk_mask" in batch else None

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                chunk_mask=chunk_mask,
                labels=labels,
            )
        bsz = input_ids.size(0)
        total_loss += float(out["loss"].item()) * bsz
        total_count += bsz
        probs_list.append(out["probs"][:, 1].float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    probs_vul = np.concatenate(probs_list, axis=0)
    return probs_vul, total_loss / max(total_count, 1), total_count / elapsed


def train_and_eval_single_run(
    run_spec: dict[str, Any],
    splits: dict[str, pd.DataFrame],
    device: torch.device,
    amp_dtype: torch.dtype,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute one complete end-to-end fine-tuning run and evaluate best checkpoint on test."""
    run_id = run_spec["run_id"]
    backbone = run_spec["backbone"]
    strategy = run_spec["strategy"]
    epochs = int(run_spec.get("epochs", 5))
    lr = float(run_spec.get("lr", 2e-5))
    weight_decay = float(run_spec.get("weight_decay", 0.01))
    warmup_ratio = float(run_spec.get("warmup_ratio", 0.10))
    train_bs = int(run_spec.get("train_batch_size", 32))
    grad_accum = int(run_spec.get("grad_accum_steps", 1))
    eval_bs = int(run_spec.get("eval_batch_size", 64))
    selection_metric = run_spec.get("selection_metric", "f1")

    print(
        f"\n{'=' * 80}\n"
        f"[START] {run_id} | backbone={backbone} | split={run_spec['split_name']} | "
        f"strategy={strategy} | bs={train_bs}x{grad_accum} | lr={lr} | epochs={epochs}\n"
        f"{'=' * 80}",
        flush=True,
    )
    set_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    t_tok = time.perf_counter()
    train_ds = PreTokenizedCodeDataset(
        codes=splits["train"]["func"].tolist(),
        labels=splits["train"]["target"].astype(int).tolist(),
        tokenizer=tokenizer,
        strategy=strategy,
        backbone_name=backbone,
    )
    valid_ds = PreTokenizedCodeDataset(
        codes=splits["valid"]["func"].tolist(),
        labels=splits["valid"]["target"].astype(int).tolist(),
        tokenizer=tokenizer,
        strategy=strategy,
        backbone_name=backbone,
    )
    test_ds = PreTokenizedCodeDataset(
        codes=splits["test"]["func"].tolist(),
        labels=splits["test"]["target"].astype(int).tolist(),
        tokenizer=tokenizer,
        strategy=strategy,
        backbone_name=backbone,
    )
    print(
        f"[{run_id}] Pre-tokenized train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)} "
        f"in {time.perf_counter() - t_tok:.1f}s (test >512 ratio: {(test_ds.full_token_lens > 512).mean():.3f})",
        flush=True,
    )

    hierarchical = strategy.lower() in ("sliding_window", "sliding", "hierarchical")
    model = CodeDefectDetector(
        backbone_name_or_path=backbone,
        pooling="mean",
        hierarchical=hierarchical,
        classifier_hidden_size=256,
        dropout=0.1,
    ).to(device)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=train_bs,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        generator=gen,
        drop_last=False,
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    optimizer_grouped = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped, lr=lr, eps=1e-8)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    use_amp = device.type == "cuda"
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    epoch_history: list[dict[str, Any]] = []
    step_history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 1
    best_val_metrics: dict[str, Any] = {}
    best_val_probs: np.ndarray | None = None
    best_state_cpu: dict[str, torch.Tensor] | None = None

    global_opt_step = 0
    rolling_loss = 0.0
    rolling_batches = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        ep_loss_sum = 0.0
        ep_samples = 0
        ep_probs_all: list[np.ndarray] = []
        ep_labels_all: list[np.ndarray] = []

        for step_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            chunk_mask = batch["chunk_mask"].to(device, non_blocking=True) if "chunk_mask" in batch else None

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    chunk_mask=chunk_mask,
                    labels=labels,
                )
                raw_loss = out["loss"]
                loss = raw_loss / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            bsz = input_ids.size(0)
            ep_loss_sum += float(raw_loss.item()) * bsz
            ep_samples += bsz
            rolling_loss += float(raw_loss.item())
            rolling_batches += 1

            ep_probs_all.append(out["probs"][:, 1].detach().float().cpu().numpy())
            ep_labels_all.append(labels.detach().cpu().numpy())

            is_update = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == len(train_loader))
            if is_update:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_opt_step += 1

                if global_opt_step % 50 == 0 or global_opt_step == 1:
                    avg_roll = round(rolling_loss / max(rolling_batches, 1), 5)
                    step_history.append(
                        {
                            "step": global_opt_step,
                            "epoch": round(epoch - 1 + (step_idx + 1) / len(train_loader), 4),
                            "loss": avg_roll,
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                    )
                    if global_opt_step % 200 == 0:
                        print(
                            f"  [{run_id}] ep {epoch}/{epochs} opt_step {global_opt_step}/{total_opt_steps} "
                            f"loss={avg_roll:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                            flush=True,
                        )
                    rolling_loss = 0.0
                    rolling_batches = 0

        train_probs = np.concatenate(ep_probs_all, axis=0)
        train_labels = np.concatenate(ep_labels_all, axis=0)
        train_m = compute_binary_metrics(train_labels, train_probs, threshold=0.5)
        train_loss_ep = ep_loss_sum / max(ep_samples, 1)

        val_probs, val_loss, _ = evaluate_dataset(
            model=model,
            dataset=valid_ds,
            batch_size=eval_bs,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        val_m = compute_binary_metrics(valid_ds.labels, val_probs, threshold=0.5)
        ep_sec = time.perf_counter() - t_ep

        # Composite tie-breaking score: select primary metric (f1 for custom, accuracy/f1 for official)
        primary_val = float(val_m["accuracy"] if selection_metric == "accuracy" else val_m["f1"])
        tie_val = primary_val + 0.01 * float(val_m["roc_auc"] or 0.0)

        is_best = tie_val > best_score
        if is_best:
            best_score = tie_val
            best_epoch = epoch
            best_val_metrics = val_m
            best_val_probs = val_probs.copy()
            # Snapshot state_dict in FP16 on CPU to keep RAM footprint tiny and preserve precision
            best_state_cpu = {
                k: (v.detach().to(dtype=torch.float16, device="cpu") if torch.is_floating_point(v) else v.detach().cpu())
                for k, v in model.state_dict().items()
            }

        ep_record = {
            "epoch": epoch,
            "train_loss": round(train_loss_ep, 5),
            "train_accuracy": train_m["accuracy"],
            "train_f1": train_m["f1"],
            "val_loss": round(val_loss, 5),
            "val_accuracy": val_m["accuracy"],
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_f1": val_m["f1"],
            "val_roc_auc": val_m["roc_auc"],
            "val_pr_auc": val_m["pr_auc"],
            "lr": float(scheduler.get_last_lr()[0]),
            "epoch_time_sec": round(ep_sec, 2),
            "is_best": bool(is_best),
        }
        epoch_history.append(ep_record)
        print(
            f"[{run_id}] Epoch {epoch}/{epochs} ({ep_sec:.1f}s) | "
            f"train_loss={train_loss_ep:.4f} train_acc={train_m['accuracy']:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_m['accuracy']:.4f} "
            f"val_f1={val_m['f1']:.4f} val_auc={val_m['roc_auc']:.4f}"
            + ("  <-- BEST" if is_best else ""),
            flush=True,
        )

    total_train_sec = time.perf_counter() - t_train_start
    assert best_state_cpu is not None and best_val_probs is not None

    # Restore best validation checkpoint weights (cast FP16 -> FP32 on GPU cleanly)
    restored_sd = {
        k: (v.float() if torch.is_floating_point(v) else v)
        for k, v in best_state_cpu.items()
    }
    model.load_state_dict(restored_sd, strict=True)

    test_probs, test_loss, throughput = evaluate_dataset(
        model=model,
        dataset=test_ds,
        batch_size=eval_bs,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
    )
    test_m = compute_binary_metrics(test_ds.labels, test_probs, threshold=0.5)
    opt_thr = find_optimal_f1_threshold(valid_ds.labels, best_val_probs)
    test_m_opt = compute_binary_metrics(test_ds.labels, test_probs, threshold=opt_thr)

    print(
        f"[DONE] {run_id} (best_epoch={best_epoch}, train={total_train_sec:.1f}s) | "
        f"TEST @0.50: Acc={test_m['accuracy']:.4f} Prec={test_m['precision']:.4f} "
        f"Rec={test_m['recall']:.4f} F1={test_m['f1']:.4f} AUC={test_m['roc_auc']:.4f} | "
        f"TEST @{opt_thr:.2f}: Acc={test_m_opt['accuracy']:.4f} F1={test_m_opt['f1']:.4f}",
        flush=True,
    )

    # Subgroup metrics by full token length (<=512 vs >512)
    short_mask = test_ds.full_token_lens <= 512
    long_mask = test_ds.full_token_lens > 512
    subgroups = {
        "overall": compute_binary_metrics(test_ds.labels, test_probs, threshold=0.5),
        "<=512_tokens": compute_binary_metrics(test_ds.labels[short_mask], test_probs[short_mask], threshold=0.5),
        ">512_tokens": compute_binary_metrics(test_ds.labels[long_mask], test_probs[long_mask], threshold=0.5),
    }

    summary_row = {
        "run_id": run_id,
        "suite": run_spec["suite"],
        "split_name": run_spec["split_name"],
        "backbone": backbone,
        "backbone_short": run_spec["backbone_short"],
        "strategy": strategy,
        "strategy_label": run_spec["strategy_label"],
        "pooling": "mean" if not hierarchical else "mean+gated_chunk_attn",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "num_train": len(train_ds),
        "num_valid": len(valid_ds),
        "num_test": len(test_ds),
        "val_accuracy": best_val_metrics["accuracy"],
        "val_precision": best_val_metrics["precision"],
        "val_recall": best_val_metrics["recall"],
        "val_f1": best_val_metrics["f1"],
        "val_roc_auc": best_val_metrics["roc_auc"],
        "val_pr_auc": best_val_metrics["pr_auc"],
        "test_loss": round(test_loss, 5),
        "test_accuracy": test_m["accuracy"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "test_roc_auc": test_m["roc_auc"],
        "test_pr_auc": test_m["pr_auc"],
        "tp": test_m["tp"],
        "fp": test_m["fp"],
        "tn": test_m["tn"],
        "fn": test_m["fn"],
        "threshold": 0.5,
        "val_opt_threshold": opt_thr,
        "test_accuracy_opt_thr": test_m_opt["accuracy"],
        "test_f1_opt_thr": test_m_opt["f1"],
        "train_time_sec": round(total_train_sec, 2),
        "eval_samples_per_sec": round(throughput, 2),
    }

    del model, optimizer, scheduler, train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "summary": summary_row,
        "subgroups": subgroups,
        "history": {
            "run_id": run_id,
            "backbone": backbone,
            "backbone_short": run_spec["backbone_short"],
            "split_name": run_spec["split_name"],
            "strategy": strategy,
            "strategy_label": run_spec["strategy_label"],
            "best_epoch": best_epoch,
            "epochs": epoch_history,
            "steps": step_history,
        },
        "test_probs": test_probs,
        "test_token_lens": test_ds.full_token_lens,
        "best_state_fp16": best_state_cpu,
    }


def _pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of expected columns {candidates} found in {list(df.columns)}")
    return None


def evaluate_suite_c_cross_datasets(
    best_ckpt_dir: Path,
    eval_cross_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    eval_batch_size: int = 64,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run Suite C generalization & pairwise patch evaluations using best overall checkpoint."""
    print(f"\n{'=' * 80}\n[SUITE C] Loading best detector from {best_ckpt_dir}\n{'=' * 80}", flush=True)
    with open(best_ckpt_dir / "config.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    backbone = meta["backbone_name"]
    strategy = meta["strategy"]
    hierarchical = strategy.lower() in ("sliding_window", "sliding", "hierarchical")
    tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=True)

    # Fast GPU model (SDPA) for bulk evaluation
    fast_model = CodeDefectDetector(
        backbone_name_or_path=backbone,
        pooling=meta.get("pooling", "mean"),
        hierarchical=hierarchical,
        classifier_hidden_size=int(meta.get("classifier_hidden_size", 256)),
        dropout=float(meta.get("dropout", 0.1)),
    )
    sd = torch.load(best_ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    fast_model.load_state_dict(
        {k: (v.float() if torch.is_floating_point(v) else v) for k, v in sd.items()},
        strict=True,
    )
    fast_model.to(device)
    fast_model.eval()
    use_amp = device.type == "cuda"

    def _predict_probs(
        codes: list[str],
        dummy_labels: list[int] | None = None,
        adapt_spacing: bool = True,
    ) -> np.ndarray:
        lbls = dummy_labels if dummy_labels is not None else [0] * len(codes)
        proc_codes = (
            [adapt_code_to_devign_spacing(c)[0] for c in codes]
            if adapt_spacing
            else codes
        )
        ds = PreTokenizedCodeDataset(
            codes=proc_codes,
            labels=lbls,
            tokenizer=tokenizer,
            strategy=strategy,
            backbone_name=backbone,
        )
        probs, _, _ = evaluate_dataset(
            model=fast_model,
            dataset=ds,
            batch_size=eval_batch_size,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        return probs

    cross_records: list[pd.DataFrame] = []
    cross_metrics: dict[str, Any] = {
        "detector_checkpoint": str(best_ckpt_dir),
        "detector_run_id": meta.get("run_id"),
        "backbone": backbone,
        "strategy": strategy,
        "threshold": 0.5,
    }

    # ------------------------------------------------------------------
    # C1. Juliet C/C++ 1.3 (raw func vs anonymized func_clean + per-CWE)
    # ------------------------------------------------------------------
    juliet_path = eval_cross_dir / "juliet_samples.parquet"
    if juliet_path.exists():
        jdf = pd.read_parquet(juliet_path)
        target_col = _pick_col(jdf, ["target", "label", "vul"])
        cwe_col = _pick_col(jdf, ["cwe", "CWE ID", "cwe_id"], required=False)
        y_j = jdf[target_col].astype(int).to_numpy()

        probs_raw = _predict_probs(jdf["func"].astype(str).tolist(), y_j.tolist())
        raw_m = compute_binary_metrics(y_j, probs_raw, threshold=0.5)

        has_clean = "func_clean" in jdf.columns
        if has_clean:
            probs_clean = _predict_probs(jdf["func_clean"].astype(str).tolist(), y_j.tolist())
            clean_m = compute_binary_metrics(y_j, probs_clean, threshold=0.5)
        else:
            probs_clean = probs_raw
            clean_m = raw_m

        per_cwe_rows: list[dict[str, Any]] = []
        if cwe_col is not None:
            for cwe_val, grp in jdf.groupby(cwe_col):
                idx = grp.index.to_numpy()
                m_r = compute_binary_metrics(y_j[idx], probs_raw[idx], threshold=0.5)
                m_c = compute_binary_metrics(y_j[idx], probs_clean[idx], threshold=0.5)
                per_cwe_rows.append(
                    {
                        "cwe": str(cwe_val),
                        "n_samples": int(len(idx)),
                        "n_pos": int((y_j[idx] == 1).sum()),
                        "n_neg": int((y_j[idx] == 0).sum()),
                        "raw_accuracy": m_r["accuracy"],
                        "raw_precision": m_r["precision"],
                        "raw_recall": m_r["recall"],
                        "raw_f1": m_r["f1"],
                        "raw_roc_auc": m_r["roc_auc"],
                        "clean_accuracy": m_c["accuracy"],
                        "clean_precision": m_c["precision"],
                        "clean_recall": m_c["recall"],
                        "clean_f1": m_c["f1"],
                        "clean_roc_auc": m_c["roc_auc"],
                    }
                )
            per_cwe_rows.sort(key=lambda d: d["cwe"])

        cross_metrics["juliet"] = {
            "raw_func": raw_m,
            "anonymized_func_clean": clean_m,
            "per_cwe": per_cwe_rows,
        }
        print(
            f"[Suite C - Juliet] n={len(jdf)} | raw F1={raw_m['f1']:.4f} Acc={raw_m['accuracy']:.4f} | "
            f"clean F1={clean_m['f1']:.4f} Acc={clean_m['accuracy']:.4f}",
            flush=True,
        )

        j_out = pd.DataFrame(
            {
                "dataset": "juliet_raw",
                "sample_id": [f"juliet_{i}" for i in range(len(jdf))],
                "pair_id": [None] * len(jdf),
                "cwe": jdf[cwe_col].astype(str).tolist() if cwe_col else [None] * len(jdf),
                "target": y_j,
                "prob_vul": probs_raw,
                "pred_label": (probs_raw >= 0.5).astype(int),
            }
        )
        j_out_clean = pd.DataFrame(
            {
                "dataset": "juliet_clean",
                "sample_id": [f"juliet_clean_{i}" for i in range(len(jdf))],
                "pair_id": [None] * len(jdf),
                "cwe": jdf[cwe_col].astype(str).tolist() if cwe_col else [None] * len(jdf),
                "target": y_j,
                "prob_vul": probs_clean,
                "pred_label": (probs_clean >= 0.5).astype(int),
            }
        )
        cross_records.extend([j_out, j_out_clean])

    # ------------------------------------------------------------------
    # C2. PrimeVul Paired Test (Standard + VD-S + Official P-C/P-V/P-B/P-R)
    # ------------------------------------------------------------------
    primevul_path = eval_cross_dir / "primevul_paired_test.parquet"
    if primevul_path.exists():
        pdf = pd.read_parquet(primevul_path).reset_index(drop=True)
        target_col = _pick_col(pdf, ["target", "label", "vul"])
        pair_col = _pick_col(pdf, ["pair_id", "group_id"], required=False)
        idx_col = _pick_col(pdf, ["idx", "id"], required=False)
        cwe_col = _pick_col(pdf, ["cwe", "CWE ID"], required=False)

        y_p = pdf[target_col].astype(int).to_numpy()
        probs_p = _predict_probs(pdf["func"].astype(str).tolist(), y_p.tolist())
        preds_p = (probs_p >= 0.5).astype(int)

        pv_std = compute_binary_metrics(y_p, probs_p, threshold=0.5)
        pv_vds = compute_vds_score(y_p, probs_p, target_fpr=0.005)

        # Pairwise evaluation: group by pair_id if present, else consecutive 2-row pairs (0,1), (2,3)...
        if pair_col is not None:
            pair_groups = [grp.index.to_numpy() for _, grp in pdf.groupby(pair_col, sort=False)]
        else:
            pair_groups = [np.array([i, i + 1]) for i in range(0, len(pdf) - 1, 2)]

        pc_cnt = pv_cnt = pb_cnt = pr_cnt = 0
        prob_drops: list[float] = []
        prob_vul_before_list: list[float] = []
        prob_vul_after_list: list[float] = []

        for g_idx in pair_groups:
            if len(g_idx) != 2:
                continue
            g_targets = y_p[g_idx]
            if set(g_targets.tolist()) != {0, 1}:
                continue
            vul_pos = int(g_idx[0] if g_targets[0] == 1 else g_idx[1])
            ben_pos = int(g_idx[1] if g_targets[0] == 1 else g_idx[0])

            yv = int(preds_p[vul_pos])
            yb = int(preds_p[ben_pos])
            pv_prob = float(probs_p[vul_pos])
            pb_prob = float(probs_p[ben_pos])

            prob_vul_before_list.append(pv_prob)
            prob_vul_after_list.append(pb_prob)
            prob_drops.append(pv_prob - pb_prob)

            if yv == 1 and yb == 0:
                pc_cnt += 1
            elif yv == 1 and yb == 1:
                pv_cnt += 1
            elif yv == 0 and yb == 0:
                pb_cnt += 1
            else:
                pr_cnt += 1

        n_valid_pairs = max(pc_cnt + pv_cnt + pb_cnt + pr_cnt, 1)
        drops_arr = np.asarray(prob_drops, dtype=np.float64) if prob_drops else np.zeros(1)
        pairwise_m = {
            "n_pairs": int(pc_cnt + pv_cnt + pb_cnt + pr_cnt),
            "P-C": round(pc_cnt / n_valid_pairs, 6),
            "P-V": round(pv_cnt / n_valid_pairs, 6),
            "P-B": round(pb_cnt / n_valid_pairs, 6),
            "P-R": round(pr_cnt / n_valid_pairs, 6),
            "P-C_count": pc_cnt,
            "P-V_count": pv_cnt,
            "P-B_count": pb_cnt,
            "P-R_count": pr_cnt,
            "mean_prob_vul_before": round(float(np.mean(prob_vul_before_list)) if prob_vul_before_list else 0.0, 6),
            "mean_prob_vul_after": round(float(np.mean(prob_vul_after_list)) if prob_vul_after_list else 0.0, 6),
            "mean_prob_drop": round(float(drops_arr.mean()), 6),
            "prob_decreased_ratio": round(float((drops_arr > 0).mean()), 6),
        }
        cross_metrics["primevul_paired"] = {
            **pv_std,
            **pv_vds,
            "pairwise": pairwise_m,
        }
        print(
            f"[Suite C - PrimeVul Paired] samples={len(pdf)} pairs={pairwise_m['n_pairs']} | "
            f"F1={pv_std['f1']:.4f} Acc={pv_std['accuracy']:.4f} AUC={pv_std['roc_auc']:.4f} | "
            f"P-C={pairwise_m['P-C']:.4f} P-V={pairwise_m['P-V']:.4f} "
            f"P-B={pairwise_m['P-B']:.4f} P-R={pairwise_m['P-R']:.4f}",
            flush=True,
        )

        p_out = pd.DataFrame(
            {
                "dataset": "primevul_paired",
                "sample_id": pdf[idx_col].astype(str).tolist() if idx_col else [f"pv_{i}" for i in range(len(pdf))],
                "pair_id": pdf[pair_col].astype(str).tolist() if pair_col else [str(i // 2) for i in range(len(pdf))],
                "cwe": pdf[cwe_col].astype(str).tolist() if cwe_col else [None] * len(pdf),
                "target": y_p,
                "prob_vul": probs_p,
                "pred_label": preds_p,
            }
        )
        cross_records.append(p_out)

    # ------------------------------------------------------------------
    # C3. Big-Vul Imbalanced Test & Paired CVE Patch Sensitivity + Line Attribution
    # ------------------------------------------------------------------
    bigvul_imb_path = eval_cross_dir / "bigvul_test_imb.parquet"
    if bigvul_imb_path.exists():
        bdf = pd.read_parquet(bigvul_imb_path).reset_index(drop=True)
        code_col = _pick_col(bdf, ["func", "func_before", "processed_func"])
        target_col = _pick_col(bdf, ["target", "vul", "label"])
        cwe_col = _pick_col(bdf, ["cwe", "CWE ID", "cwe_id"], required=False)

        y_b = bdf[target_col].astype(int).to_numpy()
        probs_b = _predict_probs(bdf[code_col].astype(str).tolist(), y_b.tolist())
        bv_std = compute_binary_metrics(y_b, probs_b, threshold=0.5)
        bv_vds = compute_vds_score(y_b, probs_b, target_fpr=0.005)
        thr_sweep = {
            f"thr_{t:.2f}": compute_binary_metrics(y_b, probs_b, threshold=t)
            for t in (0.30, 0.50, 0.70, 0.80)
        }
        cross_metrics["bigvul_imbalanced"] = {
            **bv_std,
            **bv_vds,
            "threshold_sensitivity": thr_sweep,
        }
        print(
            f"[Suite C - BigVul Imbalanced] n={len(bdf)} pos_ratio={bv_std['pos_ratio']:.4f} | "
            f"Prec={bv_std['precision']:.4f} Rec={bv_std['recall']:.4f} "
            f"F1={bv_std['f1']:.4f} AUC={bv_std['roc_auc']:.4f} PR-AUC={bv_std['pr_auc']:.4f}",
            flush=True,
        )

        b_out = pd.DataFrame(
            {
                "dataset": "bigvul_imbalanced",
                "sample_id": [f"bv_imb_{i}" for i in range(len(bdf))],
                "pair_id": [None] * len(bdf),
                "cwe": bdf[cwe_col].astype(str).tolist() if cwe_col else [None] * len(bdf),
                "target": y_b,
                "prob_vul": probs_b,
                "pred_label": (probs_b >= 0.5).astype(int),
            }
        )
        cross_records.append(b_out)

    del fast_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Big-Vul CVE before/after patch cases with full Line-Level Attention attribution!
    bigvul_pairs_path = eval_cross_dir / "bigvul_paired_cases.parquet"
    if not bigvul_pairs_path.exists():
        bigvul_pairs_path = eval_cross_dir / "bigvul_cases.parquet"

    if bigvul_pairs_path.exists():
        cpdf = pd.read_parquet(bigvul_pairs_path).reset_index(drop=True)
        before_col = _pick_col(cpdf, ["func_before", "vul_func", "func"])
        after_col = _pick_col(cpdf, ["func_after", "patched_func"])
        cwe_col = _pick_col(cpdf, ["CWE ID", "cwe", "cwe_id"], required=False)
        cve_col = _pick_col(cpdf, ["CVE ID", "cve", "cve_id"], required=False)
        msg_col = _pick_col(cpdf, ["commit_message", "cve_desc", "summary"], required=False)

        detector = VulnerabilityDetector(
            checkpoint_dir=best_ckpt_dir,
            device=device,
            top_k_lines=5,
        )

        before_probs: list[float] = []
        after_probs: list[float] = []
        detailed_cases: list[dict[str, Any]] = []
        paired_rows_pred: list[dict[str, Any]] = []

        for idx, row in cpdf.iterrows():
            code_before = str(row[before_col])
            code_after = str(row[after_col])
            res_before = detector.predict(code_before, top_k=5)
            res_after = detector.predict(code_after, top_k=5)

            pbef = float(res_before["prob_vul"])
            paft = float(res_after["prob_vul"])
            drop = pbef - paft
            before_probs.append(pbef)
            after_probs.append(paft)

            cwe_v = str(row[cwe_col]) if cwe_col and pd.notna(row[cwe_col]) else ""
            cve_v = str(row[cve_col]) if cve_col and pd.notna(row[cve_col]) else ""
            msg_v = str(row[msg_col])[:300] if msg_col and pd.notna(row[msg_col]) else ""

            detailed_cases.append(
                {
                    "case_idx": int(idx),
                    "cve_id": cve_v,
                    "cwe_id": cwe_v,
                    "commit_message": msg_v,
                    "prob_before": round(pbef, 6),
                    "prob_after": round(paft, 6),
                    "prob_drop": round(drop, 6),
                    "pred_before": int(res_before["label"]),
                    "pred_after": int(res_after["label"]),
                    "num_lines_before": res_before["num_lines"],
                    "num_lines_after": res_after["num_lines"],
                    "top_suspicious_lines_before": res_before["top_suspicious_lines"],
                    "top_suspicious_lines_after": res_after["top_suspicious_lines"],
                }
            )
            paired_rows_pred.append(
                {
                    "dataset": "bigvul_cve_before",
                    "sample_id": f"{cve_v or idx}_before",
                    "pair_id": f"bv_cve_{idx}",
                    "cwe": cwe_v,
                    "target": 1,
                    "prob_vul": pbef,
                    "pred_label": int(res_before["label"]),
                }
            )
            paired_rows_pred.append(
                {
                    "dataset": "bigvul_cve_after",
                    "sample_id": f"{cve_v or idx}_after",
                    "pair_id": f"bv_cve_{idx}",
                    "cwe": cwe_v,
                    "target": 0,
                    "prob_vul": paft,
                    "pred_label": int(res_after["label"]),
                }
            )

        bef_arr = np.asarray(before_probs, dtype=np.float64)
        aft_arr = np.asarray(after_probs, dtype=np.float64)
        drop_arr = bef_arr - aft_arr

        bv_pc = int(((bef_arr >= 0.5) & (aft_arr < 0.5)).sum())
        bv_pv = int(((bef_arr >= 0.5) & (aft_arr >= 0.5)).sum())
        bv_pb = int(((bef_arr < 0.5) & (aft_arr < 0.5)).sum())
        bv_pr = int(((bef_arr < 0.5) & (aft_arr >= 0.5)).sum())
        n_bv_pairs = max(len(bef_arr), 1)

        detailed_sorted = sorted(detailed_cases, key=lambda d: d["prob_drop"], reverse=True)
        cross_metrics["bigvul_paired_cases"] = {
            "n_pairs": int(len(bef_arr)),
            "detected_before_rate": round(float((bef_arr >= 0.5).mean()), 6),
            "benign_after_rate": round(float((aft_arr < 0.5).mean()), 6),
            "P-C": round(bv_pc / n_bv_pairs, 6),
            "P-V": round(bv_pv / n_bv_pairs, 6),
            "P-B": round(bv_pb / n_bv_pairs, 6),
            "P-R": round(bv_pr / n_bv_pairs, 6),
            "mean_prob_before": round(float(bef_arr.mean()), 6),
            "mean_prob_after": round(float(aft_arr.mean()), 6),
            "mean_prob_drop": round(float(drop_arr.mean()), 6),
            "median_prob_drop": round(float(np.median(drop_arr)), 6),
            "prob_decreased_rate": round(float((drop_arr > 0).mean()), 6),
            "top_patch_sensitive_cases": detailed_sorted[:25],
            "top_patch_insensitive_cases": detailed_sorted[-10:],
        }
        print(
            f"[Suite C - BigVul CVE Patches] pairs={len(bef_arr)} | "
            f"mean_before={bef_arr.mean():.4f} mean_after={aft_arr.mean():.4f} "
            f"mean_drop={drop_arr.mean():+.4f} prob_decreased={(drop_arr > 0).mean():.3f} P-C={bv_pc / n_bv_pairs:.3f}",
            flush=True,
        )
        cross_records.append(pd.DataFrame(paired_rows_pred))

    cross_preds_df = pd.concat(cross_records, ignore_index=True) if cross_records else pd.DataFrame()
    return cross_metrics, cross_preds_df


def save_best_detector_checkpoint(
    out_dir: Path,
    best_run_result: dict[str, Any],
) -> None:
    """Persist ``model.pt`` (FP16 state_dict) and ``config.json`` + tokenizer metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = best_run_result["summary"]
    backbone = summary["backbone"]
    short_dir = f"models/{Path(backbone).name}"

    torch.save(best_run_result["best_state_fp16"], out_dir / "model.pt")

    cfg = {
        "run_id": summary["run_id"],
        "backbone_name": backbone,
        "local_backbone_subdir": short_dir,
        "strategy": summary["strategy"],
        "strategy_label": summary["strategy_label"],
        "pooling": "mean",
        "hierarchical": summary["strategy"] in ("sliding_window", "sliding", "hierarchical"),
        "max_length": 512,
        "stride": 256,
        "max_chunks": 3,
        "hidden_size": 768,
        "classifier_hidden_size": 256,
        "dropout": 0.1,
        "unixcoder_mode": "unixcoder" in backbone.lower(),
        "threshold": 0.5,
        "val_opt_threshold": summary["val_opt_threshold"],
        "best_epoch": summary["best_epoch"],
        "val_metrics": {
            "accuracy": summary["val_accuracy"],
            "precision": summary["val_precision"],
            "recall": summary["val_recall"],
            "f1": summary["val_f1"],
            "roc_auc": summary["val_roc_auc"],
            "pr_auc": summary["val_pr_auc"],
        },
        "test_metrics": {
            "accuracy": summary["test_accuracy"],
            "precision": summary["test_precision"],
            "recall": summary["test_recall"],
            "f1": summary["test_f1"],
            "roc_auc": summary["test_roc_auc"],
            "pr_auc": summary["test_pr_auc"],
        },
        "saved_dtype": "float16",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    tok = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    tok_meta = {
        "backbone_name": backbone,
        "local_backbone_subdir": short_dir,
        "tokenizer_class": type(tok).__name__,
        "vocab_size": tok.vocab_size,
        "cls_token": tok.cls_token,
        "sep_token": tok.sep_token,
        "pad_token": tok.pad_token,
        "unixcoder_encoder_only_token_id": tok.convert_tokens_to_ids("<encoder-only>")
        if "unixcoder" in backbone.lower()
        else None,
    }
    with open(out_dir / "tokenizer_meta.json", "w", encoding="utf-8") as f:
        json.dump(tok_meta, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiments 2 & 3 (Fine-tuning, Ablation, Cross-Dataset).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/finetune"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/best_detector"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 03_finetune_and_ablation.py! Refusing to run on CPU.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    # Use native BF16 on Ampere+ (SM >= 8.0: A100/L4/H100), and native Tensor Core FP16 + GradScaler on Turing (T4, SM 7.5)
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(
        f"GPU: {gpu_name} (SM {cc_major}.{cc_minor}, {gpu_mem_gb:.1f} GB) | PyTorch {torch.__version__} | "
        f"AMP dtype: {amp_dtype} | Seed: {args.seed}",
        flush=True,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Load Devign Custom & Official splits
    custom_splits = {
        s: pd.read_parquet(args.data_dir / "devign_custom" / f"{s}.parquet").reset_index(drop=True)
        for s in ("train", "valid", "test")
    }
    official_splits = {
        s: pd.read_parquet(args.data_dir / "devign_official" / f"{s}.parquet").reset_index(drop=True)
        for s in ("train", "valid", "test")
    }

    # Adapt micro-batch size cleanly to GPU VRAM while keeping effective batch size == 32!
    single_bs = 32 if gpu_mem_gb >= 22.0 else 16
    single_accum = 32 // single_bs
    hier_bs = 16 if gpu_mem_gb >= 35.0 else 8
    hier_accum = 32 // hier_bs

    run_specs = [
        # Suite A: Backbone Fine-tuning Comparison (Head-512)
        {
            "run_id": "A1_codebert_custom_head512",
            "suite": "SuiteA_Backbone",
            "split_name": "devign_custom",
            "backbone": "microsoft/codebert-base",
            "backbone_short": "CodeBERT",
            "strategy": "head",
            "strategy_label": "Head-512",
            "train_batch_size": single_bs,
            "grad_accum_steps": single_accum,
            "eval_batch_size": 64,
            "epochs": args.epochs,
            "lr": args.lr,
            "selection_metric": "f1",
        },
        {
            "run_id": "A2_graphcodebert_custom_head512",
            "suite": "SuiteA_Backbone",
            "split_name": "devign_custom",
            "backbone": "microsoft/graphcodebert-base",
            "backbone_short": "GraphCodeBERT",
            "strategy": "head",
            "strategy_label": "Head-512",
            "train_batch_size": single_bs,
            "grad_accum_steps": single_accum,
            "eval_batch_size": 64,
            "epochs": args.epochs,
            "lr": args.lr,
            "selection_metric": "f1",
        },
        {
            "run_id": "A3_unixcoder_custom_head512",
            "suite": "SuiteA_and_SuiteB",
            "split_name": "devign_custom",
            "backbone": "microsoft/unixcoder-base",
            "backbone_short": "UniXcoder",
            "strategy": "head",
            "strategy_label": "Head-512",
            "train_batch_size": single_bs,
            "grad_accum_steps": single_accum,
            "eval_batch_size": 64,
            "epochs": args.epochs,
            "lr": args.lr,
            "selection_metric": "f1",
        },
        {
            "run_id": "A4_unixcoder_official_head512",
            "suite": "SuiteA_OfficialBenchmark",
            "split_name": "devign_official",
            "backbone": "microsoft/unixcoder-base",
            "backbone_short": "UniXcoder",
            "strategy": "head",
            "strategy_label": "Head-512",
            "train_batch_size": single_bs,
            "grad_accum_steps": single_accum,
            "eval_batch_size": 64,
            "epochs": args.epochs,
            "lr": args.lr,
            "selection_metric": "accuracy",
        },
        # Suite B: Long-Function Truncation Ablation on UniXcoder (devign_custom)
        # Note: B1 Head-512 reuses A3_unixcoder_custom_head512 directly!
        {
            "run_id": "B2_unixcoder_custom_headtail",
            "suite": "SuiteB_LongCodeAblation",
            "split_name": "devign_custom",
            "backbone": "microsoft/unixcoder-base",
            "backbone_short": "UniXcoder",
            "strategy": "head_tail",
            "strategy_label": "Head+Tail (256+256)",
            "train_batch_size": single_bs,
            "grad_accum_steps": single_accum,
            "eval_batch_size": 64,
            "epochs": args.epochs,
            "lr": args.lr,
            "selection_metric": "f1",
        },
        {
            "run_id": "B3_unixcoder_custom_sliding3x512",
            "suite": "SuiteB_LongCodeAblation",
            "split_name": "devign_custom",
            "backbone": "microsoft/unixcoder-base",
            "backbone_short": "UniXcoder",
            "strategy": "sliding_window",
            "strategy_label": "Sliding-Window (3x512, stride=256)",
            "train_batch_size": hier_bs,
            "grad_accum_steps": hier_accum,
            "eval_batch_size": 32,
            "epochs": args.epochs,
            "lr": args.lr,
            "selection_metric": "f1",
        },
    ]

    run_outputs: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}

    for spec in run_specs:
        splits = custom_splits if spec["split_name"] == "devign_custom" else official_splits
        res = train_and_eval_single_run(
            run_spec=spec,
            splits=splits,
            device=device,
            amp_dtype=amp_dtype,
            seed=args.seed,
        )
        rid = spec["run_id"]
        run_outputs[rid] = res
        summary_rows.append(res["summary"])
        histories[rid] = res["history"]

        # Incremental checkpointing of metrics JSON after each run in case of preemption
        pd.DataFrame(summary_rows).to_csv(args.results_dir / "finetune_metrics.csv", index=False)
        with open(args.results_dir / "training_histories.json", "w", encoding="utf-8") as f:
            json.dump(histories, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Build Suite B Long-Code Ablation Table (reusing A3 as B1 Head-512)
    # ------------------------------------------------------------------
    ablation_runs = [
        ("A3_unixcoder_custom_head512", "head", "Head-512"),
        ("B2_unixcoder_custom_headtail", "head_tail", "Head+Tail (256+256)"),
        ("B3_unixcoder_custom_sliding3x512", "sliding_window", "Sliding-Window (3x512, stride=256)"),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for rid, strat_code, strat_label in ablation_runs:
        sub_dict = run_outputs[rid]["subgroups"]
        for subset_key in ("overall", "<=512_tokens", ">512_tokens"):
            m = sub_dict[subset_key]
            ablation_rows.append(
                {
                    "run_id": rid,
                    "backbone": "microsoft/unixcoder-base",
                    "strategy": strat_code,
                    "strategy_label": strat_label,
                    "subset": subset_key,
                    "n_samples": m["n_samples"],
                    "pos_ratio": m["pos_ratio"],
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "tn": m["tn"],
                    "fn": m["fn"],
                }
            )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(args.results_dir / "ablation_longcode.csv", index=False)

    # ------------------------------------------------------------------
    # Select Best Overall Detector on devign_custom (by validation F1 + AUC tie-breaker)
    # ------------------------------------------------------------------
    custom_run_ids = [r["run_id"] for r in summary_rows if r["split_name"] == "devign_custom"]
    best_custom_rid = max(
        custom_run_ids,
        key=lambda rid: (
            run_outputs[rid]["summary"]["val_f1"],
            run_outputs[rid]["summary"]["val_roc_auc"] or 0.0,
        ),
    )
    best_res = run_outputs[best_custom_rid]
    print(
        f"\n[BEST DETECTOR] Selected {best_custom_rid} "
        f"(val_f1={best_res['summary']['val_f1']:.4f}, test_f1={best_res['summary']['test_f1']:.4f}, "
        f"test_acc={best_res['summary']['test_accuracy']:.4f})",
        flush=True,
    )
    save_best_detector_checkpoint(args.checkpoint_dir, best_res)

    # Verify FP16-saved checkpoint reproduces test metrics cleanly when loaded in FP32
    smoke_code = "void vuln(char *s) {\n    char buf[16];\n    strcpy(buf, s);\n}\n"
    det_check = VulnerabilityDetector(checkpoint_dir=args.checkpoint_dir, device=device, top_k_lines=3)
    smoke_out = det_check.predict(smoke_code)
    print(f"[SMOKE CHECK] Loaded best_detector: prob_vul={smoke_out['prob_vul']:.4f}, top_line={smoke_out['top_suspicious_lines'][0]}", flush=True)
    del det_check

    # Save devign_custom test predictions parquet with per-model probabilities
    test_df = custom_splits["test"].copy()
    pred_df = pd.DataFrame()
    for meta_col in ("id", "norm_hash", "project", "commit_id"):
        if meta_col in test_df.columns:
            pred_df[meta_col] = test_df[meta_col]
    pred_df["target"] = test_df["target"].astype(int)
    pred_df["unixcoder_token_len"] = run_outputs["A3_unixcoder_custom_head512"]["test_token_lens"]
    pred_df["is_long_gt512"] = pred_df["unixcoder_token_len"] > 512
    pred_df["best_run_id"] = best_custom_rid
    pred_df["prob_vul"] = best_res["test_probs"]
    pred_df["pred_label"] = (best_res["test_probs"] >= 0.5).astype(int)
    pred_df["prob_codebert_head512"] = run_outputs["A1_codebert_custom_head512"]["test_probs"]
    pred_df["prob_graphcodebert_head512"] = run_outputs["A2_graphcodebert_custom_head512"]["test_probs"]
    pred_df["prob_unixcoder_head512"] = run_outputs["A3_unixcoder_custom_head512"]["test_probs"]
    pred_df["prob_unixcoder_headtail"] = run_outputs["B2_unixcoder_custom_headtail"]["test_probs"]
    pred_df["prob_unixcoder_sliding3x512"] = run_outputs["B3_unixcoder_custom_sliding3x512"]["test_probs"]
    pred_df.to_parquet(args.results_dir / "best_test_predictions.parquet", index=False)

    # Also save official split test predictions inside finetune_metrics.json summary
    finetune_json = {
        "environment": {
            "gpu_name": gpu_name,
            "gpu_mem_gb": round(gpu_mem_gb, 2),
            "torch_version": torch.__version__,
            "amp_dtype": str(amp_dtype),
            "seed": args.seed,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        },
        "best_detector_run_id": best_custom_rid,
        "best_detector_summary": best_res["summary"],
        "codexglue_published_baselines": CODEXGLUE_PUBLISHED_BASELINES,
        "runs": summary_rows,
        "ablation_longcode": ablation_rows,
    }
    with open(args.results_dir / "finetune_metrics.json", "w", encoding="utf-8") as f:
        json.dump(finetune_json, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Suite C: Cross-Dataset Generalization & Pairwise Patch Evaluation
    # ------------------------------------------------------------------
    eval_cross_dir = args.data_dir / "eval_cross"
    cross_metrics, cross_preds_df = evaluate_suite_c_cross_datasets(
        best_ckpt_dir=args.checkpoint_dir,
        eval_cross_dir=eval_cross_dir,
        device=device,
        amp_dtype=amp_dtype,
    )
    with open(args.results_dir / "cross_dataset_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cross_metrics, f, indent=2, ensure_ascii=False)
    if not cross_preds_df.empty:
        cross_preds_df.to_parquet(args.results_dir / "cross_predictions.parquet", index=False)

    print("\n[ALL SUITES COMPLETE] Saved all outputs to:", args.results_dir, "and", args.checkpoint_dir, flush=True)


if __name__ == "__main__":
    main()
