#!/usr/bin/env python3
"""Experiment 1 Runner: Frozen Pre-trained Code LM Features + Lightweight Classifiers.

Intended to run remotely on a Google Colab GPU VM (never run GPU workloads locally!).

Workflow executed by this script:
1. Loads both ``devign_custom`` (deduplicated 8:1:1 split) and ``devign_official`` (CodeXGLUE split).
2. Deduplicates unique function strings across splits so each pre-trained encoder
   (CodeBERT, GraphCodeBERT, UniXcoder) computes forward passes without redundant work,
   then scatters exact representations back to each split.
3. Extracts:
   - ``cls`` (``last_hidden_state[:, 0, :]``, avoiding GraphCodeBERT's uninitialized pooler)
   - ``mean`` (masked mean pooling over ``last_hidden_state``)
   - ``seq16`` (16 adaptive-pooled ordered code segments per function)
   - On ``unixcoder``: ``chunk3_mean_max`` & ``chunk3_seq32`` (up to 3x512 tokens, stride 256)
4. Trains & evaluates lightweight classifiers (seed=42, early stopping on validation F1):
   - ``LogisticRegression`` (L2 probe with train-fitted StandardScaler)
   - ``MLP`` (``input_dim -> 256 -> 2``, LayerNorm + GELU + Dropout(0.3), AdamW lr=1e-3, cosine LR)
   - ``GatedResMLP`` (GEGLU residual MLP on vector representations)
   - ``BiGRU_Attn`` (1D-Conv + BiGRU + Gated Attention Pooling over segment tokens)
5. Evaluates the best frozen ``UniXcoder + MLP`` model (plus chunked MLP comparison) on
   ``eval_cross/`` (Juliet raw & clean + per-CWE, PrimeVul paired with P-C/P-V/P-B/P-R,
   Big-Vul imbalanced test, and Big-Vul before/after CVE patch cases).
6. Writes all deliverables to ``results/frozen/`` and ``checkpoints/frozen_best/``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vuldetect.frozen_models import (  # noqa: E402
    ENCODER_REGISTRY,
    ClassifierRunResult,
    FrozenBiGRUAttnClassifier,
    FrozenFeatureExtractor,
    FrozenGatedResMLP,
    FrozenMLPClassifier,
    _predict_neural_probs,
    compute_binary_metrics,
    compute_curve_points,
    compute_pairwise_metrics,
    resolve_amp_dtype,
    save_frozen_mlp_checkpoint,
    set_global_seed,
    train_logistic_probe,
    train_neural_classifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 1: Frozen Code LM + Lightweight Classifiers")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Path to unpacked data/processed directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "frozen",
        help="Output directory for frozen experiment metrics, curves, and predictions.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "frozen_best",
        help="Output directory for best frozen MLP checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Encoder extraction batch size.")
    parser.add_argument("--clf-batch-size", type=int, default=256, help="Classifier training batch size.")
    parser.add_argument("--max-epochs", type=int, default=40, help="Max epochs for neural heads.")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience on validation F1.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running on CPU (for tiny synthetic smoke tests only).",
    )
    return parser.parse_args()


def get_hardware_metadata(device: torch.device) -> dict[str, Any]:
    gpu_name = "CPU"
    vram_gb = 0.0
    nvidia_smi_summary = ""
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        vram_gb = round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
        try:
            nvidia_smi_summary = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except Exception:
            nvidia_smi_summary = gpu_name
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "nvidia_smi": nvidia_smi_summary,
        "amp_dtype": str(resolve_amp_dtype(device)),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": sys.version.split()[0],
    }


def load_devign_splits(data_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """Load both devign_custom and devign_official {train, valid, test} parquet splits."""
    splits_data: dict[str, dict[str, pd.DataFrame]] = {}
    for split_group in ("devign_custom", "devign_official"):
        group_dir = data_dir / split_group
        if not group_dir.exists():
            raise FileNotFoundError(f"Missing split directory: {group_dir}")
        valid_path = group_dir / "valid.parquet"
        if not valid_path.exists() and (group_dir / "validation.parquet").exists():
            valid_path = group_dir / "validation.parquet"
        splits_data[split_group] = {
            "train": pd.read_parquet(group_dir / "train.parquet").reset_index(drop=True),
            "valid": pd.read_parquet(valid_path).reset_index(drop=True),
            "test": pd.read_parquet(group_dir / "test.parquet").reset_index(drop=True),
        }
    return splits_data


def build_unique_code_Catalog(
    splits_data: dict[str, dict[str, pd.DataFrame]],
) -> tuple[list[str], dict[tuple[str, str], np.ndarray]]:
    """Map every (split_group, part) dataframe to indices into a deduplicated code list."""
    code_to_idx: dict[str, int] = {}
    unique_codes: list[str] = []
    index_map: dict[tuple[str, str], np.ndarray] = {}

    for split_group, parts in splits_data.items():
        for part_name, df in parts.items():
            idxs = np.empty(len(df), dtype=np.int32)
            funcs = df["func"].tolist()
            for row_i, code in enumerate(funcs):
                c_str = code if isinstance(code, str) else ""
                existing = code_to_idx.get(c_str)
                if existing is None:
                    existing = len(unique_codes)
                    code_to_idx[c_str] = existing
                    unique_codes.append(c_str)
                idxs[row_i] = existing
            index_map[(split_group, part_name)] = idxs
    return unique_codes, index_map


def compute_length_subgroup_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    token_lengths: np.ndarray,
    cutoff: int = 512,
) -> dict[str, Any]:
    """Compute subgroup test metrics for functions <= 512 tokens vs > 512 tokens."""
    short_mask = token_lengths <= cutoff
    long_mask = token_lengths > cutoff
    out: dict[str, Any] = {
        "cutoff": cutoff,
        "le_512_count": int(short_mask.sum()),
        "gt_512_count": int(long_mask.sum()),
    }
    if short_mask.sum() > 0:
        out["le_512"] = compute_binary_metrics(y_true[short_mask], y_prob[short_mask])
    if long_mask.sum() > 0:
        out["gt_512"] = compute_binary_metrics(y_true[long_mask], y_prob[long_mask])
    return out


def format_metric_row(
    *,
    split_group: str,
    encoder_key: str,
    encoder_hf_id: str,
    pooling: str,
    classifier_name: str,
    feature_dim: str,
    is_primary_matrix: bool,
    run_res: ClassifierRunResult,
    encoder_sps: float,
) -> dict[str, Any]:
    clf_sps = run_res.classifier_samples_per_sec
    e2e_sps = 1.0 / ((1.0 / max(encoder_sps, 1e-6)) + (1.0 / max(clf_sps, 1e-6)))
    exp_id = f"{split_group}__{encoder_key}__{pooling}__{classifier_name}"
    vm = run_res.val_metrics
    tm = run_res.test_metrics
    return {
        "exp_id": exp_id,
        "split": split_group,
        "encoder": encoder_key,
        "encoder_hf_id": encoder_hf_id,
        "pooling": pooling,
        "classifier": classifier_name,
        "feature_dim": feature_dim,
        "is_primary_matrix": is_primary_matrix,
        "num_params": run_res.num_params,
        "best_epoch": run_res.best_epoch,
        "val_accuracy": round(vm["accuracy"], 6),
        "val_precision": round(vm["precision"], 6),
        "val_recall": round(vm["recall"], 6),
        "val_f1": round(vm["f1"], 6),
        "val_roc_auc": round(vm["roc_auc"], 6),
        "val_pr_auc": round(vm["pr_auc"], 6),
        "test_accuracy": round(tm["accuracy"], 6),
        "test_precision": round(tm["precision"], 6),
        "test_recall": round(tm["recall"], 6),
        "test_f1": round(tm["f1"], 6),
        "test_roc_auc": round(tm["roc_auc"], 6),
        "test_pr_auc": round(tm["pr_auc"], 6),
        "tp": tm["tp"],
        "fp": tm["fp"],
        "tn": tm["tn"],
        "fn": tm["fn"],
        "train_time_sec": round(run_res.train_time_sec, 4),
        "encoder_samples_per_sec": round(encoder_sps, 2),
        "classifier_samples_per_sec": round(clf_sps, 2),
        "end_to_end_samples_per_sec": round(e2e_sps, 2),
    }


def evaluate_cross_datasets(
    extractor: FrozenFeatureExtractor,
    mlp_model: FrozenMLPClassifier,
    pooling_mode: str,
    eval_cross_dir: Path,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate frozen UniXcoder + MLP on Juliet, PrimeVul paired, and Big-Vul imbalanced sets."""
    results: dict[str, Any] = {"pooling": pooling_mode}
    if not eval_cross_dir.exists():
        print(f"[WARN] eval_cross directory not found at {eval_cross_dir}; skipping cross-dataset eval.")
        return results

    def _encode_and_score(codes: list[str]) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if pooling_mode == "chunk3_mean_max":
            ext = extractor.extract_sliding_chunks(codes, max_chunks=3, stride=256, batch_size=batch_size)
            feats = ext["chunk3_mean_max"]
        else:
            ext = extractor.extract_single_window(codes, batch_size=batch_size, extract_segments=False)
            feats = ext[pooling_mode]
        probs, _ = _predict_neural_probs(mlp_model, feats, device=device, batch_size=512)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        return probs, float(len(codes) / elapsed)

    # 1. Juliet C/C++ 1.3 (both raw `func` and anonymized `func_clean` + per-CWE breakdown)
    juliet_path = eval_cross_dir / "juliet_samples.parquet"
    if juliet_path.exists():
        j_df = pd.read_parquet(juliet_path).reset_index(drop=True)
        y_j = j_df["target"].to_numpy(dtype=np.int64)
        cwe_col = "cwe" if "cwe" in j_df.columns else ("CWE ID" if "CWE ID" in j_df.columns else None)

        for variant_key, col_name in (("juliet_raw", "func"), ("juliet_clean", "func_clean")):
            if col_name not in j_df.columns:
                continue
            probs_j, sps_j = _encode_and_score(j_df[col_name].astype(str).tolist())
            overall_j = compute_binary_metrics(y_j, probs_j)
            overall_j["num_samples"] = int(len(j_df))
            overall_j["samples_per_sec"] = round(sps_j, 2)

            per_cwe: list[dict[str, Any]] = []
            if cwe_col is not None:
                for cwe_val, grp in j_df.groupby(cwe_col):
                    idx = grp.index.to_numpy()
                    m_cwe = compute_binary_metrics(y_j[idx], probs_j[idx])
                    per_cwe.append(
                        {
                            "cwe": str(cwe_val),
                            "count": int(len(idx)),
                            "accuracy": round(m_cwe["accuracy"], 6),
                            "precision": round(m_cwe["precision"], 6),
                            "recall": round(m_cwe["recall"], 6),
                            "f1": round(m_cwe["f1"], 6),
                        }
                    )
                per_cwe.sort(key=lambda d: d["cwe"])
            overall_j["per_cwe"] = per_cwe
            results[variant_key] = overall_j
            print(
                f"  [Cross] {variant_key}: Acc={overall_j['accuracy']:.4f}, "
                f"F1={overall_j['f1']:.4f}, ROC-AUC={overall_j['roc_auc']:.4f}"
            )

    # 2. PrimeVul Paired Test Set (sample metrics + official P-C / P-V / P-B / P-R pairwise metrics)
    primevul_path = eval_cross_dir / "primevul_paired_test.parquet"
    if primevul_path.exists():
        pv_df = pd.read_parquet(primevul_path).reset_index(drop=True)
        y_pv = pv_df["target"].to_numpy(dtype=np.int64)
        probs_pv, sps_pv = _encode_and_score(pv_df["func"].astype(str).tolist())
        preds_pv = (probs_pv >= 0.5).astype(np.int64)

        pv_metrics = compute_binary_metrics(y_pv, probs_pv)
        pv_metrics["num_samples"] = int(len(pv_df))
        pv_metrics["pos_ratio"] = round(float(y_pv.mean()), 6)
        pv_metrics["samples_per_sec"] = round(sps_pv, 2)

        pair_col = None
        for candidate in ("pair_id", "commit_id", "cve"):
            if candidate in pv_df.columns:
                pair_col = candidate
                break
        if pair_col is not None:
            pv_metrics["pairwise"] = compute_pairwise_metrics(pv_df[pair_col].tolist(), y_pv, preds_pv)
        else:
            # Fallback: consecutive (0,1) rows if structured sequentially in pairs
            sequential_pair_ids = [i // 2 for i in range(len(pv_df))]
            pv_metrics["pairwise"] = compute_pairwise_metrics(sequential_pair_ids, y_pv, preds_pv)
        results["primevul_paired_test"] = pv_metrics
        pw = pv_metrics["pairwise"]
        print(
            f"  [Cross] primevul_paired_test: Acc={pv_metrics['accuracy']:.4f}, F1={pv_metrics['f1']:.4f}, "
            f"ROC-AUC={pv_metrics['roc_auc']:.4f} | P-C={pw['P-C']:.4f}, P-V={pw['P-V']:.4f}, "
            f"P-B={pw['P-B']:.4f}, P-R={pw['P-R']:.4f} ({pw['num_pairs']} pairs)"
        )

    # 3. Big-Vul Imbalanced Test Subset (~3.1% positive ratio)
    bigvul_imb_path = eval_cross_dir / "bigvul_test_imb.parquet"
    if bigvul_imb_path.exists():
        bv_df = pd.read_parquet(bigvul_imb_path).reset_index(drop=True)
        code_col = "func" if "func" in bv_df.columns else "func_before"
        label_col = "target" if "target" in bv_df.columns else "vul"
        y_bv = bv_df[label_col].to_numpy(dtype=np.int64)
        probs_bv, sps_bv = _encode_and_score(bv_df[code_col].astype(str).tolist())
        bv_metrics = compute_binary_metrics(y_bv, probs_bv)
        bv_metrics["num_samples"] = int(len(bv_df))
        bv_metrics["pos_ratio"] = round(float(y_bv.mean()), 6)
        bv_metrics["samples_per_sec"] = round(sps_bv, 2)
        results["bigvul_test_imb"] = bv_metrics
        print(
            f"  [Cross] bigvul_test_imb: Acc={bv_metrics['accuracy']:.4f}, Prec={bv_metrics['precision']:.4f}, "
            f"Rec={bv_metrics['recall']:.4f}, F1={bv_metrics['f1']:.4f}, ROC-AUC={bv_metrics['roc_auc']:.4f}, "
            f"PR-AUC={bv_metrics['pr_auc']:.4f}"
        )

    # 4. Big-Vul Paired Before/After Patch Sensitivity Cases (if available)
    bigvul_cases_path = eval_cross_dir / "bigvul_paired_cases.parquet"
    if bigvul_cases_path.exists():
        bvc_df = pd.read_parquet(bigvul_cases_path).reset_index(drop=True)
        if "func_before" in bvc_df.columns and "func_after" in bvc_df.columns and len(bvc_df) > 0:
            probs_before, _ = _encode_and_score(bvc_df["func_before"].astype(str).tolist())
            probs_after, _ = _encode_and_score(bvc_df["func_after"].astype(str).tolist())
            diff = probs_before - probs_after
            pred_b = (probs_before >= 0.5).astype(np.int64)
            pred_a = (probs_after >= 0.5).astype(np.int64)
            pair_ids_bv = list(range(len(bvc_df)))
            results["bigvul_paired_cases"] = {
                "num_cases": int(len(bvc_df)),
                "mean_prob_before": round(float(probs_before.mean()), 6),
                "mean_prob_after": round(float(probs_after.mean()), 6),
                "mean_prob_drop": round(float(diff.mean()), 6),
                "pct_prob_decreased": round(float((diff > 0).mean()), 6),
                "detected_before_rate": round(float(pred_b.mean()), 6),
                "false_alarm_after_rate": round(float(pred_a.mean()), 6),
                "pairwise": compute_pairwise_metrics(
                    pair_ids_bv + pair_ids_bv,
                    np.concatenate([np.ones(len(bvc_df), dtype=np.int64), np.zeros(len(bvc_df), dtype=np.int64)]),
                    np.concatenate([pred_b, pred_a]),
                ),
            }
            print(
                f"  [Cross] bigvul_paired_cases ({len(bvc_df)} CVE patches): "
                f"prob_before={probs_before.mean():.4f} -> prob_after={probs_after.mean():.4f} "
                f"(P-C={results['bigvul_paired_cases']['pairwise']['P-C']:.4f})"
            )

    return results


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        raise RuntimeError(
            "CUDA GPU is required for Experiment 1! Refusing to run on local CPU without --allow-cpu."
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    hw_meta = get_hardware_metadata(device)
    print("=" * 80)
    print(f"[Experiment 1] Frozen Pre-trained Code LM + Lightweight Neural Classifiers")
    print(f"Device: {hw_meta['gpu_name']} ({hw_meta['gpu_vram_gb']} GB) | AMP: {hw_meta['amp_dtype']}")
    print(f"PyTorch: {hw_meta['torch_version']} | Transformers: {hw_meta['transformers_version']}")
    print("=" * 80)

    splits_data = load_devign_splits(args.data_dir)
    for sg, parts in splits_data.items():
        print(
            f"[Data] {sg}: train={len(parts['train'])} ({parts['train']['target'].mean():.3f} pos), "
            f"valid={len(parts['valid'])} ({parts['valid']['target'].mean():.3f} pos), "
            f"test={len(parts['test'])} ({parts['test']['target'].mean():.3f} pos)"
        )

    unique_codes, index_map = build_unique_code_Catalog(splits_data)
    print(f"[Data] Deduplicated catalog across both splits: {len(unique_codes)} unique C/C++ functions.")

    all_rows: list[dict[str, Any]] = []
    all_json_runs: list[dict[str, Any]] = []
    curves_payload: dict[str, Any] = {"training_histories": {}, "roc_pr_curves": {}}
    extraction_stats: dict[str, Any] = {}

    # Prepare prediction collector per split_group
    pred_frames: dict[str, pd.DataFrame] = {}
    for sg in ("devign_custom", "devign_official"):
        tdf = splits_data[sg]["test"]
        base_cols: dict[str, Any] = {
            "split": sg,
            "sample_idx": np.arange(len(tdf), dtype=np.int32),
            "target": tdf["target"].to_numpy(dtype=np.int64),
        }
        for opt_col in ("id", "project", "commit_id", "norm_hash"):
            if opt_col in tdf.columns:
                base_cols[opt_col] = tdf[opt_col].to_numpy()
        pred_frames[sg] = pd.DataFrame(base_cols)

    best_unixcoder_mlp_info: dict[str, Any] | None = None
    cross_eval_results: dict[str, Any] = {}
    cross_eval_chunk3_results: dict[str, Any] = {}

    for encoder_key, hf_id in ENCODER_REGISTRY.items():
        print("\n" + "-" * 80)
        print(f"[Encoder] Loading frozen {encoder_key} ({hf_id}) ...")
        t_enc_load = time.perf_counter()
        extractor = FrozenFeatureExtractor(
            model_name_or_path=hf_id,
            device=device,
            max_length=512,
            num_segments=16,
        )
        load_sec = time.perf_counter() - t_enc_load

        print(f"[Encoder] Extracting single-window (max_length=512) cls, mean, seq16 on {len(unique_codes)} functions...")
        ext_single = extractor.extract_single_window(
            unique_codes,
            batch_size=args.batch_size,
            extract_segments=True,
        )
        enc_sps = ext_single["samples_per_sec"]
        extraction_stats[encoder_key] = {
            "hf_id": hf_id,
            "load_time_sec": round(load_sec, 3),
            "num_unique_functions": len(unique_codes),
            "total_elapsed_sec": round(ext_single["total_elapsed_sec"], 3),
            "gpu_elapsed_sec": round(ext_single["gpu_elapsed_sec"], 3),
            "samples_per_sec": round(enc_sps, 2),
            "gpu_forward_samples_per_sec": round(ext_single["gpu_forward_samples_per_sec"], 2),
            "gt_512_ratio_unique": round(float((ext_single["token_lengths"] > 512).mean()), 6),
        }
        print(
            f"[Encoder] {encoder_key} extracted in {ext_single['total_elapsed_sec']:.2f}s "
            f"({enc_sps:.1f} samples/s | GPU forward {ext_single['gpu_forward_samples_per_sec']:.1f} samples/s)"
        )

        ext_chunk: dict[str, Any] | None = None
        if encoder_key == "unixcoder":
            print(f"[Encoder] Extracting multi-chunk (3x512, stride=256) representations on unixcoder...")
            ext_chunk = extractor.extract_sliding_chunks(
                unique_codes,
                max_chunks=3,
                stride=256,
                batch_size=args.batch_size,
                out_seq_segments=32,
            )
            extraction_stats["unixcoder_chunk3"] = {
                "hf_id": hf_id,
                "max_chunks": 3,
                "stride": 256,
                "total_chunks_encoded": int(ext_chunk["total_chunks_encoded"]),
                "mean_chunks_per_func": round(float(ext_chunk["num_chunks"].mean()), 4),
                "total_elapsed_sec": round(ext_chunk["total_elapsed_sec"], 3),
                "samples_per_sec": round(ext_chunk["samples_per_sec"], 2),
            }
            print(
                f"[Encoder] unixcoder chunk3 extracted ({ext_chunk['total_chunks_encoded']} chunks, "
                f"{ext_chunk['samples_per_sec']:.1f} funcs/s)"
            )
            for sg in ("devign_custom", "devign_official"):
                te_idx = index_map[(sg, "test")]
                pred_frames[sg]["unixcoder_token_len"] = ext_single["token_lengths"][te_idx]

        # Train all downstream heads on BOTH splits
        unixcoder_custom_mlps: dict[str, ClassifierRunResult] = {}

        for sg in ("devign_custom", "devign_official"):
            tr_idx = index_map[(sg, "train")]
            va_idx = index_map[(sg, "valid")]
            te_idx = index_map[(sg, "test")]

            y_tr = splits_data[sg]["train"]["target"].to_numpy(dtype=np.int64)
            y_va = splits_data[sg]["valid"]["target"].to_numpy(dtype=np.int64)
            y_te = splits_data[sg]["test"]["target"].to_numpy(dtype=np.int64)
            te_tok_lens = ext_single["token_lengths"][te_idx]

            # 1) Vector poolings: cls & mean -> LogisticRegression, MLP, GatedResMLP
            for pool_name in ("cls", "mean"):
                X_all = ext_single[pool_name]
                X_tr, X_va, X_te = X_all[tr_idx], X_all[va_idx], X_all[te_idx]

                # 1a. Logistic Regression
                lr_res = train_logistic_probe(X_tr, y_tr, X_va, y_va, X_te, y_te, seed=args.seed)
                # 1b. MLP (768 -> 256 -> 2, LayerNorm + GELU + Dropout(0.3))
                mlp_res = train_neural_classifier(
                    FrozenMLPClassifier(input_dim=768, hidden_dim=256, num_classes=2, dropout=0.3),
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    X_te,
                    y_te,
                    device=device,
                    lr=1e-3,
                    weight_decay=1e-2,
                    batch_size=args.clf_batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=args.seed,
                )
                # 1c. GatedResMLP
                gated_res = train_neural_classifier(
                    FrozenGatedResMLP(input_dim=768, hidden_dim=256, num_classes=2, dropout=0.3),
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    X_te,
                    y_te,
                    device=device,
                    lr=8e-4,
                    weight_decay=1e-2,
                    batch_size=args.clf_batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=args.seed,
                )

                for clf_name, res in (
                    ("LogisticRegression", lr_res),
                    ("MLP", mlp_res),
                    ("GatedResMLP", gated_res),
                ):
                    row = format_metric_row(
                        split_group=sg,
                        encoder_key=encoder_key,
                        encoder_hf_id=hf_id,
                        pooling=pool_name,
                        classifier_name=clf_name,
                        feature_dim="768",
                        is_primary_matrix=True,
                        run_res=res,
                        encoder_sps=enc_sps,
                    )
                    all_rows.append(row)
                    json_entry = dict(row)
                    if res.extra_info:
                        json_entry["extra_info"] = res.extra_info
                    if encoder_key == "unixcoder":
                        json_entry["length_subgroups"] = compute_length_subgroup_metrics(
                            y_te, res.test_probs, te_tok_lens
                        )
                    all_json_runs.append(json_entry)

                    if res.history is not None:
                        curves_payload["training_histories"][row["exp_id"]] = {
                            "split": sg,
                            "encoder": encoder_key,
                            "pooling": pool_name,
                            "classifier": clf_name,
                            "best_epoch": res.best_epoch,
                            "history": res.history,
                        }
                    if clf_name == "MLP" or (encoder_key == "unixcoder" and pool_name == "mean"):
                        curves_payload["roc_pr_curves"][row["exp_id"]] = compute_curve_points(y_te, res.test_probs)

                    pred_col = f"{encoder_key}_{pool_name}_{clf_name.lower()}_prob"
                    pred_frames[sg][pred_col] = res.test_probs
                    print(
                        f"  [{sg}] {encoder_key:13s} | {pool_name:5s} | {clf_name:18s} -> "
                        f"Val F1={row['val_f1']:.4f} | Test Acc={row['test_accuracy']:.4f}, "
                        f"Prec={row['test_precision']:.4f}, Rec={row['test_recall']:.4f}, "
                        f"F1={row['test_f1']:.4f}, AUC={row['test_roc_auc']:.4f}"
                    )

                if encoder_key == "unixcoder" and sg == "devign_custom":
                    unixcoder_custom_mlps[pool_name] = mlp_res

            # 2) Sequence summary pooling: seq16 -> BiGRU_Attn
            seq_all = ext_single["seq16"]
            S_tr, S_va, S_te = seq_all[tr_idx], seq_all[va_idx], seq_all[te_idx]
            bigru_res = train_neural_classifier(
                FrozenBiGRUAttnClassifier(input_dim=768, proj_dim=192, gru_hidden=96, num_classes=2, dropout=0.3),
                S_tr,
                y_tr,
                S_va,
                y_va,
                S_te,
                y_te,
                device=device,
                lr=8e-4,
                weight_decay=1e-2,
                batch_size=args.clf_batch_size,
                max_epochs=args.max_epochs,
                patience=args.patience,
                seed=args.seed,
            )
            seq_row = format_metric_row(
                split_group=sg,
                encoder_key=encoder_key,
                encoder_hf_id=hf_id,
                pooling="seq16",
                classifier_name="BiGRU_Attn",
                feature_dim="16x768",
                is_primary_matrix=True,
                run_res=bigru_res,
                encoder_sps=enc_sps,
            )
            all_rows.append(seq_row)
            seq_json = dict(seq_row)
            if encoder_key == "unixcoder":
                seq_json["length_subgroups"] = compute_length_subgroup_metrics(y_te, bigru_res.test_probs, te_tok_lens)
            all_json_runs.append(seq_json)
            curves_payload["training_histories"][seq_row["exp_id"]] = {
                "split": sg,
                "encoder": encoder_key,
                "pooling": "seq16",
                "classifier": "BiGRU_Attn",
                "best_epoch": bigru_res.best_epoch,
                "history": bigru_res.history,
            }
            curves_payload["roc_pr_curves"][seq_row["exp_id"]] = compute_curve_points(y_te, bigru_res.test_probs)
            pred_frames[sg][f"{encoder_key}_seq16_bigru_attn_prob"] = bigru_res.test_probs
            print(
                f"  [{sg}] {encoder_key:13s} | seq16 | {'BiGRU_Attn':18s} -> "
                f"Val F1={seq_row['val_f1']:.4f} | Test Acc={seq_row['test_accuracy']:.4f}, "
                f"Prec={seq_row['test_precision']:.4f}, Rec={seq_row['test_recall']:.4f}, "
                f"F1={seq_row['test_f1']:.4f}, AUC={seq_row['test_roc_auc']:.4f}"
            )

            # 3) Multi-chunk frozen pooling ablation on UniXcoder (3x512, stride=256)
            if encoder_key == "unixcoder" and ext_chunk is not None:
                chunk_sps = ext_chunk["samples_per_sec"]
                C_all = ext_chunk["chunk3_mean_max"]
                C_tr, C_va, C_te = C_all[tr_idx], C_all[va_idx], C_all[te_idx]

                chunk_lr = train_logistic_probe(C_tr, y_tr, C_va, y_va, C_te, y_te, seed=args.seed)
                chunk_mlp = train_neural_classifier(
                    FrozenMLPClassifier(input_dim=1536, hidden_dim=256, num_classes=2, dropout=0.3),
                    C_tr,
                    y_tr,
                    C_va,
                    y_va,
                    C_te,
                    y_te,
                    device=device,
                    lr=1e-3,
                    weight_decay=1e-2,
                    batch_size=args.clf_batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=args.seed,
                )

                CS_all = ext_chunk["chunk3_seq32"]
                CS_tr, CS_va, CS_te = CS_all[tr_idx], CS_all[va_idx], CS_all[te_idx]
                chunk_bigru = train_neural_classifier(
                    FrozenBiGRUAttnClassifier(input_dim=768, proj_dim=192, gru_hidden=96, num_classes=2, dropout=0.3),
                    CS_tr,
                    y_tr,
                    CS_va,
                    y_va,
                    CS_te,
                    y_te,
                    device=device,
                    lr=8e-4,
                    weight_decay=1e-2,
                    batch_size=args.clf_batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=args.seed,
                )

                for p_lbl, f_dim, c_lbl, c_res in (
                    ("chunk3_mean_max", "1536", "LogisticRegression", chunk_lr),
                    ("chunk3_mean_max", "1536", "MLP", chunk_mlp),
                    ("chunk3_seq32", "32x768", "BiGRU_Attn", chunk_bigru),
                ):
                    c_row = format_metric_row(
                        split_group=sg,
                        encoder_key=encoder_key,
                        encoder_hf_id=hf_id,
                        pooling=p_lbl,
                        classifier_name=c_lbl,
                        feature_dim=f_dim,
                        is_primary_matrix=False,
                        run_res=c_res,
                        encoder_sps=chunk_sps,
                    )
                    all_rows.append(c_row)
                    c_json = dict(c_row)
                    c_json["length_subgroups"] = compute_length_subgroup_metrics(y_te, c_res.test_probs, te_tok_lens)
                    all_json_runs.append(c_json)
                    if c_res.history is not None:
                        curves_payload["training_histories"][c_row["exp_id"]] = {
                            "split": sg,
                            "encoder": encoder_key,
                            "pooling": p_lbl,
                            "classifier": c_lbl,
                            "best_epoch": c_res.best_epoch,
                            "history": c_res.history,
                        }
                    curves_payload["roc_pr_curves"][c_row["exp_id"]] = compute_curve_points(y_te, c_res.test_probs)
                    pred_frames[sg][f"unixcoder_{p_lbl}_{c_lbl.lower()}_prob"] = c_res.test_probs
                    print(
                        f"  [{sg}] {encoder_key:13s} | {p_lbl:15s} | {c_lbl:18s} -> "
                        f"Val F1={c_row['val_f1']:.4f} | Test Acc={c_row['test_accuracy']:.4f}, "
                        f"F1={c_row['test_f1']:.4f}, AUC={c_row['test_roc_auc']:.4f} "
                        f"(>512 F1={c_json['length_subgroups'].get('gt_512', {}).get('f1', float('nan')):.4f})"
                    )

                if sg == "devign_custom":
                    unixcoder_custom_mlps["chunk3_mean_max"] = chunk_mlp

        # Save best frozen UniXcoder + MLP (768->256->2) checkpoint & run cross-dataset evaluation
        if encoder_key == "unixcoder":
            best_pool = (
                "mean"
                if unixcoder_custom_mlps["mean"].val_metrics["f1"] >= unixcoder_custom_mlps["cls"].val_metrics["f1"]
                else "cls"
            )
            best_res = unixcoder_custom_mlps[best_pool]
            assert best_res.best_state_dict is not None

            ckpt_config = {
                "experiment": "Experiment 1 - Best Frozen UniXcoder + MLP",
                "split_trained_on": "devign_custom",
                "encoder": "unixcoder",
                "encoder_hf_id": hf_id,
                "pooling": best_pool,
                "max_length": 512,
                "classifier": "FrozenMLPClassifier",
                "input_dim": 768,
                "hidden_dim": 256,
                "num_classes": 2,
                "dropout": 0.3,
                "threshold": 0.5,
                "seed": args.seed,
                "best_epoch": best_res.best_epoch,
                "val_metrics": best_res.val_metrics,
                "test_metrics": best_res.test_metrics,
            }
            pt_path, cfg_path = save_frozen_mlp_checkpoint(
                args.checkpoint_dir,
                best_res.best_state_dict,
                ckpt_config,
            )
            best_unixcoder_mlp_info = ckpt_config
            print(f"\n[Checkpoint] Saved best frozen UniXcoder ({best_pool}) + MLP to {pt_path} & {cfg_path}")

            # Alias primary prob_vul / pred columns in frozen_test_preds.parquet
            for sg in ("devign_custom", "devign_official"):
                primary_col = f"unixcoder_{best_pool}_mlp_prob"
                pred_frames[sg]["prob_vul"] = pred_frames[sg][primary_col]
                pred_frames[sg]["pred"] = (pred_frames[sg]["prob_vul"] >= 0.5).astype(np.int64)

            # Evaluate best single-window UniXcoder + MLP on eval_cross/
            print(f"\n[Cross-Dataset] Evaluating best frozen UniXcoder ({best_pool}) + MLP on eval_cross/ ...")
            eval_mlp = FrozenMLPClassifier(input_dim=768, hidden_dim=256, num_classes=2, dropout=0.3).to(device)
            eval_mlp.load_state_dict(best_res.best_state_dict)
            eval_mlp.eval()
            cross_eval_results = evaluate_cross_datasets(
                extractor=extractor,
                mlp_model=eval_mlp,
                pooling_mode=best_pool,
                eval_cross_dir=args.data_dir / "eval_cross",
                device=device,
                batch_size=args.batch_size,
            )

            # Also evaluate chunk3_mean_max + MLP on eval_cross/ for long-function comparison
            chunk_best_res = unixcoder_custom_mlps.get("chunk3_mean_max")
            if chunk_best_res is not None and chunk_best_res.best_state_dict is not None:
                print(f"\n[Cross-Dataset] Evaluating frozen UniXcoder (chunk3_mean_max) + MLP on eval_cross/ ...")
                eval_chunk_mlp = FrozenMLPClassifier(input_dim=1536, hidden_dim=256, num_classes=2, dropout=0.3).to(
                    device
                )
                eval_chunk_mlp.load_state_dict(chunk_best_res.best_state_dict)
                eval_chunk_mlp.eval()
                cross_eval_chunk3_results = evaluate_cross_datasets(
                    extractor=extractor,
                    mlp_model=eval_chunk_mlp,
                    pooling_mode="chunk3_mean_max",
                    eval_cross_dir=args.data_dir / "eval_cross",
                    device=device,
                    batch_size=args.batch_size,
                )

        # Free GPU & CPU memory before loading the next backbone
        del ext_single
        if ext_chunk is not None:
            del ext_chunk
        del extractor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Write all outputs to results/frozen/
    metrics_df = pd.DataFrame(all_rows)
    csv_path = args.results_dir / "frozen_metrics.csv"
    metrics_df.to_csv(csv_path, index=False)

    # Identify overall highest test F1 on devign_custom & devign_official
    custom_runs = [r for r in all_json_runs if r["split"] == "devign_custom"]
    official_runs = [r for r in all_json_runs if r["split"] == "devign_official"]
    best_overall_custom = max(custom_runs, key=lambda r: r["val_f1"])
    best_overall_official = max(official_runs, key=lambda r: r["val_f1"])

    metrics_json_payload = {
        "metadata": {
            **hw_meta,
            "seed": args.seed,
            "split_sizes": {
                sg: {part: int(len(df)) for part, df in parts.items()} for sg, parts in splits_data.items()
            },
            "extraction_stats": extraction_stats,
        },
        "best_frozen_unixcoder_mlp": best_unixcoder_mlp_info,
        "best_by_val_f1": {
            "devign_custom": best_overall_custom,
            "devign_official": best_overall_official,
        },
        "devign_experiments": all_json_runs,
        "cross_dataset_evaluation": cross_eval_results,
        "cross_dataset_chunk3_mlp": cross_eval_chunk3_results,
    }
    json_path = args.results_dir / "frozen_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_json_payload, f, indent=2, ensure_ascii=False)

    curves_path = args.results_dir / "frozen_curves.json"
    with curves_path.open("w", encoding="utf-8") as f:
        json.dump(curves_payload, f, indent=2, ensure_ascii=False)

    preds_df = pd.concat([pred_frames["devign_custom"], pred_frames["devign_official"]], ignore_index=True)
    preds_path = args.results_dir / "frozen_test_preds.parquet"
    preds_df.to_parquet(preds_path, index=False)

    print("\n" + "=" * 80)
    print("[Done] Experiment 1 artifacts written successfully:")
    print(f"  - {csv_path} ({len(metrics_df)} rows)")
    print(f"  - {json_path}")
    print(f"  - {curves_path} ({len(curves_payload['training_histories'])} training curves)")
    print(f"  - {preds_path} ({len(preds_df)} rows, {len(preds_df.columns)} columns)")
    print("=" * 80)


if __name__ == "__main__":
    main()
