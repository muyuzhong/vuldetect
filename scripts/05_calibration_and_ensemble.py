#!/usr/bin/env python3
"""CPU-only probability calibration, decision-threshold sensitivity & multi-model ensemble.

Everything is computed from saved test-set predictions (no GPU inference, no re-training):
  - results/finetune/best_test_predictions.parquet   (devign_custom, n=2,715)
  - results/frozen/frozen_test_preds.parquet         (split == devign_custom, aligned by id)
  - results/finetune/cross_predictions.parquet       (dataset == bigvul_imbalanced, n=4,000)

Leakage control: every quantity that is *fitted* on devign_custom (temperature T, ensemble
weights, F1-optimal ensemble threshold) is estimated with 5-fold Stratified cross-fitting
(StratifiedKFold(n_splits=5, shuffle=True, random_state=42)): parameters are fitted on 4 folds
and applied strictly out-of-fold to the held-out fold.  Big-Vul is never used for fitting; it
only receives the global devign temperature T* (pure transfer).

Outputs produced exclusively by this script:
  - results/calibration/calibration_metrics.json
  - results/calibration/tab6_calibration_ensemble.{csv,md}
  - results/calibration/fig8_calibration_and_ensemble.{png,pdf}

Run with:
    CUDA_VISIBLE_DEVICES="" uv run python scripts/05_calibration_and_ensemble.py
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "calibration"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-6
N_BINS = 15
SEED = 42
N_FOLDS = 5
THR_COARSE = np.round(np.arange(0.10, 0.9001, 0.05), 2)
THR_FINE = np.round(np.arange(0.05, 0.9501, 0.01), 2)
WEIGHT_STEP = 0.05

PALETTE = {
    "navy": "#1D3557", "blue": "#2B6CB0", "sky": "#4EA8DE", "teal": "#2A9D8F",
    "amber": "#E9C46A", "orange": "#F4A261", "coral": "#E76F51", "red": "#C1121F",
    "purple": "#6D597A", "slate": "#5C677D", "lightgray": "#E9ECEF", "darkgray": "#343A40",
}


# ---------------------------------------------------------------------------
# Styling (identical to scripts/04_plot_and_analyze.py)
# ---------------------------------------------------------------------------
def configure_matplotlib_fonts() -> str:
    for p in [Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
              Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc"),
              Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc")]:
        if p.exists():
            fm.fontManager.addfont(str(p))
    names = {f.name for f in fm.fontManager.ttflist}
    chosen = next((n for n in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "SimHei"]
                   if n in names), None)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
        "axes.edgecolor": "#495057", "axes.linewidth": 0.9, "font.size": 10.5,
        "axes.titlesize": 11.8, "axes.titleweight": "bold", "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.0,
        "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "#DEE2E6",
    })
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"] if chosen else ["DejaVu Sans"]
    return chosen or "DejaVu Sans"


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]).replace("|", "\\|") for c in df.columns) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)


def logit(p: np.ndarray) -> np.ndarray:
    p = clip(p)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def nll(y: np.ndarray, p: np.ndarray) -> float:
    p = clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - y) ** 2))


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> dict[str, Any]:
    """Equal-width reliability bins on [0, 1]; returns per-bin stats + ECE / MCE."""
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    conf, acc, cnt = [], [], []
    ece, mce = 0.0, 0.0
    for b in range(n_bins):
        m = idx == b
        c = int(m.sum())
        cnt.append(c)
        if c == 0:
            conf.append(None)
            acc.append(None)
            continue
        cb, ab = float(p[m].mean()), float(y[m].mean())
        conf.append(cb)
        acc.append(ab)
        gap = abs(ab - cb)
        ece += c / len(p) * gap
        mce = max(mce, gap)
    return {"ece": float(ece), "mce": float(mce), "bin_edges": edges.tolist(),
            "bin_confidence": conf, "bin_frac_positive": acc, "bin_count": cnt}


def cls_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {
        "n": int(len(y)), "pos_rate": float(y.mean()), "threshold": float(thr),
        "acc": (tp + tn) / len(y), "precision": prec, "recall": rec, "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0, "flag_rate": float(pred.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    cb = calibration_bins(y, p)
    out.update({"ece": cb["ece"], "mce": cb["mce"], "brier": brier(y, p), "nll": nll(y, p)})
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based (Mann-Whitney) ROC-AUC; equals sklearn roc_auc_score incl. ties."""
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1_threshold(y: np.ndarray, p: np.ndarray, grid: np.ndarray = THR_FINE) -> tuple[float, float]:
    pred = p[None, :] >= grid[:, None]
    tp = (pred & (y[None, :] == 1)).sum(1)
    fp = (pred & (y[None, :] == 0)).sum(1)
    fn = (~pred & (y[None, :] == 1)).sum(1)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    i = int(np.argmax(f1))
    return float(grid[i]), float(f1[i])


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------
def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    def obj(log_t: float) -> float:
        return nll(y, sigmoid(z / np.exp(log_t)))
    res = minimize_scalar(obj, bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                          options={"xatol": 1e-7})
    return float(np.exp(res.x))


def oof_temperature(p: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]):
    z = logit(p)
    out = np.empty_like(z)
    temps = []
    for tr, te in folds:
        t = fit_temperature(z[tr], y[tr])
        temps.append(t)
        out[te] = sigmoid(z[te] / t)
    return out, temps, fit_temperature(z, y)


# ---------------------------------------------------------------------------
# Data loading & strict alignment
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    ft = pd.read_parquet(ROOT / "results/finetune/best_test_predictions.parquet")
    fr = pd.read_parquet(ROOT / "results/frozen/frozen_test_preds.parquet")
    fr = fr[fr["split"] == "devign_custom"].copy()
    assert len(ft) == 2715 and len(fr) == 2715, (len(ft), len(fr))
    assert ft["id"].is_unique and fr["id"].is_unique
    fr = fr[["id", "norm_hash", "target", "unixcoder_chunk3_mean_max_mlp_prob",
             "unixcoder_mean_gatedresmlp_prob"]].rename(columns={"norm_hash": "fr_hash", "target": "fr_target"})
    ft["id"] = ft["id"].astype(str)
    fr["id"] = fr["id"].astype(str)
    df = ft.merge(fr, on="id", how="inner", validate="one_to_one")
    assert len(df) == 2715, len(df)
    assert (df["norm_hash"] == df["fr_hash"]).all(), "norm_hash mismatch between finetune & frozen"
    assert (df["target"].astype(int) == df["fr_target"].astype(int)).all(), "target mismatch"
    df = df.drop(columns=["fr_hash", "fr_target"]).reset_index(drop=True)

    cross = pd.read_parquet(ROOT / "results/finetune/cross_predictions.parquet")
    bv = cross[cross["dataset"] == "bigvul_imbalanced"].reset_index(drop=True)
    assert len(bv) == 4000, len(bv)
    return df, bv


MODELS = {
    "unixcoder_headtail": ("prob_unixcoder_headtail", "UniXcoder Head+Tail (256+256)"),
    "unixcoder_sliding3x512": ("prob_unixcoder_sliding3x512", "UniXcoder Sliding-Window (3×512)"),
    "unixcoder_head512": ("prob_unixcoder_head512", "UniXcoder Head-512"),
    "frozen_unixcoder_chunk3_mlp": ("unixcoder_chunk3_mean_max_mlp_prob", "Frozen UniXcoder Chunk3 Mean+Max MLP"),
}
ENS_MEMBERS = ["unixcoder_headtail", "unixcoder_sliding3x512", "frozen_unixcoder_chunk3_mlp"]


def subset_metrics(y, p, long_mask, thr=0.5) -> dict[str, dict]:
    return {"overall": cls_metrics(y, p, thr),
            "short_le512": cls_metrics(y[~long_mask], p[~long_mask], thr),
            "long_gt512": cls_metrics(y[long_mask], p[long_mask], thr)}


def simplex_grid(step: float = WEIGHT_STEP) -> np.ndarray:
    k = int(round(1 / step))
    return np.array([(a / k, b / k, (k - a - b) / k) for a in range(k + 1) for b in range(k + 1 - a)])


def threshold_sweep(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> list[dict]:
    rows = []
    for t in grid:
        m = cls_metrics(y, p, float(t))
        rows.append({k: m[k] for k in ["threshold", "acc", "precision", "recall", "f1", "fpr", "flag_rate",
                                       "tp", "fp", "fn", "tn"]})
    return rows


def operating_modes(sweep: list[dict], gate_rule: str) -> dict[str, dict]:
    """audit: largest tau with recall>=0.80; F1*: argmax F1; gate: smallest tau satisfying gate rule."""
    audit = [r for r in sweep if r["recall"] >= 0.80]
    audit_r = max(audit, key=lambda r: r["threshold"]) if audit else None
    f1_r = max(sweep, key=lambda r: (r["f1"], -abs(r["threshold"] - 0.5)))
    if gate_rule == "precision>=0.75":
        g = [r for r in sweep if r["precision"] >= 0.75 and r["tp"] > 0]
    else:  # fpr<=0.15
        g = [r for r in sweep if r["fpr"] <= 0.15]
    gate_r = min(g, key=lambda r: r["threshold"]) if g else max(sweep, key=lambda r: r["precision"])
    return {"high_recall_audit": audit_r, "balanced_optimal_f1": f1_r,
            "precision_first_ci_gate": {**gate_r, "rule": gate_rule, "rule_satisfied": bool(g)}}


# ---------------------------------------------------------------------------
def main() -> None:
    font = configure_matplotlib_fonts()
    df, bv = load_data()
    y = df["target"].to_numpy().astype(int)
    long_mask = df["is_long_gt512"].to_numpy().astype(bool)
    assert long_mask.sum() == 1021 and (~long_mask).sum() == 1694
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(y)), y))

    results: dict[str, Any] = {
        "meta": {
            "script": "scripts/05_calibration_and_ensemble.py", "device": "CPU",
            "font": font, "devign_custom_n": int(len(y)), "devign_custom_pos_rate": float(y.mean()),
            "n_short_le512": int((~long_mask).sum()), "n_long_gt512": int(long_mask.sum()),
            "bigvul_imbalanced_n": int(len(bv)), "bigvul_pos_rate": float(bv["target"].mean()),
            "alignment": "finetune & frozen devign_custom aligned by id; norm_hash and target match 100% (asserted)",
            "cv": f"StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED})",
            "ece_bins": N_BINS, "logit_clip": EPS, "default_threshold": 0.5,
            "weight_grid_step": WEIGHT_STEP,
        }
    }

    # ---------------- 1. Temperature scaling ----------------
    raw, cal, temps_info = {}, {}, {}
    for key, (col, name) in MODELS.items():
        p = df[col].to_numpy().astype(np.float64)
        p_cal, temps, t_global = oof_temperature(p, y, folds)
        raw[key], cal[key] = p, p_cal
        temps_info[key] = {
            "name": name, "column": col, "fold_T": temps, "mean_T": float(np.mean(temps)),
            "sd_T": float(np.std(temps, ddof=1)), "global_T_full_fit": t_global,
            "before": subset_metrics(y, p, long_mask),
            "after_oof_ts": subset_metrics(y, p_cal, long_mask),
            "reliability_before": calibration_bins(y, p),
            "reliability_after": calibration_bins(y, p_cal),
        }
        # per-fold AUC invariance check (monotonic within each fold)
        fold_auc_diff = [abs(fast_auc(y[te], p[te]) - fast_auc(y[te], p_cal[te])) for _, te in folds]
        temps_info[key]["max_per_fold_auc_change"] = float(max(fold_auc_diff))
    results["temperature_scaling"] = temps_info
    T_star = temps_info["unixcoder_headtail"]["mean_T"]

    # ---------------- 2. Threshold sensitivity ----------------
    p_ht_raw, p_ht_cal = raw["unixcoder_headtail"], cal["unixcoder_headtail"]
    bv_y = bv["target"].to_numpy().astype(int)
    bv_raw = bv["prob_vul"].to_numpy().astype(np.float64)
    bv_cal = sigmoid(logit(bv_raw) / T_star)
    # Optional prior-shift (label-shift) logit correction 0.4556 -> 0.031, uses only known prevalences
    pi_s, pi_t = float(y.mean()), float(bv_y.mean())
    bv_prior = sigmoid(logit(bv_raw) / T_star + np.log(pi_t / (1 - pi_t)) - np.log(pi_s / (1 - pi_s)))

    thr = {"grid_coarse": THR_COARSE.tolist(), "grid_fine_step": 0.01,
           "big_vul_T_star_source": "devign_custom Head+Tail mean OOF T* (no Big-Vul labels used)",
           "mode_rules": {"high_recall_audit": "largest tau with Recall >= 0.80",
                          "balanced_optimal_f1": "argmax F1",
                          "precision_first_ci_gate": "smallest tau with Precision >= 0.75 (Devign) / FPR <= 0.15 (Big-Vul)"}}
    sweeps = {}
    for ds, yy, variants, rule in [
        ("devign_custom", y, {"raw": p_ht_raw, "ts_calibrated": p_ht_cal}, "precision>=0.75"),
        ("bigvul_imbalanced", bv_y, {"raw": bv_raw, "ts_calibrated": bv_cal}, "fpr<=0.15"),
    ]:
        thr[ds] = {}
        for vn, pp in variants.items():
            coarse = threshold_sweep(yy, pp, THR_COARSE)
            fine = threshold_sweep(yy, pp, THR_FINE)
            sweeps[(ds, vn)] = coarse
            thr[ds][vn] = {"sweep_coarse": coarse, "modes_coarse": operating_modes(coarse, rule),
                           "modes_fine": operating_modes(fine, rule),
                           "auc": float(roc_auc_score(yy, pp)), "pr_auc": float(average_precision_score(yy, pp)),
                           "ece": calibration_bins(yy, pp)["ece"], "brier": brier(yy, pp), "nll": nll(yy, pp)}
    thr["bigvul_imbalanced"]["prior_shift_corrected"] = {
        "formula": "sigmoid(z/T* + logit(0.031) - logit(0.4556))",
        "ece": calibration_bins(bv_y, bv_prior)["ece"], "brier": brier(bv_y, bv_prior), "nll": nll(bv_y, bv_prior),
        "mean_prob": float(bv_prior.mean()),
        "note": "monotone transform: ranking/AUC unchanged; only fixes probability scale under 3.10% prevalence",
    }
    thr["bigvul_imbalanced"]["mean_prob_raw"] = float(bv_raw.mean())
    thr["bigvul_imbalanced"]["mean_prob_ts"] = float(bv_cal.mean())
    # Leakage-free F1 threshold for the production detector on devign (fit T & tau strictly on 4 folds, apply OOF)
    z_ht = logit(p_ht_raw)
    oof_pred = np.zeros(len(y), dtype=int)
    oof_taus = []
    for tr, te in folds:
        tk = fit_temperature(z_ht[tr], y[tr])
        p_tr_k = sigmoid(z_ht[tr] / tk)
        p_te_k = sigmoid(z_ht[te] / tk)
        t, _ = best_f1_threshold(y[tr], p_tr_k)
        oof_taus.append(t)
        oof_pred[te] = (p_te_k >= t).astype(int)
    _m = cls_metrics(y, oof_pred.astype(float), 0.5)
    thr["devign_custom"]["oof_selected_f1_threshold"] = {
        "fold_taus": oof_taus, "note": "T and tau (argmax F1, step 0.01) both fitted strictly on 4 training folds, applied OOF",
        "metrics": {k: _m[k] for k in ["n", "acc", "precision", "recall", "f1", "fpr", "flag_rate", "tp", "fp", "fn", "tn"]}
        | {"mean_threshold": float(np.mean(oof_taus))},
    }
    results["threshold_sensitivity"] = thr

    # ---------------- 3. Ensembles ----------------
    R = np.stack([raw[k] for k in ENS_MEMBERS], 1)
    C = np.stack([cal[k] for k in ENS_MEMBERS], 1)
    ens_p: dict[str, np.ndarray] = {}
    ens_p["soft_vote3_raw"] = R.mean(1)
    ens_p["soft_vote3_ts"] = C.mean(1)
    ens_p["finetune2_raw"] = R[:, :2].mean(1)
    ens_p["finetune2_ts"] = C[:, :2].mean(1)

    W = simplex_grid()
    Z = np.stack([logit(raw[k]) for k in ENS_MEMBERS], 1)
    oof_auc_p = np.zeros(len(y))
    oof_f1_score = np.zeros(len(y))
    oof_f1_pred = np.zeros(len(y), dtype=int)
    fold_w_auc, fold_w_f1, fold_tau_f1 = [], [], []
    for tr, te in folds:
        # members calibrated with temperatures fitted on the 4 training folds only
        Ts = [fit_temperature(Z[tr, j], y[tr]) for j in range(3)]
        Ck = sigmoid(Z / np.array(Ts)[None, :])
        S = Ck @ W.T  # (n, n_weights)
        aucs = np.array([fast_auc(y[tr], S[tr, i]) for i in range(len(W))])
        i_auc = int(np.argmax(aucs))
        fold_w_auc.append({"w": W[i_auc].tolist(), "train_auc": float(aucs[i_auc]), "member_T": Ts})
        oof_auc_p[te] = S[te, i_auc]
        best = (-1.0, None, None)
        for i in range(len(W)):
            t, f = best_f1_threshold(y[tr], S[tr, i])
            if f > best[0]:
                best = (f, i, t)
        f, i_f1, t_f1 = best
        fold_w_f1.append({"w": W[i_f1].tolist(), "tau": t_f1, "train_f1": f})
        fold_tau_f1.append(t_f1)
        oof_f1_score[te] = S[te, i_f1]
        oof_f1_pred[te] = (S[te, i_f1] >= t_f1).astype(int)
    ens_p["oof_weighted3_auc"] = oof_auc_p

    def summarise_w(fw):
        arr = np.array([d["w"] for d in fw])
        return {"fold_weights": fw, "mean_w": arr.mean(0).tolist(), "sd_w": arr.std(0, ddof=1).tolist()}

    ens_names = {
        "soft_vote3_raw": "Soft Voting 3-Model (1/3 each, raw)",
        "soft_vote3_ts": "Soft Voting 3-Model (1/3 each, OOF-TS)",
        "finetune2_raw": "Fine-tuned 2-Model (0.5 HT + 0.5 SW, raw)",
        "finetune2_ts": "Fine-tuned 2-Model (0.5 HT + 0.5 SW, OOF-TS)",
        "oof_weighted3_auc": "OOF-Weighted 3-Model (AUC-optimal w, OOF-TS, tau=0.5)",
        "oof_weighted3_f1": "OOF-Weighted 3-Model (F1-optimal w + tau, OOF-TS)",
    }
    ens = {}
    for k, p in ens_p.items():
        ens[k] = {"name": ens_names[k], **subset_metrics(y, p, long_mask)}
    # F1 variant: hard predictions at fold-specific tau; ranking metrics from its continuous OOF score
    f1_entry = {"name": ens_names["oof_weighted3_f1"]}
    for sub, m in [("overall", np.ones(len(y), bool)), ("short_le512", ~long_mask), ("long_gt512", long_mask)]:
        hard = cls_metrics(y[m], oof_f1_pred[m].astype(float), 0.5)
        cont = cls_metrics(y[m], oof_f1_score[m], 0.5)
        hard.update({"roc_auc": cont["roc_auc"], "pr_auc": cont["pr_auc"], "ece": cont["ece"],
                     "mce": cont["mce"], "brier": cont["brier"], "nll": cont["nll"],
                     "threshold": float(np.mean(fold_tau_f1))})
        f1_entry[sub] = hard
    ens["oof_weighted3_f1"] = f1_entry
    ens["oof_weighted3_auc"]["weights"] = summarise_w(fold_w_auc)
    ens["oof_weighted3_f1"]["weights"] = summarise_w(fold_w_f1)
    ens["oof_weighted3_f1"]["weights"]["fold_tau"] = fold_tau_f1
    ens_p["oof_weighted3_f1"] = oof_f1_score

    # complementarity (hard predictions at 0.5 on OOF-TS probs)
    preds = {k: (cal[k] >= 0.5).astype(int) for k in ENS_MEMBERS}
    correct = {k: preds[k] == y for k in ENS_MEMBERS}
    comp = {"members": ENS_MEMBERS, "error_rate": {k: float(1 - correct[k].mean()) for k in ENS_MEMBERS},
            "pairwise": {}}
    for a, b in itertools.combinations(ENS_MEMBERS, 2):
        comp["pairwise"][f"{a}|{b}"] = {
            "disagreement": float((preds[a] != preds[b]).mean()),
            "double_fault": float((~correct[a] & ~correct[b]).mean()),
            "prob_pearson_r": float(np.corrcoef(cal[a], cal[b])[0, 1]),
            "oracle_acc": float((correct[a] | correct[b]).mean()),
        }
    comp["oracle_acc_any_of_3"] = float(np.any(np.stack(list(correct.values())), 0).mean())
    comp["all_three_wrong"] = float(np.all(~np.stack(list(correct.values())), 0).mean())
    ens["complementarity"] = comp
    results["ensemble"] = ens
    results["single_models_ts"] = {k: subset_metrics(y, cal[k], long_mask) for k in MODELS}
    results["single_models_raw"] = {k: subset_metrics(y, raw[k], long_mask) for k in MODELS}
    results["meta"]["runtime_sec"] = None

    # ---------------- Tables ----------------
    def pct(v):
        return f"{100 * v:.2f}"

    rows_a = []
    entries = []
    for k in ["unixcoder_headtail", "unixcoder_sliding3x512", "unixcoder_head512", "frozen_unixcoder_chunk3_mlp"]:
        entries.append((MODELS[k][1] + " [raw]", "单模型", results["single_models_raw"][k]))
        entries.append((MODELS[k][1] + f" [TS, T={temps_info[k]['mean_T']:.3f}]", "单模型+温度缩放",
                        results["single_models_ts"][k]))
    for k in ["soft_vote3_raw", "soft_vote3_ts", "finetune2_raw", "finetune2_ts", "oof_weighted3_auc", "oof_weighted3_f1"]:
        entries.append((ens_names[k], "多模型融合", ens[k]))
    for name, group, m in entries:
        row = {"子表": "(a)", "类别": group, "模型 / 融合策略": name}
        for sub, tag in [("overall", "Overall"), ("short_le512", "≤512"), ("long_gt512", ">512")]:
            mm = m[sub]
            for met, lab in [("acc", "Acc"), ("precision", "Prec"), ("recall", "Rec"), ("f1", "F1"),
                             ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]:
                row[f"{tag} {lab}(%)"] = pct(mm[met])
            row[f"{tag} ECE"] = f"{mm['ece']:.4f}"
            row[f"{tag} Brier"] = f"{mm['brier']:.4f}"
        rows_a.append(row)
    tab_a = pd.DataFrame(rows_a)

    mode_cn = {"high_recall_audit": "高召回安全审计 (Recall≥80%)", "balanced_optimal_f1": "均衡最优 F1",
               "precision_first_ci_gate": "精确优先 CI 门禁"}
    rows_b = []
    for ds, ds_cn in [("devign_custom", "Devign custom (n=2,715, 45.56%)"),
                      ("bigvul_imbalanced", "Big-Vul 非平衡 (n=4,000, 3.10%)")]:
        for vn, vcn in [("raw", "原始概率"), ("ts_calibrated", f"TS 校准 (T*={T_star:.3f})")]:
            for mk, mcn in mode_cn.items():
                r = thr[ds][vn]["modes_coarse"][mk]
                gate = mcn + (" (Prec≥75%)" if (mk == "precision_first_ci_gate" and ds == "devign_custom")
                              else (" (FPR≤15%)" if mk == "precision_first_ci_gate" else ""))
                if mk == "precision_first_ci_gate" and not r.get("rule_satisfied", True):
                    gate += " [约束不可达, 取最高 Prec]"
                rows_b.append({"子表": "(b)", "数据集": ds_cn, "概率": vcn, "运行模式": gate,
                               "阈值 τ": f"{r['threshold']:.2f}", "Acc(%)": pct(r["acc"]),
                               "Prec(%)": pct(r["precision"]), "Rec(%)": pct(r["recall"]),
                               "F1(%)": pct(r["f1"]), "FPR(%)": pct(r["fpr"]),
                               "告警率(%)": pct(r["flag_rate"])})
    tab_b = pd.DataFrame(rows_b)
    pd.concat([tab_a, tab_b], ignore_index=True).to_csv(OUT / "tab6_calibration_ensemble.csv", index=False,
                                                         encoding="utf-8-sig")

    # Calibration before/after compact sub-table
    rows_c = []
    for k in MODELS:
        ti = temps_info[k]
        b, a = ti["before"]["overall"], ti["after_oof_ts"]["overall"]
        rows_c.append({"模型": ti["name"], "T* (mean±SD, 5 折)": f"{ti['mean_T']:.3f} ± {ti['sd_T']:.3f}",
                       "ECE 前→后": f"{b['ece']:.4f} → {a['ece']:.4f}", "MCE 前→后": f"{b['mce']:.4f} → {a['mce']:.4f}",
                       "Brier 前→后": f"{b['brier']:.4f} → {a['brier']:.4f}", "NLL 前→后": f"{b['nll']:.4f} → {a['nll']:.4f}",
                       "ROC-AUC 前→后(%)": f"{pct(b['roc_auc'])} → {pct(a['roc_auc'])}"})
    tab_c = pd.DataFrame(rows_c)

    a_cols_md = ["类别", "模型 / 融合策略"] + [f"Overall {x}" for x in
                                          ["Acc(%)", "Prec(%)", "Rec(%)", "F1(%)", "ROC-AUC(%)", "PR-AUC(%)", "ECE", "Brier"]] + \
                [f">512 {x}" for x in ["Acc(%)", "F1(%)", "ROC-AUC(%)", "PR-AUC(%)", "ECE"]]
    a2_cols_md = ["类别", "模型 / 融合策略"] + [f"≤512 {x}" for x in
                                           ["Acc(%)", "Prec(%)", "Rec(%)", "F1(%)", "ROC-AUC(%)", "PR-AUC(%)"]]
    bvp = thr["bigvul_imbalanced"]
    wa = ens["oof_weighted3_auc"]["weights"]
    wf = ens["oof_weighted3_f1"]["weights"]
    md = [
        "# 表 4-6 预测概率温度缩放校准、多场景阈值决策与异构多模型融合实验结果",
        "",
        "> 全部数值由 `scripts/05_calibration_and_ensemble.py` 在 CPU 上基于已保存的测试集预测概率计算；"
        "温度 T、融合权重与 F1 阈值均采用 5 折分层交叉拟合 (StratifiedKFold, seed=42) 在 4 折上拟合、在留出折上评估，零测试泄漏。"
        "ECE 为 15 等宽分箱；默认判定阈值 τ=0.5（F1 最优融合除外）。"
        f"OOF 加权融合 (AUC 最优) 5 折平均权重为 w=[{wa['mean_w'][0]:.2f}±{wa['sd_w'][0]:.2f}, "
        f"{wa['mean_w'][1]:.2f}±{wa['sd_w'][1]:.2f}, {wa['mean_w'][2]:.2f}±{wa['sd_w'][2]:.2f}] (对应 Head+Tail / Sliding-3×512 / Frozen-Chunk3)；"
        f"OOF 加权融合 (F1 最优) 5 折平均权重为 w=[{wf['mean_w'][0]:.2f}±{wf['sd_w'][0]:.2f}, "
        f"{wf['mean_w'][1]:.2f}±{wf['sd_w'][1]:.2f}, {wf['mean_w'][2]:.2f}±{wf['sd_w'][2]:.2f}]，平均最优阈值 τ̄={np.mean(wf['fold_tau']):.3f}。",
        "",
        "## (0) 温度缩放校准前后对比 (devign_custom, n=2,715, Overall)",
        "",
        df_to_markdown(tab_c),
        "",
        "## (a) 校准与多模型融合对比 (devign_custom：Overall n=2,715 与 >512 长函数子集 n=1,021)",
        "",
        df_to_markdown(tab_a[a_cols_md]),
        "",
        "## (a-2) 短/中等长度子集 (≤512 Tokens, n=1,694)",
        "",
        df_to_markdown(tab_a[a2_cols_md]),
        "",
        "## (b) 阈值敏感性三种运行模式 (UniXcoder Head+Tail；devign_custom vs. Big-Vul 3.10%)",
        "",
        df_to_markdown(tab_b.drop(columns=["子表"])),
        "",
        f"> 注：阈值网格 τ∈{{0.10,0.15,…,0.90}}；审计模式取满足 Recall≥80% 的最大 τ，门禁模式取满足约束的最小 τ。"
        f"Big-Vul 校准仅迁移 devign 上拟合的 T*={T_star:.3f}，未使用 Big-Vul 标签。"
        f"Big-Vul 原始平均预测概率 {bvp['mean_prob_raw']:.3f}（真实阳性率 3.10%），"
        f"ECE 原始 {bvp['raw']['ece']:.4f} / TS {bvp['ts_calibrated']['ece']:.4f} / 先验偏移校正后 {bvp['prior_shift_corrected']['ece']:.4f}，"
        "说明平衡数据上的温度校准无法消除类先验漂移，部署到真实低流行率场景需进行先验校正或提高门限。",
        "",
    ]
    (OUT / "tab6_calibration_ensemble.md").write_text("\n".join(md), encoding="utf-8")

    # ---------------- Figure ----------------
    make_figure(results, temps_info, sweeps, ens, raw, cal, ens_p, y, long_mask, T_star, thr)

    results["meta"]["runtime_sec"] = round(time.time() - T0, 3)
    (OUT / "calibration_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(results, T_star)


def make_figure(results, temps_info, sweeps, ens, raw, cal, ens_p, y, long_mask, T_star, thr) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.0))
    fig.subplots_adjust(hspace=0.36, wspace=0.24)

    # (a) reliability diagram
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], ls=":", color=PALETTE["slate"], lw=1.2, label="理想校准 (y = x)")
    specs = [("unixcoder_headtail", PALETTE["blue"], "o"), ("frozen_unixcoder_chunk3_mlp", PALETTE["coral"], "s")]
    for key, color, mk in specs:
        ti = temps_info[key]
        short = "Head+Tail" if key == "unixcoder_headtail" else "Frozen Chunk3 MLP"
        for stage, ls, alpha, fill in [("before", "--", 0.75, "none"), ("after", "-", 1.0, color)]:
            rb = ti[f"reliability_{stage}"]
            xs = [c for c, n in zip(rb["bin_confidence"], rb["bin_count"]) if n >= 10]
            ys = [a for a, n in zip(rb["bin_frac_positive"], rb["bin_count"]) if n >= 10]
            lab = (f"{short} 校准前 (ECE={rb['ece']:.3f})" if stage == "before"
                   else f"{short} TS 后 T={ti['mean_T']:.2f} (ECE={rb['ece']:.3f})")
            ax.plot(xs, ys, ls=ls, marker=mk, color=color, alpha=alpha, lw=1.6, ms=5.5,
                    markerfacecolor=fill, markeredgecolor=color, label=lab)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("平均预测概率 (置信度)")
    ax.set_ylabel("实际漏洞样本比例")
    ax.set_title("(a) 可靠性图：温度缩放前后 (devign_custom, 15 分箱)")
    ax.legend(loc="upper left", fontsize=8.6)
    # histogram inset of HT probabilities
    ins = ax.inset_axes([0.64, 0.07, 0.33, 0.24])
    ins.hist(raw["unixcoder_headtail"], bins=30, color=PALETTE["sky"], alpha=0.9)
    ins.set_title("Head+Tail 概率分布", fontsize=7.8, fontweight="normal")
    ins.tick_params(labelsize=6.8)
    ins.grid(False)

    # (b) threshold sensitivity
    ax = axes[0, 1]
    for ds, color, lab in [("devign_custom", PALETTE["blue"], "Devign (45.56%)"),
                           ("bigvul_imbalanced", PALETTE["coral"], "Big-Vul (3.10%)")]:
        sw = sweeps[(ds, "raw")]
        t = [r["threshold"] for r in sw]
        ax.plot(t, [r["f1"] for r in sw], "-", marker="o", ms=4, color=color, lw=2.0, label=f"{lab} F1")
        ax.plot(t, [r["precision"] for r in sw], "--", color=color, lw=1.4, label=f"{lab} Precision")
        ax.plot(t, [r["recall"] for r in sw], ":", color=color, lw=1.8, label=f"{lab} Recall")
    m = thr["devign_custom"]["raw"]["modes_coarse"]
    for mk, c, txt in [("high_recall_audit", PALETTE["teal"], "审计"), ("balanced_optimal_f1", PALETTE["purple"], "F1*"),
                       ("precision_first_ci_gate", PALETTE["darkgray"], "门禁")]:
        tau = m[mk]["threshold"]
        ax.axvline(tau, color=c, lw=1.0, alpha=0.65)
        ax.text(tau, 1.015, f"{txt}\nτ={tau:.2f}", ha="center", va="bottom", fontsize=8.0, color=c)
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("判定阈值 τ (Head+Tail 原始概率；竖线为 Devign 三种运行模式)")
    ax.set_ylabel("指标值")
    ax.set_title("(b) 阈值敏感性：平衡 Devign vs. 非平衡 Big-Vul", pad=30)
    ax.legend(loc="lower left", fontsize=8.2, ncol=2, bbox_to_anchor=(0.01, 0.11), columnspacing=1.0)

    # (c) ensemble vs single models
    ax = axes[1, 0]
    items = [("HT", results["single_models_ts"]["unixcoder_headtail"]),
             ("SW", results["single_models_ts"]["unixcoder_sliding3x512"]),
             ("Frozen", results["single_models_ts"]["frozen_unixcoder_chunk3_mlp"]),
             ("投票-3", ens["soft_vote3_ts"]), ("FT-2", ens["finetune2_ts"]),
             ("加权-3", ens["oof_weighted3_auc"])]
    colors = [PALETTE["blue"], PALETTE["sky"], PALETTE["slate"], PALETTE["teal"], PALETTE["amber"], PALETTE["red"]]
    groups = [("overall", "acc", "Overall\nAcc"), ("overall", "f1", "Overall\nF1"), ("overall", "roc_auc", "Overall\nROC-AUC"),
              ("long_gt512", "acc", ">512\nAcc"), ("long_gt512", "f1", ">512\nF1"), ("long_gt512", "roc_auc", ">512\nROC-AUC")]
    x = np.arange(len(groups))
    wbar = 0.135
    for i, ((nm, mm), c) in enumerate(zip(items, colors)):
        vals = [100 * mm[s][k] for s, k, _ in groups]
        bars = ax.bar(x + (i - 2.5) * wbar, vals, wbar, color=c, label=nm, edgecolor="white", lw=0.5)
        if nm in ("HT", "投票-3", "加权-3"):
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7.0, color=c, fontweight="bold" if nm == "加权-3" else "normal", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([g[2] for g in groups])
    allv = [100 * mm[s][k] for _, mm in items for s, k, _ in groups]
    ax.set_ylim(max(0, min(allv) - 8), max(allv) + 10.5)
    ax.set_ylabel("指标值 (%)")
    ax.set_title("(c) 异构多模型融合 vs. 单模型 (OOF-TS 概率, τ=0.5)")
    ax.legend(ncol=6, loc="upper center", fontsize=8.2, columnspacing=0.9, handlelength=1.2)
    ax.axvline(2.5, color=PALETTE["slate"], lw=0.8, ls=":")

    # (d) complementarity heatmap
    ax = axes[1, 1]
    labels = ["Head+Tail", "Sliding 3×512", "Frozen Chunk3"]
    comp = ens["complementarity"]
    M = np.full((3, 3), np.nan)
    txt = [["" for _ in range(3)] for _ in range(3)]
    for i, a in enumerate(ENS_MEMBERS):
        M[i, i] = comp["error_rate"][a]
        txt[i][i] = f"错误率\n{100 * M[i, i]:.1f}%"
    for (i, a), (j, b) in itertools.combinations(list(enumerate(ENS_MEMBERS)), 2):
        pw = comp["pairwise"][f"{a}|{b}"]
        M[i, j] = pw["disagreement"]
        M[j, i] = pw["double_fault"]
        txt[i][j] = f"分歧率\n{100 * pw['disagreement']:.1f}%\nr={pw['prob_pearson_r']:.2f}"
        txt[j][i] = f"双错率\n{100 * pw['double_fault']:.1f}%\nOracle {100 * pw['oracle_acc']:.1f}%"
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=max(0.48, np.nanmax(M)))
    for i in range(3):
        for j in range(3):
            is_dark = M[i, j] > 0.29
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=9.0,
                    fontweight="bold" if is_dark else "medium",
                    color="white" if is_dark else "#1B263B")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("比例", fontsize=9)
    ax.set_title("(d) 两两预测互补性 (上三角: 分歧率 / 下三角: 双错率)")
    ax.set_xlabel(f"三模型 Oracle 准确率 {100 * comp['oracle_acc_any_of_3']:.1f}%，三者同错 {100 * comp['all_three_wrong']:.1f}%")

    fig.savefig(OUT / "fig8_calibration_and_ensemble.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig8_calibration_and_ensemble.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_summary(results, T_star) -> None:
    ts = results["temperature_scaling"]
    print(f"T* (Head+Tail) = {T_star:.4f}")
    for k, v in ts.items():
        b, a = v["before"]["overall"], v["after_oof_ts"]["overall"]
        print(f"{k:30s} T={v['mean_T']:.4f}±{v['sd_T']:.4f} global={v['global_T_full_fit']:.4f} "
              f"ECE {b['ece']:.4f}->{a['ece']:.4f} MCE {b['mce']:.4f}->{a['mce']:.4f} "
              f"Brier {b['brier']:.4f}->{a['brier']:.4f} NLL {b['nll']:.4f}->{a['nll']:.4f} "
              f"AUC {b['roc_auc']:.4f}->{a['roc_auc']:.4f} acc {b['acc']:.4f}->{a['acc']:.4f} dAUCfold={v['max_per_fold_auc_change']:.2e}")
    th = results["threshold_sensitivity"]
    for ds in ["devign_custom", "bigvul_imbalanced"]:
        for vn in ["raw", "ts_calibrated"]:
            e = th[ds][vn]
            print(f"[{ds}/{vn}] AUC={e['auc']:.4f} PR={e['pr_auc']:.4f} ECE={e['ece']:.4f} Brier={e['brier']:.4f}")
            for mk, r in e["modes_coarse"].items():
                print(f"   {mk:25s} tau={r['threshold']:.2f} acc={r['acc']:.4f} P={r['precision']:.4f} "
                      f"R={r['recall']:.4f} F1={r['f1']:.4f} FPR={r['fpr']:.4f} flag={r['flag_rate']:.4f}")
            for mk, r in e["modes_fine"].items():
                print(f"   fine {mk:20s} tau={r['threshold']:.2f} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} FPR={r['fpr']:.4f}")
    print("bigvul prior-shift:", {k: v for k, v in th["bigvul_imbalanced"]["prior_shift_corrected"].items() if k != "note"})
    print("devign OOF-F1 tau:", th["devign_custom"]["oof_selected_f1_threshold"]["fold_taus"],
          {k: round(v, 4) for k, v in th["devign_custom"]["oof_selected_f1_threshold"]["metrics"].items() if isinstance(v, float)})
    ens = results["ensemble"]
    rows = [(k, results["single_models_ts"][k]) for k in results["single_models_ts"]] + \
           [(k, ens[k]) for k in ens if k != "complementarity"]
    for k, m in rows:
        s = " | ".join(f"{sub}: A={m[sub]['acc']:.4f} P={m[sub]['precision']:.4f} R={m[sub]['recall']:.4f} "
                       f"F1={m[sub]['f1']:.4f} AUC={m[sub]['roc_auc']:.4f} PR={m[sub]['pr_auc']:.4f} "
                       f"ECE={m[sub]['ece']:.4f} B={m[sub]['brier']:.4f}"
                       for sub in ["overall", "short_le512", "long_gt512"])
        print(f"{k:28s} {s}")
    for k in ["oof_weighted3_auc", "oof_weighted3_f1"]:
        print(k, "mean_w", np.round(ens[k]["weights"]["mean_w"], 3), "sd", np.round(ens[k]["weights"]["sd_w"], 3),
              ens[k]["weights"].get("fold_tau"))
    print("complementarity", json.dumps(ens["complementarity"], indent=1))
    print(f"runtime {results['meta']['runtime_sec']} s")


if __name__ == "__main__":
    main()
