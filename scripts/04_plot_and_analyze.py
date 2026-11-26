#!/usr/bin/env python3
"""Generate publication-grade thesis tables, 300-DPI PNG + PDF figures, and case studies.

Outputs produced exclusively by this script:
  - results/tables/tab1_dataset_summary.{csv,md}
  - results/tables/tab2_frozen_comparison.{csv,md}
  - results/tables/tab3_frozen_vs_finetune.{csv,md}
  - results/tables/tab4_longcode_ablation.{csv,md}
  - results/tables/tab5_cross_dataset_generalization.{csv,md}
  - results/figures/fig1_token_length_dist.{png,pdf}
  - results/figures/fig2_frozen_classifiers.{png,pdf}
  - results/figures/fig3_frozen_vs_finetune.{png,pdf}
  - results/figures/fig4_training_curves.{png,pdf}
  - results/figures/fig5_longcode_ablation.{png,pdf}
  - results/figures/fig6_confusion_and_roc.{png,pdf}
  - results/figures/fig7_cross_dataset_and_cwe.{png,pdf}
  - results/cases/web_demo_cases.json
  - results/cases/error_analysis_cases.md

Run locally on CPU with:
    uv run python scripts/04_plot_and_analyze.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vuldetect.inference import VulnerabilityDetector  # noqa: E402


# ---------------------------------------------------------------------------
# Aesthetic & Font Configuration
# ---------------------------------------------------------------------------
PALETTE = {
    "navy": "#1D3557",
    "blue": "#2B6CB0",
    "sky": "#4EA8DE",
    "teal": "#2A9D8F",
    "amber": "#E9C46A",
    "orange": "#F4A261",
    "coral": "#E76F51",
    "red": "#C1121F",
    "purple": "#6D597A",
    "slate": "#5C677D",
    "lightgray": "#E9ECEF",
    "darkgray": "#343A40",
}


def configure_matplotlib_fonts() -> str:
    """Configure clean CJK sans-serif font if available, else crisp academic English."""
    cjk_candidates = [
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc"),
        Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
    ]
    for p in cjk_candidates:
        if p.exists():
            fm.fontManager.addfont(str(p))

    available_names = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for name in ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "SimHei"]:
        if name in available_names:
            chosen = name
            break

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.edgecolor": "#495057",
            "axes.linewidth": 0.9,
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#DEE2E6",
        }
    )
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
        return chosen
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return "DejaVu Sans"


def save_dual_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Save figure in both 300-DPI PNG and vector PDF formats."""
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figure] Saved {png_path.relative_to(ROOT)} and {pdf_path.relative_to(ROOT)}")


def df_to_markdown(df: pd.DataFrame) -> str:
    """Format DataFrame as clean GitHub-flavored Markdown table without extra dependencies."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("|", "\\|") for c in df.columns]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows]) + "\n"


def write_table_pair(
    csv_df: pd.DataFrame,
    md_text: str,
    tables_dir: Path,
    stem: str,
) -> None:
    """Write paired CSV and Markdown table files."""
    csv_path = tables_dir / f"{stem}.csv"
    md_path = tables_dir / f"{stem}.md"
    csv_df.to_csv(csv_path, index=False, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[Table] Saved {csv_path.relative_to(ROOT)} and {md_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 1. Generate Thesis Tables (results/tables/tab1..tab5.{csv,md})
# ---------------------------------------------------------------------------
def build_tab1_dataset_summary(ds_stats: dict[str, Any], tables_dir: Path) -> None:
    dev = ds_stats["devign"]
    clean = dev["cleaning_summary"]
    off = dev["official_splits"]
    cus = dev["custom_splits"]
    ec = ds_stats["eval_cross"]
    ld = ds_stats["length_distributions"]

    def tok_triplet(ds_key: str, tok_key: str) -> tuple[str, str, str]:
        if ds_key not in ld:
            return ("-", "-", "-")
        t = ld[ds_key]["tokenizers"][tok_key]
        return (
            f"{t['median']:.1f}",
            f"{t['p90']:.1f}",
            f"{t['gt_512_ratio'] * 100:.2f}%",
        )

    # Note: devign_official shares the 27,318 raw functions; compute exact official token stats if needed or report split/corpus stats
    rows = []

    def add_row(
        dataset_label: str,
        split_label: str,
        total_n: int,
        vul_n: int,
        benign_n: int,
        pos_pct: float,
        ld_key: str,
        note: str,
    ) -> None:
        cb_med, cb_p90, cb_gt = tok_triplet(ld_key, "codebert-base")
        gcb_med, gcb_p90, gcb_gt = tok_triplet(ld_key, "graphcodebert-base")
        ux_med, ux_p90, ux_gt = tok_triplet(ld_key, "unixcoder-base")
        rows.append(
            {
                "数据集": dataset_label,
                "划分/子集": split_label,
                "样本总数": total_n,
                "漏洞样本数": vul_n,
                "正常样本数": benign_n,
                "漏洞占比(%)": f"{pos_pct:.2f}%",
                "CodeBERT 中位数/P90/>512": f"{cb_med} / {cb_p90} / {cb_gt}" if cb_med != "-" else "-",
                "GraphCodeBERT 中位数/P90/>512": f"{gcb_med} / {gcb_p90} / {gcb_gt}" if gcb_med != "-" else "-",
                "UniXcoder 中位数/P90/>512": f"{ux_med} / {ux_p90} / {ux_gt}" if ux_med != "-" else "-",
                "说明": note,
            }
        )

    raw_vul = off["train"]["vul_count"] + off["valid"]["vul_count"] + off["test"]["vul_count"]
    raw_ben = off["train"]["benign_count"] + off["valid"]["benign_count"] + off["test"]["benign_count"]
    add_row(
        "Devign (原始总计)",
        "Official 全量合并",
        clean["raw_total_rows"],
        raw_vul,
        raw_ben,
        raw_vul / clean["raw_total_rows"] * 100,
        "",
        "含跨划分重叠哈希 22 组、标签冲突哈希 86 组(172 条)+同标签重复 4 条",
    )
    for sp_name, cn_label in [("train", "Official-Train"), ("valid", "Official-Valid"), ("test", "Official-Test")]:
        sp = off[sp_name]
        add_row(
            "Devign (官方划分)",
            cn_label,
            sp["rows"],
            sp["vul_count"],
            sp["benign_count"],
            sp["vul_ratio"] * 100,
            "",
            "CodeXGLUE 官方基准划分",
        )
    add_row(
        "Devign (清洗去重总计)",
        "Custom 全量 (8:1:1)",
        clean["clean_deduplicated_rows"],
        clean["clean_vul_count"],
        clean["clean_benign_count"],
        clean["clean_vul_ratio"] * 100,
        "devign_custom",
        "剔除 176 条冲突/重复样本，QEMU 17,495 + FFmpeg 9,647，跨集零哈希泄漏",
    )
    for sp_name, cn_label, ldk in [
        ("train", "Custom-Train (80%)", "devign_custom_train"),
        ("valid", "Custom-Valid (10%)", "devign_custom_valid"),
        ("test", "Custom-Test (10%)", "devign_custom_test"),
    ]:
        sp = cus[sp_name]
        add_row(
            "Devign (自主划分)",
            cn_label,
            sp["rows"],
            sp["vul_count"],
            sp["benign_count"],
            sp["vul_ratio"] * 100,
            ldk,
            "分层随机抽样 (seed=42)，norm_hash 零重叠",
        )

    pv = ec["primevul_paired_test"]
    add_row(
        "PrimeVul Paired",
        "跨库成对测试集",
        pv["rows"],
        pv["vul_count"],
        pv["benign_count"],
        50.00,
        "primevul_paired_test",
        f"435 对真实漏洞与补丁修复函数 ({pv['unique_projects']} 个项目, {pv['unique_cwes']} 类 CWE)",
    )
    ju = ec["juliet_samples"]
    add_row(
        "Juliet C/C++ 1.3 (Raw)",
        "8 类典型 CWE (原始)",
        ju["rows"],
        ju["vul_count"],
        ju["benign_count"],
        50.00,
        "juliet_samples_raw",
        "每类 CWE 各 30 bad + 30 goodG2B/B2G，含原始函数名与注释",
    )
    add_row(
        "Juliet C/C++ 1.3 (Clean)",
        "8 类典型 CWE (去标识符)",
        ju["rows"],
        ju["vul_count"],
        ju["benign_count"],
        50.00,
        "juliet_samples_clean",
        "剥离注释并匿名化 bad/good/CWE 标识符，消除符号泄漏",
    )
    bv_imb = ec["bigvul"]["bigvul_test_imb"]
    add_row(
        "Big-Vul Imbalanced",
        "真实极度不平衡测试集",
        bv_imb["rows"],
        bv_imb["vul_count"],
        bv_imb["benign_count"],
        bv_imb["vul_ratio"] * 100,
        "bigvul_test_imb",
        "保持原始测试集 3.10% 真实漏洞比例的分层子集",
    )
    bv_pair = ec["bigvul"]["bigvul_paired_cases"]
    add_row(
        "Big-Vul CVE Pairs",
        "CVE 补丁前后对比库",
        bv_pair["rows"] * 2,
        bv_pair["rows"],
        bv_pair["rows"],
        50.00,
        "",
        f"150 组含 CVE/CWE 与修复前后代码的真实补丁对 ({bv_pair['unique_projects']} 个项目)",
    )

    df = pd.DataFrame(rows)
    md = (
        "# 表 3-1 实验数据集清洗、划分规模与多分词器 Token 长度统计汇总\n\n"
        "> 注：CodeBERT 与 GraphCodeBERT 共享相同的 RoBERTa BPE 词表，故两者的子词切分长度统计完全一致；"
        "UniXcoder 采用跨模态统一 BPE 词表，在 C/C++ 操作符与指针语法上编码效率显著更高（Devign 超 512 比例由 48.26% 降至 37.31%）。\n\n"
        + df_to_markdown(df)
    )
    write_table_pair(df, md, tables_dir, "tab1_dataset_summary")


def build_tab2_frozen_comparison(frozen_df: pd.DataFrame, tables_dir: Path) -> None:
    enc_map = {
        "codebert": "CodeBERT",
        "graphcodebert": "GraphCodeBERT",
        "unixcoder": "UniXcoder",
    }
    pool_map = {
        "cls": "[CLS]",
        "mean": "Mean Pooling",
        "seq16": "Seq-16 Segments",
        "chunk3_mean_max": "Chunk3 Mean+Max (3×512)",
        "chunk3_seq32": "Chunk3 Seq-32 (3×512)",
    }
    split_order = {"devign_custom": 0, "devign_official": 1}
    enc_order = {"codebert": 0, "graphcodebert": 1, "unixcoder": 2}
    pool_order = {"cls": 0, "mean": 1, "seq16": 2, "chunk3_mean_max": 3, "chunk3_seq32": 4}
    clf_order = {"LogisticRegression": 0, "MLP": 1, "GatedResMLP": 2, "BiGRU_Attn": 3}

    df_sorted = frozen_df.copy()
    df_sorted["_so"] = df_sorted["split"].map(split_order)
    df_sorted["_eo"] = df_sorted["encoder"].map(enc_order)
    df_sorted["_po"] = df_sorted["pooling"].map(pool_order)
    df_sorted["_co"] = df_sorted["classifier"].map(clf_order)
    df_sorted = df_sorted.sort_values(["_so", "_eo", "_po", "_co"]).reset_index(drop=True)

    out_rows = []
    for _, r in df_sorted.iterrows():
        out_rows.append(
            {
                "数据集划分": "Custom (8:1:1)" if r["split"] == "devign_custom" else "Official (CodeXGLUE)",
                "冻结编码器": enc_map.get(r["encoder"], r["encoder"]),
                "池化表示": pool_map.get(r["pooling"], r["pooling"]),
                "下游分类器": r["classifier"],
                "可训练参数量": f"{int(r['num_params']):,}",
                "Val F1(%)": f"{r['val_f1'] * 100:.2f}",
                "Test Acc(%)": f"{r['test_accuracy'] * 100:.2f}",
                "Precision(%)": f"{r['test_precision'] * 100:.2f}",
                "Recall(%)": f"{r['test_recall'] * 100:.2f}",
                "F1(%)": f"{r['test_f1'] * 100:.2f}",
                "ROC-AUC(%)": f"{r['test_roc_auc'] * 100:.2f}",
                "PR-AUC(%)": f"{r['test_pr_auc'] * 100:.2f}",
                "端到端吞吐(samples/s)": f"{r['end_to_end_samples_per_sec']:.1f}",
            }
        )

    out_df = pd.DataFrame(out_rows)
    custom_md_df = out_df[out_df["数据集划分"] == "Custom (8:1:1)"].drop(columns=["数据集划分"])
    official_md_df = out_df[out_df["数据集划分"] == "Official (CodeXGLUE)"].drop(columns=["数据集划分"])

    md = (
        "# 表 4-1 实验一：冻结预训练代码编码器 × 池化策略 × 轻量分类头全矩阵对比结果\n\n"
        "## （a）自主去重划分（`devign_custom`，Test $n = 2,715$）\n\n"
        + df_to_markdown(custom_md_df)
        + "\n## （b）CodeXGLUE 官方划分（`devign_official`，Test $n = 2,732$）\n\n"
        + df_to_markdown(official_md_df)
    )
    write_table_pair(out_df, md, tables_dir, "tab2_frozen_comparison")


def build_tab3_frozen_vs_finetune(
    frozen_df: pd.DataFrame,
    ft_json: dict[str, Any],
    th_json: dict[str, Any],
    tables_dir: Path,
) -> None:
    ft_runs = {r["run_id"]: r for r in ft_json["runs"]}
    fr_map = {r["exp_id"]: r for _, r in frozen_df.iterrows()}

    rows = []

    def add_entry(
        split_label: str,
        model_label: str,
        paradigm: str,
        strategy: str,
        acc: float,
        prec: float | None,
        rec: float | None,
        f1: float | None,
        auc: float | None,
        pr_auc: float | None,
        speed: str,
        note: str,
    ) -> None:
        rows.append(
            {
                "评测划分": split_label,
                "模型底座 / 基线": model_label,
                "训练范式": paradigm,
                "截断与池化": strategy,
                "Test Acc(%)": f"{acc * 100:.2f}",
                "Precision(%)": f"{prec * 100:.2f}" if prec is not None else "-",
                "Recall(%)": f"{rec * 100:.2f}" if rec is not None else "-",
                "F1(%)": f"{f1 * 100:.2f}" if f1 is not None else "-",
                "ROC-AUC(%)": f"{auc * 100:.2f}" if auc is not None else "-",
                "PR-AUC(%)": f"{pr_auc * 100:.2f}" if pr_auc is not None else "-",
                "推理吞吐(samples/s)": speed,
                "对比说明": note,
            }
        )

    # Part A: devign_custom Frozen vs Fine-tune
    r = fr_map["devign_custom__codebert__cls__LogisticRegression"]
    add_entry(
        "Custom (8:1:1)", "CodeBERT", "冻结特征 + LR", "Head-512 ([CLS])",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "CodeBERT 冻结线性探针最优准确率基线",
    )
    r = fr_map["devign_custom__codebert__cls__MLP"]
    add_entry(
        "Custom (8:1:1)", "CodeBERT", "冻结特征 + MLP", "Head-512 ([CLS])",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "各向异性句向量导致非线性头偏向高召回",
    )
    r = ft_runs["A1_codebert_custom_head512"]
    add_entry(
        "Custom (8:1:1)", "CodeBERT", "端到端全量微调", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['eval_samples_per_sec']:.1f}", "相比冻结 MLP 准确率 +16.65%，ROC-AUC +14.39%",
    )

    r = fr_map["devign_custom__graphcodebert__cls__MLP"]
    add_entry(
        "Custom (8:1:1)", "GraphCodeBERT", "冻结特征 + MLP", "Head-512 ([CLS])",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "无预训练 pooler，取 last_hidden_state[:,0]",
    )
    r = fr_map["devign_custom__graphcodebert__seq16__BiGRU_Attn"]
    add_entry(
        "Custom (8:1:1)", "GraphCodeBERT", "冻结序列 + BiGRU-Attn", "Head-512 (Seq-16)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "GraphCodeBERT 冻结态最优 AUC",
    )
    r = ft_runs["A2_graphcodebert_custom_head512"]
    ep4 = th_json["A2_graphcodebert_custom_head512"]["epochs"][3]
    add_entry(
        "Custom (8:1:1)", "GraphCodeBERT", "端到端全量微调", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['eval_samples_per_sec']:.1f}",
        f"按 Val F1 早停选中 Ep1；Ep4 Val Acc 达 {ep4['val_accuracy']*100:.2f}% / Val AUC {ep4['val_roc_auc']*100:.2f}%",
    )

    r = fr_map["devign_custom__unixcoder__cls__MLP"]
    add_entry(
        "Custom (8:1:1)", "UniXcoder", "冻结特征 + MLP", "Head-512 ([CLS])",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "单窗口冻结 MLP 最优 Val F1 模型",
    )
    r = fr_map["devign_custom__unixcoder__mean__MLP"]
    add_entry(
        "Custom (8:1:1)", "UniXcoder", "冻结特征 + MLP", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "与微调同池化方式的冻结直接对照基线",
    )
    r = fr_map["devign_custom__unixcoder__mean__GatedResMLP"]
    add_entry(
        "Custom (8:1:1)", "UniXcoder", "冻结特征 + GatedResMLP", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "单窗口冻结全矩阵最高 ROC-AUC (70.44%)",
    )
    r = fr_map["devign_custom__unixcoder__chunk3_mean_max__MLP"]
    add_entry(
        "Custom (8:1:1)", "UniXcoder", "冻结多段 + MLP", "Chunk3 (3×512 Mean+Max)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "冻结态最高测试准确率 (62.80%)",
    )
    r = ft_runs["A3_unixcoder_custom_head512"]
    add_entry(
        "Custom (8:1:1)", "UniXcoder", "端到端全量微调", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['eval_samples_per_sec']:.1f}", "相比同池化冻结 MLP 准确率 +4.86%，ROC-AUC +5.27%",
    )
    r = ft_runs["B2_unixcoder_custom_headtail"]
    add_entry(
        "Custom (8:1:1)", "UniXcoder (本文最优)", "端到端全量微调", "Head+Tail (256+256, Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['eval_samples_per_sec']:.1f}", "全实验最优检测器：Acc 69.47%，F1 66.56%，AUC 77.26%",
    )

    # Part B: devign_official CodeXGLUE Benchmark
    baselines = [
        ("BiLSTM (CodeXGLUE 文献)", 0.5937, "CodeXGLUE 官方基准（循环神经网络基线）"),
        ("TextCNN (CodeXGLUE 文献)", 0.6069, "CodeXGLUE 官方基准（局部卷积特征基线）"),
        ("RoBERTa (CodeXGLUE 文献)", 0.6105, "CodeXGLUE 官方基准（自然语言预训练基线）"),
        ("CodeBERT (CodeXGLUE 官方微调)", 0.6208, "Lu 等 (2021) 官方公布的 CodeBERT 全量微调基线"),
        ("PLBART (文献公开基线)", 0.6318, "Ahmad 等 (2021) 生成式代码预训练微调基线"),
        ("CoTexT (文献公开基线)", 0.6662, "Phan 等 (2021) T5 架构代码序列微调基线"),
    ]
    for b_name, b_acc, b_note in baselines:
        add_entry("Official (CodeXGLUE)", b_name, "文献公开结果", "官方设置", b_acc, None, None, None, None, None, "-", b_note)

    r = fr_map["devign_official__unixcoder__mean__MLP"]
    add_entry(
        "Official (CodeXGLUE)", "UniXcoder (本文冻结)", "冻结特征 + MLP", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['end_to_end_samples_per_sec']:.1f}", "无需反向传播微调即超越 RoBERTa (61.05%)，逼近官方 CodeBERT",
    )
    r = ft_runs["A4_unixcoder_official_head512"]
    add_entry(
        "Official (CodeXGLUE)", "UniXcoder (本文微调)", "端到端全量微调", "Head-512 (Mean)",
        r["test_accuracy"], r["test_precision"], r["test_recall"], r["test_f1"], r["test_roc_auc"], r["test_pr_auc"],
        f"{r['eval_samples_per_sec']:.1f}", "较官方 CodeBERT (62.08%) 提升 +5.60%，超越 CoTexT +1.06%",
    )

    df = pd.DataFrame(rows)
    md_custom = df[df["评测划分"] == "Custom (8:1:1)"].drop(columns=["评测划分"])
    md_off = df[df["评测划分"] == "Official (CodeXGLUE)"].drop(columns=["评测划分"])
    md = (
        "# 表 4-2 实验二（上）：冻结特征与端到端微调性能对比及 CodeXGLUE 官方基准对照\n\n"
        "## （a）`devign_custom` 上冻结轻量分类器与端到端微调对比\n\n"
        + df_to_markdown(md_custom)
        + "\n## （b）`devign_official` 上与 CodeXGLUE 公开文献基线公平对比\n\n"
        + df_to_markdown(md_off)
    )
    write_table_pair(df, md, tables_dir, "tab3_frozen_vs_finetune")


def build_tab4_longcode_ablation(
    abl_df: pd.DataFrame,
    frozen_json: dict[str, Any],
    ft_json: dict[str, Any],
    tables_dir: Path,
) -> None:
    ft_runs = {r["run_id"]: r for r in ft_json["runs"]}
    fr_runs = {r["exp_id"]: r for r in frozen_json["devign_experiments"]}

    rows = []

    def add_frozen_subgroup_rows(exp_id: str, label: str) -> None:
        r = fr_runs[exp_id]
        sg = r["length_subgroups"]
        speed = f"{r['end_to_end_samples_per_sec']:.1f}"
        rows.append(
            {
                "训练范式": "冻结特征 + MLP",
                "长代码处理策略": label,
                "测试子集": "Overall (全量 n=2,715)",
                "样本数": 2715,
                "漏洞占比(%)": "45.56%",
                "Acc(%)": f"{r['test_accuracy'] * 100:.2f}",
                "Precision(%)": f"{r['test_precision'] * 100:.2f}",
                "Recall(%)": f"{r['test_recall'] * 100:.2f}",
                "F1(%)": f"{r['test_f1'] * 100:.2f}",
                "ROC-AUC(%)": f"{r['test_roc_auc'] * 100:.2f}",
                "PR-AUC(%)": f"{r['test_pr_auc'] * 100:.2f}",
                "TP/FP/TN/FN": f"{r['tp']}/{r['fp']}/{r['tn']}/{r['fn']}",
                "推理吞吐(samples/s)": speed,
            }
        )
        for sub_key, sub_label, pos_r in [
            ("le_512", "<=512 Tokens (n=1,694)", "43.33%"),
            ("gt_512", ">512 Tokens (n=1,021)", "49.27%"),
        ]:
            s = sg[sub_key]
            rows.append(
                {
                    "训练范式": "冻结特征 + MLP",
                    "长代码处理策略": label,
                    "测试子集": sub_label,
                    "样本数": sg[f"{sub_key}_count"],
                    "漏洞占比(%)": pos_r,
                    "Acc(%)": f"{s['accuracy'] * 100:.2f}",
                    "Precision(%)": f"{s['precision'] * 100:.2f}",
                    "Recall(%)": f"{s['recall'] * 100:.2f}",
                    "F1(%)": f"{s['f1'] * 100:.2f}",
                    "ROC-AUC(%)": f"{s['roc_auc'] * 100:.2f}",
                    "PR-AUC(%)": f"{s['pr_auc'] * 100:.2f}",
                    "TP/FP/TN/FN": f"{s['tp']}/{s['fp']}/{s['tn']}/{s['fn']}",
                    "推理吞吐(samples/s)": speed,
                }
            )

    add_frozen_subgroup_rows("devign_custom__unixcoder__mean__MLP", "Head-512 (单窗口直接截断)")
    add_frozen_subgroup_rows("devign_custom__unixcoder__chunk3_mean_max__MLP", "Chunk3 Mean+Max (3×512, stride=256)")

    subset_map = {
        "overall": "Overall (全量 n=2,715)",
        "<=512_tokens": "<=512 Tokens (n=1,694)",
        ">512_tokens": ">512 Tokens (n=1,021)",
    }
    for _, r in abl_df.iterrows():
        speed = f"{ft_runs[r['run_id']]['eval_samples_per_sec']:.1f}"
        rows.append(
            {
                "训练范式": "端到端全量微调",
                "长代码处理策略": r["strategy_label"],
                "测试子集": subset_map.get(r["subset"], r["subset"]),
                "样本数": int(r["n_samples"]),
                "漏洞占比(%)": f"{r['pos_ratio'] * 100:.2f}%",
                "Acc(%)": f"{r['accuracy'] * 100:.2f}",
                "Precision(%)": f"{r['precision'] * 100:.2f}",
                "Recall(%)": f"{r['recall'] * 100:.2f}",
                "F1(%)": f"{r['f1'] * 100:.2f}",
                "ROC-AUC(%)": f"{r['roc_auc'] * 100:.2f}",
                "PR-AUC(%)": f"{r['pr_auc'] * 100:.2f}",
                "TP/FP/TN/FN": f"{int(r['tp'])}/{int(r['fp'])}/{int(r['tn'])}/{int(r['fn'])}",
                "推理吞吐(samples/s)": speed,
            }
        )

    df = pd.DataFrame(rows)
    md = (
        "# 表 4-3 实验二（下）：UniXcoder 超长函数截断与多段聚合策略消融实验（`devign_custom`）\n\n"
        "> 注：按 UniXcoder 子词长度划分，`devign_custom` 测试集含短中函数（`<=512` tokens）1,694 条（占 62.39%），"
        "超长函数（`>512` tokens）1,021 条（占 37.61%）。`Head+Tail (256+256)` 在保持与 `Head-512` 相同单窗口推理速度（143.9 samples/s）的同时，"
        "将 `>512` 超长子集准确率由 57.39% 大幅提升至 62.98%（+5.58%），ROC-AUC 由 62.98% 提升至 68.93%（+5.95%）。\n\n"
        + df_to_markdown(df)
    )
    write_table_pair(df, md, tables_dir, "tab4_longcode_ablation")


def build_tab5_cross_dataset_generalization(
    frozen_json: dict[str, Any],
    cdm_json: dict[str, Any],
    tables_dir: Path,
) -> None:
    fr_c = frozen_json["cross_dataset_evaluation"]
    fr_c3 = frozen_json["cross_dataset_chunk3_mlp"]
    fa = cdm_json["formatting_artifact_ablation"]

    main_rows = []

    def add_main(
        ds_name: str,
        model_name: str,
        n_samp: int,
        pos_pct: str,
        acc: float,
        prec: float,
        rec: float,
        f1: float,
        auc: float,
        pr_auc: float,
        extra: str,
    ) -> None:
        main_rows.append(
            {
                "目标跨库评测集": ds_name,
                "模型与推理配置": model_name,
                "样本数": n_samp,
                "正例占比": pos_pct,
                "Acc(%)": f"{acc * 100:.2f}",
                "Precision(%)": f"{prec * 100:.2f}",
                "Recall(%)": f"{rec * 100:.2f}",
                "F1(%)": f"{f1 * 100:.2f}",
                "ROC-AUC(%)": f"{auc * 100:.2f}",
                "PR-AUC(%)": f"{pr_auc * 100:.2f}",
                "成对评测 / 关键指标": extra,
            }
        )

    # Juliet
    jr_ft = cdm_json["juliet"]["raw_func"]
    jc_ft = cdm_json["juliet"]["anonymized_func_clean"]
    add_main(
        "Juliet Raw (含原始标识符)", "微调 UniXcoder (Head+Tail, 未做行距自适应)",
        480, "50.00%", fa["juliet_raw_unadapted"]["accuracy"], fa["juliet_raw_unadapted"]["precision"],
        fa["juliet_raw_unadapted"]["recall"], fa["juliet_raw_unadapted"]["f1"],
        fa["juliet_raw_unadapted"]["roc_auc"], fa["juliet_raw_unadapted"]["pr_auc"],
        "单换行格式伪影导致全判正例 (TP=240, FP=240)",
    )
    add_main(
        "Juliet Raw (含原始标识符)", "微调 UniXcoder (Head+Tail, 行距自适应)",
        480, "50.00%", jr_ft["accuracy"], jr_ft["precision"], jr_ft["recall"], jr_ft["f1"],
        jr_ft["roc_auc"], jr_ft["pr_auc"], "CWE-476 AUC 91.00%, CWE-121 AUC 80.11%",
    )
    add_main(
        "Juliet Clean (去注释/匿名化)", "冻结 UniXcoder ([CLS] + MLP)",
        480, "50.00%", fr_c["juliet_clean"]["accuracy"], fr_c["juliet_clean"]["precision"],
        fr_c["juliet_clean"]["recall"], fr_c["juliet_clean"]["f1"],
        fr_c["juliet_clean"]["roc_auc"], fr_c["juliet_clean"]["pr_auc"],
        "冻结表征对局部合成语法偏差敏感度较低",
    )
    add_main(
        "Juliet Clean (去注释/匿名化)", "冻结 UniXcoder (Chunk3 Mean+Max + MLP)",
        480, "50.00%", fr_c3["juliet_clean"]["accuracy"], fr_c3["juliet_clean"]["precision"],
        fr_c3["juliet_clean"]["recall"], fr_c3["juliet_clean"]["f1"],
        fr_c3["juliet_clean"]["roc_auc"], fr_c3["juliet_clean"]["pr_auc"],
        "跨库洁净合成集最高准确率 (62.71%), CWE-415 F1 83.87%",
    )
    add_main(
        "Juliet Clean (去注释/匿名化)", "微调 UniXcoder (Head+Tail, 行距自适应)",
        480, "50.00%", jc_ft["accuracy"], jc_ft["precision"], jc_ft["recall"], jc_ft["f1"],
        jc_ft["roc_auc"], jc_ft["pr_auc"], "CWE-415 AUC 67.22%, CWE-476 AUC 65.72%, CWE-78 域偏移 26.44%",
    )

    # PrimeVul Paired
    pv_fr = fr_c["primevul_paired_test"]
    pv_fr_pw = pv_fr["pairwise"]
    pv_ft = cdm_json["primevul_paired"]
    pv_ft_pw = pv_ft["pairwise"]
    pv_un = fa["primevul_paired_unadapted"]
    add_main(
        "PrimeVul Paired (435 对)", "微调 UniXcoder (未做行距自适应对照)",
        870, "50.00%", pv_un["accuracy"], pv_un["precision"], pv_un["recall"], pv_un["f1"],
        pv_un["roc_auc"], pv_un["pr_auc"],
        "P-C=0.00%, P-V=100.00%, P-B=0.00%, P-R=0.00% (格式伪影饱和)",
    )
    add_main(
        "PrimeVul Paired (435 对)", "冻结 UniXcoder ([CLS] + MLP)",
        870, "50.00%", pv_fr["accuracy"], pv_fr["precision"], pv_fr["recall"], pv_fr["f1"],
        pv_fr["roc_auc"], pv_fr["pr_auc"],
        f"P-C={pv_fr_pw['P-C']*100:.2f}% (7对), P-V={pv_fr_pw['P-V']*100:.2f}%, P-B={pv_fr_pw['P-B']*100:.2f}%, P-R={pv_fr_pw['P-R']*100:.2f}%",
    )
    add_main(
        "PrimeVul Paired (435 对)", "微调 UniXcoder (Head+Tail, 行距自适应)",
        870, "50.00%", pv_ft["accuracy"], pv_ft["precision"], pv_ft["recall"], pv_ft["f1"],
        pv_ft["roc_auc"], pv_ft["pr_auc"],
        f"P-C={pv_ft_pw['P-C']*100:.2f}% (10对), P-V={pv_ft_pw['P-V']*100:.2f}%, P-B={pv_ft_pw['P-B']*100:.2f}%, P-R={pv_ft_pw['P-R']*100:.2f}%",
    )

    # Big-Vul Imbalanced & CVE Pairs
    bv_fr = fr_c["bigvul_test_imb"]
    bv_ft = cdm_json["bigvul_imbalanced"]
    add_main(
        "Big-Vul Imbalanced (极度不平衡)", "冻结 UniXcoder ([CLS] + MLP, thr=0.50)",
        4000, "3.10%", bv_fr["accuracy"], bv_fr["precision"], bv_fr["recall"], bv_fr["f1"],
        bv_fr["roc_auc"], bv_fr["pr_auc"],
        f"TP={bv_fr['tp']}, FP={bv_fr['fp']}, TN={bv_fr['tn']}, FN={bv_fr['fn']}",
    )
    for thr_k, thr_lbl in [("thr_0.30", "0.30"), ("thr_0.50", "0.50"), ("thr_0.70", "0.70"), ("thr_0.80", "0.80")]:
        ts = bv_ft["threshold_sensitivity"][thr_k]
        add_main(
            "Big-Vul Imbalanced (极度不平衡)", f"微调 UniXcoder (Head+Tail, thr={thr_lbl})",
            4000, "3.10%", ts["accuracy"], ts["precision"], ts["recall"], ts["f1"],
            ts["roc_auc"], ts["pr_auc"],
            f"TP={ts['tp']}, FP={ts['fp']}, TN={ts['tn']}, FN={ts['fn']}",
        )

    bvp_ft = cdm_json["bigvul_paired_cases"]
    bvp_fr = fr_c["bigvul_paired_cases"]
    add_main(
        "Big-Vul CVE Pairs (150 组补丁)", "冻结 UniXcoder ([CLS] + MLP)",
        300, "50.00%",
        (bvp_fr["detected_before_rate"] + (1.0 - bvp_fr["false_alarm_after_rate"])) / 2.0,
        bvp_fr["detected_before_rate"] / max(1e-9, bvp_fr["detected_before_rate"] + bvp_fr["false_alarm_after_rate"]),
        bvp_fr["detected_before_rate"],
        2 * bvp_fr["detected_before_rate"] / max(1e-9, 1.0 + bvp_fr["detected_before_rate"] + bvp_fr["false_alarm_after_rate"]),
        0.50, 0.50,
        f"P-C={bvp_fr['pairwise']['P-C']*100:.2f}% (5组), 补丁后概率下降占比 {bvp_fr['pct_prob_decreased']*100:.1f}%",
    )
    det_b = bvp_ft["detected_before_rate"]
    ben_a = bvp_ft["benign_after_rate"]
    fp_a = 1.0 - ben_a
    acc_bvp = (det_b + ben_a) / 2.0
    prec_bvp = det_b / max(1e-9, det_b + fp_a)
    f1_bvp = 2 * prec_bvp * det_b / max(1e-9, prec_bvp + det_b)
    add_main(
        "Big-Vul CVE Pairs (150 组补丁)", "微调 UniXcoder (Head+Tail, 行距自适应)",
        300, "50.00%", acc_bvp, prec_bvp, det_b, f1_bvp, 0.50, 0.50,
        f"P-C={bvp_ft['P-C']*100:.2f}% (6组), P-V={bvp_ft['P-V']*100:.2f}%, P-B={bvp_ft['P-B']*100:.2f}%, 补丁后概率下降占比 {bvp_ft['prob_decreased_rate']*100:.1f}%",
    )

    main_df = pd.DataFrame(main_rows)

    # Sub-table: Juliet Per-CWE Breakdown
    cwe_desc_map = {
        "CWE-121": "栈缓冲区溢出 (Stack Buffer Overflow)",
        "CWE-122": "堆缓冲区溢出 (Heap Buffer Overflow)",
        "CWE-134": "受控格式化字符串 (Uncontrolled Format String)",
        "CWE-190": "整数溢出或环绕 (Integer Overflow)",
        "CWE-415": "双重释放 (Double Free)",
        "CWE-416": "释放后重用 (Use After Free)",
        "CWE-476": "空指针解引用 (NULL Pointer Dereference)",
        "CWE-78": "OS 命令注入 (OS Command Injection)",
    }
    fr_c3_cwe = {item["cwe"]: item for item in fr_c3["juliet_clean"]["per_cwe"]}
    cwe_rows = []
    for item in cdm_json["juliet"]["per_cwe"]:
        cwe = item["cwe"]
        fc_item = fr_c3_cwe[cwe]
        cwe_rows.append(
            {
                "CWE 编号": cwe,
                "漏洞类型": cwe_desc_map.get(cwe, cwe),
                "样本数(正/负)": f"{item['n_samples']} ({item['n_pos']}/{item['n_neg']})",
                "微调 Raw Acc(%)": f"{item['raw_accuracy'] * 100:.2f}",
                "微调 Raw F1(%)": f"{item['raw_f1'] * 100:.2f}",
                "微调 Raw AUC(%)": f"{item['raw_roc_auc'] * 100:.2f}",
                "微调 Clean Acc(%)": f"{item['clean_accuracy'] * 100:.2f}",
                "微调 Clean F1(%)": f"{item['clean_f1'] * 100:.2f}",
                "微调 Clean AUC(%)": f"{item['clean_roc_auc'] * 100:.2f}",
                "冻结 Chunk3 Clean Acc(%)": f"{fc_item['accuracy'] * 100:.2f}",
                "冻结 Chunk3 Clean F1(%)": f"{fc_item['f1'] * 100:.2f}",
            }
        )
    cwe_df = pd.DataFrame(cwe_rows)

    md = (
        "# 表 4-4 实验三：跨数据集泛化、成对补丁辨别（Pairwise）与按 CWE 细粒度评测汇总\n\n"
        "## （a）跨数据集整体表现、格式伪影消融与极度类别不平衡阈值敏感性\n\n"
        + df_to_markdown(main_df)
        + "\n## （b）Juliet C/C++ 1.3 八类代表性 CWE 细粒度泛化结果（原始代码 `func` vs. 匿名化去注释 `func_clean`）\n\n"
        + df_to_markdown(cwe_df)
    )
    write_table_pair(main_df, md, tables_dir, "tab5_cross_dataset_generalization")


# ---------------------------------------------------------------------------
# 2. Generate High-Resolution Figures (results/figures/fig1..fig7.{png,pdf})
# ---------------------------------------------------------------------------
def plot_fig1_token_length_dist(ds_stats: dict[str, Any], figs_dir: Path) -> None:
    ld = ds_stats["length_distributions"]
    dev_cb = np.array(ld["devign_custom"]["tokenizers"]["codebert-base"]["sampled_lengths"], dtype=float)
    dev_ux = np.array(ld["devign_custom"]["tokenizers"]["unixcoder-base"]["sampled_lengths"], dtype=float)

    cb_stats = ld["devign_custom"]["tokenizers"]["codebert-base"]
    ux_stats = ld["devign_custom"]["tokenizers"]["unixcoder-base"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Devign Token Length Histogram + ECDF Twin Axis (capped at 2500 for readability)
    max_x = 2500
    bins = np.linspace(0, max_x, 42)
    ax1.hist(
        np.clip(dev_cb, 0, max_x),
        bins=bins,
        density=True,
        alpha=0.38,
        color=PALETTE["coral"],
        edgecolor=PALETTE["coral"],
        linewidth=0.6,
        label=f"CodeBERT / GraphCodeBERT (中位数={cb_stats['median']:.0f}, >512={cb_stats['gt_512_ratio']*100:.1f}%)",
    )
    ax1.hist(
        np.clip(dev_ux, 0, max_x),
        bins=bins,
        density=True,
        alpha=0.45,
        color=PALETTE["blue"],
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        label=f"UniXcoder (中位数={ux_stats['median']:.0f}, >512={ux_stats['gt_512_ratio']*100:.1f}%)",
    )
    ax1.axvspan(512, max_x, color="#FFF3BF", alpha=0.28, zorder=0)
    ax1.axvline(512, color=PALETTE["red"], linestyle="--", linewidth=1.8, zorder=4)
    ax1.text(
        545,
        ax1.get_ylim()[1] * 0.84,
        "标准单窗口上限 L = 512\n右侧区域发生截断信息丢失",
        color=PALETTE["red"],
        fontsize=9.2,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": PALETTE["red"], "alpha": 0.9},
    )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    for arr, col, ls in [(dev_cb, PALETTE["coral"], "-."), (dev_ux, PALETTE["navy"], "-")]:
        s_arr = np.sort(arr)
        y_ecdf = np.arange(1, len(s_arr) + 1) / len(s_arr) * 100.0
        mask = s_arr <= max_x
        ax1_r.plot(s_arr[mask], y_ecdf[mask], color=col, linestyle=ls, linewidth=2.0)
    ax1_r.set_ylabel("累积分布比例 ECDF (%)", color=PALETTE["darkgray"])
    ax1_r.set_ylim(0, 105)

    ax1.set_xlim(0, max_x)
    ax1.set_xlabel("函数子词序列长度 (Tokens，>2500 归入右端尾桶)")
    ax1.set_ylabel("概率密度 (Density)")
    ax1.set_title("(a) Devign 清洗后全量数据集 (n=27,142) 子词长度分布")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Cross-dataset >512% ratio & median comparison
    ds_keys = [
        ("devign_custom", "Devign\n(n=27,142)"),
        ("bigvul_test_imb", "Big-Vul\n(n=4,000)"),
        ("primevul_paired_test", "PrimeVul Paired\n(n=870)"),
        ("juliet_samples_clean", "Juliet Clean\n(n=480)"),
    ]
    x = np.arange(len(ds_keys))
    width = 0.37
    cb_gt_vals = [ld[k]["tokenizers"]["codebert-base"]["gt_512_ratio"] * 100 for k, _ in ds_keys]
    ux_gt_vals = [ld[k]["tokenizers"]["unixcoder-base"]["gt_512_ratio"] * 100 for k, _ in ds_keys]
    cb_meds = [ld[k]["tokenizers"]["codebert-base"]["median"] for k, _ in ds_keys]
    ux_meds = [ld[k]["tokenizers"]["unixcoder-base"]["median"] for k, _ in ds_keys]

    b1 = ax2.bar(x - width / 2, cb_gt_vals, width, color=PALETTE["coral"], alpha=0.88, label="CodeBERT / GraphCodeBERT (>512 占比)")
    b2 = ax2.bar(x + width / 2, ux_gt_vals, width, color=PALETTE["blue"], alpha=0.90, label="UniXcoder (>512 占比)")

    for bar, med in zip(b1, cb_meds):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.1,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#9B2226",
        )
        if h >= 14.0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h / 2,
                f"Med\n{med:.0f}",
                ha="center",
                va="center",
                fontsize=7.6,
                color="white",
                fontweight="bold",
            )
    for bar, med in zip(b2, ux_meds):
        h = bar.get_height()
        lbl_txt = f"{h:.1f}%" if h >= 12.0 else f"{h:.1f}% (M:{med:.0f})"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.1,
            lbl_txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        if h >= 12.0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h / 2,
                f"Med\n{med:.0f}",
                ha="center",
                va="center",
                fontsize=7.6,
                color="white",
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in ds_keys])
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("超过 512 Tokens 的长函数占比 (%)")
    ax2.set_title("(b) 多数据集超长函数 (>512 Tokens) 比例与中位数对比")
    ax2.legend(loc="upper left")

    fig.tight_layout(pad=1.6)
    save_dual_figure(fig, figs_dir, "fig1_token_length_dist")


def plot_fig2_frozen_classifiers(frozen_df: pd.DataFrame, figs_dir: Path) -> None:
    sub = frozen_df[(frozen_df["split"] == "devign_custom") & (frozen_df["is_primary_matrix"] == True)].copy()  # noqa: E712

    combos = [
        ("cls", "LogisticRegression", "[CLS]\n+ LR"),
        ("cls", "MLP", "[CLS]\n+ MLP"),
        ("cls", "GatedResMLP", "[CLS]\n+ GatedResMLP"),
        ("mean", "LogisticRegression", "Mean\n+ LR"),
        ("mean", "MLP", "Mean\n+ MLP"),
        ("mean", "GatedResMLP", "Mean\n+ GatedResMLP"),
        ("seq16", "BiGRU_Attn", "Seq-16\n+ BiGRU-Attn"),
    ]
    encoders = [
        ("codebert", "CodeBERT (Frozen)", PALETTE["coral"]),
        ("graphcodebert", "GraphCodeBERT (Frozen)", PALETTE["teal"]),
        ("unixcoder", "UniXcoder (Frozen)", PALETTE["blue"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.32, 1.0]})

    x = np.arange(len(combos))
    width = 0.25
    offsets = [-width, 0.0, width]

    for (enc_key, enc_lbl, col), off in zip(encoders, offsets):
        vals = []
        for pool_k, clf_k, _ in combos:
            m = sub[(sub["encoder"] == enc_key) & (sub["pooling"] == pool_k) & (sub["classifier"] == clf_k)]
            vals.append(float(m["test_roc_auc"].iloc[0]) * 100.0)
        bars = ax1.bar(x + off, vals, width, color=col, alpha=0.9, label=enc_lbl)
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + 0.35,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
                color=PALETTE["darkgray"],
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in combos])
    ax1.set_ylim(52, 75.5)
    ax1.set_ylabel("测试集 ROC-AUC (%)")
    ax1.set_title("(a) 冻结预训练编码器 × 池化 × 轻量分类头 ROC-AUC 对比")
    ax1.legend(loc="upper left", ncol=3)

    # Panel (b): Accuracy vs F1 scatter on devign_custom (including UniXcoder Chunk3)
    all_cus = frozen_df[frozen_df["split"] == "devign_custom"].copy()
    marker_map = {
        "LogisticRegression": ("o", "LogisticRegression"),
        "MLP": ("s", "MLP (768→256→2)"),
        "GatedResMLP": ("^", "GatedResMLP"),
        "BiGRU_Attn": ("D", "BiGRU-Attn"),
    }
    color_map = {
        "codebert": PALETTE["coral"],
        "graphcodebert": PALETTE["teal"],
        "unixcoder": PALETTE["blue"],
    }

    for _, r in all_cus.iterrows():
        mk, _ = marker_map[r["classifier"]]
        is_chunk = str(r["pooling"]).startswith("chunk3")
        ax2.scatter(
            r["test_accuracy"] * 100.0,
            r["test_f1"] * 100.0,
            s=95 if not is_chunk else 125,
            marker=mk,
            color=color_map[r["encoder"]],
            edgecolor="black" if is_chunk else "white",
            linewidth=1.3 if is_chunk else 0.7,
            alpha=0.9,
            zorder=4 if is_chunk else 3,
        )

    # Highlight key configurations with clean callouts
    highlights = [
        ("devign_custom__unixcoder__chunk3_mean_max__MLP", "UniXcoder Chunk3+MLP\n(Acc=62.80%, F1=63.11%)", (-9.8, -4.6)),
        ("devign_custom__unixcoder__mean__GatedResMLP", "UniXcoder Mean+GatedResMLP\n(Acc=62.39%, F1=64.83%)", (-5.6, 2.5)),
        ("devign_custom__unixcoder__cls__LogisticRegression", "UniXcoder [CLS]+LR\n(Acc=62.21%)", (-8.5, -3.5)),
        ("devign_custom__codebert__mean__MLP", "CodeBERT Mean+MLP\n(全判正例退化: Acc=45.49%)", (1.2, -2.5)),
    ]
    for exp_id, text_lbl, (dx, dy) in highlights:
        row = all_cus[all_cus["exp_id"] == exp_id].iloc[0]
        px, py = row["test_accuracy"] * 100.0, row["test_f1"] * 100.0
        ax2.annotate(
            text_lbl,
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=8.2,
            arrowprops={"arrowstyle": "->", "color": "#495057", "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#ADB5BD", "alpha": 0.92},
        )

    # Custom legend combining encoder colors and classifier markers
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="CodeBERT", markerfacecolor=PALETTE["coral"], markersize=8),
        Line2D([0], [0], marker="o", color="w", label="GraphCodeBERT", markerfacecolor=PALETTE["teal"], markersize=8),
        Line2D([0], [0], marker="o", color="w", label="UniXcoder (黑边=Chunk3)", markerfacecolor=PALETTE["blue"], markeredgecolor="black", markersize=8),
        Line2D([0], [0], marker="o", color="#495057", linestyle="None", label="LR", markersize=6.5),
        Line2D([0], [0], marker="s", color="#495057", linestyle="None", label="MLP", markersize=6.5),
        Line2D([0], [0], marker="^", color="#495057", linestyle="None", label="GatedResMLP", markersize=6.5),
        Line2D([0], [0], marker="D", color="#495057", linestyle="None", label="BiGRU-Attn", markersize=6.5),
    ]
    ax2.legend(handles=legend_handles, loc="upper left", ncol=2, fontsize=8.1)
    ax2.set_xlim(44, 65.5)
    ax2.set_ylim(54.5, 69.8)
    ax2.set_xlabel("测试集准确率 Test Accuracy (%)")
    ax2.set_ylabel("测试集 F1 值 (%)")
    ax2.set_title("(b) 冻结特征下分类准确率与 F1 权衡分布 (devign_custom)")

    fig.tight_layout(pad=1.6)
    save_dual_figure(fig, figs_dir, "fig2_frozen_classifiers")


def plot_fig3_frozen_vs_finetune(
    frozen_df: pd.DataFrame,
    ft_json: dict[str, Any],
    figs_dir: Path,
) -> None:
    fr_map = {r["exp_id"]: r for _, r in frozen_df.iterrows()}
    ft_map = {r["run_id"]: r for r in ft_json["runs"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel (a): Frozen Best Single-Window vs Fine-tuned across Backbones on devign_custom
    # Use Mean+MLP / CLS+MLP frozen vs Head-512 Fine-tuned + Head+Tail Fine-tuned
    models = ["CodeBERT\n(Head-512)", "GraphCodeBERT\n(Head-512)", "UniXcoder\n(Head-512)", "UniXcoder\n(Head+Tail)"]
    fr_accs = [
        fr_map["devign_custom__codebert__cls__LogisticRegression"]["test_accuracy"] * 100.0,
        fr_map["devign_custom__graphcodebert__cls__MLP"]["test_accuracy"] * 100.0,
        fr_map["devign_custom__unixcoder__cls__MLP"]["test_accuracy"] * 100.0,
        fr_map["devign_custom__unixcoder__chunk3_mean_max__MLP"]["test_accuracy"] * 100.0,
    ]
    ft_accs = [
        ft_map["A1_codebert_custom_head512"]["test_accuracy"] * 100.0,
        ft_map["A2_graphcodebert_custom_head512"]["test_accuracy"] * 100.0,
        ft_map["A3_unixcoder_custom_head512"]["test_accuracy"] * 100.0,
        ft_map["B2_unixcoder_custom_headtail"]["test_accuracy"] * 100.0,
    ]
    fr_aucs = [
        fr_map["devign_custom__codebert__cls__LogisticRegression"]["test_roc_auc"] * 100.0,
        fr_map["devign_custom__graphcodebert__cls__MLP"]["test_roc_auc"] * 100.0,
        fr_map["devign_custom__unixcoder__cls__MLP"]["test_roc_auc"] * 100.0,
        fr_map["devign_custom__unixcoder__chunk3_mean_max__MLP"]["test_roc_auc"] * 100.0,
    ]
    ft_aucs = [
        ft_map["A1_codebert_custom_head512"]["test_roc_auc"] * 100.0,
        ft_map["A2_graphcodebert_custom_head512"]["test_roc_auc"] * 100.0,
        ft_map["A3_unixcoder_custom_head512"]["test_roc_auc"] * 100.0,
        ft_map["B2_unixcoder_custom_headtail"]["test_roc_auc"] * 100.0,
    ]

    x = np.arange(len(models))
    w = 0.19
    b_fa = ax1.bar(x - 1.5 * w, fr_accs, w, color="#90CAF9", edgecolor=PALETTE["blue"], linewidth=0.8, label="冻结特征最优 Acc (%)")
    b_ta = ax1.bar(x - 0.5 * w, ft_accs, w, color=PALETTE["blue"], label="端到端微调 Acc (%)")
    b_fu = ax1.bar(x + 0.5 * w, fr_aucs, w, color="#F6BD60", edgecolor=PALETTE["coral"], linewidth=0.8, label="冻结特征最优 ROC-AUC (%)")
    b_tu = ax1.bar(x + 1.5 * w, ft_aucs, w, color=PALETTE["coral"], label="端到端微调 ROC-AUC (%)")

    for bars in [b_fa, b_ta, b_fu, b_tu]:
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + 0.45,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylim(52, 83.5)
    ax1.set_ylabel("测试集指标 (%)")
    ax1.set_title("(a) 冻结预训练特征 vs. 端到端全量微调对比 (devign_custom)")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.5)

    # Panel (b): CodeXGLUE Official Split Leaderboard Horizontal Bar Chart
    bench_items = [
        ("BiLSTM (CodeXGLUE)", 59.37, "#ADB5BD"),
        ("TextCNN (CodeXGLUE)", 60.69, "#ADB5BD"),
        ("RoBERTa (CodeXGLUE)", 61.05, "#ADB5BD"),
        ("本文: Frozen UniXcoder + MLP", fr_map["devign_official__unixcoder__mean__MLP"]["test_accuracy"] * 100.0, PALETTE["sky"]),
        ("CodeBERT (CodeXGLUE 官方微调)", 62.08, PALETTE["orange"]),
        ("PLBART (文献公开基线)", 63.18, "#8ECAE6"),
        ("CoTexT (文献公开基线)", 66.62, "#8ECAE6"),
        ("本文: Fine-tuned UniXcoder", ft_map["A4_unixcoder_official_head512"]["test_accuracy"] * 100.0, PALETTE["navy"]),
    ]
    y_pos = np.arange(len(bench_items))
    vals = [v for _, v, _ in bench_items]
    cols = [c for _, _, c in bench_items]
    labels = [lbl for lbl, _, _ in bench_items]

    bars2 = ax2.barh(y_pos, vals, height=0.62, color=cols, alpha=0.92, edgecolor="#343A40", linewidth=0.6)
    ax2.axvline(62.08, color=PALETTE["coral"], linestyle="--", linewidth=1.3, label="CodeBERT 官方基线 (62.08%)")
    for b in bars2:
        w_val = b.get_width()
        ax2.text(
            w_val + 0.18,
            b.get_y() + b.get_height() / 2,
            f"{w_val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if w_val > 67.0 else "normal",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(56.5, 70.6)
    ax2.set_xlabel("CodeXGLUE 官方测试集准确率 Test Accuracy (%)")
    ax2.set_title("(b) Devign 官方划分 (devign_official) 与公开基线对比")
    ax2.legend(loc="lower right")

    fig.tight_layout(pad=1.6)
    save_dual_figure(fig, figs_dir, "fig3_frozen_vs_finetune")


def plot_fig4_training_curves(th_json: dict[str, Any], figs_dir: Path) -> None:
    runs_cfg = [
        ("A1_codebert_custom_head512", "CodeBERT (Head-512)", PALETTE["coral"], "o", "--"),
        ("A2_graphcodebert_custom_head512", "GraphCodeBERT (Head-512)", PALETTE["teal"], "s", "-."),
        ("A3_unixcoder_custom_head512", "UniXcoder (Head-512)", PALETTE["sky"], "^", "-"),
        ("B3_unixcoder_custom_sliding3x512", "UniXcoder (Sliding 3×512)", PALETTE["purple"], "D", "-"),
        ("B2_unixcoder_custom_headtail", "UniXcoder (Head+Tail, 最优)", PALETTE["navy"], "P", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel (a): Train Loss (solid) & Val Loss (dotted/light) across epochs
    for run_id, lbl, col, mk, _ in runs_cfg:
        eps = th_json[run_id]["epochs"]
        x_ep = [e["epoch"] for e in eps]
        tr_loss = [e["train_loss"] for e in eps]
        va_loss = [e["val_loss"] for e in eps]
        ax1.plot(x_ep, tr_loss, color=col, marker=mk, linewidth=2.0, markersize=5.5, label=f"{lbl} (Train)")
        ax1.plot(x_ep, va_loss, color=col, linestyle=":", linewidth=1.5, alpha=0.78)

    ax1.plot([], [], color="#495057", linestyle=":", linewidth=1.5, label="对应模型验证集损失 (Val Loss)")
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("交叉熵损失 (Cross-Entropy Loss)")
    ax1.set_ylim(0.30, 0.74)
    ax1.set_title("(a) 端到端微调训练损失 (实线) 与验证损失 (点线) 收敛曲线")
    ax1.legend(loc="lower left", fontsize=8.2)

    # Panel (b): Validation ROC-AUC progression + star on selected checkpoint
    for run_id, lbl, col, mk, ls in runs_cfg:
        info = th_json[run_id]
        eps = info["epochs"]
        x_ep = [e["epoch"] for e in eps]
        va_auc = [e["val_roc_auc"] * 100.0 for e in eps]
        best_ep = info["best_epoch"]
        ax2.plot(x_ep, va_auc, color=col, linestyle=ls, marker=mk, linewidth=2.1, markersize=5.8, label=lbl)
        best_val = va_auc[best_ep - 1]
        ax2.scatter(
            [best_ep],
            [best_val],
            s=150,
            marker="*",
            color=col,
            edgecolor="black",
            linewidth=0.8,
            zorder=6,
        )

    ax2.scatter([], [], s=130, marker="*", color="#FFD166", edgecolor="black", label="按 Val F1 选中的最优权重轮次")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_xlabel("训练轮次 (Epoch)")
    ax2.set_ylabel("验证集 ROC-AUC (%)")
    ax2.set_ylim(63.0, 79.0)
    ax2.set_title("(b) 验证集 ROC-AUC 演进曲线与最优 Checkpoint 选择位置")
    ax2.legend(loc="lower right", fontsize=8.4)

    fig.tight_layout(pad=1.6)
    save_dual_figure(fig, figs_dir, "fig4_training_curves")


def plot_fig5_longcode_ablation(
    abl_df: pd.DataFrame,
    frozen_json: dict[str, Any],
    figs_dir: Path,
) -> None:
    fr_runs = {r["exp_id"]: r for r in frozen_json["devign_experiments"]}

    strategies = [
        ("Frozen\nHead-512", "frozen", "devign_custom__unixcoder__mean__MLP", "#A8DADC"),
        ("Frozen\nChunk3 (3×512)", "frozen", "devign_custom__unixcoder__chunk3_mean_max__MLP", "#457B9D"),
        ("Fine-tune\nHead-512", "ft", "A3_unixcoder_custom_head512", PALETTE["orange"]),
        ("Fine-tune\nSliding (3×512)", "ft", "B3_unixcoder_custom_sliding3x512", PALETTE["teal"]),
        ("Fine-tune\nHead+Tail (最优)", "ft", "B2_unixcoder_custom_headtail", PALETTE["navy"]),
    ]

    subsets = [
        ("overall", "Overall 全量测试集\n(n=2,715)"),
        ("<=512_tokens", "短中函数 <=512 Tokens\n(n=1,694, 62.4%)"),
        (">512_tokens", "超长函数 >512 Tokens\n(n=1,021, 37.6%)"),
    ]

    def get_metric(kind: str, key: str, sub_k: str, metric: str) -> float:
        if kind == "frozen":
            r = fr_runs[key]
            if sub_k == "overall":
                return float(r[f"test_{metric}"]) * 100.0
            sg_k = "le_512" if sub_k == "<=512_tokens" else "gt_512"
            return float(r["length_subgroups"][sg_k][metric]) * 100.0
        m = abl_df[(abl_df["run_id"] == key) & (abl_df["subset"] == sub_k)].iloc[0]
        return float(m[metric]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3))

    x = np.arange(len(subsets))
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(strategies))

    for (s_lbl, s_kind, s_key, col), off in zip(strategies, offsets):
        acc_vals = [get_metric(s_kind, s_key, sk, "accuracy") for sk, _ in subsets]
        auc_vals = [get_metric(s_kind, s_key, sk, "roc_auc") for sk, _ in subsets]

        b1 = ax1.bar(x + off, acc_vals, w, color=col, alpha=0.92, label=s_lbl.replace("\n", " "))
        b2 = ax2.bar(x + off, auc_vals, w, color=col, alpha=0.92, label=s_lbl.replace("\n", " "))

        for b in b1:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
        for b in b2:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in subsets])
    ax1.set_ylim(50, 80.5)
    ax1.set_ylabel("测试集准确率 Accuracy (%)")
    ax1.set_title("(a) 不同代码长度区间上的分类准确率消融对比")
    ax1.legend(loc="upper right", fontsize=8.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in subsets])
    ax2.set_ylim(54, 87.5)
    ax2.set_ylabel("测试集 ROC-AUC (%)")
    ax2.set_title("(b) 不同代码长度区间上的 ROC-AUC 消融对比")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout(pad=1.6)
    save_dual_figure(fig, figs_dir, "fig5_longcode_ablation")


def plot_fig6_confusion_and_roc(
    ft_preds: pd.DataFrame,
    fr_preds: pd.DataFrame,
    figs_dir: Path,
) -> None:
    y_true = ft_preds["target"].to_numpy(dtype=int)
    y_prob_best = ft_preds["prob_unixcoder_headtail"].to_numpy(dtype=float)
    y_pred_best = (y_prob_best >= 0.5).astype(int)

    tn = int(((y_true == 0) & (y_pred_best == 0)).sum())
    fp = int(((y_true == 0) & (y_pred_best == 1)).sum())
    fn = int(((y_true == 1) & (y_pred_best == 0)).sum())
    tp = int(((y_true == 1) & (y_pred_best == 1)).sum())
    cm = np.array([[tn, fp], [fn, tp]], dtype=float)
    cm_row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    fr_cus = fr_preds[fr_preds["split"] == "devign_custom"].sort_values("id").reset_index(drop=True)
    ft_sorted = ft_preds.sort_values("id").reset_index(drop=True)
    assert np.array_equal(fr_cus["id"].to_numpy(), ft_sorted["id"].to_numpy())
    yt = ft_sorted["target"].to_numpy(dtype=int)

    curve_specs = [
        ("UniXcoder 微调 (Head+Tail)", ft_sorted["prob_unixcoder_headtail"].to_numpy(), PALETTE["navy"], "-", 2.3),
        ("UniXcoder 微调 (Sliding 3×512)", ft_sorted["prob_unixcoder_sliding3x512"].to_numpy(), PALETTE["teal"], "-", 1.8),
        ("UniXcoder 微调 (Head-512)", ft_sorted["prob_unixcoder_head512"].to_numpy(), PALETTE["sky"], "--", 1.8),
        ("CodeBERT 微调 (Head-512)", ft_sorted["prob_codebert_head512"].to_numpy(), PALETTE["coral"], "-.", 1.7),
        ("UniXcoder 冻结 (Mean+GatedResMLP)", fr_cus["unixcoder_mean_gatedresmlp_prob"].to_numpy(), PALETTE["orange"], ":", 2.0),
        ("CodeBERT 冻结 ([CLS]+LR)", fr_cus["codebert_cls_logisticregression_prob"].to_numpy(), PALETTE["slate"], ":", 1.6),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.9), gridspec_kw={"width_ratios": [0.95, 1.05, 1.05]})

    # Panel (a): Confusion Matrix
    ax1.grid(False)
    im = ax1.imshow(cm_row_pct, cmap="Blues", vmin=15, vmax=85)
    cell_names = [["真阴性 TN", "假阳性 FP (误报)"], ["假阴性 FN (漏报)", "真阳性 TP"]]
    for i in range(2):
        for j in range(2):
            cnt = int(cm[i, j])
            pct = cm_row_pct[i, j]
            txt_col = "white" if pct > 55 else PALETTE["darkgray"]
            ax1.text(
                j,
                i,
                f"{cell_names[i][j]}\n{cnt:,} 条\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=9.5,
                fontweight="bold",
            )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["预测正常 (0)", "预测漏洞 (1)"])
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["真实正常 (0)\n(n=1,478)", "真实漏洞 (1)\n(n=1,237)"])
    ax1.set_title("(a) 最优模型混淆矩阵\n(UniXcoder Head+Tail, Acc=69.47%)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="行归一化比例 (%)")

    # Panel (b): ROC Curves
    ax2.plot([0, 1], [0, 1], color="#ADB5BD", linestyle="--", linewidth=1.2, label="随机猜测 (AUC=0.500)")
    for lbl, probs, col, ls, lw in curve_specs:
        fpr, tpr, _ = roc_curve(yt, probs)
        auc_v = roc_auc_score(yt, probs)
        ax2.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({auc_v:.4f})")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("假阳性率 False Positive Rate (FPR)")
    ax2.set_ylabel("真阳性率 True Positive Rate (TPR)")
    ax2.set_title("(b) 测试集 ROC 曲线对比 (devign_custom)")
    ax2.legend(loc="lower right", fontsize=7.9)

    # Panel (c): PR Curves
    pos_rate = float(yt.mean())
    ax3.axhline(pos_rate, color="#ADB5BD", linestyle="--", linewidth=1.2, label=f"正例基线 ({pos_rate:.4f})")
    for lbl, probs, col, ls, lw in curve_specs:
        prec_c, rec_c, _ = precision_recall_curve(yt, probs)
        ap_v = average_precision_score(yt, probs)
        ax3.plot(rec_c, prec_c, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AP={ap_v:.4f})")
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.25, 1.03)
    ax3.set_xlabel("召回率 Recall")
    ax3.set_ylabel("精确率 Precision")
    ax3.set_title("(c) 测试集 Precision-Recall 曲线对比")
    ax3.legend(loc="lower left", fontsize=7.5)

    fig.tight_layout(pad=1.5)
    save_dual_figure(fig, figs_dir, "fig6_confusion_and_roc")


def plot_fig7_cross_dataset_and_cwe(
    frozen_json: dict[str, Any],
    cdm_json: dict[str, Any],
    figs_dir: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [1.18, 1.05, 0.95]})

    # Panel (a): Juliet Per-CWE ROC-AUC (Raw vs Clean Fine-tuned) + Frozen Chunk3 Clean F1/Acc reference
    per_cwe = cdm_json["juliet"]["per_cwe"]
    fr_c3_map = {d["cwe"]: d for d in frozen_json["cross_dataset_chunk3_mlp"]["juliet_clean"]["per_cwe"]}
    cwes = [d["cwe"] for d in per_cwe]
    raw_aucs = [d["raw_roc_auc"] * 100.0 for d in per_cwe]
    clean_aucs = [d["clean_roc_auc"] * 100.0 for d in per_cwe]
    fr_clean_accs = [fr_c3_map[c]["accuracy"] * 100.0 for c in cwes]

    x = np.arange(len(cwes))
    w = 0.26
    ax1.bar(x - w, raw_aucs, w, color=PALETTE["sky"], label="微调模型: 原始代码 ROC-AUC")
    ax1.bar(x, clean_aucs, w, color=PALETTE["navy"], label="微调模型: 匿名化 Clean ROC-AUC")
    ax1.bar(x + w, fr_clean_accs, w, color=PALETTE["teal"], alpha=0.88, label="冻结 Chunk3: 匿名化 Clean Acc")
    ax1.axhline(50.0, color=PALETTE["red"], linestyle="--", linewidth=1.1, alpha=0.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cwes, rotation=28, ha="right")
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("跨库泛化指标 (%)")
    ax1.set_title("(a) Juliet 8 类典型 CWE 细粒度泛化对比")
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel (b): Pairwise Patch Outcomes (P-C, P-V, P-B, P-R) Stacked Horizontal Bar
    pw_configs = [
        ("PrimeVul\n未做行距自适应", cdm_json["formatting_artifact_ablation"]["primevul_paired_unadapted"]["pairwise"]),
        ("PrimeVul\n冻结 UniXcoder", frozen_json["cross_dataset_evaluation"]["primevul_paired_test"]["pairwise"]),
        ("PrimeVul\n微调 Head+Tail", cdm_json["primevul_paired"]["pairwise"]),
        ("Big-Vul CVE 对\n微调 Head+Tail", cdm_json["bigvul_paired_cases"]),
    ]
    y_p = np.arange(len(pw_configs))
    pc_vals = [d["P-C"] * 100.0 for _, d in pw_configs]
    pv_vals = [d["P-V"] * 100.0 for _, d in pw_configs]
    pb_vals = [d["P-B"] * 100.0 for _, d in pw_configs]
    pr_vals = [d["P-R"] * 100.0 for _, d in pw_configs]

    ax2.barh(y_p, pc_vals, height=0.55, color=PALETTE["teal"], label="P-C (漏洞对&补丁对)")
    ax2.barh(y_p, pv_vals, left=pc_vals, height=0.55, color=PALETTE["orange"], label="P-V (前后均判漏洞)")
    left_pb = np.array(pc_vals) + np.array(pv_vals)
    ax2.barh(y_p, pb_vals, left=left_pb, height=0.55, color=PALETTE["sky"], label="P-B (前后均判正常)")
    left_pr = left_pb + np.array(pb_vals)
    ax2.barh(y_p, pr_vals, left=left_pr, height=0.55, color=PALETTE["coral"], label="P-R (前后预测颠倒)")

    for idx_y in range(len(pw_configs)):
        if pv_vals[idx_y] > 18:
            ax2.text(
                pc_vals[idx_y] + pv_vals[idx_y] / 2,
                idx_y,
                f"{pv_vals[idx_y]:.1f}%",
                ha="center",
                va="center",
                color="black",
                fontsize=8.3,
                fontweight="bold",
            )
        if pb_vals[idx_y] > 18:
            ax2.text(
                left_pb[idx_y] + pb_vals[idx_y] / 2,
                idx_y,
                f"{pb_vals[idx_y]:.1f}%",
                ha="center",
                va="center",
                color="black",
                fontsize=8.3,
                fontweight="bold",
            )
        if pc_vals[idx_y] > 0.5:
            ax2.text(
                1.2,
                idx_y + 0.34,
                f"P-C={pc_vals[idx_y]:.1f}%",
                ha="left",
                va="bottom",
                color=PALETTE["teal"],
                fontsize=8.0,
                fontweight="bold",
            )

    ax2.set_yticks(y_p)
    ax2.set_yticklabels([lbl for lbl, _ in pw_configs])
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("成对样本判定分布比例 (%)")
    ax2.set_title("(b) 真实漏洞修复前后成对评测 (Pairwise)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=7.8)

    # Panel (c): Big-Vul Extreme Imbalance (3.1% Pos) Threshold Sensitivity
    ts = cdm_json["bigvul_imbalanced"]["threshold_sensitivity"]
    thrs = [0.30, 0.50, 0.70, 0.80]
    keys = ["thr_0.30", "thr_0.50", "thr_0.70", "thr_0.80"]
    accs = [ts[k]["accuracy"] * 100.0 for k in keys]
    recs = [ts[k]["recall"] * 100.0 for k in keys]
    f1s = [ts[k]["f1"] * 100.0 for k in keys]
    precs = [ts[k]["precision"] * 100.0 for k in keys]

    ax3.plot(thrs, accs, color=PALETTE["navy"], marker="o", linewidth=2.1, label="整体准确率 Acc (%)")
    ax3.plot(thrs, recs, color=PALETTE["coral"], marker="s", linewidth=2.1, label="漏洞召回率 Recall (%)")
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.grid(False)
    ax3_r.plot(thrs, f1s, color=PALETTE["teal"], marker="^", linestyle="--", linewidth=1.9, label="F1 值 (%)")
    ax3_r.plot(thrs, precs, color=PALETTE["purple"], marker="D", linestyle=":", linewidth=1.8, label="精确率 Precision (%)")
    ax3_r.axhline(3.10, color="#ADB5BD", linestyle="-.", linewidth=1.1)

    ax3.set_xticks(thrs)
    ax3.set_xlabel("分类判定阈值 (Decision Threshold)")
    ax3.set_ylabel("准确率 / 召回率 (%)")
    ax3.set_ylim(10, 106)
    ax3_r.set_ylabel("精确率 / F1 值 (%)", color=PALETTE["teal"])
    ax3_r.set_ylim(0, 12.8)
    ax3.set_title("(c) Big-Vul 极度不平衡集 (3.1% 正例)\n阈值敏感性分析")

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=7.4)

    fig.tight_layout(pad=1.5)
    save_dual_figure(fig, figs_dir, "fig7_cross_dataset_and_cwe")


# ---------------------------------------------------------------------------
# 3. Curate Web Demo Case Library & Error Analysis Markdown
# ---------------------------------------------------------------------------
def compact_devign_code(raw_code: str) -> str:
    """Convert Devign's scraped multi-blank lines into clean single-spaced C code for display."""
    non_empty = [ln.rstrip("\r") for ln in raw_code.splitlines() if ln.strip()]
    return ("\n".join(non_empty) if non_empty else raw_code.strip()) + "\n"


def curate_cases_and_error_analysis(cases_dir: Path) -> list[dict[str, Any]]:
    print("[Cases] Loading production VulnerabilityDetector on CPU...")
    detector = VulnerabilityDetector(checkpoint_dir=ROOT / "checkpoints" / "best_detector", device="cpu", top_k_lines=5)

    dev_test = pd.read_parquet(ROOT / "data/processed/devign_custom/test.parquet").set_index("id")
    ft_preds = pd.read_parquet(ROOT / "results/finetune/best_test_predictions.parquet").set_index("id")
    bv_pairs = pd.read_parquet(ROOT / "data/processed/eval_cross/bigvul_paired_cases.parquet")
    pv_df = pd.read_parquet(ROOT / "data/processed/eval_cross/primevul_paired_test.parquet")
    ju_df = pd.read_parquet(ROOT / "data/processed/eval_cross/juliet_samples.parquet")
    cp_df = pd.read_parquet(ROOT / "results/finetune/cross_predictions.parquet")

    # Select clean Juliet TP/TN examples
    cp_ju = cp_df[cp_df["dataset"] == "juliet_clean"].copy()
    cp_ju["row_idx"] = cp_ju["sample_id"].map(lambda s: int(str(s).split("_")[-1]))
    ju_merged = ju_df.merge(cp_ju[["row_idx", "prob_vul", "pred_label"]], left_on="id", right_on="row_idx")

    ju_cwe121_tp = ju_merged[(ju_merged["cwe"] == "CWE-121") & (ju_merged["target"] == 1) & (ju_merged["pred_label"] == 1)].sort_values("prob_vul", ascending=False).iloc[0]
    ju_cwe415_tp = ju_merged[(ju_merged["cwe"] == "CWE-415") & (ju_merged["target"] == 1) & (ju_merged["pred_label"] == 1)].sort_values("prob_vul", ascending=False).iloc[0]
    ju_cwe190_tn = ju_merged[(ju_merged["cwe"] == "CWE-190") & (ju_merged["target"] == 0) & (ju_merged["pred_label"] == 0)].sort_values("prob_vul", ascending=True).iloc[0]

    pv_417_vul = pv_df[(pv_df["pair_id"] == 417) & (pv_df["target"] == 1)].iloc[0]
    pv_417_ben = pv_df[(pv_df["pair_id"] == 417) & (pv_df["target"] == 0)].iloc[0]

    bv_25 = bv_pairs.iloc[25]
    bv_127 = bv_pairs.iloc[127]

    raw_specs: list[dict[str, Any]] = [
        # --- Devign True Positives (TP) ---
        {
            "case_id": "devign_tp_ffmpeg_mxf_index",
            "title": "FFmpeg MXF 索引表外部计数未校验分配与 EOF 漏返漏洞",
            "category": "Devign_TP",
            "dataset": "devign_custom/test",
            "source_id": "11392",
            "project": "FFmpeg",
            "commit_id": str(dev_test.loc[11392, "commit_id"]),
            "cve_id": None,
            "cwe_id": "CWE-190 / CWE-125",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[11392, "func"])),
            "prob_head512_ref": float(ft_preds.loc[11392, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "函数直接从不可信输入流 `avio_rb32(pb)` 读取 `nb_index_entries` 与 `length`，未经上限校验便连续三次调用 "
                "`av_calloc` 分配数组；且循环内 `if (avio_feof(pb))` 后缺失 `return AVERROR_INVALIDDATA` 语句，导致文件截断时仍继续读取并基于未校验的 `length - 11` 跳转。"
            ),
            "fix_suggestion_zh": "对 `nb_index_entries` 与 `length >= 11` 增加合法上下界校验，并在 `avio_feof(pb)` 分支中释放已分配内存后立即返回错误码。",
        },
        {
            "case_id": "devign_tp_ffmpeg_jpeg2000_cod",
            "title": "FFmpeg JPEG2000 get_cod 字节流剩余长度检查失效越界读",
            "category": "Devign_TP",
            "dataset": "devign_custom/test",
            "source_id": "15096",
            "project": "FFmpeg",
            "commit_id": str(dev_test.loc[15096, "commit_id"]),
            "cve_id": None,
            "cwe_id": "CWE-125",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[15096, "func"])),
            "prob_head512_ref": float(ft_preds.loc[15096, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "`if (bytestream2_get_bytes_left(&s->g) < 5)` 分支遗漏了错误处理与 `return` 语句，"
                "导致缓冲区不足 5 字节时只跳过了第一条 `tmp.csty` 赋值，随后连续执行的无边界检查宏 `bytestream2_get_byteu` / `bytestream2_get_be16u` 直接触发缓冲区越界读取。"
            ),
            "fix_suggestion_zh": "在 `bytestream2_get_bytes_left(&s->g) < 5` 条件成立时记录日志并立即 `return AVERROR_INVALIDDATA;`。",
        },
        {
            "case_id": "devign_tp_ffmpeg_ogm_dshow",
            "title": "FFmpeg OGM DirectShow 头部固定偏移无边界读取漏洞",
            "category": "Devign_TP",
            "dataset": "devign_custom/test",
            "source_id": "13723",
            "project": "FFmpeg",
            "commit_id": str(dev_test.loc[13723, "commit_id"]),
            "cve_id": None,
            "cwe_id": "CWE-125",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[13723, "func"])),
            "prob_head512_ref": float(ft_preds.loc[13723, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "函数仅检查首字节 `*p` 后，未校验当前数据包长度 `os->psize` 是否足以容纳头部结构，便直接通过 `AV_RL32(p + 96)`、"
                "`AV_RL64(p + 164)`、`AV_RL32(p + 180)` 解引用高偏移内存，畸形短包将引发堆越界读取及除零风险。"
            ),
            "fix_suggestion_zh": "在读取 `p + 96` 及视频/音频头字段前，严格校验 `os->psize >= 184`（视频分支）或 `os->psize >= 136`（音频分支）。",
        },
        {
            "case_id": "devign_tp_qemu_long_rescued_pdiscard",
            "title": "QEMU bdrv_co_pdiscard 超长函数对齐分片死循环与溢出漏洞（Head+Tail 挽回案例）",
            "category": "Devign_TP_LongCode_Rescued",
            "dataset": "devign_custom/test",
            "source_id": "13340",
            "project": "qemu",
            "commit_id": str(dev_test.loc[13340, "commit_id"]),
            "cve_id": "CVE-2016-9907 (Related)",
            "cwe_id": "CWE-835 / CWE-190",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[13340, "func"])),
            "prob_head512_ref": float(ft_preds.loc[13340, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "该函数共 1,079 个 UniXcoder 子词（超出 512 单窗口上限逾一倍）。漏洞位于函数后半段的 `while (bytes > 0)` 对齐分片循环："
                "当 `num < bs->bl.request_alignment` 时 `num %= bs->bl.request_alignment` 退化为 0，导致 `offset += 0; bytes -= 0;` 死循环拒绝服务。"
                "`Head-512` 因截断丢失尾部循环而漏报（`prob=0.2253`），`Head+Tail (256+256)` 保留了尾部循环与收尾状态更新，以 `0.9999` 置信度成功挽回检出。"
            ),
            "fix_suggestion_zh": "在对齐取模前校验剩余 `bytes >= bs->bl.request_alignment`，避免产生零长度子请求导致协程死循环。",
        },
        # --- Devign True Negative (TN) ---
        {
            "case_id": "devign_tn_qemu_ppc_fadd",
            "title": "QEMU PowerPC 浮点加法异常完备防护函数（真阴性安全基线）",
            "category": "Devign_TN",
            "dataset": "devign_custom/test",
            "source_id": "16528",
            "project": "qemu",
            "commit_id": str(dev_test.loc[16528, "commit_id"]),
            "cve_id": None,
            "cwe_id": "Safe",
            "ground_truth": 0,
            "code": compact_devign_code(str(dev_test.loc[16528, "func"])),
            "prob_head512_ref": float(ft_preds.loc[16528, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "函数对正负无穷相减（`VXISI`）与信令非数（`VXSNAN`）均进行了完备的前置判定并委托软浮点状态机 `float64_add` 计算，"
                "无任何裸指针偏移或外部输入驱动的内存分配，模型以 `0.0009` 极低漏洞概率准确判定为正常代码。"
            ),
            "fix_suggestion_zh": "当前实现边界防护完备，无需修改。",
        },
        # --- Devign False Positives (FP) ---
        {
            "case_id": "devign_fp_ffmpeg_h264_pred_mode",
            "title": "FFmpeg H.264 帧内预测模式校验函数（误报：调用方前置范围不变量不可见）",
            "category": "Devign_FP",
            "dataset": "devign_custom/test",
            "source_id": "8741",
            "project": "FFmpeg",
            "commit_id": str(dev_test.loc[8741, "commit_id"]),
            "cve_id": None,
            "cwe_id": "False_Positive",
            "ground_truth": 0,
            "code": compact_devign_code(str(dev_test.loc[8741, "func"])),
            "prob_head512_ref": float(ft_preds.loc[8741, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "【误报根因：跨函数前置不变量不可见】代码中使用嵌套数组查表 `top[h->intra4x4_pred_mode_cache[scan8[0] + 8*i]]`，"
                "在单函数视角下看似未经边界检查的静态小数组（长度 12）嵌套下标访问；但实际上 H.264 宏块解码器写入 `intra4x4_pred_mode_cache` 时已严格保证其值域落在 `[0, 11]` 内。"
            ),
            "fix_suggestion_zh": "静态安全代码（误报）；工程上可添加 `av_assert2((unsigned)mode < 12)` 显式化局部值域契约以降低静态/深度学习检测器误报。",
        },
        {
            "case_id": "devign_fp_qemu_set_mem_path",
            "title": "QEMU QOM 属性设置函数 set_mem_path（误报：宏封装类型转换与释放重赋值模式）",
            "category": "Devign_FP",
            "dataset": "devign_custom/test",
            "source_id": "18617",
            "project": "qemu",
            "commit_id": str(dev_test.loc[18617, "commit_id"]),
            "cve_id": None,
            "cwe_id": "False_Positive",
            "ground_truth": 0,
            "code": compact_devign_code(str(dev_test.loc[18617, "func"])),
            "prob_head512_ref": float(ft_preds.loc[18617, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "【误报根因：防御性宏隐藏与表面危险原语】函数包含 `MEMORY_BACKEND(o)` 动态转型宏及 `g_free(fb->mem_path); fb->mem_path = g_strdup(str);` 序列。"
                "QEMU 历史漏洞中大量 UAF/空指针补丁集中于此类生命周期属性回调，模型因看不见 `OBJECT_CHECK` 宏内部的运行时类型断言与调用栈锁保护而产生高置信度误报。"
            ),
            "fix_suggestion_zh": "静态安全代码（误报）；若 `str` 可能与 `fb->mem_path` 指向同一缓冲区，可先 `char * dup = g_strdup(str);` 再 `g_free` 以增强自赋值安全性。",
        },
        {
            "case_id": "devign_fp_qemu_hpet_diff",
            "title": "QEMU HPET 32 位硬件计数器模环绕差值计算（误报：合法无符号回绕算术）",
            "category": "Devign_FP",
            "dataset": "devign_custom/test",
            "source_id": "18244",
            "project": "qemu",
            "commit_id": str(dev_test.loc[18244, "commit_id"]),
            "cve_id": None,
            "cwe_id": "False_Positive",
            "ground_truth": 0,
            "code": compact_devign_code(str(dev_test.loc[18244, "func"])),
            "prob_head512_ref": float(ft_preds.loc[18244, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "【误报根因：有意模算术与整数溢出语法同构】`cmp = (uint32_t)t->cmp; diff = cmp - (uint32_t)current; diff = (int32_t)diff > 0 ? diff : 0;` "
                "利用 64→32 位截断与有符号转型精确模拟 HPET 32 位硬件定时器回绕语义，在词法特征上与 CWE-190/CWE-681 整数截断下溢高度相似，触发模型误报。"
            ),
            "fix_suggestion_zh": "静态安全代码（误报）；结合硬件寄存器规范注释即可通过人工复核排除。",
        },
        # --- Devign False Negatives (FN) ---
        {
            "case_id": "devign_fn_qemu_v9fs_mkdir",
            "title": "QEMU VirtFS proxy_mkdir 自定义字符串封装双重释放漏洞（漏报：跨过程语义缺失）",
            "category": "Devign_FN",
            "dataset": "devign_custom/test",
            "source_id": "2209",
            "project": "qemu",
            "commit_id": str(dev_test.loc[2209, "commit_id"]),
            "cve_id": None,
            "cwe_id": "CWE-415",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[2209, "func"])),
            "prob_head512_ref": float(ft_preds.loc[2209, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "【漏报根因：项目私有释放封装与幂等性误判】函数在第 10 行调用 `v9fs_string_free(&fullname)` 后，在 `if (retval < 0)` 分支外第 15 行再次冗余调用 "
                "`v9fs_string_free(&fullname)`。由于释放操作封装在自定义函数而非标准 `free()` 中，且代码控制流短小规整，单函数模型缺乏被调函数副作用摘要而发生漏报。"
            ),
            "fix_suggestion_zh": "删除末尾重复的第二次 `v9fs_string_free(&fullname)` 调用，或确保 `v9fs_string_free` 内部将指针置 `NULL`。",
        },
        {
            "case_id": "devign_fn_qemu_s390_phys_page",
            "title": "QEMU S390 页表转换返回值未检查与未初始化输出变量漏报",
            "category": "Devign_FN",
            "dataset": "devign_custom/test",
            "source_id": "19997",
            "project": "qemu",
            "commit_id": str(dev_test.loc[19997, "commit_id"]),
            "cve_id": None,
            "cwe_id": "CWE-252 / CWE-457",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[19997, "func"])),
            "prob_head512_ref": float(ft_preds.loc[19997, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "【漏报根因：跨过程返回值契约盲区】`target_ulong raddr;` 未初始化，若 `mmu_translate(...)` 页表翻译失败返回非零值，`raddr` 不会被赋值，"
                "函数直接 `return raddr;` 将泄漏栈上未初始化内存而非返回 `-1`（`MEMTX_ERROR`）。因不了解 `mmu_translate` 的失败契约，模型将其误判为普通包装函数。"
            ),
            "fix_suggestion_zh": "检查返回值：`if (mmu_translate(env, vaddr, MMU_INST_FETCH, asc, &raddr, &prot, false)) { return -1; }`。",
        },
        {
            "case_id": "devign_fn_qemu_s390_mchk_oob",
            "title": "QEMU S390 do_mchk_interrupt 差一边界越界读与长上下文稀释漏报",
            "category": "Devign_FN",
            "dataset": "devign_custom/test",
            "source_id": "7182",
            "project": "qemu",
            "commit_id": str(dev_test.loc[7182, "commit_id"]),
            "cve_id": None,
            "cwe_id": "CWE-193 / CWE-125",
            "ground_truth": 1,
            "code": compact_devign_code(str(dev_test.loc[7182, "func"])),
            "prob_head512_ref": float(ft_preds.loc[7182, "prob_unixcoder_head512"]),
            "explanation_zh": (
                "【漏报根因：宏常量差一错误 (Off-by-One) 与长函数特征稀释】第 11 行边界检查写为 `env->mchk_index > MAX_MCHK_QUEUE`（应为 `>=`），"
                "当 `mchk_index == MAX_MCHK_QUEUE` 时紧接着 `&env->mchk_queue[env->mchk_index]` 发生差一越界访问；同时函数含大量寄存器保存样板代码（978 tokens），稀释了细粒度比较符差异。"
            ),
            "fix_suggestion_zh": "将上界检查修正为 `if (env->mchk_index < 0 || env->mchk_index >= MAX_MCHK_QUEUE)`。",
        },
        # --- Real CVE Before/After Patch Pairs (PrimeVul & Big-Vul) ---
        {
            "case_id": "cve_2016_8605_guile_before",
            "title": "CVE-2016-8605 GNU Guile scm_mkdir 多线程 umask(0) 竞态权限漏洞（修复前）",
            "category": "CVE_Patch_Before",
            "dataset": "primevul_paired_test",
            "source_id": str(pv_417_vul["idx"]),
            "pair_group": "CVE-2016-8605",
            "project": str(pv_417_vul["project"]),
            "commit_id": str(pv_417_vul["commit_id"]),
            "cve_id": "CVE-2016-8605",
            "cwe_id": "CWE-275",
            "ground_truth": 1,
            "code": str(pv_417_vul["func"]).strip() + "\n",
            "explanation_zh": (
                "修复前在缺省权限分支中调用 `mask = umask(0); umask(mask);` 临时清空整个进程的 umask，多线程并发窗口内其他线程创建的文件将失去权限掩码保护。"
                "模型准确捕获危险系统调用序列并给出高风险预警。"
            ),
            "fix_suggestion_zh": "删除全局 `umask(0)` 调用，直接向 `mkdir(c_path, 0777)` 传入 `0777`，由操作系统内核原子应用当前进程 `umask`。",
        },
        {
            "case_id": "cve_2016_8605_guile_after",
            "title": "CVE-2016-8605 GNU Guile scm_mkdir 补丁修复版（移除 umask(0) 竞态窗口）",
            "category": "CVE_Patch_After",
            "dataset": "primevul_paired_test",
            "source_id": str(pv_417_ben["idx"]),
            "pair_group": "CVE-2016-8605",
            "project": str(pv_417_ben["project"]),
            "commit_id": str(pv_417_ben["commit_id"]),
            "cve_id": "CVE-2016-8605",
            "cwe_id": "CWE-275",
            "ground_truth": 0,
            "code": str(pv_417_ben["func"]).strip() + "\n",
            "explanation_zh": (
                "补丁移除了 `umask(0)` 与手动异或掩码计算，改为 `c_mode = SCM_UNBNDP(mode) ? 0777 : scm_to_uint(mode);`。"
                "模型预测漏洞概率由修复前的 `0.7841` 大幅下降至 `0.2843`（降幅 `-0.4998`），成功实现成对正确辨别（P-C）。"
            ),
            "fix_suggestion_zh": "已完成安全修复，消除了进程级 `umask` 竞态条件。",
        },
        {
            "case_id": "cve_2016_2495_android_before",
            "title": "CVE-2016-2495 Android Stagefright SampleTable 输入校验缺陷（修复前）",
            "category": "CVE_Patch_Before",
            "dataset": "bigvul_paired_cases",
            "source_id": "bigvul_case_25_before",
            "pair_group": "CVE-2016-2495",
            "project": str(bv_25["project"]),
            "commit_id": str(bv_25["commit_id"]),
            "cve_id": "CVE-2016-2495",
            "cwe_id": "CWE-20",
            "ground_truth": 1,
            "code": str(bv_25["func_before"]).strip() + "\n",
            "explanation_zh": (
                "Android `libstagefright` MP4 `stts` 表解析中仅通过 `!mTimeToSample.empty()` 判断重复初始化，"
                "当首个攻击性 box 的 `mTimeToSampleCount == 0` 时向量仍为空，允许后续伪造重复 `stts` box 绕过状态锁。"
            ),
            "fix_suggestion_zh": "引入独立布尔状态位 `mHasTimeToSample` 记录是否已解析过 `stts` 表，防止空表重入绕过。",
        },
        {
            "case_id": "cve_2016_2495_android_after",
            "title": "CVE-2016-2495 Android Stagefright SampleTable 补丁修复版（状态锁加固）",
            "category": "CVE_Patch_After",
            "dataset": "bigvul_paired_cases",
            "source_id": "bigvul_case_25_after",
            "pair_group": "CVE-2016-2495",
            "project": str(bv_25["project"]),
            "commit_id": str(bv_25["commit_id"]),
            "cve_id": "CVE-2016-2495",
            "cwe_id": "CWE-20",
            "ground_truth": 0,
            "code": str(bv_25["func_after"]).strip() + "\n",
            "explanation_zh": (
                "补丁将入口检查替换为显式状态标志 `if (mHasTimeToSample || data_size < 8)` 并在返回前设置 `mHasTimeToSample = true;`。"
                "模型预测漏洞概率由修复前的 `0.6707` 降至 `0.4003`（跨过 0.50 阈值翻转为正常），实现成对正确区分。"
            ),
            "fix_suggestion_zh": "已完成安全修复。",
        },
        {
            "case_id": "cve_2016_5356_wireshark_before",
            "title": "CVE-2016-5356 Wireshark CoSine 十六进制报文解析缓冲区溢出（修复前）",
            "category": "CVE_Patch_Before",
            "dataset": "bigvul_paired_cases",
            "source_id": "bigvul_case_127_before",
            "pair_group": "CVE-2016-5356",
            "project": str(bv_127["project"]),
            "commit_id": str(bv_127["commit_id"]),
            "cve_id": "CVE-2016-5356",
            "cwe_id": "CWE-119",
            "ground_truth": 1,
            "code": str(bv_127["func_before"]).strip() + "\n",
            "explanation_zh": (
                "修复前按固定常量 `ws_buffer_assure_space(buf, COSINE_MAX_PACKET_LEN)` 预留空间，但后续循环次数 `hex_lines` 由外部报文头参数 `pkt_len` 决定，"
                "当 `pkt_len > COSINE_MAX_PACKET_LEN` 时 `parse_single_hex_dump_line(line, pd, i*16)` 发生堆缓冲区越界写。"
            ),
            "fix_suggestion_zh": "校验 `pkt_len` 非负且不超过全局最大包长后，按实际 `pkt_len` 动态调用 `ws_buffer_assure_space(buf, pkt_len)`。",
        },
        {
            "case_id": "cve_2016_5356_wireshark_after",
            "title": "CVE-2016-5356 Wireshark CoSine 报文解析补丁修复版（按实际 pkt_len 扩容）",
            "category": "CVE_Patch_After",
            "dataset": "bigvul_paired_cases",
            "source_id": "bigvul_case_127_after",
            "pair_group": "CVE-2016-5356",
            "project": str(bv_127["project"]),
            "commit_id": str(bv_127["commit_id"]),
            "cve_id": "CVE-2016-5356",
            "cwe_id": "CWE-119",
            "ground_truth": 0,
            "code": str(bv_127["func_after"]).strip() + "\n",
            "explanation_zh": (
                "补丁将固定宏长度替换为实际长度 `ws_buffer_assure_space(buf, pkt_len)`，消除了缓冲区分配与循环写入上界不一致问题，"
                "模型预测概率由 `0.5016`（漏洞）降至 `0.3971`（正常）。"
            ),
            "fix_suggestion_zh": "已完成安全修复。",
        },
        # --- Juliet C/C++ 1.3 Anonymized CWE Examples ---
        {
            "case_id": "juliet_cwe121_stack_overflow_bad",
            "title": "Juliet CWE-121 栈缓冲区溢出标准测试用例（去注释与标识符匿名化）",
            "category": "Juliet_CWE_TP",
            "dataset": "juliet_samples_clean",
            "source_id": f"juliet_clean_{int(ju_cwe121_tp['id'])}",
            "project": "NIST-Juliet-1.3",
            "commit_id": str(ju_cwe121_tp["file_path"]),
            "cve_id": None,
            "cwe_id": "CWE-121",
            "ground_truth": 1,
            "code": str(ju_cwe121_tp["func_clean"]).strip() + "\n",
            "explanation_zh": (
                "在完全剥离 `bad`/`CWE121` 等标识符提示后，模型仍准确识别出局部栈缓冲区分配尺寸小于 `memcpy`/`memmove`/下标写入源数据长度的典型栈溢出模式。"
            ),
            "fix_suggestion_zh": "确保栈上目标缓冲区容量不小于源拷贝字节数（含末尾 NUL 终止符），或改用带目标容量校验的安全拷贝接口。",
        },
        {
            "case_id": "juliet_cwe415_double_free_bad",
            "title": "Juliet CWE-415 堆内存双重释放标准测试用例（去注释与标识符匿名化）",
            "category": "Juliet_CWE_TP",
            "dataset": "juliet_samples_clean",
            "source_id": f"juliet_clean_{int(ju_cwe415_tp['id'])}",
            "project": "NIST-Juliet-1.3",
            "commit_id": str(ju_cwe415_tp["file_path"]),
            "cve_id": None,
            "cwe_id": "CWE-415",
            "ground_truth": 1,
            "code": str(ju_cwe415_tp["func_clean"]).strip() + "\n",
            "explanation_zh": (
                "匿名化代码在同一指针生命周期内连续两次执行释放原语（`free` / `delete`）而未置空或提前返回，"
                "验证了模型对标准 C/C++ 内存释放原语具有强泛化能力（Juliet Clean 上 CWE-415 召回率达 100%，AUC 67.22%）。"
            ),
            "fix_suggestion_zh": "首次释放指针后立即将其赋值为 `NULL`，消除悬垂指针二次释放路径。",
        },
        {
            "case_id": "juliet_cwe190_int_overflow_good",
            "title": "Juliet CWE-190 整数溢出安全修复对照用例（goodB2G 上界守卫）",
            "category": "Juliet_CWE_TN",
            "dataset": "juliet_samples_clean",
            "source_id": f"juliet_clean_{int(ju_cwe190_tn['id'])}",
            "project": "NIST-Juliet-1.3",
            "commit_id": str(ju_cwe190_tn["file_path"]),
            "cve_id": None,
            "cwe_id": "CWE-190 (Mitigated)",
            "ground_truth": 0,
            "code": str(ju_cwe190_tn["func_clean"]).strip() + "\n",
            "explanation_zh": (
                "该 `good` 变体在执行乘法/自增运算前显式校验操作数绝对值不超过类型上界（如 `sqrt(MAX)` 或 `MAX - 1`），"
                "模型识别出算术守卫分支并正确判定为安全代码。"
            ),
            "fix_suggestion_zh": "已具备前置溢出守卫检查，无需额外修改。",
        },
    ]

    enriched_cases: list[dict[str, Any]] = []
    for spec in raw_specs:
        pred = detector.predict(spec["code"], top_k=5)
        item = {
            "case_id": spec["case_id"],
            "title": spec["title"],
            "category": spec["category"],
            "dataset": spec["dataset"],
            "source_id": spec["source_id"],
            "project": spec["project"],
            "commit_id": spec["commit_id"],
            "cve_id": spec["cve_id"],
            "cwe_id": spec["cwe_id"],
            "pair_group": spec.get("pair_group"),
            "ground_truth": spec["ground_truth"],
            "ground_truth_text": "vulnerable" if spec["ground_truth"] == 1 else "benign",
            "pred_label": pred["label"],
            "pred_label_text": pred["label_text"],
            "prob_vul": pred["prob_vul"],
            "prob_benign": pred["prob_benign"],
            "threshold": pred["threshold"],
            "prob_head512_ref": spec.get("prob_head512_ref"),
            "num_lines": pred["num_lines"],
            "full_token_len": pred["full_token_len"],
            "truncated": pred["truncated"],
            "explanation_zh": spec["explanation_zh"],
            "fix_suggestion_zh": spec["fix_suggestion_zh"],
            "top_suspicious_lines": pred["top_suspicious_lines"],
            "line_scores": pred["line_scores"],
            "code": spec["code"],
        }
        enriched_cases.append(item)

    demo_payload = {
        "schema_version": "1.0",
        "detector_checkpoint": "checkpoints/best_detector",
        "detector_model": "UniXcoder (microsoft/unixcoder-base, End-to-End Fine-tuned, Head+Tail 256+256)",
        "num_cases": len(enriched_cases),
        "categories_summary": pd.Series([c["category"] for c in enriched_cases]).value_counts().to_dict(),
        "cases": enriched_cases,
    }
    json_path = cases_dir / "web_demo_cases.json"
    json_path.write_text(json.dumps(demo_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Cases] Saved {len(enriched_cases)} rich cases to {json_path.relative_to(ROOT)}")

    # Build detailed error_analysis_cases.md
    by_id = {c["case_id"]: c for c in enriched_cases}

    def render_case_block(c: dict[str, Any]) -> str:
        top_lines_md = "\n".join(
            f"  - Rank {tl['rank']}（第 {tl['line_no']} 行，注意力得分 `{tl['score']:.4f}`）：`{tl['code'].strip()}`"
            for tl in c["top_suspicious_lines"][:3]
        )
        h512_str = f" | `Head-512` 对照概率：`{c['prob_head512_ref']:.4f}`" if c.get("prob_head512_ref") is not None else ""
        return (
            f"### `{c['case_id']}` — {c['title']}\n\n"
            f"- **来源项目 / 样本标识**：`{c['project']}`（`{c['dataset']}` ID `{c['source_id']}`，Commit/Path `{c['commit_id'][:36]}`）\n"
            f"- **真实标签 vs. 模型预测**：真实 `{c['ground_truth']} ({c['ground_truth_text']})` | "
            f"预测 `{c['pred_label']} ({c['pred_label_text']})` | **漏洞概率 `prob_vul = {c['prob_vul']:.4f}`**{h512_str}\n"
            f"- **代码规模**：{c['num_lines']} 行（适配后 `{c['full_token_len']}` UniXcoder tokens，`truncated={c['truncated']}`）\n"
            f"- **注意力机制定位的前 3 可疑代码行**：\n{top_lines_md}\n"
            f"- **机理剖析**：{c['explanation_zh']}\n"
            f"- **修复 / 改进建议**：{c['fix_suggestion_zh']}\n\n"
            f"```c\n{c['code'].rstrip()}\n```\n"
        )

    err_md_parts = [
        "# 典型检测样本、误报漏报根因剖析与真实 CVE 补丁前后对比分析报告\n\n"
        "> 本文件基于生产级最优检测器 `checkpoints/best_detector/`（端到端微调 `UniXcoder + Head+Tail (256+256)`，CPU 实测推理）自动生成，"
        "供毕业论文第 4 章“典型案例分析与误报漏报机理讨论”及后续 Web 漏洞检测系统演示库直接引用。\n\n"
        "## 一、高置信度真阳性检出与超长函数挽回案例（True Positives）\n",
        render_case_block(by_id["devign_tp_ffmpeg_mxf_index"]),
        render_case_block(by_id["devign_tp_ffmpeg_jpeg2000_cod"]),
        render_case_block(by_id["devign_tp_qemu_long_rescued_pdiscard"]),
        "---\n\n## 二、典型误报案例深度剖析（False Positives：为何安全代码被判为高危？）\n\n"
        "在 `devign_custom` 测试集（1,478 条正常样本）上，最优模型产生 417 条误报（FPR = 28.21%）。"
        "结合以下三类代表性样本可见，函数级模型的误报主要源于**跨函数前置值域不变量不可见**、**C 语言防御性宏展开隐藏**以及**合法模环绕算术与溢出漏洞语法同构**：\n",
        render_case_block(by_id["devign_fp_ffmpeg_h264_pred_mode"]),
        render_case_block(by_id["devign_fp_qemu_set_mem_path"]),
        render_case_block(by_id["devign_fp_qemu_hpet_diff"]),
        "---\n\n## 三、典型漏报案例深度剖析（False Negatives：为何真实漏洞逃过检测？）\n\n"
        "在 `devign_custom` 测试集（1,237 条漏洞样本）上，最优模型产生 412 条漏报（FNR = 33.31%）。"
        "具体根因集中于**跨过程自定义分配/释放原语缺少过程间摘要**、**被调函数失败返回值与输出参数未初始化契约盲区**以及**长函数中单字符比较符差一错误（`<` vs `<=`）被样板代码稀释**：\n",
        render_case_block(by_id["devign_fn_qemu_v9fs_mkdir"]),
        render_case_block(by_id["devign_fn_qemu_s390_phys_page"]),
        render_case_block(by_id["devign_fn_qemu_s390_mchk_oob"]),
        "---\n\n## 四、真实 CVE 漏洞修复前后成对敏感度验证（Before vs. After Patch）\n\n"
        "尽管跨项目成对评测（PrimeVul / Big-Vul）整体上受限于单行补丁细微差异（`P-C = 2.30% ~ 4.00%`），"
        "当补丁消除了明确的危险 API 调用模式或引入了局部结构化守卫时，模型能够给出显著的风险降幅并翻转判定结果：\n",
        render_case_block(by_id["cve_2016_8605_guile_before"]),
        render_case_block(by_id["cve_2016_8605_guile_after"]),
        render_case_block(by_id["cve_2016_2495_android_before"]),
        render_case_block(by_id["cve_2016_2495_android_after"]),
        render_case_block(by_id["cve_2016_5356_wireshark_before"]),
        render_case_block(by_id["cve_2016_5356_wireshark_after"]),
    ]

    err_md_path = cases_dir / "error_analysis_cases.md"
    err_md_path.write_text("\n".join(err_md_parts), encoding="utf-8")
    print(f"[Cases] Saved detailed error analysis to {err_md_path.relative_to(ROOT)}")
    return enriched_cases


def main() -> None:
    font_used = configure_matplotlib_fonts()
    print(f"[Init] Matplotlib font configured: {font_used}")

    tables_dir = ROOT / "results" / "tables"
    figs_dir = ROOT / "results" / "figures"
    cases_dir = ROOT / "results" / "cases"
    for d in (tables_dir, figs_dir, cases_dir):
        d.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "data/processed/dataset_stats.json", "r", encoding="utf-8") as f:
        ds_stats = json.load(f)
    frozen_df = pd.read_csv(ROOT / "results/frozen/frozen_metrics.csv")
    with open(ROOT / "results/frozen/frozen_metrics.json", "r", encoding="utf-8") as f:
        frozen_json = json.load(f)
    with open(ROOT / "results/finetune/finetune_metrics.json", "r", encoding="utf-8") as f:
        ft_json = json.load(f)
    abl_df = pd.read_csv(ROOT / "results/finetune/ablation_longcode.csv")
    with open(ROOT / "results/finetune/training_histories.json", "r", encoding="utf-8") as f:
        th_json = json.load(f)
    with open(ROOT / "results/finetune/cross_dataset_metrics.json", "r", encoding="utf-8") as f:
        cdm_json = json.load(f)

    ft_preds = pd.read_parquet(ROOT / "results/finetune/best_test_predictions.parquet")
    fr_preds = pd.read_parquet(ROOT / "results/frozen/frozen_test_preds.parquet")

    # 1. Tables
    build_tab1_dataset_summary(ds_stats, tables_dir)
    build_tab2_frozen_comparison(frozen_df, tables_dir)
    build_tab3_frozen_vs_finetune(frozen_df, ft_json, th_json, tables_dir)
    build_tab4_longcode_ablation(abl_df, frozen_json, ft_json, tables_dir)
    build_tab5_cross_dataset_generalization(frozen_json, cdm_json, tables_dir)

    # 2. Figures
    plot_fig1_token_length_dist(ds_stats, figs_dir)
    plot_fig2_frozen_classifiers(frozen_df, figs_dir)
    plot_fig3_frozen_vs_finetune(frozen_df, ft_json, figs_dir)
    plot_fig4_training_curves(th_json, figs_dir)
    plot_fig5_longcode_ablation(abl_df, frozen_json, figs_dir)
    plot_fig6_confusion_and_roc(ft_preds, fr_preds, figs_dir)
    plot_fig7_cross_dataset_and_cwe(frozen_json, cdm_json, figs_dir)

    # 3. Cases & Error Analysis
    curate_cases_and_error_analysis(cases_dir)
    print("[Done] All thesis tables, figures, and curated cases generated successfully.")


if __name__ == "__main__":
    main()
