# vuldetect — 基于深度学习与预训练大语言模型的代码漏洞检测系统设计与实现

**Function-Level C/C++ Vulnerability Detection & Line-Level Attention Localization with Pre-trained Code Language Models (`CodeBERT` / `GraphCodeBERT` / `UniXcoder`)**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](pyproject.toml)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](pyproject.toml)

---

## 项目简介 (Overview)

`vuldetect` 面向 C/C++ 源代码安全审计场景，基于预训练代码语言模型（`CodeBERT`、`GraphCodeBERT`、`UniXcoder`）构建**函数级漏洞二分类检测**与**行级注意力可疑代码定位（Line-Level Attention Attribution）**流水线，为后端判别式快速初筛与大语言模型（LLM）漏洞成因解释/修复建议提供统一算法底座。

### 核心亮点 (Key Highlights)

- **数据审计与双轨零泄漏基准**：对原始 Devign（27,318 条 QEMU/FFmpeg C 函数）执行去空白规范化 SHA-256 指纹审计，剔除 176 条跨集冲突/重复样本后构建**零哈希重叠 8:1:1 划分（`devign_custom`，27,142 条）**，同时保留 **CodeXGLUE 官方划分（`devign_official`）** 以便与文献基线严格对齐。
- **首尾拼接长代码策略（`UniXcoder Head+Tail 256+256`）实现精度与吞吐帕累托最优**：
  - 在零泄漏 `devign_custom` 测试集（$n=2,715$）上取得 **69.47% Accuracy / 66.56% F1 / 77.26% ROC-AUC / 77.11% PR-AUC**；在 `>512` tokens 超长函数子集（占比 37.61%）上较直接截断 `Head-512` 提升 **+5.58% Accuracy**（`57.39% → 62.98%`）与 **+5.95% ROC-AUC**，且保持单窗口同级推理吞吐（**143.9 samples/s**）。
  - 在 **CodeXGLUE 官方基准（`devign_official`）** 上，`UniXcoder` 微调取得 **67.68% Accuracy（75.80% ROC-AUC）**，较官方 `CodeBERT` 基线（**62.08%**）提升 **+5.60 个百分点**，并超越 `PLBART`（63.18%）与 `CoTexT`（66.62%）。
- **48 组冻结预训练特征 × 轻量分类器系统评测**：无需反向传播更新预训练主干，`UniXcoder` 单窗口特征提取吞吐达 **315.3 samples/s**，配合轻量 `MLP` / `GatedResMLP` 取得 **62.80% Accuracy / 70.44% ROC-AUC**，并在匿名化跨库合成基准 `Juliet Clean` 上展现出优于全量微调的跨域稳健性（**62.71% Acc / 67.52% AUC**）。
- **LineVul 风格行级注意力定位与格式伪影自适应消除**：`src/vuldetect/inference.py` 实现尾层多头自注意力去对角线行级投影（$\sum s_i / \sqrt{|T_\ell|}$ 长度正则化）及无损双换行自适应映射 `adapt_code_to_devign_spacing()`，有效消除公开数据集换行符分布伪影，精准输出 Top-K 高危代码行。

---

## 核心实验结果汇总 (Verified Benchmark Results)

### 1. 主实验对比（`devign_custom` 零泄漏划分 & `devign_official` 官方基准）

| 数据集划分 | 模型底座 / 方法 | 训练范式与截断策略 | Test Acc (%) | Precision (%) | Recall (%) | F1 (%) | ROC-AUC (%) | 推理吞吐 (samples/s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `devign_official` | BiLSTM / TextCNN / RoBERTa | CodeXGLUE 文献基线 | 59.37 / 60.69 / 61.05 | - | - | - | - | - |
| `devign_official` | CodeBERT (Lu et al., 2021) | CodeXGLUE 官方全量微调 | 62.08 | - | - | - | - | - |
| `devign_official` | PLBART / CoTexT | 文献公开序列微调基线 | 63.18 / 66.62 | - | - | - | - | - |
| `devign_official` | **UniXcoder (Ours)** | 冻结特征 (`Mean`) + `MLP` | 61.71 | 56.46 | 72.75 | 63.58 | 69.26 | **315.3** |
| `devign_official` | **UniXcoder (Ours)** | 端到端微调 (`Head-512`) | **67.68** | 66.15 | 60.72 | 63.32 | **75.80** | 144.3 |
| `devign_custom` | CodeBERT | 冻结特征 (`[CLS]`) + `LR` | 59.82 | 55.84 | 56.43 | 56.13 | 64.03 | 279.3 |
| `devign_custom` | GraphCodeBERT | 冻结序列 (`Seq-16`) + `BiGRU-Attn` | 59.56 | 53.73 | 80.84 | 64.56 | 68.54 | 278.0 |
| `devign_custom` | UniXcoder | 冻结特征 (`Mean`) + `GatedResMLP` | 62.39 | 56.48 | 76.07 | 64.83 | 70.44 | 315.2 |
| `devign_custom` | UniXcoder | 冻结多段 (`Chunk3`) + `MLP` | 62.80 | 57.56 | 69.85 | 63.11 | 70.38 | 188.4 |
| `devign_custom` | CodeBERT | 端到端微调 (`Head-512`) | 65.93 | 66.60 | 50.61 | 57.51 | 72.90 | 143.6 |
| `devign_custom` | UniXcoder | 端到端微调 (`Head-512`) | 66.30 | 62.82 | 63.78 | 63.30 | 75.22 | 144.6 |
| `devign_custom` | **UniXcoder (`Sliding 3×512`)** | 端到端微调 + 门控层次注意力 | 68.58 | 66.35 | 62.97 | 64.62 | 76.38 | 86.9 |
| `devign_custom` | **UniXcoder (`Head+Tail 256+256`)** | **端到端微调（生产级最优模型）** | **69.47** | **66.43** | **66.69** | **66.56** | **77.26** | **143.9** |

> 完整 5 张实验汇总表见 [`results/tables/`](results/tables/)，详细机理剖析与跨数据集（Juliet 8 类 CWE、PrimeVul 成对补丁、Big-Vul 极度不平衡）评估见 [`docs/experiment_report.md`](docs/experiment_report.md)。

### 2. 关键实验图表预览 (Key Figures)

#### （1）冻结预训练特征 vs. 端到端微调及 CodeXGLUE 官方基准对照
![冻结特征与端到端微调对比](results/figures/fig3_frozen_vs_finetune.png)

#### （2）超长 C/C++ 函数截断与多段聚合消融实验（`<=512` vs. `>512` Tokens）
![超长函数截断策略消融实验](results/figures/fig5_longcode_ablation.png)

#### （3）最优检测器（`UniXcoder Head+Tail`）混淆矩阵、ROC 与 PR 曲线
![混淆矩阵与ROC曲线](results/figures/fig6_confusion_and_roc.png)

---

## 仓库目录结构 (Repository Layout)

```text
vuldetect/
├── src/vuldetect/                 # 核心算法与生产推理模块
│   ├── data.py                    # Devign 去重双轨划分、Juliet 去标识符清洗、PrimeVul/Big-Vul 构建
│   ├── frozen_models.py           # 冻结编码器特征提取与 LR / MLP / GatedResMLP / BiGRU-Attn 分类头
│   ├── finetune_models.py         # 端到端微调架构、Head+Tail (256+256) 与 Sliding-Window 层次聚合
│   └── inference.py               # VulnerabilityDetector 生产级推理与 LineVul 风格行级注意力归因
├── scripts/                       # 实验全流程可复现脚本
│   ├── 01_prepare_data.py         # 本地 CPU 数据清洗、双轨划分、分词统计与云端数据包打包
│   ├── 02_frozen_experiments.py   # 实验一：48 组冻结预训练特征 + 轻量分类器训练与跨库评测 (GPU)
│   ├── 03_finetune_and_ablation.py# 实验二 & 三：端到端微调、超长代码消融与成对补丁评测 (GPU)
│   └── 04_plot_and_analyze.py     # 一键生成 5 张论文表格、7 组 300-DPI PNG/PDF 图表与 20 个案例
├── results/                       # 已核验的完整实验指标、图表与典型案例产物
│   ├── tables/                    # tab1 ~ tab5 指标汇总表 (.csv & .md)
│   ├── figures/                   # fig1 ~ fig7 论文级高清配图 (.png & .pdf)
│   ├── cases/                     # 20 个精选 Web 演示案例 (web_demo_cases.json) 与误报漏报深度分析
│   ├── frozen/                    # 实验一完整指标、训练曲线、测试集预测与 Colab L4 运行日志
│   └── finetune/                  # 实验二/三完整指标、训练历史、跨库预测与 Colab T4 运行日志
├── docs/
│   ├── training_plan.md           # 四阶段实验设计矩阵与交付规范
│   └── experiment_report.md       # 实验评估、图表分析与误报/漏报机理综合报告
├── notebooks/
│   └── 00_colab_setup.ipynb       # Google Colab GPU 环境初始化与数据集快速拉取示例
├── refs/
│   └── references_gbt7714.md      # 30 篇核心领域参考文献整理（GB/T 7714-2015 格式）
├── RESOURCES.md                   # 数据集统计、预训练模型说明与工程备忘
└── pyproject.toml                 # Python 3.12 与 PyTorch / Transformers 依赖锁配置 (uv)
```

> **说明**：原始数据集（`data/`）、本地预训练底座（`models/`）与训练权重（`checkpoints/*.pt`）体积较大，已配置在 `.gitignore` 中不随 Git 仓库提交。

---

## 环境安装与实验复现 (Setup & Reproduction)

### 1. 安装依赖

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 虚拟环境与依赖锁文件：

```bash
uv sync
```

### 2. 四步复现实验流水线

```bash
# Step 1: 清洗原始数据集、生成零重叠划分与分词长度统计（本地 CPU）
uv run python scripts/01_prepare_data.py

# Step 2: 运行冻结预训练特征 + 4 类轻量分类器矩阵实验（GPU）
uv run python scripts/02_frozen_experiments.py

# Step 3: 运行端到端微调、Head+Tail / Sliding-Window 消融及跨库评测（GPU）
uv run python scripts/03_finetune_and_ablation.py

# Step 4: 从实验结果一键生成全部论文表格、高清 PDF/PNG 图表与行级归因案例（本地 CPU）
uv run python scripts/04_plot_and_analyze.py
```

---

## 快速上手：函数漏洞检测与行级定位 (Quick Start)

将微调权重置于 `checkpoints/best_detector/` 后，仅需 10 行代码即可通过 `VulnerabilityDetector` 在 CPU 或 GPU 上完成函数漏洞概率预测与高危代码行定位（运行时指定 `PYTHONPATH=src`）：

```python
from vuldetect.inference import VulnerabilityDetector

detector = VulnerabilityDetector("checkpoints/best_detector", device="cpu")
code = """void copy_input(const char *user_buf) {
    char stack_buf[32];
    strcpy(stack_buf, user_buf);
}"""
res = detector.predict(code, top_k=3)
print(f"Result: {res['label_text']} (prob={res['prob_vul']:.4f})")
for line in res["top_suspicious_lines"]:
    print(f"  Rank {line['rank']} | L{line['line_no']} (score={line['score']:.4f}): {line['code']}")
```

---

## 致谢与参考基准 (References)

本项目评测数据集与对比基线构建于 [Devign](https://papers.nips.cc/paper/2019/hash/49265d2447bc3bbfe9e76306ce40a31f-Abstract.html)、[CodeXGLUE](https://github.com/microsoft/CodeXGLUE)、[PrimeVul](https://github.com/DLVulDet/PrimeVul)、[Big-Vul](https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset)、[NIST Juliet C/C++ 1.3](https://samate.nist.gov/SARD/test-suites/112) 及预训练模型 [CodeBERT](https://huggingface.co/microsoft/codebert-base)、[GraphCodeBERT](https://huggingface.co/microsoft/graphcodebert-base)、[UniXcoder](https://huggingface.co/microsoft/unixcoder-base) 之上，完整文献列表见 [`refs/references_gbt7714.md`](refs/references_gbt7714.md)。
