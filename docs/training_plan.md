# 模型训练与实验总体方案（Colab 云端执行版）

> 对照《课题申请表》（表6）、《任务书》（表7）及《评分表》（表3/表4）制定。所有重计算均通过 `colab` CLI 在远程 GPU（`A100` / `H100`）上执行，结果与最优权重同步回本地 `results/` 与 `checkpoints/`。

## 1. 数据整理与划分（对应任务书研究内容 1）

- **主数据集**：`data/raw/devign/`（27,318 条 QEMU / FFmpeg C 函数，正负样本约 45% : 55%）
  1. 代码规范化去重（保留原始换行以支持行级高亮，按去空白指纹剔除重复冲突样本）。
  2. 生成两套划分存入 `data/processed/devign/`：
     - `custom_split`：去重后按 **8 : 1 : 1 分层随机划分**（固定 `seed=42`，满足任务书自主划分要求）。
     - `official_split`：CodeXGLUE 官方划分（用于与文献公开基线公平对比）。
  3. 统计字符数、代码行数及 3 种 Tokenizer 下的 Token 长度分布（重点统计 `>512` 比例），生成论文数据分布图。
- **辅助评测集**（不参与主模型训练，用于实验三泛化与案例分析）：
  - `PrimeVul` 成对测试集（`primevul_test_paired.jsonl`，漏洞函数 vs 修复后函数成对评测）。
  - `Big-Vul` 与 `Juliet C/C++ 1.3` 抽样典型 CWE 用例集（覆盖缓冲区溢出、空指针解引用、整数溢出、释放后重用等常见 CWE）。

---

## 2. 四组实验矩阵（对应论文第 3、4 章核心图表）

### 实验一：冻结预训练特征 + 轻量神经网络分类器对比（核心贴题实验）
> 严格对应导师申报表：“利用已有预训练代码语言模型提取代码语义特征，结合简单的神经网络分类器，实现对代码是否存在漏洞的二分类判断，不涉及大模型从头预训练”。

- **特征编码器（冻结参数）**：
  1. `microsoft/codebert-base`
  2. `microsoft/graphcodebert-base`（注意无预训练 pooler，统一从 `last_hidden_state` 池化）
  3. `microsoft/unixcoder-base`
- **池化方式对比**：`[CLS]` 向量 vs. `Mean Pooling`（掩码均值池化）
- **下游分类器对比**：
  1. `Logistic Regression`（线性可分性参考基线）
  2. `MLP`（`768 -> 256 -> 2`，含 LayerNorm、GELU、Dropout，主轻量神经网络分类器）
  3. `Token-level BiGRU / TextCNN Head`（在冻结的 `L × 768` 序列隐状态上训练轻量序列分类头，保留局部漏洞模式）
- **输出指标**：Accuracy、Precision、Recall、F1、ROC-AUC（在 `custom_split` 与 `official_split` 上分别评测）。

### 实验二：冻结特征 vs. 端到端微调（Fine-tuning）及超长代码消融实验
> 既验证不从头预训练下的性能上限，又产出供 Web 系统实际部署的高精度权重与行级注意力分数。

- **训练策略对比**：在 `CodeBERT`、`GraphCodeBERT`、`UniXcoder` 上对比 **Frozen + MLP** vs. **End-to-End Fine-tuning**（`lr=2e-5`，AdamW，Cosine Warmup，BF16，Early Stopping）。
- **超长函数截断消融（以最优底座 `UniXcoder` 为对象）**：
  1. `Head-512`：直接截断保留前 512 tokens（标准基线）
  2. `Head+Tail (256+256)`：保留函数签名/局部变量声明（前 256）+ 返回前逻辑（后 256）
  3. `Sliding Window Chunking`：滑动窗口切成多段（如 `max_len=512, stride=256`，最多 3 段）分别编码后经注意力/最大值池化聚合分类

### 实验三：跨数据集泛化、成对修复辨别与系统适用范围分析
> 对应任务书研究内容 4：“结合典型代码样例验证系统功能，分析误报、漏报原因及系统适用范围”。

1. **Juliet 典型 CWE 合成样例测试**：检验模型在边界清晰的标准漏洞模式（`bad()` vs `good()`）上的检出率。
2. **PrimeVul / Big-Vul 真实漏洞修复前后成对测试（Pairwise Evaluation）**：评估模型能否区分仅相差几行补丁的“修复前漏洞函数”与“修复后安全函数”，借此深入讨论真实场景标签噪声、类别极度不平衡及跨项目泛化瓶颈。
3. **误报（FP）与漏报（FN）典型样本自动归档**：导出高置信度 TP、FP、FN 样本及注意力权重最高的前 K 行代码，形成案例分析素材与 Web 系统内置演示库。

---

## 3. 交付产物规范

```
finalDesign/
├── src/vuldetect/          # 可复用工程代码（数据处理、模型定义、训练评估、推理与行级注意力提取）
├── scripts/                # 云端一键运行脚本（01_prepare_data.py, 02_extract_and_train_frozen.py, 03_finetune_and_ablation.py, 04_eval_and_cases.py）
├── results/
│   ├── tables/             # CSV / Markdown 指标汇总表（直接贴入论文）
│   ├── figures/            # 高分辨率对比柱状图、训练曲线、混淆矩阵、长度分布图（PDF/PNG）
│   └── cases/              # 典型 TP / FP / FN 样本与可疑行定位 JSON
└── checkpoints/
    └── best_detector/      # 最优模型权重与配置（供后续 FastAPI Web 系统直接加载推理）
```
