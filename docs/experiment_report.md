# 实验评估、图表分析与案例研究综合报告

> **对应毕业论文题目**：基于深度学习与预训练大语言模型的代码漏洞检测系统设计与实现  
> **章节映射关系**：本报告第 1～2 节可直接映射至毕业论文**第 3 章（数据集构建与漏洞检测模型设计）**，第 3～6 节可直接映射至毕业论文**第 4 章（实验评估、典型案例分析与系统适用性讨论）**。报告内所有指标均与 `data/processed/dataset_stats.json`、`results/frozen/`、`results/finetune/`、`results/tables/` 及 Colab 真实 GPU 运行日志严格核验一致。

---

## 1. 实验环境与总体方案说明

### 1.1 软硬件实验环境
为兼顾任务书“利用已有预训练代码语言模型提取代码语义特征，结合轻量神经网络分类器实现函数级漏洞二分类检测（不从头预训练大模型）”的总体要求与学术对比严谨性，本研究采用“**本地 CPU 数据清洗与生产推理 + 云端 GPU 特征提取与微调对比**”的协同计算架构：

- **本地开发与推理环境**：Linux 工作站，Python 3.12（`uv` 虚拟环境），PyTorch 2.11.0、Transformers 5.24.0、Scikit-learn、Pandas、Matplotlib。生产级最优模型通过 `src/vuldetect/inference.py` 在本地 CPU 上离线加载 `models/unixcoder-base` 与 `checkpoints/best_detector/` 完成函数级推理及行级注意力（Line-Level Attention）归因定位。
- **云端特征提取与轻量分类器训练环境（实验一，`vd-frozen`）**：Google Colab **NVIDIA L4 GPU**（22.03 GB 显存，BFloat16 混合精度，PyTorch 2.14.1+cu130，随机种子 `seed=42`，完整日志见 `results/frozen/colab_run_log.md`）。
- **云端端到端微调与超长代码消融环境（实验二与实验三，`vd-finetune`）**：Google Colab **NVIDIA Tesla T4 GPU**（14.56 GiB 显存，FP16 混合精度，AdamW 优化器，梯度累积等效批大小 32，余弦退火预热调度，`seed=42`，完整日志见 `results/finetune/colab_run_log.md`）。

### 1.2 四阶段实验设计矩阵
1. **数据质量审计与双轨划分构建**：对主数据集 Devign 执行空白规范化 SHA-256 指纹去重与冲突标签剔除，同时保留 CodeXGLUE 官方划分（`devign_official`）与零重叠 8:1:1 自主分层划分（`devign_custom`），并构建 PrimeVul 成对补丁集、Juliet 8 类 CWE 去标识符集与 Big-Vul 极度不平衡集。
2. **实验一（冻结预训练特征 + 轻量分类器对比）**：冻结 `CodeBERT`、`GraphCodeBERT`、`UniXcoder` 三种预训练编码器，系统对比 `[CLS]`、掩码均值池化（`Mean Pooling`）、16 段序列池化（`Seq-16`）及滑动多段聚合（`Chunk3`）与 `LogisticRegression`、`MLP`、`GatedResMLP`、`BiGRU-Attn` 四类分类器（共 48 组实验）。
3. **实验二（冻结特征 vs. 端到端全量微调 & 超长函数截断消融）**：在不从头预训练的前提下评估端到端微调带来的表征对齐增益，与 CodeXGLUE 官方公开基线正面对比，并针对 C/C++ 超长函数（`>512` tokens）对比 `Head-512`、`Head+Tail (256+256)` 与 `Sliding-Window (3×512, stride=256)` 三种策略。
4. **实验三（跨数据集泛化、格式伪影消融、成对补丁辨别与误报漏报机理分析）**：在 Juliet、PrimeVul Paired 与 Big-Vul 上评估跨项目泛化边界、成对补丁指标（`P-C`、`P-V`、`P-B`、`P-R`）与类别极度不平衡表现，结合行级注意力得分完成 20 个典型案例归档与误报/漏报根因剖析。

---

## 2. 数据集构建、清洗去重与子词长度分布分析（对应论文第 3 章）

> 对应汇总表：`results/tables/tab1_dataset_summary.md`（`.csv`）  
> 对应分布图：`results/figures/fig1_token_length_dist.png`（`.pdf`）

### 2.1 Devign 数据审计与双轨划分结果
对原始 Devign 数据集（来自 QEMU 与 FFmpeg 真实漏洞修复提交，共 **27,318** 条 C 函数，正例 12,460 条 / 负例 14,858 条，漏洞占比 **45.61%**）进行去空白规范化哈希（`re.sub(r"\s+", "", func)` 的 SHA-256）审计后发现：
- **CodeXGLUE 官方划分（`devign_official`）存在跨集重叠与冲突噪声**：训练集 21,854 条（45.84% 正例）、验证集 2,732 条（43.45% 正例）、测试集 2,732 条（45.94% 正例）之间存在 **22 组跨划分完全相同的规范化代码哈希**（其中 Train-Valid 共享 8 组、Train-Test 共享 13 组、Valid-Test 共享 1 组），且全量合并后存在 **86 组代码完全相同但人工标签相反的冲突哈希（共 172 条样本）** 以及 **4 条同标签重复样本**。
- **自主去重分层划分（`devign_custom`）**：严格剔除上述 176 条冲突与重复样本后，得到 **27,142** 条唯一样本（漏洞样本 12,370 条，正常样本 14,772 条，正例占比 **45.58%**；其中 QEMU 17,495 条、FFmpeg 9,647 条）。按 `seed=42` 执行 **8 : 1 : 1** 分层随机划分后，得到训练集 **21,713** 条（45.58% 正例）、验证集 **2,714** 条（45.58% 正例）、测试集 **2,715** 条（1,237 正 / 1,478 负，**45.56%** 正例），经校验三者间 `norm_hash` 重叠数为 **0**。

### 2.2 三种预训练分词器下的序列长度与截断瓶颈分析
如图 `fig1_token_length_dist` 与表 `tab1_dataset_summary` 所示，真实开源 C/C++ 系统代码普遍偏长，标准 Transformer 的 `512` 子词窗口存在显著截断风险：
1. **分词效率显著差异**：`CodeBERT` 与 `GraphCodeBERT` 共享相同的 RoBERTa BPE 词表，在清洗后 Devign（27,142 条）上的子词长度均值为 **1,117.36**、中位数为 **484.5**、P90 高达 **2,423.0**，超过 512 tokens 的函数达 **13,100 条（占 48.26%）**，超过 1,024 tokens 的占 **27.89%**。相比之下，`UniXcoder` 的跨模态代码 BPE 词表对 C 语言指针解引用、结构体成员访问与复合缩进编码更为紧凑，均值降至 **725.05**、中位数降至 **351.0**、P90 降至 **1,575.0**，超过 512 tokens 的比例下降 **10.95 个百分点**至 **37.31%**（10,126 条）。
2. **跨数据集长度跨度巨大**：在 `PrimeVul Paired`（870 条真实补丁对）中，函数规模进一步增大，`UniXcoder` 中位数达 **835.0** tokens，超 512 比例高达 **67.70%**（CodeBERT 达 **75.75%**）；`Big-Vul` 不平衡测试集（4,000 条）中 `UniXcoder` 中位数为 **139.0**，超 512 比例为 **13.83%**；而在合成基准 `Juliet Clean`（480 条）中，去注释后 `UniXcoder` 中位数仅为 **128.5**，超 512 比例为 **0.00%**。这一统计规律直接确立了以 `UniXcoder` 为主干模型并开展超长代码截断消融（实验二）的必要性。

---

## 3. 实验一：冻结预训练代码特征与轻量分类器对比分析

> 对应汇总表：`results/tables/tab2_frozen_comparison.md`（`.csv`）  
> 对应对比图：`results/figures/fig2_frozen_classifiers.png`（`.pdf`）

本实验严格贴合任务书“冻结预训练代码模型提取语义特征 + 简单神经网络分类器”的技术路线，在 `devign_custom` 与 `devign_official` 上完成了 48 组实验：

1. **底座表征质量排序明确（`UniXcoder > GraphCodeBERT > CodeBERT`）**：
   - 在 `devign_custom` 单窗口冻结矩阵中，`UniXcoder` 在全部下游分类器上均取得最高判别力：`Mean + GatedResMLP` 取得单窗口最高 **ROC-AUC 70.44%**（Acc **62.39%**，F1 **64.83%**，PR-AUC **67.72%**）；`[CLS] + MLP` 取得 **Acc 61.47%**、**F1 64.61%**、**ROC-AUC 69.92%**；仅含 769 个可训练参数的线性探针 `[CLS] + LogisticRegression` 亦达到 **Acc 62.21%**、**ROC-AUC 66.71%**。
   - `GraphCodeBERT`（注意其预训练权重不含 `pooler.dense`，本实验统一从 `last_hidden_state` 提取句向量与分段序列）引入了数据流预训练先验，表现显著优于 `CodeBERT`：`Seq-16 + BiGRU_Attn` 达到 **Acc 59.56%**、**F1 64.56%**、**ROC-AUC 68.54%**；`Mean + MLP` 达到 **ROC-AUC 67.35%**。
   - `CodeBERT` 冻结表征存在明显的**表示空间各向异性（Anisotropy）**：线性探针 `[CLS] + LR` 在 L2 正则约束下尚能保持 **Acc 59.82%**、**ROC-AUC 64.03%**，但直接接入非线性 `Mean + MLP` 时模型在早停阶段容易退化为偏向高召回的全正例预测（Recall **99.52%**，Acc **45.49%**，ROC-AUC **55.82%**）。对比之下，`UniXcoder` 借助跨模态对比学习目标使句向量空间更加均匀可分，直接训练两层 `MLP` 即可获得稳健的分类边界。
2. **冻结多段池化对超长函数的增益**：在 `UniXcoder` 上将最多 3 段滑动窗口（`3×512, stride=256`）的均值与最大值池化拼接为 1,536 维特征训练 `MLP`（`Chunk3 Mean+Max + MLP`），`devign_custom` 测试准确率进一步提升至冻结实验最高值 **62.80%**（ROC-AUC **70.38%**，PR-AUC **67.94%**），其中 `>512` 超长子集准确率由单窗口 `Mean + MLP` 的 **52.89%** 提升至 **55.83%**（+2.94%）。
3. **极高的训练与推理效率**：在 NVIDIA L4 上，对全部 27,258 个唯一函数提取 `UniXcoder` 单窗口特征仅耗时 **86.4 秒**（端到端推理吞吐 **315.3 samples/s**），下游 `MLP`（199,426 参数）训练 10～13 轮仅需 **4.8～6.4 秒**，非常适合算力受限场景下的快速建模。

---

## 4. 实验二：冻结特征 vs. 端到端微调及超长代码截断消融

> 对应汇总表：`results/tables/tab3_frozen_vs_finetune.md`、`results/tables/tab4_longcode_ablation.md`  
> 对应图表：`results/figures/fig3_frozen_vs_finetune.png`、`fig4_training_curves.png`、`fig5_longcode_ablation.png`、`fig6_confusion_and_roc.png`

### 4.1 冻结特征与端到端全量微调对比（Suite A）
将预训练编码器放开参数与分类头端到端联合微调（`lr=2e-5`，5 Epochs）后，模型能够将深层自注意力聚焦于边界校验缺失、危险指针算术等任务特定语义：
- **`UniXcoder (Head-512)`**：在 `devign_custom` 上测试准确率由同池化冻结 `Mean + MLP` 的 **61.44%** 跃升至 **66.30%**（**+4.86%**），ROC-AUC 由 **69.95%** 跃升至 **75.22%**（**+5.27%**），PR-AUC 提升至 **74.19%**（**+6.63%**）。
- **`CodeBERT (Head-512)`**：端到端微调彻底消除了冻结态下的各向异性退化，测试准确率提升至 **65.93%**（较冻结 `[CLS] + LR` 提升 **+6.11%**，较冻结 `[CLS] + MLP` 提升 **+16.65%**），ROC-AUC 提升至 **72.90%**。
- **`GraphCodeBERT (Head-512)` 收敛动力学说明**：如图 `fig4_training_curves` 所示，由于模型选择准则固定为验证集 F1（阈值 0.50），`GraphCodeBERT` 在第 1 轮因高召回偏好（Val Recall 73.00%）取得略高的 `Val F1 = 61.81%`（对应测试集 Acc **58.97%**、F1 **61.59%**、ROC-AUC **65.65%**）；而训练历史记录（`training_histories.json`）显示其在第 4～5 轮已平稳收敛至 **Val Acc 66.91% / 66.88%**、**Val F1 60.72% / 61.00%**、**Val ROC-AUC 74.50%**，处于 `CodeBERT`（Val AUC 74.25%）与 `UniXcoder`（Val AUC 75.16%）之间，体现了三个底座一致的性能梯度。
- **CodeXGLUE 官方基准对比（`devign_official`）**：如图 `fig3_frozen_vs_finetune(b)` 与表 `tab3` 所示，在未去重的 CodeXGLUE 官方划分上，本文冻结模型 `UniXcoder + MLP`（**61.71%**）无需反向传播微调即超越公开基准 `BiLSTM`（**59.37%**）、`TextCNN`（**60.69%**）与 `RoBERTa`（**61.05%**）；而端到端微调 `UniXcoder` 取得 **67.68%** 的测试准确率（ROC-AUC **75.80%**），较 CodeXGLUE 官方公布的 `CodeBERT` 微调结果（**62.08%**）大幅提升 **+5.60 个百分点**，并超越 `PLBART`（**63.18%**，+4.50%）与 `CoTexT`（**66.62%**，+1.06%）。

### 4.2 超长函数截断策略消融实验（Suite B）
针对 `devign_custom` 测试集中占 **37.61%** 的超长函数（`>512` tokens，$n = 1,021$）与占 **62.39%** 的短中函数（`<=512` tokens，$n = 1,694$），表 `tab4_longcode_ablation` 与图 `fig5_longcode_ablation` 揭示了极为关键的工程与学术结论：
1. **直接截断（`Head-512`）在超长函数上遭遇“性能断崖”**：`UniXcoder (Head-512)` 在 `<=512` 子集上准确率高达 **71.66%**（ROC-AUC **80.73%**），但在 `>512` 超长子集上骤降至 **57.39%**（ROC-AUC **62.98%**），准确率暴跌 **14.27 个百分点**！原因在于 C 语言大型函数的前 512 tokens 往往被局部变量声明与参数初始化占据，真正触发越界写入、整数溢出或错误处理缺失的代码常位于函数中部循环及尾部清理阶段。
2. **滑动窗口层次注意力（`Sliding-Window 3×512, stride=256`）**：覆盖至多约 1,024 tokens，使全量测试准确率提升至 **68.58%**（ROC-AUC **76.38%**），在 `<=512` 子集上取得最高准确率 **73.91%**（ROC-AUC **81.08%**），`>512` 子集准确率升至 **59.75%**；但因其需要对每条样本编码 3 个窗口，单卡训练时间增加 61%（4,470 s vs. 2,772 s），推理吞吐降至 **86.9 samples/s**。
3. **首尾拼接策略（`Head+Tail 256+256`）实现精度与速度帕累托最优**：保留函数前 255 个子词（函数签名、参数类型与缓冲区声明）与后 255 个子词（核心写入收尾、错误处理跳转 `goto out/fail` 与返回值），在**不增加任何计算开销**（推理吞吐 **143.9 samples/s**，与 `Head-512` 的 **144.6 samples/s** 持平）的前提下，取得全实验最优表现：
   - **全量测试集（$n=2,715$）**：**Accuracy = 69.47%**（较 `Head-512` **+3.17%**），**Precision = 66.43%**，**Recall = 66.69%**，**F1 = 66.56%**（**+3.26%**），**ROC-AUC = 77.26%**（**+2.04%**），**PR-AUC = 77.11%**（混淆矩阵：`TN = 1,061`，`FP = 417`，`FN = 412`，`TP = 825`，见图 `fig6_confusion_and_roc`）。
   - **超长函数子集（`>512` tokens，$n=1,021$）**：准确率由 **57.39%** 跃升至 **62.98%**（**+5.58%**），F1 由 **58.13%** 提升至 **62.20%**（**+4.07%**），ROC-AUC 由 **62.98%** 提升至 **68.93%**（**+5.95%**），PR-AUC 大幅提升 **+8.49%** 至 **73.22%**。因此，本研究最终选定 `B2_unixcoder_custom_headtail` 作为 Web 系统生产级检测器权重（保存于 `checkpoints/best_detector/`）。

---

## 5. 实验三：跨数据集泛化、成对补丁辨别与系统适用范围讨论

> 对应汇总表：`results/tables/tab5_cross_dataset_generalization.md`（`.csv`）  
> 对应多维图：`results/figures/fig7_cross_dataset_and_cwe.png`（`.pdf`）

### 5.1 公开数据集隐式格式伪影发现与自适应修正
在零样本跨库推理阶段，本研究发现了一个容易被忽略的重要数据工程现象（记录于 `cross_dataset_metrics.json["formatting_artifact_ablation"]`）：在 CodeXGLUE 发布的原始 Devign 数据中，**100.0% 的正常样本带有双换行（`\n\n`）行距，而约 5.6% 的漏洞样本为单换行（`\n`）**。导致微调模型学到了“单换行即高危”的伪影捷径——若直接输入未转换的外部单换行代码，`PrimeVul` 上的 `P-V`（成对全判漏洞率）会异常饱和至 **100.00%**。为此，`src/vuldetect/inference.py` 设计了无损行距自适应映射算法 `adapt_code_to_devign_spacing()`，在推理前统一行距格式，并在注意力归因阶段将子词得分精确逆映射回原始 `1..N` 行号，彻底消除了格式伪影干扰。

### 5.2 Juliet C/C++ 1.3 标准 CWE 评测与“冻结 vs. 微调”域泛化权衡
在涵盖 8 类常见漏洞的 480 条平衡合成函数上（表 `tab5(b)` 与图 `fig7(a)`）：
- **标识符泄漏效应验证**：微调模型在含原始函数名/注释的 `Juliet Raw` 上 ROC-AUC 为 **63.85%**（其中 `CWE-476` 空指针解引用达 **91.00%**、`CWE-121` 栈溢出达 **80.11%**、`CWE-416` 释放后重用达 **79.33%**）；当剥离全部注释并将 `bad`/`good`/`CWE` 标识符匿名化为 `func_clean` 后，整体 ROC-AUC 降至 **50.73%**（Recall 仍保持 **82.92%**，F1 **60.76%**）。细粒度拆解表明：模型在与 QEMU/FFmpeg 同源的内存与算术类漏洞上仍保持真实语义判别力——**`CWE-415` 双重释放 Clean AUC = 67.22%**（Recall 100%）、**`CWE-476` 空指针解引用 Clean AUC = 65.72%**、**`CWE-190` 整数溢出 Clean AUC = 64.67%**；但在训练集中完全未出现过的 **`CWE-78` OS 命令注入**（`system`/`popen`/`execl` 字符串拼接）上 Clean AUC 仅为 **26.44%**，清晰刻画了训练语料领域分布决定的能力边界。
- **冻结特征 vs. 全量微调的跨库稳健性新发现**：值得关注的是，冻结模型 `UniXcoder Chunk3 + MLP` 在完全匿名化的 `Juliet Clean` 上取得了 **62.71%** 的准确率与 **67.52%** 的 ROC-AUC（其中 `CWE-415` 准确率高达 **83.33%**、F1 **83.87%**），反超端到端微调模型！这说明端到端微调在显著提升同源项目检测精度（Devign +6.67%）的同时，也更深地耦合了 QEMU/FFmpeg 特有的宏与代码风格；而冻结预训练编码器保留了更通用的跨项目基础语法语义。这一对比为论文讨论两类范式的优劣提供了扎实的实证支撑。

### 5.3 PrimeVul 与 Big-Vul 成对补丁评测及极度类别不平衡分析
1. **成对补丁微小差异瓶颈（Pairwise Evaluation）**：在 `PrimeVul Paired`（435 对来自 143 个开源项目的漏洞与修复函数）上，微调模型取得 `Accuracy = 50.00%`、`F1 = 53.28%`，成对指标为 **`P-C = 2.30%`（10 对完全正确区分）**、**`P-V = 54.71%`（238 对前后均判漏洞）**、**`P-B = 40.69%`（177 对前后均判正常）**、**`P-R = 2.30%`**；在 `Big-Vul` 150 组真实 CVE 补丁对上，**38.0% 的样本在打补丁后预测漏洞概率下降**，`P-C = 4.00%`（6 组）。这与 Ding 等（ICSE 2025，PrimeVul）指出的行业共性瓶颈高度吻合：真实安全补丁往往仅在数十至数百行代码中新增 1～2 行边界条件检查，全局池化分类器看到的函数主体词法在补丁前后有 98% 以上完全重合，因此容易给出相近分数（`P-V` 或 `P-B`）。但如第 6 节案例所示，当补丁移除了明确的危险调用模式（如 `CVE-2016-8605` 移除 `umask(0)`，概率从 `0.7842` 降至 `0.2843`）或修正了缓冲区容量来源（如 `CVE-2016-5356`，概率从 `0.5016` 降至 `0.3971`）时，模型能够有效响应安全修复。
2. **真实极度类别不平衡挑战（Big-Vul 3.10% 正例，$n = 4,000$）**：微调模型 `ROC-AUC = 55.66%`（较冻结模型 `50.29%` 提升 **+5.37%**）。如图 `fig7(c)` 所示，在仅 3.10% 正例的真实分布下，默认阈值 `0.50` 整体准确率 **Acc = 56.45%**（较冻结模型 `18.90%` 提升 **+37.55%**），能检出过半漏洞（Recall **52.42%**，TP=65，TN=2,193），但因负样本基数庞大（3,876 条），假阳性数达 1,683 条，受贝叶斯基率效应影响 Precision 为 **3.72%**（F1 **6.94%**）；将判定阈值调高至 `0.80` 可使整体准确率升至 **79.92%**、误报减半（FP=703），但召回率随之降至 **19.35%**。这从定量角度证明：基于预训练模型的漏洞检测器**适合作为代码审计优先级排序与高危行辅助初筛工具，而非无人值守的阻断式门禁**。

---

## 6. 典型案例分析、行级注意力可解释性与误报漏报根因总结

> 对应案例库：`results/cases/web_demo_cases.json`（20 个完整案例，含行级得分）  
> 对应深度剖析文档：`results/cases/error_analysis_cases.md`

依托 `src/vuldetect/inference.py` 实现的尾层多头注意力去对角线行级投影算法（结合长度正则化 $\sum s_i / \sqrt{|T_\ell|}$），我们对测试集中的真阳性、误报、漏报及真实 CVE 补丁对开展了代码级复盘：

1. **高置信度真阳性与超长代码挽回机理（TP）**：
   - 在 `FFmpeg mxf_read_index_entry_array`（ID `11392`，`prob_vul = 0.9531`）与 `get_cod`（ID `15096`，`prob_vul = 0.9999`）中，模型不仅高置信度预警，且行级注意力前 3 名精准命中未校验外部长度的 `av_calloc(segment->nb_index_entries, ...)`、遗漏返回语句的 `if (avio_feof(pb))` 等核心缺陷语句。
   - 在超长函数 `QEMU bdrv_co_pdiscard`（ID `13340`，共 1,079 tokens）中，因对齐取模退化为 0 引发的死循环位于第 40～70 行的 `while (bytes > 0)` 循环内：`Head-512` 因截断丢失后半段而漏报（`prob = 0.2253`），`Head+Tail` 成功保留尾部循环结构并以 **`prob_vul = 0.9999`** 准确检出，直观印证了消融实验的定量增益。
2. **三大误报根因（False Positives，测试集 FPR = 28.21%）**：
   - **调用方前置值域不变量不可见**：如 `FFmpeg ff_h264_check_intra4x4_pred_mode`（ID `8741`，`prob_vul = 0.9997`），单函数内部呈现复杂的二维嵌套数组下标查表 `top[h->intra4x4_pred_mode_cache[...]]`，其输入合法范围 `[0, 11]` 由上游宏块解码函数保证，函数级视野无法获知该跨过程契约。
   - **C 语言防御性宏隐藏与危险原语表面同构**：如 `QEMU set_mem_path`（ID `18617`，`prob_vul = 0.9955`），`MEMORY_BACKEND(o)` 动态类型安全检查隐藏在未展开的预处理器宏定义中，而显露在外的 `g_free` + 指针重赋值模式与历史 UAF 漏洞高度相似。
   - **合法硬件模环绕算术与整数溢出语法同构**：如 `QEMU hpet_calculate_diff`（ID `18244`，`prob_vul = 0.9928`），模拟 32 位硬件计数器回绕的强制截断减法在词法上与整数下溢漏洞几乎一致。
3. **三大漏报根因（False Negatives，测试集 FNR = 33.31%）**：
   - **项目私有内存封装原语缺少跨过程副作用摘要**：如 `QEMU proxy_mkdir`（ID `2209`，`prob_vul = 0.0047`），连续两次调用自定义释放封装 `v9fs_string_free(&fullname)` 触发双重释放，但因未使用标准库 `free()` 且代码短小规整而逃过单函数检测。
   - **被调函数错误码契约与未初始化输出参数盲区**：如 `s390_cpu_get_phys_page_debug`（ID `19997`，`prob_vul = 0.0095`），未检查 `mmu_translate` 返回值便直接返回可能未初始化的栈变量 `raddr`。
   - **单字符比较符差一错误（Off-by-One）与长上下文稀释**：如 `do_mchk_interrupt`（ID `7182`，978 tokens，`prob_vul = 0.0359`），`env->mchk_index > MAX_MCHK_QUEUE`（应为 `>=`）仅相差一个 `=` 号，淹没在大段寄存器保存样板代码中。

### 6.1 对本课题 Web 检测系统设计与 LLM 辅助解释的指导意义
上述实验结论直接闭环支撑了本毕设系统的整体架构设计：
1. **双层协同检测工作流**：后端以微调 `UniXcoder (Head+Tail)` 模型提供毫秒级函数风险评分（CPU 单条推理约 35～60 ms）与 Top-5 可疑代码行高亮定位；前端支持用户根据场景（高召回安全初筛 vs. 低误报日常巡检）灵活调节判定阈值。
2. **大语言模型（LLM）深度语义互补**：将小模型定位出的 Top-K 高注意力可疑代码行、函数上下文及预测概率一并注入提示词（Prompt），调用大语言模型接口生成自然语言漏洞成因说明、区分有意模算术/缺少前置校验等潜在误报情形，并给出可直接参考的补丁修复代码建议，从而有效弥补纯判别式分类器缺乏跨过程语义推演与可操作修复指导的短板。

---

## 7. 交付产物清单索引

| 类别 | 文件路径 | 内容说明 |
|---|---|---|
| 分析与绘图脚本 | `scripts/04_plot_and_analyze.py` | 一键复现全部 5 张论文表格、7 组双格式高清图与 20 个精选案例 |
| 论文表格 1 | `results/tables/tab1_dataset_summary.{csv,md}` | 原始 vs. 清洗样本数、双划分统计与 3 种分词器长度分布（对应第 3 章） |
| 论文表格 2 | `results/tables/tab2_frozen_comparison.{csv,md}` | 冻结 3 底座 × 池化 × 分类头 48 组完整指标矩阵（对应第 4 章实验一） |
| 论文表格 3 | `results/tables/tab3_frozen_vs_finetune.{csv,md}` | 冻结 vs. 端到端微调对比及 CodeXGLUE 官方公开基线对照（对应实验二） |
| 论文表格 4 | `results/tables/tab4_longcode_ablation.{csv,md}` | `Head-512` / `Head+Tail` / `Sliding-Window` 全量与分长度消融表（对应实验二） |
| 论文表格 5 | `results/tables/tab5_cross_dataset_generalization.{csv,md}` | Juliet Raw/Clean 及 8 类 CWE、PrimeVul 成对、Big-Vul 不平衡评测表（对应实验三） |
| 论文图表 1～7 | `results/figures/fig1_*.{png,pdf}` ～ `fig7_*.{png,pdf}` | 300 DPI PNG + 矢量 PDF（`Noto Sans CJK SC` 排版，零缺字、零重叠核验通过） |
| Web 演示案例库 | `results/cases/web_demo_cases.json` | 20 个真实/标准 C/C++ 用例（含 TP/TN/FP/FN、CVE 修复前后对、Juliet CWE 及行级得分） |
| 误报漏报剖析文档 | `results/cases/error_analysis_cases.md` | 代码级 TP、FP、FN 及 CVE 成对补丁敏感度深度分析报告 |
| 最优模型权重 | `checkpoints/best_detector/` & `checkpoints/frozen_best/` | 生产级微调 `UniXcoder Head+Tail` 与最优冻结 `MLP` 权重配置 |
