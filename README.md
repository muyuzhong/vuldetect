# vuldetect — 基于深度学习与预训练大语言模型的代码漏洞检测系统设计与实现

**Function-Level C/C++ Vulnerability Detection, Line-Level Attention Attribution, Probability Calibration & AI-Assisted Security Audit Workbench (`CodeBERT` / `GraphCodeBERT` / `UniXcoder`)**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Workbench-009688?logo=fastapi&logoColor=white)](src/vuldetect/web/app.py)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](pyproject.toml)
[![Tests](https://img.shields.io/badge/pytest-99%20passed-2EA043)](tests/)

---

## 项目简介 (Overview)

`vuldetect` 面向 C/C++ 源代码安全审计场景，基于预训练代码语言模型（`CodeBERT`、`GraphCodeBERT`、`UniXcoder`）构建了从**数据防泄漏审计、多范式训练与概率校准/多模型融合**到**行级注意力定位、Web 交互式安全审计工作台、终端 CLI 扫描器及双模式 AI 解释与修复生成**的完整端到端漏洞检测系统。

### 核心亮点 (Key Highlights)

- **数据审计与双轨零泄漏基准**：对原始 Devign（27,318 条 QEMU/FFmpeg C 函数）执行去空白规范化 SHA-256 指纹审计，剔除 176 条跨集冲突/重复样本后构建**零哈希重叠 8:1:1 划分（`devign_custom`，27,142 条）**，同时保留 **CodeXGLUE 官方划分（`devign_official`）** 以便与文献基线严格对齐。
- **首尾拼接长代码策略（`UniXcoder Head+Tail 256+256`）实现精度与吞吐帕累托最优**：
  - 在零泄漏 `devign_custom` 测试集（$n=2,715$）上取得 **69.47% Accuracy / 66.56% F1 / 77.26% ROC-AUC / 77.11% PR-AUC**；在 `>512` tokens 超长函数子集（占比 37.61%）上较直接截断 `Head-512` 提升 **+5.58% Accuracy**（`57.39% → 62.98%`）与 **+5.95% ROC-AUC**，且保持单窗口同级推理吞吐（**143.9 samples/s**）。
  - 在 **CodeXGLUE 官方基准（`devign_official`）** 上，`UniXcoder` 微调取得 **67.68% Accuracy（75.80% ROC-AUC）**，较官方 `CodeBERT` 基线（**62.08%**）提升 **+5.60 个百分点**，并超越 `PLBART`（63.18%）与 `CoTexT`（66.62%）。
- **48 组冻结预训练特征 × 轻量分类器系统评测**：无需反向传播更新预训练主干，`UniXcoder` 单窗口特征提取吞吐达 **315.3 samples/s**，配合轻量 `MLP` / `GatedResMLP` 取得 **62.80% Accuracy / 70.44% ROC-AUC**，并在匿名化跨库合成基准 `Juliet Clean` 上展现出优于全量微调的跨域稳健性（**62.71% Acc / 67.52% AUC**）。
- **概率温度缩放校准与异构多模型融合**：基于 5 折分层交叉拟合（零测试泄漏）的温度缩放将 `UniXcoder Head+Tail` 的 **ECE 从 `0.1250` 降至 `0.0424`（降幅 66.1%）**，Brier Score 从 `0.2087` 降至 `0.1901`；异构三模型（`Head+Tail` + `Sliding-3×512` + `Frozen Chunk3-MLP`）校准融合进一步将 **ROC-AUC 推升至 `77.67%`（PR-AUC `77.35%`）**，F1 最优加权融合达 **`68.56%` F1**。
- **LineVul 风格行级注意力定位与格式伪影自适应消除**：`src/vuldetect/inference.py` 实现多头自注意力去对角线入向行级投影（$\sum w_i s_i / \sqrt{|T_\ell|}$ 长度正则化）及无损双换行自适应映射 `adapt_code_to_devign_spacing()`，有效消除公开数据集换行符分布伪影，精准输出 Top-K 高危代码行。
- **零本地模型 Web 审计工作台 + 终端 CLI 扫描器**：默认启用三层 `ColabRemoteDetector`（`--backend colab`，**宿主机零 `torch` 导入、毫秒级冷启动**），集成 **20 例预计算真实 `UniXcoder` 缓存**、**远程 Google Colab GPU 实时神经推理**、**行级注意力热力图**、**整文件/Unified `git diff` 扫描**、**真实 CVE 补丁修复前后并排对比**、**OpenAI 兼容 LLM + 离线 CWE 规则双模式 SSE 流式解释与修复代码生成**以及 **SQLite 审计历史与 Markdown 报告导出**；配套 **99 项全通过 `pytest` 自动化测试**。

---

## Web 漏洞检测与 AI 辅助审计系统 (Web Audit Workbench)

系统提供完整的前后端分离交互式安全审计工作台（FastAPI + Uvicorn + 原生明暗双主题 SPA，零外部 CDN 依赖），详细架构、API/SSE 接口规范、远程 Tesla T4 GPU 实测与操作手册见 [**`docs/system_design_and_manual.md`**](docs/system_design_and_manual.md)。

### 核心功能模块

- **三层零本地模型推理引擎（`ColabRemoteDetector`）**：
  1. **Layer A · `demo_cache`**：内置 20 个精选真实/标准 C/C++ 案例（覆盖 Devign TP/TN/FP/FN、超长函数挽回、3 组真实 CVE 补丁对与 Juliet CWE 用例），精确/归一化匹配返回真实 `UniXcoder` 概率与逐行注意力得分（与远程 Tesla T4 GPU 实测 6 位小数一致）。
  2. **Layer B · `colab_gpu`**：配置 `--colab-session` / `VULDETECT_COLAB_SESSION` 后，通过持久化远程 Google Colab GPU 内核对任意自定义 C/C++ 代码执行真实 `UniXcoder` 前向推理（单函数 CUDA 前向 `18–46 ms`）。
  3. **Layer C · `heuristic_preview`**：未挂载远端会话时优雅降级为纯 Python 词法屏蔽静态启发式预览，绝不在宿主机私自加载本地权重；需要本地单机运行时可通过 `--backend local` 显式开启。
- **单函数检测与行级热力图**：展示 SVG 概率仪表、推理来源徽章、逐行注意力热力色带与 Top-K 可疑行定位跳转；支持全局阈值滑块（`0.10–0.90`）与三档场景预设（高召回审计 `0.30` / 均衡 `0.50` / 低误报门禁 `0.70`）实时无重算切换。
- **整文件与 Unified Diff 批量扫描**：自动抽取 `.c/.cpp/.h` 源文件全部函数（支持 `/api/scan/file/stream` SSE 流式回报与源文件绝对行号映射），或解析 `git diff` 补丁量化各变更函数修复前后风险变化量 $\Delta = p_{\text{after}} - p_{\text{before}}$。
- **真实 CVE 补丁并排对比**：内置 `CVE-2016-8605`（GNU Guile）、`CVE-2016-2495`（Android Stagefright）、`CVE-2016-5356`（Wireshark）三组真实补丁对，直观展示逐行差异、双侧注意力热力图与风险概率下降轨迹。
- **双模式 AI 漏洞解释与修复生成**：优先调用任意 OpenAI 兼容接口（支持 GPT / DeepSeek / 通义千问 / Ollama 等，API Key 严格遵循**不落盘、不入库、不回显**三不原则），无密钥或远端异常时无缝回退至离线内置 CWE 规则引擎（`builtin-rules-v1`），以 SSE 流式输出结构化 CWE 归类、注意力融合触发点、中文根因分析与完整 `fixed_code`。
- **SQLite 审计历史中心**：自动持久化全部检测/扫描/对比记录并回写 AI 解释，支持关键词/结论/类型组合检索、一键复盘回放及标准中文 Markdown 审计报告下载（`vuldetect_report_<id>.md`）。

### 启动 Web 工作台

```bash
# 模式 1（默认推荐）：零本地模型模式（20 例真实 UniXcoder 缓存 + 静态启发式预览，毫秒级启动）
uv run python scripts/run_web.py --host 127.0.0.1 --port 8000

# 模式 2（远程云端 GPU）：挂载已准备好的 Google Colab GPU 会话执行任意代码实时神经推理
VULDETECT_COLAB_SESSION=<session-name> uv run python scripts/run_web.py --host 127.0.0.1 --port 8000

# 模式 3（显式本地离线模式）：在宿主机 CPU 加载 checkpoints/best_detector 权重
uv run python scripts/run_web.py --backend local --device cpu --host 127.0.0.1 --port 8000
```

启动后浏览器访问 `http://127.0.0.1:8000/` 即可使用（交互式 OpenAPI 文档位于 `/docs`）。

### 界面实拍预览 (UI Screenshots)

#### （1）单函数漏洞检测、行级注意力热力图与实时阈值滑块
![单函数漏洞检测与行级注意力热力图](docs/screenshots/01_detect_heatmap.png)

#### （2）真实 CVE 补丁修复前后并排对比（`CVE-2016-8605` 风险概率 `0.784 → 0.284`）
![真实 CVE 补丁修复前后并排对比](docs/screenshots/03_cve_compare.png)

#### （3）双模式 AI 漏洞成因解释、CWE 归类与修复代码生成
![双模式 AI 漏洞解释与修复生成](docs/screenshots/05_ai_explain.png)

> 更多界面截图（20 例精选案例库抽屉、多函数与 Diff 扫描、SQLite 历史中心、Colab 远端状态设置弹窗）及完整功能说明见 [`docs/system_design_and_manual.md`](docs/system_design_and_manual.md)。

---

## 终端 CLI 扫描工具 (CLI Scanner)

`src/vuldetect/cli.py` 提供面向终端与 CI/CD 流水线的轻量化命令行扫描工具（默认 `--backend colab` 零本地 `torch` 导入，支持 `scan` / `snippet` / `diff` / `demo` 四个子命令、CJK 对齐彩色表格、`--json` 结构化输出及 `--fail-on-vuln` 漏洞门禁退出码 `1`）：

```bash
# 1. 扫描单个或多个 C/C++ 源文件，发现高危函数时返回非零退出码（适配 CI 门禁）
PYTHONPATH=src uv run python -m vuldetect.cli scan tests/fixtures/sample_multi_vuln.c --threshold 0.50 --fail-on-vuln

# 2. 直接通过管道扫描 git diff 补丁，量化变更函数的修复前后风险变化量 Δ
git diff HEAD~1 | PYTHONPATH=src uv run python -m vuldetect.cli diff - --repo-root .

# 3. 扫描本地 Unified Diff 文件并输出机器可读 JSON 报告
PYTHONPATH=src uv run python -m vuldetect.cli diff tests/fixtures/sample_patch.diff --json

# 4. 浏览并运行内置 20 例精选基准 / CVE 案例（自动命中 demo_cache 真实 UniXcoder 推理结果）
PYTHONPATH=src uv run python -m vuldetect.cli demo --list
PYTHONPATH=src uv run python -m vuldetect.cli demo devign_tp_ffmpeg_mxf_index --threshold 0.50

# 5. 连接远程 Google Colab GPU 会话对任意自定义代码片段执行云端实时推理
uv run python src/vuldetect/cli.py snippet \
  --colab-session <session-name> \
  --code 'void f(char *s){ char b[16]; strcpy(b, s); }' \
  --json
```

> **提示**：`uv run python src/vuldetect/cli.py ...` 内置 `sys.path` 引导，与 `PYTHONPATH=src uv run python -m vuldetect.cli ...` 完全等价；如需在宿主机直接加载本地权重，追加 `--backend local --device cpu` 即可。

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

> 完整 5 张主实验汇总表见 [`results/tables/`](results/tables/)，详细机理剖析与跨数据集（Juliet 8 类 CWE、PrimeVul 成对补丁、Big-Vul 极度不平衡）评估见 [`docs/experiment_report.md`](docs/experiment_report.md)。

### 2. 概率校准与多模型融合实验（5 折 OOF 零泄漏评估）

通过 [`scripts/05_calibration_and_ensemble.py`](scripts/05_calibration_and_ensemble.py) 对已保存的测试集预测执行 5 折分层交叉拟合温度缩放（Temperature Scaling）与异构多模型融合，完整指标见 [`results/calibration/tab6_calibration_ensemble.md`](results/calibration/tab6_calibration_ensemble.md)：

| 策略 / 模型（`devign_custom`, $n=2,715$） | Overall Acc (%) | Overall F1 (%) | ROC-AUC (%) | PR-AUC (%) | ECE (15-bin) ↓ | Brier ↓ | `>512` F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UniXcoder Head+Tail (256+256) `[raw]` | **69.47** | 66.56 | 77.26 | 77.11 | 0.1250 | 0.2087 | 62.20 |
| UniXcoder Head+Tail `[OOF-TS, T*=2.479]` | **69.47** | 66.56 | 77.25 | 77.09 | **0.0424** | 0.1901 | 62.20 |
| UniXcoder Sliding-Window (3×512) `[OOF-TS, T*=2.433]` | 68.58 | 64.62 | 76.37 | 75.85 | 0.0410 | 0.1921 | 58.27 |
| Fine-tuned 2-Model (`0.5 HT + 0.5 SW`, `OOF-TS`) | 68.84 | 65.50 | 77.57 | 77.21 | **0.0381** | **0.1880** | 60.88 |
| Soft Voting 3-Model (`HT + SW + Frozen-Chunk3`, `OOF-TS`) | 69.13 | 66.93 | 77.64 | 77.13 | 0.0643 | 0.1907 | 62.23 |
| **OOF-Weighted 3-Model (AUC 最优, `OOF-TS`, $\tau=0.5$)** | 68.84 | 66.27 | **77.67** | **77.35** | 0.0557 | 0.1891 | 61.32 |
| **OOF-Weighted 3-Model (F1 最优 $w+\tau$, `OOF-TS`, $\bar{\tau}=0.394$)** | 63.35 | **68.56** | 77.07 | 76.41 | 0.0585 | 0.1924 | **66.91** |

- **校准收益**：端到端微调模型普遍存在过度自信（ECE `0.1214–0.1250`），5 折 OOF 温度缩放使 `Head+Tail` 的 **ECE 下降 66.1%（`0.1250 → 0.0424`）**、MCE 从 `0.3124` 降至 `0.0919`、NLL 从 `0.6488` 降至 `0.5499`，同时几乎无损排序能力。
- **异构融合与多场景阈值**：融合微调主干与冻结多段模型后，Overall **ROC-AUC 提升至 `77.67%` / PR-AUC `77.35%`**，`≤512` 子集三模型校准软投票达 **73.97% Acc / 70.26% F1 / 81.86% ROC-AUC**；面向不同部署场景可通过阈值适配高召回审计（`τ=0.30`，Recall `80.60%`）或精确优先 CI 门禁（`τ=0.70`，Precision `75.22%`，FPR `13.60%`）。在极度非平衡 Big-Vul（3.10% 正例）上，迁移温度缩放无法单独消除类先验漂移，需结合先验偏移校正（ECE 可由 `0.4236` 降至 `0.0166`）。

![概率校准、阈值敏感性与异构多模型融合](results/calibration/fig8_calibration_and_ensemble.png)

### 3. 关键主实验图表预览 (Key Benchmark Figures)

#### （1）冻结预训练特征 vs. 端到端微调及 CodeXGLUE 官方基准对照
![冻结特征与端到端微调对比](results/figures/fig3_frozen_vs_finetune.png)

#### （2）超长 C/C++ 函数截断与多段聚合消融实验（`<=512` vs. `>512` Tokens）
![超长函数截断策略消融实验](results/figures/fig5_longcode_ablation.png)

#### （3）最优检测器（`UniXcoder Head+Tail`）混淆矩阵、ROC 与 PR 曲线
![混淆矩阵与ROC曲线](results/figures/fig6_confusion_and_roc.png)

---

## 自动化测试 (Automated Testing)

项目内置覆盖三层 Colab 远程桥接、FastAPI REST/SSE 路由、双模式 AI 解释器、C/C++ 与 Unified Diff 解析、终端 CLI 以及零本地 `torch` 导入约束的 `pytest` 自动化测试套件：

```bash
uv run pytest
```

- **实测结果**：共收集 `103` 项用例 → **`99 passed, 4 skipped, 0 failed`**（全程约 `5.2s`，并在默认模式下硬断言宿主机进程未导入 `torch`）：
  - [`tests/test_web_api.py`](tests/test_web_api.py)（38 passed）：全量 REST/SSE 接口、2MB 上传限流、Colab 默认启动、历史 CRUD 与 Markdown 报告导出
  - [`tests/test_llm_explainer.py`](tests/test_llm_explainer.py)（28 passed）：离线 CWE 规则引擎、`httpx.MockTransport` 在线 LLM 同步/流式路径、畸形 JSON 修复与 API Key 零泄漏
  - [`tests/test_colab_bridge.py`](tests/test_colab_bridge.py)（11 passed）：20 例精确/归一化缓存命中、Mock `colab exec` 远端协议解析、启发式降级与零 `torch` 导入隔离
  - [`tests/test_diff_scanner.py`](tests/test_diff_scanner.py)（11 passed）：C/C++ 函数抽取边界、Unified Diff 解析与源文件绝对行号映射
  - [`tests/test_cli.py`](tests/test_cli.py)（8 passed）：`scan` / `snippet` / `diff` / `demo` 子命令、`--json` 输出与 `--fail-on-vuln` 退出码
  - [`tests/test_inference_cpu.py`](tests/test_inference_cpu.py)（3 passed, 4 skipped）：20 例预计算案例不变量校验（4 项 `@pytest.mark.real_model` 本地权重回归测试默认跳过，需显式设置 `VULDETECT_RUN_LOCAL_MODEL=1` 启用）

---

## 仓库目录结构 (Repository Layout)

```text
vuldetect/
├── src/vuldetect/                     # 核心算法、CLI 与 Web 审计工作台源码
│   ├── data.py                        # Devign 去重双轨划分、Juliet 清洗、PrimeVul/Big-Vul 构建
│   ├── frozen_models.py               # 冻结编码器特征提取与 LR / MLP / GatedResMLP / BiGRU-Attn 分类头
│   ├── finetune_models.py             # 端到端微调架构、Head+Tail (256+256) 与 Sliding-Window 层次聚合
│   ├── inference.py                   # VulnerabilityDetector 生产级推理与 LineVul 风格行级注意力归因
│   ├── cli.py                         # 终端 CLI 扫描工具 (scan / snippet / diff / demo，默认 --backend colab)
│   └── web/                           # FastAPI Web 审计工作台子包
│       ├── app.py                     # FastAPI 应用工厂、REST/SSE 流式路由与 Markdown 报告生成
│       ├── colab_bridge.py            # 三层零本地模型检测器 ColabRemoteDetector 与远程 Colab GPU 桥接
│       ├── db.py                      # SQLite 历史审计库建表、索引与线程安全 CRUD 封装
│       ├── diff_scanner.py            # C/C++ 函数抽取、Unified Diff 解析与源文件绝对行号映射
│       ├── llm_explainer.py           # 双模式 AI 漏洞解释与修复引擎 (OpenAI 兼容 + 离线规则降级)
│       ├── cwe_knowledge.py           # C/C++ 常见 CWE 知识库与静态修复规则模板
│       ├── schemas.py                 # Pydantic v2 请求校验模型
│       ├── templates/index.html       # 明暗双主题单页安全审计工作台 HTML5 模板
│       └── static/                    # 本地 CSS 设计系统、SVG 图标与 13 个原生 ES 模块 (.js)
├── scripts/                           # 实验复现与服务启动脚本
│   ├── 01_prepare_data.py             # 本地 CPU 数据清洗、双轨划分、分词统计与云端数据包打包
│   ├── 02_frozen_experiments.py       # 实验一：48 组冻结预训练特征 + 轻量分类器训练与跨库评测 (GPU)
│   ├── 03_finetune_and_ablation.py    # 实验二 & 三：端到端微调、超长代码消融与成对补丁评测 (GPU)
│   ├── 04_plot_and_analyze.py         # 一键生成 5 张主实验表格、7 组 300-DPI PNG/PDF 图表与 20 个案例
│   ├── 05_calibration_and_ensemble.py # 5 折 OOF 温度缩放概率校准、阈值敏感性与异构多模型融合 (CPU)
│   └── run_web.py                     # Web 审计工作台启动入口 (默认 --backend colab，支持远程 GPU 与本地模式)
├── tests/                             # 自动化测试套件 (99 passed, 4 opt-in real_model skipped)
│   ├── conftest.py                    # 测试路径注入、real_model 显式守卫与共享 FakeDetector 夹具
│   ├── test_colab_bridge.py           # 三层 ColabRemoteDetector 与零 torch 导入审计测试
│   ├── test_web_api.py                # FastAPI 全量 REST/SSE/历史/导出集成测试
│   ├── test_llm_explainer.py          # 双模式 AI 解释器、Mock LLM 与密钥脱敏测试
│   ├── test_diff_scanner.py           # C/C++ 函数抽取与 Unified Diff 解析单元测试
│   ├── test_cli.py                    # CLI 四大子命令、JSON 输出与门禁退出码测试
│   ├── test_inference_cpu.py          # 20 例缓存不变量校验与显式本地模型回归测试
│   └── fixtures/                      # C/C++ 多函数源码与 Unified Diff 测试夹具
├── results/                           # 已核验的完整实验指标、图表与典型案例产物
│   ├── tables/                        # tab1 ~ tab5 主实验指标汇总表 (.csv & .md)
│   ├── figures/                       # fig1 ~ fig7 论文级高清配图 (.png & .pdf)
│   ├── calibration/                   # tab6 概率校准/融合表、fig8 高清配图与 calibration_metrics.json
│   ├── cases/                         # 20 个精选 Web 演示案例 (web_demo_cases.json) 与误报漏报深度分析
│   ├── frozen/                        # 实验一完整指标、训练曲线、测试集预测与 Colab L4 运行日志
│   └── finetune/                      # 实验二/三完整指标、训练历史、跨库预测与 Colab T4 运行日志
├── docs/                              # 设计文档、实验报告与高清界面截图
│   ├── training_plan.md               # 四阶段实验设计矩阵与交付规范
│   ├── experiment_report.md           # 实验评估、图表分析与误报/漏报机理综合报告
│   ├── system_design_and_manual.md    # Web 与 CLI 系统架构设计文档、API 规范与使用手册
│   └── screenshots/                   # Web 审计工作台全窗口高清界面实拍截图 (.png)
├── notebooks/
│   └── 00_colab_setup.ipynb           # Google Colab GPU 环境初始化与数据集快速拉取示例
├── refs/
│   └── references_gbt7714.md          # 30 篇核心领域参考文献整理（GB/T 7714-2015 格式）
├── RESOURCES.md                       # 数据集统计、预训练模型说明与工程备忘
└── pyproject.toml                     # Python 3.12、PyTorch、FastAPI 与 pytest 依赖锁配置 (uv)
```

> **说明**：原始数据集与运行期 SQLite 库（`data/`、`*.db`）、本地预训练底座（`models/`）与训练权重（`checkpoints/*.pt`）体积较大或属本地运行数据，已配置在 `.gitignore` 中不随 Git 仓库提交。

---

## 环境安装与实验复现 (Setup & Reproduction)

### 1. 安装依赖

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 虚拟环境与依赖锁文件：

```bash
uv sync
```

### 2. 五步复现实验流水线

```bash
# Step 1: 清洗原始数据集、生成零重叠划分与分词长度统计（本地 CPU）
uv run python scripts/01_prepare_data.py

# Step 2: 运行冻结预训练特征 + 4 类轻量分类器矩阵实验（GPU）
uv run python scripts/02_frozen_experiments.py

# Step 3: 运行端到端微调、Head+Tail / Sliding-Window 消融及跨库评测（GPU）
uv run python scripts/03_finetune_and_ablation.py

# Step 4: 从实验结果一键生成全部主实验表格、高清 PDF/PNG 图表与行级归因案例（本地 CPU）
uv run python scripts/04_plot_and_analyze.py

# Step 5: 运行 5 折 OOF 温度缩放概率校准、阈值敏感性与异构多模型融合分析（本地 CPU）
CUDA_VISIBLE_DEVICES="" uv run python scripts/05_calibration_and_ensemble.py
```

---

## Python SDK 快速上手：本地函数漏洞检测与行级定位 (Quick Start)

如需在自有 Python 脚本中直接调用本地微调权重（将权重置于 `checkpoints/best_detector/` 后，运行时指定 `PYTHONPATH=src`）：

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
