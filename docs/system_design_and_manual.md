# VulDetect 代码漏洞检测与 AI 辅助解释系统设计文档与使用手册

> **对应毕业论文题目**：基于深度学习与预训练大语言模型的代码漏洞检测系统设计与实现  
> **系统版本**：`v1.0.0`  
> **适用范围**：本文件面向毕业论文**第 5 章（系统设计与实现）**、**第 6 章（系统测试与案例验证）**及答辩现场系统演示与部署运维，系统性阐述 VulDetect Web 审计工作台与 CLI 扫描器的需求分析、三层零本地模型与 Colab 远程 GPU 推理架构、核心算法流程、双模式 AI 解释引擎、数据模型、接口规范、自动化测试与远程 GPU 实测结果及界面操作指南。

---

## 目录

1. [系统概述与需求分析](#1-系统概述与需求分析)
2. [总体架构设计](#2-总体架构设计)
3. [核心模块详细设计](#3-核心模块详细设计)
4. [检测与注意力归因核心流程](#4-检测与注意力归因核心流程)
5. [双模式 AI 解释引擎专题设计](#5-双模式-ai-解释引擎专题设计)
6. [数据库设计](#6-数据库设计)
7. [RESTful API 与 SSE 流式接口规范](#7-restful-api-与-sse-流式接口规范)
8. [命令行扫描工具（CLI）使用说明](#8-命令行扫描工具cli使用说明)
9. [部署、配置与运行指南](#9-部署配置与运行指南)
10. [系统测试设计与实测验证结果](#10-系统测试设计与实测验证结果)
11. [Web 审计工作台使用手册](#11-web-审计工作台使用手册)
12. [安全与隐私保护设计](#12-安全与隐私保护设计)
13. [系统局限性与未来展望](#13-系统局限性与未来展望)

---

## 1. 系统概述与需求分析

### 1.1 系统背景与定位

随着开源基础软件（如 QEMU、FFmpeg、Linux 内核、OpenSSL、Wireshark 等）代码规模持续膨胀，传统基于特征匹配的静态分析工具在面对复杂内存语义与新型漏洞模式时容易产生漏报，而纯人工代码审计门槛高、周期长。另一方面，前期四阶段实证实验（见 [experiment_report.md](experiment_report.md)）表明：

1. 基于预训练代码语言模型 `microsoft/unixcoder-base` 并结合 **Head+Tail (256+256)** 首尾截断策略端到端微调得到的函数级漏洞检测器（`B2_unixcoder_custom_headtail`），在去重零重叠的 `devign_custom` 测试集（$n=2,715$）上取得了 **Accuracy 69.47%、F1 66.56%、ROC-AUC 77.26%、PR-AUC 77.11%** 的综合最优表现，在超长函数子集（`>512` tokens）上较传统 `Head-512` 提升 **+5.58%** 准确率。
2. 跨数据集与极度类别不平衡实验（Big-Vul 3.10% 正例、PrimeVul 成对补丁）同时证明：判别式微调模型**最适合作为代码审计优先级排序与可疑语句快速初筛引擎**，需要通过**可调阈值策略**适配不同安全场景，并结合**大语言模型（LLM）与静态 CWE 规则知识库**补足自然语言根因剖析与可执行安全修复代码。
3. 在实际部署与答辩演示环境中，宿主机往往缺乏独占 GPU 或不宜在本地常驻数百兆至数 GB 的 PyTorch 权重（如共享开发机、轻薄演示本等）。

据此，本课题设计并实现了 **VulDetect 代码漏洞检测与 AI 辅助解释系统**。系统采用“**默认零本地模型的三层 Colab 远程 GPU 推理桥接（`ColabRemoteDetector`）+ 显式可选本地模式 + 双模式（在线 LLM / 离线内置规则）AI 语义解释与修复生成**”的云边协同架构：
- 默认启动模式（`VULDETECT_BACKEND=colab`）**不在宿主机导入 `torch` 或加载本地神经网络权重**，实现毫秒级冷启动与极低内存占用；
- 内置 20 个精选真实/标准案例命中预计算真实 `UniXcoder` 推理缓存（`demo_cache`），与远程 Tesla T4 GPU 实时推理结果达到 **6 位小数精确一致**；
- 任意自定义 C/C++ 代码可通过挂载远程 Google Colab GPU 会话执行真实 `UniXcoder` 神经网络前向推理与逐行注意力归因（`colab_gpu`），未连接远端会话时则优雅降级为轻量静态启发式预览（`heuristic_preview`）；
- 同时提供交互式 **Web 审计工作台**与面向自动化脚本及 CI/CD 流水线的 **命令行扫描工具（CLI）**。

### 1.2 功能性需求分析

结合任务书要求（见 [task_book.md](task_book.md)）与代码安全审计典型工作流，系统功能需求划分为七大核心域：

| 需求编号 | 功能域 | 详细需求描述 |
|---|---|---|
| **FR-01** | **单函数漏洞检测与行级归因** | 支持粘贴或编辑 C/C++ 函数代码，实时输出漏洞预测概率 `prob_vul`、二分类判定结果、推理来源标识（`demo_cache` / `colab_gpu` / `heuristic_preview` / `local`）、序列截断状态、逐行注意力热力图及 Top-K（默认 Top-5）高危可疑代码行排序；支持通过全局同步滑块（`0.10–0.90`）与三档场景预设（高召回审计 `0.30` / 均衡 `0.50` / 低误报门禁 `0.70`）毫秒级重算判定结论。 |
| **FR-02** | **整文件与 Unified Diff 扫描** | 支持拖放上传或粘贴完整 C/C++ 源文件（`.c/.cpp/.h/.cc/.cxx/.hpp/.hh/.hxx/.c++`）自动抽取全部函数并逐个评分，同时映射至源文件绝对行号 `file_line_no`；支持输入标准 `git diff` / Unified Diff 补丁，自动重建变更前后函数体并量化风险变化量 $\Delta = p_{\text{after}} - p_{\text{before}}$；整文件扫描支持 SSE 流式逐函数增量回报。 |
| **FR-03** | **补丁修复前后对比分析** | 支持对同一函数的修复前/修复后版本并排对比展示，呈现逐行代码差异、双方注意力热力图、风险概率下降轨迹条及判定迁移（如 `vulnerable→benign`），并内置 3 组真实 CVE 补丁对一键加载。 |
| **FR-04** | **双模式 AI 解释与修复生成** | 将函数源码、检测概率、推理来源与 Top-5 高注意力可疑行联合输入解释引擎，以 SSE 流式打字机效果输出结构化中文报告（含一句话结论、风险等级、CWE 候选列表、多段根因分析、风险触发点、修改建议及完整修复后代码 `fixed_code`）；无 API Key 或远端异常时无缝回退至离线内置规则引擎。 |
| **FR-05** | **内置 20 例精选案例库演练** | 内置 `results/cases/web_demo_cases.json` 中的 20 个精选真实/标准 C/C++ 案例（覆盖 Devign TP/TN/FP/FN、超长函数 Head+Tail 挽回案例、3 组真实 CVE 补丁对及 NIST Juliet 标准 CWE 用例），支持关键词检索与 9 类标签筛选、查看真值与预测对比徽章、一键载入检测或直达补丁对比。 |
| **FR-06** | **审计历史中心与报告导出** | 自动将检测、文件扫描、Diff 扫描与补丁对比记录持久化至本地 SQLite 数据库，并将关联的 AI 解释结果回写至对应记录；支持按关键词、判定结论、任务类型多维筛选与分页浏览、历史复盘回放、单条/全量删除及一键导出标准中文 Markdown 审计报告（`vuldetect_report_<id>.md`）。 |
| **FR-07** | **命令行扫描器（CLI）** | 提供 `scan`（文件）、`snippet`（片段/标准输入）、`diff`（补丁/管道 `git diff`）与 `demo`（案例库）四个子命令，默认启用零本地模型 `colab` 后端（支持 `--backend {colab,local}`、`--colab-session`、`--colab-config`），提供终端 CJK 对齐 ANSI 表格与 `--json` 机器输出，支持 `--fail-on-vuln` 返回退出码 `1` 以对接 CI 门禁。 |

### 1.3 非功能性需求分析

| 需求编号 | 质量属性 | 指标与约束要求 |
|---|---|---|
| **NFR-01** | **默认零本地模型与云边协同** | 默认 `--backend colab` 启动与自动化测试过程**严禁在本地导入 `torch` 或加载本地模型权重**，避免抢占宿主机 GPU 与内存；Web 前端零外部 CDN 依赖（纯本地静态资源与系统字体栈）；同时保留 `--backend local` 显式开关满足本地离线单机部署需求。 |
| **NFR-02** | **秒级启动与并发安全** | 默认 `colab` 模式服务冷启动耗时在百毫秒内，20 例内置缓存推理毫秒级响应；远程 Colab GPU 会话在持久化 Jupyter 内核中常驻 `_VULDETECT_DETECTOR`，单次 Tesla T4 CUDA 前向推理仅需 `18–46 ms`；FastAPI 通过 `LockedDetector` 互斥锁与线程池隔离同步调用，保障 SSE 流式响应不被阻塞。 |
| **NFR-03** | **安全与隐私保护** | 严格执行 API Key“三不原则”（不落盘、不入库、不记录不回显），并对 FastAPI 422 校验错误剥离原始输入值；数据库操作全部参数化防止 SQL 注入；前端代码高亮与 Markdown 渲染执行严格 HTML 转义防 XSS；文件上传限制扩展名与 2 MB 体积上限。 |
| **NFR-04** | **交互体验与视觉清晰度** | 提供高对比度、低视觉噪音的安全审计工作台，支持跟随操作系统或手动锁定明暗双主题、全局 `Ctrl+Enter` 快捷键、清晰标注 `inference_source` 徽章及温和非侵入的启发式预览提示。 |
| **NFR-05** | **可维护性与可测试性** | 后端采用依赖注入式工厂 `create_app(detector, db_path, load_model, explainer, ...)`，全套 99 项非本地模型自动化用例在 `5.22s` 内 100% 通过；本地权重回归用例通过 `VULDETECT_RUN_LOCAL_MODEL=1` 显式守卫。 |

---

## 2. 总体架构设计

### 2.1 系统分层总体架构图

系统采用前后端分离分层架构与双入口设计（Web 交互工作台 + CLI 命令行工具），底层以三层零本地模型推理桥接器 `ColabRemoteDetector` 为默认检测引擎，兼顾离线即时演示、远程云端 GPU 真实神经网络推理与显式可选本地推理三种运行形态：

```mermaid
flowchart TB
    subgraph Client["交互接入层"]
        Browser["Web 审计工作台 (Light/Dark SPA)\n单函数检测 / 文件与Diff扫描 / 补丁对比 / 历史中心 / 案例库 / 设置"]
        CLI["命令行扫描器 (src/vuldetect/cli.py)\nscan / snippet / diff / demo · 默认 --backend colab"]
    end

    subgraph WebServer["应用服务层 (FastAPI + Uvicorn)"]
        API["REST API 与 SSE 流式路由 (web/app.py)\n/api/health /api/model /api/detect /api/scan/* /api/compare /api/explain* /api/demo/* /api/history/*"]
        Lock["并发控制\nLockedDetector (ThreadPool + Lock)"]
    end

    subgraph DetectorTier["三层零本地模型检测引擎 (web/colab_bridge.py · 默认 backend=colab)"]
        Bridge["ColabRemoteDetector\n零本地 torch 导入 · 统一 predict() 契约"]
        LayerA["Layer A: 20例真实推理缓存\n(demo_cache · 精确/归一化匹配 + 动态阈值)"]
        LayerB["Layer B: 远程 Colab GPU 桥接\n(colab_gpu · colab exec 持久化内核复用)"]
        LayerC["Layer C: 轻量静态启发式预览\n(heuristic_preview · 注释/字符串屏蔽)"]
    end

    subgraph RemoteColab["远程 Google Colab GPU 运行时 (按需挂载)"]
        ColabVM["Google Colab Tesla T4 GPU VM\n持久内核缓存 _VULDETECT_DETECTOR\nUniXcoder Head+Tail (256+256) · CUDA"]
    end

    subgraph OptLocal["显式本地模式 (VULDETECT_BACKEND=local)"]
        LocalDet["VulnerabilityDetector (inference.py)\n本地 PyTorch 推理 (默认关闭)"]
    end

    subgraph CoreAux["代码解析与双模式 AI 解释层"]
        Scanner["diff_scanner.py\nC/C++ 函数抽取 / Unified Diff 解析 / 行号映射"]
        Explainer["VulnExplainer (llm_explainer.py)\n双模式统一 Schema 与 SSE 流式编排"]
        LLMAPI["主通道: OpenAI-Compatible API\n(httpx 同步/流式 · 可选)"]
        Rules["离线兜底: CWE 知识与规则引擎\n(cwe_knowledge.py · 零密钥可用)"]
    end

    subgraph Storage["本地数据与配置资产层"]
        DemoCases["20例预计算真实案例\nresults/cases/web_demo_cases.json"]
        CkptMeta["模型元配置与权重\ncheckpoints/best_detector/config.json"]
        SQLite["SQLite 审计历史库\ndata/vuldetect_history.db (scans表)"]
    end

    Browser -- "HTTP JSON / Multipart / SSE" --> API
    CLI -- "默认调用" --> Bridge
    CLI -- "直接调用" --> Scanner
    CLI -- "只读加载" --> DemoCases

    API --> Lock
    Lock -- "默认 backend=colab" --> Bridge
    Lock -. "显式 backend=local" .-> LocalDet
    API --> Scanner
    Scanner --> Lock
    API --> Explainer
    API --> DemoCases
    API -- "CRUD / Markdown报告" --> SQLite

    Bridge --> LayerA
    Bridge --> LayerB
    Bridge --> LayerC
    LayerA -- "只读索引" --> DemoCases
    Bridge -- "读取元信息" --> CkptMeta
    LayerB -- "stdin 脚本 + __VULDETECT_JSON__" --> ColabVM
    LocalDet -. "显式启用时加载" .-> CkptMeta

    Explainer -- "配置可用时优先" --> LLMAPI
    Explainer -- "无密钥或异常自动降级" --> Rules
```

### 2.2 技术栈选型

| 架构层次 | 关键技术 / 组件 | 选型依据 |
|---|---|---|
| **环境与包管理** | Python 3.12、`uv`、`pyproject.toml` | 依赖锁定精确、虚拟环境构建快速；通过 `pythonpath = ["src"]` 配合入口脚本路径引导，无需额外构建安装包。 |
| **深度学习与远程桥接** | PyTorch、`transformers`（`UniXcoder`）、`colab` CLI 远端执行桥接 | 在远程 Google Colab Tesla T4 GPU 上执行 `UniXcoder Head+Tail (256+256)` 真实前向推理与 `eager` 多头注意力提取；宿主机默认通过 `colab_bridge.py` 零 `torch` 轻量调度。 |
| **后端 Web 框架** | FastAPI、Uvicorn、Pydantic v2、`httpx`、`python-multipart` | 原生提供请求校验、Multipart 上传与 `StreamingResponse` SSE 推送；`httpx` 同时支持同步/流式 OpenAI 兼容调用与测试期 `MockTransport` 隔离。 |
| **数据持久化** | Python 标准库 `sqlite3`（`web/db.py`） | 零外部数据库服务运维成本，单文件即可可靠存储全部扫描历史与回写解释记录，并通过线程锁保障并发写安全。 |
| **前端工作台** | 原生 HTML5 + CSS3（CSS Variables 明暗双主题）+ Vanilla ES Modules（13 个模块化 `.js` 文件） | 零前端构建链与零外部 CDN 依赖，内网离线秒开；支持 SVG 概率仪表、逐行注意力热力条、并排 LCS 代码差分与平滑流式 Markdown 渲染。 |
| **自动化测试与验收** | `pytest`、FastAPI `TestClient`、`httpx.MockTransport`、BrowserOS neo | 覆盖单元、接口、CLI、零本地 `torch` 导入审计、远程 Colab Tesla T4 GPU 实测与真实浏览器端到端交互验证。 |

### 2.3 工程目录结构

```text
finalDesign/
├── checkpoints/
│   └── best_detector/              # 生产级 UniXcoder Head+Tail 权重 (model.pt 240MB) 与 config.json
├── models/
│   └── unixcoder-base/             # 本地 UniXcoder 预训练基座权重与分词器（显式 local 模式使用）
├── results/
│   └── cases/web_demo_cases.json   # 20 个预计算真实 UniXcoder 推理案例（含 3 组真实 CVE 补丁对）
├── data/
│   └── vuldetect_history.db        # 运行期自动初始化的 SQLite 历史审计数据库
├── scripts/
│   └── run_web.py                  # Web 服务启动脚本（默认 --backend colab，零本地模型）
├── src/vuldetect/
│   ├── finetune_models.py          # CodeDefectDetector 网络结构与 Head+Tail 编码策略
│   ├── inference.py                # VulnerabilityDetector 真实神经网络推理与行级注意力归因引擎
│   ├── cli.py                      # 命令行扫描器（scan / snippet / diff / demo，支持 --backend colab|local）
│   └── web/
│       ├── __init__.py             # Web 子包版本与导出（__version__ = "1.0.0"）
│       ├── colab_bridge.py         # 三层零本地模型检测器 ColabRemoteDetector 与远程 Colab GPU 桥接
│       ├── app.py                  # FastAPI 应用工厂、REST/SSE 路由、运行时状态与 Markdown 报告生成
│       ├── db.py                   # SQLite scans 表建表、索引与线程安全 CRUD/检索封装
│       ├── schemas.py              # Pydantic v2 请求体校验模型
│       ├── diff_scanner.py         # C/C++ 大括号函数抽取、Unified Diff 解析与文件/补丁扫描
│       ├── llm_explainer.py        # 双模式 AI 解释与修复引擎（OpenAI 兼容 LLM + 离线规则降级）
│       ├── cwe_knowledge.py        # C/C++ 常见 CWE 知识库与静态修复模板
│       ├── templates/index.html    # 单页安全审计工作台 HTML5 主模板
│       └── static/
│           ├── favicon.svg         # 本地 SVG 站点图标
│           ├── css/app.css         # 明暗双主题设计系统与高密度审计样式表
│           └── js/                 # 13 个原生 ES 模块（main/api/store/ui/editor/detect/cases/compare/scan/explain/history/settings/markdown.js）
├── tests/
│   ├── conftest.py                 # sys.path 注入、real_model 显式守卫与共享 FakeDetector Fixture
│   ├── test_colab_bridge.py        # 三层 ColabRemoteDetector 缓存/Mock远端/启发式/零torch导入测试
│   ├── test_web_api.py             # FastAPI 全量 REST/SSE/Colab默认启动/历史/导出端点集成测试
│   ├── test_cli.py                 # CLI 子命令、--backend colab 默认行为、JSON 输出与退出码测试
│   ├── test_diff_scanner.py        # C/C++ 函数抽取边界与 Unified Diff 解析单元测试
│   ├── test_llm_explainer.py       # 双模式解释器、推理来源感知、Mock LLM 与 API Key 安全测试
│   ├── test_inference_cpu.py       # 零 torch 20例缓存不变量校验 + 显式 Opt-In 本地模型回归测试
│   └── fixtures/                   # 测试用 C/C++ 多函数文件与 Unified Diff 补丁夹具
└── docs/
    ├── system_design_and_manual.md # 本文档
    └── screenshots/                # BrowserOS 真实交互捕获的 8 张全窗口界面实拍截图（2160×1350 PNG）
```

---

## 3. 核心模块详细设计

### 3.1 漏洞检测与行级注意力归因引擎（`inference.py` & `finetune_models.py`）

该模块是课题深度学习算法的核心实现，既在远程 Google Colab GPU 内核中以 CUDA 模式运行，也可在用户显式开启 `--backend local` 时运行于本机：

1. **基座解析与权重加载**：`resolve_backbone_source()` 优先检索指定目录或本地 `models/unixcoder-base`，在远程 Colab VM 等无本地基座缓存环境下自动回退拉取 HuggingFace `microsoft/unixcoder-base`。`VulnerabilityDetector` 从 `checkpoints/best_detector/config.json` 读取架构超参（`backbone_name = "microsoft/unixcoder-base"`、`strategy = "head_tail"`、`pooling = "mean"`、`max_length = 512`、`hidden_size = 768`、`classifier_hidden_size = 256`、`dropout = 0.1`），加载以 `float16` 压缩保存的 `model.pt`（约 240 MB）并按目标设备精度还原，同时显式指定 `attn_implementation="eager"` 以稳定导出多头注意力权重张量。
2. **UniXcoder 专用前后缀与 `Head+Tail (256+256)` 截断**：`encode_function_code()` 按 UniXcoder 编码器模式规范在序列两端添加 `[<s>, <encoder-only>, </s>]` 与 `[</s>]`（占用 4 位，有效代码预算 `508` 个子词）。超长函数自动取首部 `254` 与尾部 `254` 个子词拼接，同时保留字符级 `offset_mapping`，在零额外显存开销下兼顾函数签名、资源分配与尾部释放/边界处理分支。
3. **行距格式伪影自适应与无损行号逆映射**：`adapt_code_to_devign_spacing()` 针对 Devign 语料双换行（`\n\n`）分布伪影，自动将单换行代码适配为双换行输入模型推理，并维护原始行号映射表 `orig_line_map`，输出前精确逆映射回 `1..N` 原始源码行号。
4. **多头去对角线入向注意力聚合与平方根长度正则化**：对全部 Transformer 层多头注意力矩阵取均值并置零对角线，屏蔽特殊词元与填充位后按列累加得到子词入向关注度 $s_i$；利用字符偏移将子词归属至源码行 $\ell$，对纯标点子词乘 `0.35` 降权后按平方根长度正则化：
   $$R_\ell = \frac{\sum_{i \in T_\ell} w_i s_i}{\sqrt{|T_\ell|}}$$
   再对纯花括号/注释行乘 `0.15`、首行函数原型（无分号且 $\ge 4$ 行）乘 `0.65` 结构折减，L1 归一化得到和为 1 的逐行得分 `score`，排序输出 `top_suspicious_lines`。
5. **生产模型离线评测基准**（`checkpoints/best_detector/config.json`，`run_id = B2_unixcoder_custom_headtail`）：

| 评测划分 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | 默认 / 验证最优阈值 |
|---|---:|---:|---:|---:|---:|---:|---|
| 验证集（`devign_custom/val`） | 67.28% | 63.31% | 67.10% | 65.15% | 77.16% | 77.33% | `0.50` / `0.30` |
| 测试集（`devign_custom/test`） | **69.47%** | **66.43%** | **66.69%** | **66.56%** | **77.26%** | **77.11%** | Best Epoch = 4 |

---

### 3.2 Colab 远程 GPU 推理桥接与三层零本地模型架构（`web/colab_bridge.py`）

为解决宿主机不加载本地 PyTorch 权重、同时仍需在 Web 工作台与 CLI 中提供“内置案例真实神经网络结果 + 任意代码云端 GPU 实时推理 + 离线断网兜底”的工程诉求，系统在 `src/vuldetect/web/colab_bridge.py` 中实现了与 `VulnerabilityDetector` 接口完全兼容的 `ColabRemoteDetector` 及工厂函数 `create_colab_detector()`。该模块**全链路零 `torch` 导入**，核心采用**三层路由管线**：

| 推理层级 | `inference_source` 值 | 触发条件 | 核心机制与输出特性 |
|---|---|---|---|
| **Layer A：20 例真实预计算缓存** | `demo_cache` | `force_remote=False` 且输入代码精确匹配或归一化匹配 `results/cases/web_demo_cases.json` | 初始化时对 20 个精选案例建立精确索引 `_exact_cache` 与空白/换行归一化索引 `_norm_cache`（处理 `\r\n`、行尾空格与首尾空行）；命中时直接返回真实 `UniXcoder` 的 `prob_vul`、`top_suspicious_lines` 与完整 `line_scores`，同时按请求动态重算 `label`/`label_text`、支持任意 `top_k` 并自动补偿前导空行偏移，毫秒级响应。 |
| **Layer B：远程 Colab GPU 实时推理** | `colab_gpu`（或 `colab_cpu`） | 已配置 `session_name`（或环境变量 `VULDETECT_COLAB_SESSION`）且未命中缓存（或显式指定 `force_remote=True`） | 通过子进程调用 `colab [--config <path>] [--auth <auth>] exec -s <session_name> --timeout <t>`，向远程持久化 Colab Jupyter 内核的 `stdin` 注入经 Base64 封装的自包含推理脚本 `build_remote_predict_script()`；远程内核在全局变量 `_VULDETECT_DETECTOR` 中常驻 CUDA 模型权重，调用真实 `VulnerabilityDetector.predict()` 后以单行定界标记 `__VULDETECT_JSON__<json>` 回传标准结果，同时附带 `colab_session` 与 `colab_gpu_name`。 |
| **Layer C：轻量静态启发式预览** | `heuristic_preview` | 未命中缓存且未配置 Colab 会话，或远程 `colab exec` 超时/异常且 `strict_remote=False` | 绝不回退加载本地 PyTorch，而是运行纯 Python 词法屏蔽（`_mask_c_comments_and_strings` 屏蔽注释与字符串字面量）后的 C/C++ 危险原语与安全守卫分析器（覆盖 `gets/strcpy/strcat/sprintf/system/umask(0)`、无边界 `%s`、非常量格式化串、`memcpy` 长度守卫检查、Double-Free/UAF 指针生命周期、动态分配乘法溢出与缺失判空、无上界外部循环写入），返回与神经网络完全一致的 `predict()` Schema，并附带 `preview_notice`（异常降级时附带 `colab_error`）。若设置 `strict_remote=True`，远端失败时直接抛出 `RuntimeError` 供严格 GPU 校验使用。 |

#### 远程 Colab GPU 桥接执行时序图

```mermaid
sequenceDiagram
    participant Caller as Web API (app.py) / CLI (cli.py)
    participant Bridge as ColabRemoteDetector (宿主机·零torch)
    participant Cache as 20例 UniXcoder 缓存 (Layer A)
    participant ColabCLI as colab exec 子进程 (Layer B)
    participant Kernel as Colab Tesla T4 Jupyter 内核
    participant Heur as 静态启发式预览器 (Layer C)

    Caller->>Bridge: predict(code, threshold, top_k)
    Bridge->>Cache: _lookup_demo_case(exact / normalized)
    alt 命中内置 20 个精选案例 (且非 force_remote)
        Cache-->>Bridge: 真实 UniXcoder 概率与行得分
        Bridge-->>Caller: 返回 {inference_source: "demo_cache", cache_case_id, ...}
    else 未命中缓存
        alt 已配置 colab_session
            Bridge->>ColabCLI: colab [--config] exec -s <session> --timeout 90 (stdin: Base64脚本)
            ColabCLI->>Kernel: 在持久内核中执行推理脚本
            alt 首次调用 (_VULDETECT_DETECTOR 未初始化)
                Note over Kernel: 加载 /content/vuldetect_remote/checkpoints/best_detector 到 CUDA (约9.6s)
            else 后续调用
                Note over Kernel: 直接复用常驻 GPU 的 _VULDETECT_DETECTOR (CUDA前向约18-46ms)
            end
            Kernel-->>ColabCLI: stdout 打印 __VULDETECT_JSON__{prob_vul, line_scores, _remote_gpu_name, ...}
            alt 远端执行成功且 JSON 解析有效
                ColabCLI-->>Bridge: 解析回传结果并更新 _remote_gpu_name / _last_colab_ok=True
                Bridge-->>Caller: 返回 {inference_source: "colab_gpu", colab_session, colab_gpu_name, ...}
            else 远端超时 / 会话断开 / 执行失败
                Note over Bridge: 记录 _last_colab_ok=False 与 colab_error；若 strict_remote=True 则抛异常
                Bridge->>Heur: 优雅降级执行 _heuristic_preview_score()
                Heur-->>Caller: 返回 {inference_source: "heuristic_preview", preview_notice, colab_error}
            end
        else 未连接 Colab 会话
            Bridge->>Heur: _heuristic_preview_score(code, threshold, top_k)
            Heur-->>Caller: 返回 {inference_source: "heuristic_preview", preview_notice}
        end
    end
```

此外，`ColabRemoteDetector` 提供两项关键运维接口：
- **`.bootstrap_remote_session(timeout=None)`**：通过 `build_remote_bootstrap_script()` 预热远程 Colab 内核中的 `_VULDETECT_DETECTOR` 并回读 GPU 型号（如 `Tesla T4`）与设备状态。
- **`.runtime_status()`**：零开销返回 `{backend, mode, colab_session, colab_config, colab_auth, colab_connected, colab_available, colab_gpu_name, colab_error, demo_cache_size, local_model_loaded: False, device}`，直接支撑 `/api/health`、`/api/model` 与前端设置页状态卡片。

---

### 3.3 多函数文件与 Unified Diff 扫描模块（`web/diff_scanner.py`）

`diff_scanner.py` 采用纯 Python 实现（顶层不导入 `torch`，毫秒级加载），支持整文件函数级批量扫描与 Git 补丁增量审计：

1. **词法感知的 C/C++ 函数抽取（`extract_functions(source)`）**：状态机精确跳过 `//` 单行注释、`/*...*/` 块注释、带转义的双引号字符串与字符常量及多行预处理宏，准确区分函数体与 `struct`/`union`/`enum`/`class`、初始化列表及控制流语句，兼容 `static`/`inline`/`extern "C"`、K&R 风格函数、C++ 类方法与命名空间，输出包含 `name`、`start_line`、`end_line`（1-based 闭区间）、`code`、`signature` 的 `FunctionSpan` 列表。
2. **Unified Diff 解析与变更函数重建（`parse_unified_diff` / `changed_functions`）**：支持多文件、多 Hunk、新增文件（`/dev/null → b/...`）与删除文件（`a/... → /dev/null`），自动忽略非 C/C++ 文档文件；在 Hunk 上下文不完整时结合 `repo_root` 重建完整函数体，标注变更状态（`modified` / `added` / `removed`）与变更行集合。
3. **源文件绝对行号映射与风险变化量化（`scan_source` / `scan_diff`）**：`scan_source()` 自动将函数内局部行号换算为原文件绝对行号 `file_line_no = start_line + line_no - 1`；`scan_diff()` 对比每个变更函数补丁前后的风险概率并计算风险增量 $\Delta = p_{\text{after}} - p_{\text{before}}$。

---

### 3.4 Web 服务层与前端审计工作台模块（`web/app.py`, `db.py`, `schemas.py`, `templates/`, `static/`）

1. **后端应用工厂与默认零本地模型启动（`web/app.py` & `schemas.py`）**：
   - `create_app(detector=None, db_path=None, load_model=True, explainer=None, demo_cases_path=None, backend=None, colab_session=None, colab_config=None)` 在 `lifespan` 生命周期中惰性初始化检测器：默认 `backend="colab"` 直接实例化 `ColabRemoteDetector`（`local_model_loaded=False`、`model_loaded=True`，瞬时就绪）；仅当显式指定 `VULDETECT_BACKEND=local` 时才在后台守护线程加载本地 `VulnerabilityDetector`。
   - 通过 `LockedDetector` 对共享检测器加互斥锁，并全部通过 Starlette `run_in_threadpool` / `iterate_in_threadpool` 调度，防止同步推理或 `colab exec` 子进程阻塞事件循环。
   - 在 `/api/detect`、`/api/compare`、`/api/scan/file`、`/api/scan/file/stream`、`/api/scan/diff`、`/api/explain` 与导出 Markdown 报告中全链路透传 `inference_source`、`preview_notice`、`colab_session`、`colab_gpu_name` 与 `colab_error`。
   - `schemas.py` 基于 Pydantic v2 对请求体执行严格范围与长度约束（单段代码上限 `400,000` 字符、Diff 上限 `2,000,000` 字符、`threshold ∈ [0, 1]`、`top_k ∈ [1, 50]`），并在全局 422 异常处理器中剥离 `input`/`ctx` 防止 API Key 意外回显。
2. **模块化零 CDN 前端工作台（`templates/index.html`, `static/css/app.css`, `static/js/*.js`）**：
   - 由 13 个原生 ES 模块组成（`main.js`、`api.js`、`store.js`、`ui.js`、`editor.js`、`detect.js`、`cases.js`、`compare.js`、`scan.js`、`explain.js`、`history.js`、`settings.js`、`markdown.js`），全部通过 `node --check` 零语法错误验证。
   - **视觉注意力自适应归一化（`analysisMaps`）**：鉴于 `UniXcoder` 输出的逐行注意力 `line_scores` 满足 L1 归一化（和为 1，长函数单行峰值多在 `0.05–0.20`），前端在渲染行热力色带 `--s` 时相对当前函数峰值 `maxScore` 动态缩放（带均匀分布防误触发守卫），使热力图层次清晰可读，同时在 Top-5 列表与悬停提示中完整保留原始精确分值。
   - **一等公民级 Colab 远端状态交互**：顶栏健康胶囊（可点击直达设置）实时展示 `Colab GPU 已连接 (<session> · <gpu>)`、`Colab 远端模式 · 20例真实缓存 + 静态预览` 或 `本地模型 (<device>)`；单函数检测、补丁对比、文件/Diff 扫描与历史详情均展示语义化 `inference_source` 徽章与柔和提示条；设置弹窗内置“推理后端与 Colab 远端状态”只读诊断卡片与一键复制挂载命令。

---

### 3.5 命令行扫描器模块（`cli.py`）

`src/vuldetect/cli.py` 基于 Python 标准库 `argparse` 实现，自动将 `<repo_root>/src` 注入 `sys.path`，支持全局及子命令后置两套公共参数（含 `--backend {colab,local}`、`--colab-session`、`--colab-config`）。内置支持东亚宽字符（CJK）列宽对齐的零依赖 ANSI 表格渲染器（遵循 `NO_COLOR`、非 TTY 重定向与 `--no-color` 退化），终端标题栏与 `--json` 机器输出均清晰呈现 `backend` 与 `inference_source` 元信息。

---

## 4. 检测与注意力归因核心流程

下图展示审计人员在 Web 工作台发起“代码检测 → 三层引擎路由 → 实时阈值调节 → 流式 AI 解释与历史归档”的完整端到端时序流程：

```mermaid
sequenceDiagram
    actor User as 审计人员
    participant UI as Web 工作台 (Browser)
    participant API as FastAPI 服务 (app.py)
    participant Det as ColabRemoteDetector / Local
    participant Colab as Google Colab Tesla T4 GPU
    participant DB as SQLite (scans)
    participant Exp as VulnExplainer (llm_explainer.py)
    participant LLM as OpenAI API / 内置规则引擎

    User->>UI: 输入或从案例库加载 C/C++ 函数，点击“开始检测”(Ctrl+Enter)
    UI->>API: POST /api/detect {code, threshold, top_k, title, source, save:true}
    API->>Det: 线程池 + LockedDetector.predict(code, threshold, top_k)
    alt 命中 20 例缓存 (Layer A)
        Note over Det: 精确/归一化查找 web_demo_cases.json，动态重算阈值标签与行得分
    else 挂载 Colab 会话 (Layer B)
        Det->>Colab: colab exec -s <session> (UniXcoder CUDA 前向 + 多头注意力归因)
        Colab-->>Det: __VULDETECT_JSON__ {prob_vul, line_scores, top_suspicious_lines, gpu_name}
    else 未挂载会话 (Layer C)
        Note over Det: 零 torch 词法屏蔽静态启发式预览 + preview_notice
    end
    Det-->>API: 统一 predict 字典 (含 inference_source)
    API->>DB: INSERT INTO scans (...)
    DB-->>API: history_id
    API-->>UI: 200 JSON (含 verdict, history_id, elapsed_ms, inference_source)
    UI-->>User: 渲染 SVG 概率仪表、来源徽章、逐行注意力热力条与 Top-5 高危标记

    opt 用户拖动阈值滑块 (0.10 ~ 0.90) 或点击 0.30 / 0.50 / 0.70 预设
        User->>UI: 调节全局判定阈值
        UI-->>User: 客户端基于 prob_vul >= threshold 毫秒级重算判定与仪表刻度
    end

    User->>UI: 点击“生成漏洞原因与修复建议”
    UI->>API: POST /api/explain/stream {code, detection, mode, llm, history_id}
    API->>Exp: stream_explain(code, detection, mode, cfg)
    Exp-->>API: event: meta {mode_used, model}
    API-->>UI: SSE event: meta
    Exp->>LLM: 联合注入源码、prob_vul、inference_source 与 Top-5 可疑行
    loop 流式片段推送
        LLM-->>Exp: Markdown 增量文本 delta
        Exp-->>API: event: delta {text}
        API-->>UI: SSE event: delta (平滑打字机渲染)
    end
    Note over Exp: 校验/补全结构化 JSON Schema；LLM 异常且 mode=auto 时自动降级内置规则引擎
    Exp-->>API: event: result {完整结构化报告}
    API->>DB: UPDATE scans SET explanation_json=?, explanation_mode=? WHERE id=?
    API-->>UI: SSE event: result
    UI-->>User: 渲染 CWE 徽章、可跳转风险触发点、根因剖析、修复建议与修复代码对比
```

---

## 5. 双模式 AI 解释引擎专题设计

针对毕业设计答辩可能面临的“无商业 API Key / 离线内网环境”约束与实际工程接入大语言模型的双重要求，系统在 `src/vuldetect/web/llm_explainer.py` 与 `src/vuldetect/web/cwe_knowledge.py` 中构建了**统一输出契约、感知推理来源、自动故障降级**的双模式 AI 解释引擎。

### 5.1 双模式路由与自动降级状态机

```mermaid
flowchart LR
    Req["explain / stream_explain 请求\n(code, detection, mode, llm_config)"] --> ModeCheck{"mode 参数判定"}

    ModeCheck -- "fallback" --> RuleEngine["内置规则与 CWE 知识引擎\nanalyze_static()"]
    ModeCheck -- "llm" --> KeyCheck1{"API Key 是否存在?"}
    ModeCheck -- "auto (默认)" --> KeyCheck2{"请求覆盖 / 环境变量 / .env\n是否配置有效 API Key?"}

    KeyCheck2 -- "否" --> RuleEngine
    KeyCheck2 -- "是" --> CallLLM["调用 OpenAI-Compatible API\n(httpx 同步 / SSE stream:true)"]
    KeyCheck1 -- "否" --> ErrFallback["记录 llm_error 并降级输出\n(确保 SSE 必以 result 收尾)"]
    KeyCheck1 -- "是" --> CallLLM

    CallLLM -- "成功返回" --> ParseRepair["多级 JSON 提取与容错补全\n(剥离代码块围栏 + 缺失字段规则补齐)"]
    CallLLM -- "超时 / HTTP 错误 / 解析失败" --> AutoFallback["捕获异常写入 llm_error\n无缝回退内置规则引擎"]

    AutoFallback --> RuleEngine
    ErrFallback --> RuleEngine
    ParseRepair --> Unified["统一结构化 JSON Schema\n+ 渲染完整中文 Markdown"]
    RuleEngine --> Unified
```

### 5.2 主通道与离线兜底通道关键设计

1. **三级配置优先级与来源感知提示词**：单次请求体 `llm.{api_key, base_url, model}`（最高，仅驻留当次请求内存）> 系统环境变量 `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` > 项目根目录 `.env` 只读加载。提示词与离线结论均会结合 `detection.inference_source`（准确区分 `UniXcoder 真实预计算缓存`、`Colab GPU 实时神经推理` 与 `静态启发式预览`），避免表述失真。
2. **高覆盖 C/C++ CWE 知识库与静态语义分析**：`cwe_knowledge.py` 与 `llm_explainer.py` 内置覆盖 **15 类以上**高频 C/C++ 弱点（含 `CWE-119/120/121/122/125/787` 缓冲区读写溢出、`CWE-190/191/369` 整数上下溢与除零、`CWE-415/416/476/401/772` 内存生命周期缺陷、`CWE-134` 格式化字符串、`CWE-78/22` 命令注入与路径穿越、`CWE-362/275/20/252/193/835/400` 权限竞态与边界校验缺陷等）。
3. **注意力 × 规则融合归因与可执行代码改写**：将静态规则命中的危险行与模型 `top_suspicious_lines` 融合排序，输出带行号和注意力权重的 `risk_triggers`；并基于原代码执行针对性安全改写生成 `fixed_code`（如将 `strcpy/sprintf` 改写为带长度上限的 `snprintf`、补充 `avio_feof`/`NULL` 错误返回与分配上界守卫、修复 `free` 后置空等）。
4. **SSE 稳定收尾保证**：无论在线 LLM 是否发生网络中断或解析异常，`/api/explain/stream` 均保证按 `meta → delta* → result` 顺序稳定收尾，前端对后台标签页 `requestAnimationFrame` 节流与 `prefers-reduced-motion` 做了专门加固。

### 5.3 统一输出数据结构（Schema）

```json
{
  "mode_used": "llm | fallback",
  "model": "gpt-4o-mini | builtin-rules-v1",
  "llm_error": null,
  "verdict_summary": "一句话中文结论",
  "risk_level": "高危 | 中危 | 低危 | 未见明显风险",
  "cwe_candidates": [
    {
      "cwe_id": "CWE-125",
      "name": "缓冲区越界读",
      "confidence": 0.94,
      "evidence_lines": [14]
    }
  ],
  "root_cause": "结合 prob_vul、推理来源与注意力 Top 行的多段中文根因分析",
  "risk_triggers": [
    {
      "line_no": 14,
      "code": "if(avio_feof(pb))",
      "reason": "边界/流结束判断缺少错误返回语句，导致后续无边界读取继续执行",
      "attention_score": 0.071
    }
  ],
  "fix_suggestions": ["具体可落地的安全加固步骤"],
  "fixed_code": "完整的修复后 C/C++ 函数代码",
  "attention_notes": "对模型注意力 Top-5 行与规则命中一致性的分析说明",
  "markdown": "整合渲染后的完整 Markdown 报告片段"
}
```

---

## 6. 数据库设计

系统使用 Python 标准库 `sqlite3` 在 `data/vuldetect_history.db`（可通过 `--db` 或 `VULDETECT_DB` 覆盖，测试期支持 `:memory:`）持久化全部扫描与对比记录。`HistoryDB`（`src/vuldetect/web/db.py`）采用“短生命周期连接 + 进程级写互斥锁 `threading.Lock`”策略，兼容 FastAPI 异步线程池高并发访问。

### 6.1 实体关系图（ER Diagram）

```mermaid
erDiagram
    SCANS {
        INTEGER id PK "自增主键 (AUTOINCREMENT)"
        TEXT created_at "带时区 ISO-8601 创建时间 (NOT NULL, 索引)"
        TEXT kind "扫描类型: detect | file | diff | compare (NOT NULL)"
        TEXT title "记录标题/文件名/案例名"
        TEXT source "输入来源: editor | demo | upload | diff | compare"
        TEXT code "原始输入代码/完整文件内容/Diff文本"
        TEXT code_after "补丁对比修复后代码 (仅 compare 非空)"
        REAL threshold "本次扫描使用的判定阈值"
        REAL prob_vul "漏洞概率或批量扫描最高风险概率"
        TEXT verdict "判定结论: vulnerable | benign (索引)"
        INTEGER num_lines "代码总行数"
        TEXT result_json "完整检测/扫描结果 JSON 序列化"
        TEXT explanation_json "关联的 AI 解释结构化 JSON (可空)"
        TEXT explanation_mode "解释模式: llm | fallback (可空)"
    }
```

### 6.2 `scans` 表精确结构与索引（与 `web/db.py` 一致）

| 字段名 | SQLite 类型 | DDL 约束 | 业务含义与说明 |
|---|---|---|---|
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | 唯一审计记录编号，用于详情查询、AI 解释回写与报告导出。 |
| `created_at` | `TEXT` | `NOT NULL` | 本地时区 ISO-8601 秒级时间戳（`_now_iso()`）。 |
| `kind` | `TEXT` | `NOT NULL` | 任务类别，代码层强制校验属于 `("detect", "file", "diff", "compare")`。 |
| `title` | `TEXT` | 允许为空 | 展示标题（自动从函数首行提取或采用文件名/案例标题）。 |
| `source` | `TEXT` | 允许为空 | 输入来源标识（`editor` / `demo` / `upload` / `diff` / `compare` / `cli` / `api`）。 |
| `code` | `TEXT` | 允许为空 | 原始待测代码、上传文件内容或 Unified Diff 补丁文本。 |
| `code_after` | `TEXT` | `NULL` | 仅 `kind = 'compare'` 时存储修复后的对照函数代码。 |
| `threshold` | `REAL` | 允许为空 | 执行该次扫描时生效的判定阈值（如 `0.50`）。 |
| `prob_vul` | `REAL` | 允许为空 | 单函数漏洞概率；文件扫描存 `max_prob`；Diff 扫描存 `max_prob_after`；对比存修复后 `prob_vul`。 |
| `verdict` | `TEXT` | 允许为空 | 风险判定结果：`vulnerable` 或 `benign`。 |
| `num_lines` | `INTEGER` | 允许为空 | 输入代码总行数统计。 |
| `result_json` | `TEXT` | 允许为空 | 完整检测结果 JSON（含 `line_scores`、`top_suspicious_lines`、`inference_source` 等），支持历史零推理回放。 |
| `explanation_json` | `TEXT` | `NULL` | 触发 `/api/explain` 或 `/api/explain/stream` 并携带 `history_id` 时回写的完整 AI 解释 JSON。 |
| `explanation_mode` | `TEXT` | `NULL` | 生效解释引擎标识（`llm` 或 `fallback`）。 |

**索引与安全约定**：
- 建立两项显式索引：`idx_scans_created_at ON scans(created_at)` 与 `idx_scans_verdict ON scans(verdict)`，加速历史按时间倒序分页与风险筛选；
- 列表查询仅截取 `substr(code, 1, 2000)` 生成 120 字符单行摘要 `snippet`，避免大文件/长补丁拖慢历史分页；
- 全部读写 SQL 严格采用 `?` 参数化绑定，表结构与代码逻辑均**绝不存储任何 API Key**。

---

## 7. RESTful API 与 SSE 流式接口规范

全部接口挂载于 `/api` 前缀下，采用 `UTF-8` 编码 JSON 响应（文件上传同时支持 `multipart/form-data`，报告导出为 `text/markdown`，流式接口为 `text/event-stream`），服务运行时可通过 `/docs` 访问自动生成的 OpenAPI 交互文档。

### 7.1 接口总览表（与 `src/vuldetect/web/app.py` 精确同步）

| 方法 | 路径 | 请求体 / 查询参数 | 响应结构与核心说明 |
|---|---|---|---|
| `GET` | `/` | 无 | 返回单页安全审计工作台 `templates/index.html`；`/static/*` 挂载本地静态资产。 |
| `GET` | `/api/health` | 无 | 返回 `{status, model_loaded, model_loading, load_error, device, backend, inference_mode, colab_session, colab_config, colab_connected, colab_available, colab_gpu_name, colab_error, demo_cache_size, local_model_loaded, run_id, backbone, strategy, default_threshold, val_opt_threshold, llm_env_configured, llm_model, llm_base_url, version}`。默认 `colab` 模式下 `model_loaded: true`、`local_model_loaded: false`、`demo_cache_size: 20`。 |
| `GET` | `/api/model` | 无 | 返回 `checkpoints/best_detector/config.json` 元信息、`val_metrics`、`test_metrics`、三档 `threshold_presets`（`0.30/0.50/0.70`）及完整后端运行时字段（`backend`、`inference_mode`、`colab_session`、`colab_connected`、`colab_gpu_name`、`demo_cache_size`、`local_model_loaded`）。 |
| `POST` | `/api/detect` | JSON: `{code, threshold?:0.5, top_k?:5, title?, source?:"editor", save?:true}` | 返回完整预测字典（含 `prob_vul`、`line_scores`、`top_suspicious_lines`、`inference_source`，命中缓存带 `cache_case_id`，静态预览带 `preview_notice`）及 `{verdict, elapsed_ms, history_id}`。 |
| `POST` | `/api/scan/file` | `multipart/form-data`（`file` 字段，支持 `.c/.cpp/.h/.cc/.cxx/.hpp/.hh/.hxx/.c++`，上限 2 MB）或 JSON `{filename, content, threshold?, top_k?, save?}` | 返回 `{filename, num_functions, functions:[...], summary:{max_prob, mean_prob, num_vulnerable, num_benign, num_functions, threshold, most_suspicious_function, verdict, inference_source}, inference_source, elapsed_ms, history_id}`，每条可疑行附带源文件绝对行号 `file_line_no`。 |
| `POST` | `/api/scan/file/stream` | 同 `/api/scan/file`（JSON 或 Multipart） | SSE 流：`start {filename, num_functions, threshold}` → 逐函数推送 `function` → `done {summary, history_id, elapsed_ms, filename, num_functions, inference_source}`。 |
| `POST` | `/api/scan/diff` | JSON: `{diff, threshold?, top_k?, title?, save?:true}` | 解析 Unified Diff 并评估各变更函数前后风险，返回 `{files, functions:[{file, name, status, before, after, delta, ...}], summary:{num_files, num_functions, num_vulnerable_after, num_introduced, num_fixed, max_prob_after, max_delta, min_delta, threshold, verdict, inference_source}, inference_source, elapsed_ms, history_id}`。 |
| `POST` | `/api/compare` | JSON: `{code_before, code_after, threshold?, top_k?, title?, save?:true}` | 评估补丁前后两版代码，返回 `{before, after, delta, verdict_change, risk_reduced, threshold, elapsed_ms, inference_source, history_id}`。 |
| `GET` | `/api/demo/cases` | Query: `?category=` | 返回 20 个精选演示案例摘要列表（不含 `code` 正文）及 `categories_summary`、`detector_model`。 |
| `GET` | `/api/demo/cases/{case_id}` | Path: `case_id` | 返回单个演示案例完整信息（含 `code`、`explanation_zh`、`prob_vul`、`top_suspicious_lines`）。 |
| `GET` | `/api/demo/pairs` | 无 | 返回 3 组成对真实 CVE 补丁摘要（`CVE-2016-8605`、`CVE-2016-2495`、`CVE-2016-5356`），含 `before_case_id`、`after_case_id`、`prob_before`、`prob_after` 与 `delta`。 |
| `POST` | `/api/explain` | JSON: `{code, detection?, mode?:"auto", llm?:{api_key?, base_url?, model?}, history_id?, threshold?, top_k?}` | 返回双模式统一解释 Schema + `{stored, detection}`；未传 `detection` 时优先复用 `history_id` 对应结果或即时执行检测；携带 `history_id` 时回写 SQLite。 |
| `POST` | `/api/explain/stream` | 同 `/api/explain` | SSE 流：`meta` → `delta`（0..N 次）→ `result`（必有且仅一次完整结果，含 `stored`），异常时先发 `error` 再以静态规则引擎兜底补发 `result`。 |
| `POST` | `/api/llm/test` | JSON: `{api_key?, base_url?, model?}` | 探测 OpenAI 兼容接口连通性，返回 `{ok, model, latency_ms, error}`，自动对异常文本脱敏，严禁回显密钥。 |
| `GET` | `/api/history` | Query: `?q=&verdict=vulnerable\|benign&kind=detect\|file\|diff\|compare&limit=20&offset=0` | 分页检索审计历史，返回 `{total, items:[{id, created_at, kind, title, source, verdict, prob_vul, threshold, num_lines, explanation_mode, has_explanation, snippet}]}`。 |
| `GET` | `/api/history/{scan_id}` | Path: `scan_id` | 返回单条审计历史完整记录（含源码、`code_after`、反序列化后的 `result` 与 `explanation`）。 |
| `DELETE` | `/api/history/{scan_id}` | Path: `scan_id` | 删除指定审计记录，返回 `{deleted:true, id}`。 |
| `DELETE` | `/api/history` | Query: `?confirm=true` | 二次确认后清空全部历史，返回 `{deleted:true, count}`。 |
| `GET` | `/api/history/{scan_id}/report.md` | Path: `scan_id` | 返回 `text/markdown; charset=utf-8` 附件 `vuldetect_report_<id>.md`（含基本信息、推理来源、风险结论、Top-K 可疑行表、带行号源码及 AI 解释与修复代码）。 |

### 7.2 SSE 帧协议与错误码约定

- **SSE 标准帧**：每帧严格按 `event: <name>\ndata: <json>\n\n` 编码，响应头附带 `Cache-Control: no-cache`、`X-Accel-Buffering: no`、`Connection: keep-alive`。
- **统一错误处理**：非法扩展名/参数错误返回 `HTTP 400`，上传超过 2 MB 返回 `HTTP 413`，Pydantic 字段校验失败返回脱敏后的 `HTTP 422`，记录不存在返回 `HTTP 404`，显式本地模式加载中或检测器未就绪返回 `HTTP 503`。

---

## 8. 命令行扫描工具（CLI）使用说明

CLI 入口位于 `src/vuldetect/cli.py`，**默认启用 `--backend colab` 零本地模型模式**（零 `torch` 导入、毫秒级启动），支持直接执行脚本或模块方式调用：

```bash
# 方式一：直接运行脚本（内置 sys.path 引导，默认 --backend colab）
uv run python src/vuldetect/cli.py <subcommand> [options]

# 方式二：模块方式调用
PYTHONPATH=src uv run python -m vuldetect.cli <subcommand> [options]
```

### 8.1 公共后端与运行参数（支持放在子命令之前或之后）

| 参数 | 对应环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `--backend {colab,local}` | `VULDETECT_BACKEND` | `colab` | 推理后端：`colab` 为默认零本地模型三层模式；`local` 显式启用本地 PyTorch 权重加载。 |
| `--colab-session NAME` | `VULDETECT_COLAB_SESSION` | 无 | 挂载远程 Google Colab GPU 会话名称，用于对任意自定义 C/C++ 代码执行云端实时神经网络推理。 |
| `--colab-config PATH` | `VULDETECT_COLAB_CONFIG` | 无 | 指定隔离的 Colab CLI 状态配置文件路径（如 `/tmp/colab-websys.json`）。 |
| `-t, --threshold FLOAT` | — | `0.5` | 漏洞分类判定阈值（如 `0.30` / `0.50` / `0.70`）。 |
| `-k, --top-k INT` | — | `5` | 展示的 Top-K 高危可疑代码行数。 |
| `--json` | — | `False` | 输出结构化 JSON（包含 `backend` 与 `inference_source` 字段）。 |
| `--fail-on-vuln` | — | `False` | 若检出至少 1 个漏洞函数（`prob_vul >= threshold`），进程返回退出码 `1`。 |
| `--device` / `--checkpoint` | — | `cpu` / `checkpoints/best_detector` | 仅在显式指定 `--backend local` 时生效的本地设备与权重目录。 |
| `--no-color` | `NO_COLOR` | 自动检测 TTY | 禁用 ANSI 终端色彩序列，便于日志留档与管道处理。 |

### 8.2 四大子命令实用示例

```bash
# 1. 列出内置 20 个精选案例（纯元数据读取，零 torch 加载）
uv run python src/vuldetect/cli.py demo --list

# 2. 对内置真实漏洞案例执行检测（自动命中 demo_cache，返回精确 UniXcoder 得分与 Top-5 行）
uv run python src/vuldetect/cli.py demo devign_tp_ffmpeg_mxf_index --threshold 0.50

# 3. 扫描单个或多个 C/C++ 源文件，并开启 CI 门禁退出码
uv run python src/vuldetect/cli.py scan tests/fixtures/sample_multi_vuln.c --threshold 0.50 --fail-on-vuln

# 4. 扫描 Unified Diff 补丁（支持文件或 git diff 管道）
uv run python src/vuldetect/cli.py diff tests/fixtures/sample_patch.diff --json
git diff HEAD~1 | uv run python src/vuldetect/cli.py diff - --repo-root .

# 5. 连接实时 Google Colab GPU 会话对任意自定义 C 函数执行云端 UniXcoder 推理
uv run python src/vuldetect/cli.py snippet \
  --colab-session vuldetect-verify \
  --colab-config /tmp/colab-websys.json \
  --code 'void f(char *s){ char b[16]; strcpy(b, s); }' \
  --json
```

---

## 9. 部署、配置与运行指南

### 9.1 环境要求与依赖同步

- **操作系统**：Linux / macOS / Windows（本课题验证环境为 Linux x86_64）。
- **Python 与包管理**：Python `3.12` + `uv`。
- **宿主机硬件要求**：默认 `colab` 模式下仅需常规 CPU 与极少量内存（**< 200 MB**，零 PyTorch/CUDA 依赖）；若挂载远程 Colab GPU 会话，神经网络计算完全卸载至云端 Tesla T4 GPU；仅当显式启用 `--backend local` 时需宿主机具备 $\ge 4$ GB 可用内存。

```bash
cd /home/muyuzhong/Projects/finalDesign
uv sync
```

### 9.2 环境变量与 `.env` 配置说明

系统支持通过进程环境变量或项目根目录 `.env` 文件（仅只读加载 LLM 参数，服务端绝不改写）进行配置：

| 变量名 | 默认值 | 用途说明 |
|---|---|---|
| `VULDETECT_BACKEND` | `colab` | 推理后端模式：`colab`（默认，零本地模型）或 `local`（显式本地加载）。 |
| `VULDETECT_COLAB_SESSION` | 未设置（可选） | 已就绪的远程 Google Colab GPU 会话名称；配置后非缓存代码自动走远程 CUDA 推理。 |
| `VULDETECT_COLAB_CONFIG` | 未设置（可选） | 隔离的 Colab CLI 配置文件路径（如 `/tmp/colab-websys.json`）。 |
| `VULDETECT_COLAB_AUTH` | 跟随 CLI 默认 | 可选显式指定 Colab 鉴权方式（`oauth2` / `adc`；通常省略使用默认 `oauth2`）。 |
| `VULDETECT_COLAB_REMOTE_ROOT` | `/content/vuldetect_remote` | 远程 Colab VM 上暂存源码与权重的根目录路径。 |
| `VULDETECT_COLAB_REMOTE_CHECKPOINT` | `<REMOTE_ROOT>/checkpoints/best_detector` | 远程 Colab VM 上的检测器权重目录路径。 |
| `VULDETECT_COLAB_TIMEOUT` | `90` | 单次 `colab exec` 远程执行的超时秒数（同时透传给 `colab exec --timeout`）。 |
| `VULDETECT_DB` | `data/vuldetect_history.db` | SQLite 审计历史数据库文件路径（首次启动自动建库建表）。 |
| `VULDETECT_DEVICE` / `VULDETECT_CHECKPOINT` | `cpu` / `checkpoints/best_detector` | 显式 `--backend local` 模式下的推理设备与本地权重路径。 |
| `OPENAI_API_KEY` | 未设置（可选） | 在线大语言模型 API 密钥；未配置时自动使用离线内置规则引擎。 |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址（可替换为 DeepSeek、通义千问、Ollama/vLLM 等）。 |
| `OPENAI_MODEL` | `gpt-4o-mini` | 默认调用的大语言模型名称。 |

### 9.3 三种运行启动方式

```bash
# 模式 1（默认推荐）：零本地模型模式（20 例真实 UniXcoder 缓存 + 静态启发式预览，毫秒级启动）
uv run python scripts/run_web.py --host 127.0.0.1 --port 8000

# 模式 2（云端 GPU 实时推理）：挂载已准备好的远程 Google Colab GPU 会话
VULDETECT_COLAB_SESSION=vuldetect-gpu \
VULDETECT_COLAB_CONFIG=/tmp/colab-websys.json \
uv run python scripts/run_web.py --host 127.0.0.1 --port 8000

# 模式 3（显式 Opt-In 本地单机模式）：仅在确认本机需独立加载权重时启用
CUDA_VISIBLE_DEVICES="" uv run python scripts/run_web.py --backend local --device cpu --host 127.0.0.1 --port 8000
```

服务启动后访问 `http://127.0.0.1:8000/` 即可进入审计工作台，或通过 `curl -s http://127.0.0.1:8000/api/health` 查验运行时后端、Colab 会话状态及模型元信息。

---

## 10. 系统测试设计与实测验证结果

### 10.1 自动化测试分层策略

为全面验证三层 Colab 桥接器、C/C++ 代码与补丁解析器、双模式 AI 解释器、FastAPI REST/SSE 服务、CLI 工具及零本地 PyTorch 约束，系统构建了覆盖 6 个测试模块的自动化 `pytest` 套件（共收集 **103** 项测试用例）：

| 测试模块 | 测试层级与对象 | 核心验证内容 | 实测结果 |
|---|---|---|---|
| `tests/test_colab_bridge.py` | 三层远程桥接单元测试 | 覆盖 20 例精确/空白换行归一化缓存命中、动态阈值重判与 `top_k`、Mock `colab exec` 命令构造与 `__VULDETECT_JSON__` 解析、离线与远端异常优雅降级、`strict_remote=True` 报错，以及独立解释器零 `torch` 导入验证。 | **11 passed** |
| `tests/test_web_api.py` | FastAPI 全量接口集成测试 | 验证默认 `create_app()` 在 `colab` 模式下瞬时启动且 `local_model_loaded=False`；全覆盖 `/api/health`、`/api/model`、`/api/detect`、`/api/scan/file`（JSON/Multipart/2MB 上限）、`/api/scan/file/stream`（SSE）、`/api/scan/diff`、`/api/compare`、`/api/demo/*`、`/api/explain*`（含 SSE 兜底）、`/api/llm/test`（密钥不回显）及历史 CRUD/检索/Markdown 导出。 | **38 passed** |
| `tests/test_llm_explainer.py` | 双模式 AI 解释单元测试 | 验证离线内置规则引擎在多类真实 CWE 样本上的归类准确度、`fixed_code` 实质改写、良性代码不误报及 `inference_source` 感知；通过 `httpx.MockTransport` 验证在线 LLM 同步/流式路径、畸形 JSON 修复、异常自动降级与 API Key 零泄漏。 | **28 passed** |
| `tests/test_diff_scanner.py` | C/C++ 与 Diff 解析单元测试 | 验证注释/字符串/多行宏/`struct`/`enum`/K&R/C++ 类方法与命名空间下的函数抽取精度、多文件/增删 Unified Diff 解析、补丁前后函数重建与 `file_line_no` 绝对行号映射。 | **11 passed** |
| `tests/test_cli.py` | CLI 命令行端到端测试 | 验证默认 `--backend colab`（`demo_cache` 与 `heuristic_preview` + 独立进程零 `torch` 断言）、`scan`/`snippet`/`diff`/`demo` 四子命令、`--json` 输出、前置/后置参数透传、`--fail-on-vuln` 退出码 `1` 及 Mock `--backend local` 分发。 | **8 passed** |
| `tests/test_inference_cpu.py` | 基准不变量与本地模型回归 | 3 项默认执行测试验证零 `torch` 导入、`FakeDetector` 契约及 20 例 `web_demo_cases.json` 全部不变量（Devign TP/TN、超长挽回 `truncated=True`、3 组 CVE `prob_before > prob_after`）；4 项 `@pytest.mark.real_model` 本地权重测试默认守卫跳过（需显式 `VULDETECT_RUN_LOCAL_MODEL=1` 启用）。 | **3 passed, 4 skipped** |

### 10.2 本地自动化测试实测汇总与零本地模型审计

执行命令：

```bash
uv run pytest -v -rs
```

- **执行环境**：Linux x86_64，Python 3.12，`uv` 虚拟环境
- **实测结果**：**103 collected → 99 passed, 4 skipped, 0 failed**，pytest 内部耗时 **`5.22s`**（完整进程挂钟时间 **`5.56s`**，远优于 `< 10s` 目标）。
- **零本地 PyTorch 导入硬审计证明**：
  1. 在 `pytest` 会话结束时检查进程模块表：`"torch" in sys.modules == False`、`"vuldetect.inference" in sys.modules == False`、`"vuldetect.finetune_models" in sys.modules == False`；
  2. 通过 `sys.meta_path` 导入拦截钩子对默认 `colab` 模式下的全部 CLI 命令（`demo --list`、`demo devign_tp_ffmpeg_mxf_index --json`、`snippet`、`scan tests/fixtures/sample_multi_vuln.c`、`diff tests/fixtures/sample_patch.diff`）实测审计：**0 次**导入 `torch`、`vuldetect.inference` 或 `vuldetect.finetune_models`。

### 10.3 远程 Google Colab Tesla T4 GPU 端到端实测验证记录

为验证 `ColabRemoteDetector` 在真实云端 GPU 上的端到端神经网络推理精度与性能，使用独立配置 `/tmp/colab-websys.json` 申请远程 Google Colab GPU 实例执行实测：

- **远程云端算力环境**：
  - 会话标识：`vuldetect-verify`（`oauth2` 鉴权）
  - GPU 硬件：**`NVIDIA Tesla T4`**（`14.56 GB` 显存），运行环境 **PyTorch `2.14.1+cu130` / CUDA `13.0`**
  - 远端准备耗时：VM 分配 `49.10s`；源码与 `checkpoints/best_detector/model.pt`（`251,125,583` 字节）暂存至 `/content/vuldetect_remote/` `113.66s`；HuggingFace 拉取 `microsoft/unixcoder-base` `13.15s`；CUDA 权重首次加载 `9.59s`。

#### （1）远程 Tesla T4 GPU 实时神经推理与预计算缓存 6 位小数精度核对

| 测试样本 | 样本类型 | `web_demo_cases.json` 预存概率 | 远程 Tesla T4 CUDA 实测概率 | 绝对误差 | 判定结果 | CUDA 前向耗时 |
|---|---|---:|---:|---:|---|---:|
| `devign_tp_ffmpeg_mxf_index` | Devign 真阳性（FFmpeg） | `0.953070` | **`0.953070`** | `0.000000` | `vulnerable` | `46.05 ms` |
| `devign_tn_qemu_ppc_fadd` | Devign 真阴性（QEMU） | `0.001002` | **`0.001002`** | `0.000000` | `benign` | `37.48 ms` |
| `cve_2016_8605_guile_before` | 真实 CVE 修复前（Guile） | `0.784220` | **`0.784220`** | `0.000000` | `vulnerable` | `32.09 ms` |
| `cve_2016_8605_guile_after` | 真实 CVE 修复后（Guile） | `0.284330` | **`0.284329`** | `0.000001` | `benign` | `23.39 ms` |
| `parse_net_frame` *(全新自定义)* | 未校验 `payload_sz` 的 `memcpy` 溢出 | *(不在缓存)* | **`0.806316`** | — | `vulnerable` | **`18.22 ms`** |
| `format_version_tag` *(全新自定义)* | 完整判空与 `snprintf` 边界守卫 | *(不在缓存)* | **`0.061908`** | — | `benign` | **`18.04 ms`** |

> 实测表明：预计算 20 例缓存与远程 Tesla T4 GPU 实时推理结果在 6 位小数精度下几乎完全重合（最大浮点舍入误差仅 `1e-6`）；对于缓存之外的全新任意 C 函数，模型同样精准检出高危溢出样本（`0.806316`，Top-1 注意力直接聚焦危险拷贝行 L10 `score=0.192515`）并准确放行安全格式化函数（`0.061908`），且常驻显存后的 CUDA 单函数前向耗时稳定在 **`18–46 ms`**。

#### （2）宿主机 `ColabRemoteDetector` 与 CLI 端到端桥接实测

| 验证项 | 关键观测指标与结果 |
|---|---|
| 宿主机零本地模型确认 | 全程 `"torch" in sys.modules == False`、`local_model_loaded == False` |
| `.bootstrap_remote_session()` 预热 | 端到端 RTT **`2854.62 ms`**，返回 `ready=True, device="cuda", gpu_name="Tesla T4", strategy="head_tail"` |
| `.runtime_status()` 状态快照 | `backend="colab", mode="colab_gpu", colab_connected=True, colab_gpu_name="Tesla T4", demo_cache_size=20, device="colab:cuda"` |
| 任意自定义 C 代码远程检测 | 返回 `inference_source="colab_gpu", colab_session="vuldetect-verify", colab_gpu_name="Tesla T4"` 及完整逐行注意力得分，RTT **`2709.97 ms`** |
| `force_remote=True` 一致性复核 | `devign_tp_ffmpeg_mxf_index`：`demo_cache=0.95307` vs `colab_gpu=0.95307`（绝对误差 `0.0`，RTT `4899.82 ms`） |
| CLI 远程 GPU 端到端扫描 | `cli.py snippet --colab-session vuldetect-verify --colab-config /tmp/colab-websys.json --json` 返回 `backend="colab", inference_source="colab_gpu", colab_gpu_name="Tesla T4"`，RTT **`3163.04 ms`** |
| 云端会话及时销毁证明 | 测试结束立即执行 `colab stop -s vuldetect-verify`；`colab sessions` 输出 `No active sessions found on server.`，`colab usage` 输出 **`Usage rate: 0.00/hr | Active assignments: 0`**（全程仅消耗 `0.28` 计算单元） |

### 10.4 Web 工作台端到端交互功能验收（BrowserOS 实测）

在 `VULDETECT_BACKEND=colab` 零本地模型模式下启动临时 Web 服务（`http://127.0.0.1:18765`，`GET /api/health` 返回 HTTP 200：`backend="colab"`, `inference_mode="demo_cache_preview"`, `device="colab:demo_cache"`, `model_loaded=true`, `local_model_loaded=false`, `demo_cache_size=20`），通过真实桌面浏览器（BrowserOS neo，0 条 JS 控制台错误，验收后关闭标签页与临时端口）完成全部 7 项端到端核心工作流验收：

| 验收编号 | 端到端工作流 | 实测观测数据与核心验证点 | 验收结论 |
|---|---|---|---|
| **E2E-01** | 单函数检测 + 行级热力图 + 阈值滑块 | 载入 `devign_tp_ffmpeg_mxf_index`（FFmpeg MXF），验证 `prob_vul = 0.953`、`UniXcoder 预计算真实推理` 徽章、Top-5 可疑行（`L6 0.079`、`L1 0.073`、`L14 0.071`、`L4 0.067`、`L11 0.063`）及 `0.30 / 0.50 / 0.70` 阈值预设实时重算。 | 通过（图 11-1） |
| **E2E-02** | 内置 20 例精选案例库抽屉 | 展开 `案例库` 抽屉，验证 20 条样本、`全部 20` 及 9 个分类筛选标签计数、真值/预测一致徽章与一键载入/补丁对比跳转。 | 通过（图 11-2） |
| **E2E-03** | 真实 CVE 补丁修复前后对比 | 载入 `CVE-2016-8605`（GNU Guile `scm_mkdir`），验证并排逐行差异（`-14 / +9` 行）、概率由 `0.784` 降至 `0.284`（$\Delta = -0.500$，`漏洞 → 安全`）与双侧注意力热力对照。 | 通过（图 11-3） |
| **E2E-04** | 多函数源文件与 Unified Diff 扫描 | 整文件扫描 `sample_multi_vuln.c`（耗时 `4 ms`，抽取 3 函数并映射源文件行号：`vuln_copy_header` `L30–40` `0.890` 命中 `L38 strcpy`、`safe_sum_clamped` `0.111`、`legacy_kr_copy` `0.098`）；Diff 扫描 `sample_patch.diff`（4 文件 3 变更函数：`handle_username` `0.890→0.094` $\Delta=-0.796$、`vuln_log_tag` 新增 `0.890`、`legacy_unsafe_gets` 删除 `0.960`）。 | 通过（图 11-4、11-5） |
| **E2E-05** | 双模式 AI 漏洞解释与修复生成 | 触发 `/api/explain/stream` 离线规则引擎（`builtin-rules-v1`），验证 SSE 渲染输出：`高危`、CWE 候选（`CWE-125 94%`、`CWE-190 90%`、`CWE-191 83%`、`CWE-119 67%`）、5 处融合注意力的风险触发点卡片、中文根因分析、修复建议及 `fixed_code`。 | 通过（图 11-6） |
| **E2E-06** | SQLite 历史中心、复盘与 `.md` 导出 | 验证 SQLite 持久化 7 条覆盖全部 4 种类型的扫描记录、关键词/判定/类型过滤、一键回放至工作台，以及 `GET /api/history/2/report.md` 返回 HTTP 200、`text/markdown; charset=utf-8` 附件 `vuldetect_report_2.md`（`8,432` 字节完整中文审计报告）。 | 通过（图 11-7） |
| **E2E-07** | 推理后端状态面板与 API 设置 | 打开设置弹窗，验证“推理后端与 Colab 远端状态”诊断卡（`Colab 远端桥接模式（零本地 PyTorch 权重加载）`、20 例真实缓存、一键复制挂载命令）与 OpenAI 兼容接口隐私保存选项。 | 通过（图 11-8） |

---

## 11. Web 审计工作台使用手册

本节结合 BrowserOS 实测捕获的 `2160×1350` 高清全窗口界面截图，分步骤介绍 VulDetect Web 审计工作台的全部核心操作方法。页面顶部状态栏实时展示当前推理模式（如 `Colab 远端模式 · 20例真实缓存 + 静态预览` 或 `Colab GPU 已连接`）、骨干模型与解释引擎状态，右侧提供**案例库、设置、明暗主题切换**全局入口，左侧边栏集中提供视图导航、全局判定阈值与离线基准评测指标（`测试 F1 0.6656`、`测试 AUC 0.7726`）。

### 11.1 单函数漏洞检测、行级注意力热力图与实时阈值调节

1. 在 **“单函数检测”** 视图左侧编辑器中输入或载入 C/C++ 函数代码（如 FFmpeg `mxf_read_index_entry_array`），点击 **“开始检测”** 或按快捷键 **`Ctrl + Enter`**。
2. 右侧结果面板即时呈现半圆 SVG 风险概率仪表（如 `0.953`）、判定徽章（`疑似存在漏洞`，`高于阈值 0.50 · 差值 +0.453`）以及蓝色推理来源标识 **`UniXcoder 预计算真实推理`**。
3. 左侧源码区同步叠加**逐行注意力热力色带**与 **Top-5 高危排名徽章**（如 `1` 标示第 6 行外部计数未校验内存分配、`3` 标示第 14 行缺失返回语句的 `if(avio_feof(pb))`），勾选/取消顶部 **“注意力热度”** 可按需开关热力层，点击右侧 Top-5 列表条目可直接跳转并高亮源码对应行。
4. 拖动 **“判定阈值”** 滑块（`0.10 – 0.90`）或点击 **高召回审计 `0.30` / 均衡 `0.50` / 低误报门禁 `0.70`** 预设，系统无需重新推理即可毫秒级更新判定结论与仪表阈值刻度线。

![单函数漏洞检测、逐行注意力热力图与阈值滑块](screenshots/01_detect_heatmap.png)

> **图 11-1** 单函数漏洞检测界面：FFmpeg MXF 索引表漏洞检测结果（`prob_vul = 0.953`）、行级注意力热力图定位与实时阈值滑块

---

### 11.2 内置 20 例精选案例库抽屉

点击页面右上角 **“案例库”** 打开侧边抽屉，系统展示来自 Devign、真实 CVE 补丁及 NIST Juliet 的 **20 个精选真实 `UniXcoder` 推理样本**：
- 顶部支持按标题、项目名、CVE 或 CWE 编号即时检索，并提供 **`全部 20`** 及 **Devign TP (3)、超长挽回 (1)、CVE 修复前 (3)、CVE 修复后 (3)、Juliet 漏洞 (2)、Juliet 安全 (1)、误报 FP (3)、漏报 FN (3)、真阴性 TN (1)** 共 9 类快捷筛选标签；
- 每张案例卡片清晰标注来源项目、CWE/CVE 编号、代码行数、真值标签、模型预测概率及一致性标识，点击 **“载入并检测”** 即可一键进入单函数检测视图，CVE 成对样本还提供 **“补丁对比”** 直达按钮。

![内置 20 个精选真实案例库抽屉](screenshots/02_demo_cases.png)

> **图 11-2** 内置 20 例精选案例库抽屉（含 9 类筛选标签、真值/预测对照徽章与一键演练入口）

---

### 11.3 真实 CVE 补丁修复前后并排对比

切换至左侧 **“补丁对比”** 视图后，可从顶部下拉框一键载入 3 组内置真实 CVE 补丁对（`CVE-2016-8605` GNU Guile、`CVE-2016-2495` Android Stagefright、`CVE-2016-5356` Wireshark），或手动粘贴任意修复前后代码：
- 点击 **“对比检测”** 后，上方概率下降轨迹条直观展示修复前后的概率迁移与变化量 $\Delta$（例如 `CVE-2016-8605` 修复前 `0.784` 高危降至修复后 `0.284` 安全，$\Delta = -0.500$，`判定翻转：漏洞 → 安全`）；
- 下方并排逐行差异视图同时标出增删改动行（`-14 / +9` 行）与双侧注意力热力图，直观体现安全补丁如何消除高风险注意力聚焦区域。

![真实 CVE 补丁修复前后并排对比视图](screenshots/03_cve_compare.png)

> **图 11-3** 真实 CVE 补丁对比视图（`CVE-2016-8605` 修复前后概率由 `0.784` 降至 `0.284` 及并排差异对照）

---

### 11.4 多函数源文件与 Unified Diff 补丁扫描

在 **“文件 / Diff 扫描”** 视图中可在两种批量审计模式间切换：
1. **源文件模式**：拖放或上传 `.c/.cpp/.h` 源文件（或点击 **“示例”** 快速填充），系统通过 `/api/scan/file/stream` 逐函数流式返回扫描表格（如 `sample_multi_vuln.c` 在 `4 ms` 内抽取 3 个函数：`vuln_copy_header` `L30–40` 检出 `0.890` 并精准高亮第 38 行 `strcpy`，其余两个安全函数 `safe_sum_clamped` `0.111` 与 `legacy_kr_copy` `0.098` 判为安全），展开函数可查看映射到**源文件绝对行号**的 Top-5 可疑行并点击 **“在单函数检测中打开”** 深入审计；
2. **Unified Diff 模式**：粘贴 `git diff` 补丁文本（如 `sample_patch.diff`），系统自动定位 4 个文件中的 3 个变更函数，直观对比修改前后的风险概率与增量 $\Delta$（`handle_username` 由 `0.890` 降至 `0.094` 修复漏洞；新增 `vuln_log_tag` 告警 `0.890`；已移除危险函数 `legacy_unsafe_gets` `0.960`），并支持展开内联并排代码差异或一键跳转 **“在补丁对比中打开”**。

![多函数 C 源文件扫描与源文件绝对行号映射](screenshots/04_file_diff_scan.png)

> **图 11-4** 多函数源文件扫描结果界面（`sample_multi_vuln.c` 抽取 3 个函数并映射源文件绝对行号 `L30–40` 与高危行 `L38`）

![Unified Diff 补丁增量扫描与风险变化量展示](screenshots/04b_diff_scan.png)

> **图 11-5** Unified Diff 补丁扫描界面（`sample_patch.diff` 识别修改/新增/删除函数、展开前后差异并量化风险变化 $\Delta$）

---

### 11.5 双模式 AI 漏洞成因解释与修复代码生成

在完成单函数检测后，点击下方 **“AI 解释与修复”** 面板中的 **“生成漏洞原因与修复建议”**（可切换 `自动` / `大模型` / `内置规则` 三种触发策略）：
- 面板顶部标注当前生效引擎（如 `内置规则引擎 builtin-rules-v1` 或在线 LLM 模型名），支持在 **“结构化分析”** 与 **“Markdown 报告”** 两种视图间切换，并提供 **“复制 Markdown”** 按钮；
- 结构化视图完整呈现一句话风险定级结论、带置信度与证据行跳转链接的 **CWE 归类徽章**（如 `CWE-125 缓冲区越界读 94% L14`、`CWE-190 整数溢出或回绕 90% L6 L7 L8 L19`、`CWE-191 整数下溢 83% L19`、`CWE-119 内存缓冲区边界操作不当 67% L14`）、融合模型注意力得分的 **风险触发点卡片**、多段中文 **根因分析**、具体 **修复建议** 及可直接复制对照的完整 **修复后代码（`fixed_code`）**。

![双模式 AI 漏洞成因解释与修复代码生成面板](screenshots/05_ai_explain.png)

> **图 11-6** AI 辅助漏洞解释与修复面板（CWE 归类徽章、融合注意力的风险触发点、中文根因剖析与修复方案）

---

### 11.6 审计历史中心检索、复盘与 Markdown 报告导出

进入 **“历史中心”** 视图后，系统从本地 SQLite 数据库加载全部历史审计记录：
- 顶部筛选栏支持按**关键词**（标题/代码内容）、**判定结论**（漏洞/安全）和**扫描类型**（单函数/文件/Diff/补丁对比）组合检索，底部提供分页导航；
- 点击左侧任意记录可在右侧详情面板查看完整摘要、推理来源徽章、Top-5 注意力可疑行、被测源码与已保存的 AI 解释；
- 点击 **“回放到工作台”** 可零推理开销地一键恢复当时的完整工作台状态，点击 **“导出 Markdown 报告”** 调用 `GET /api/history/{id}/report.md` 下载标准中文审计报告（`vuldetect_report_<id>.md`），亦支持单条删除与带二次确认弹窗的 **“清空全部”**。

![审计历史中心检索、详情回放与 Markdown 报告导出](screenshots/06_history_and_report.png)

> **图 11-7** SQLite 审计历史中心（多维筛选、历史详情预览、`回放到工作台` 与 `导出 Markdown 报告`）

---

### 11.7 推理后端 Colab 远端状态与 AI 接口安全设置

点击顶栏运行状态胶囊或右上角齿轮按钮打开 **“推理后端与接口设置”** 弹窗，分为上下两个独立配置区：
1. **推理后端与 Colab 远端状态（只读诊断卡片）**：实时展示当前推理后端（如 `Colab 远端桥接模式（零本地 PyTorch 权重加载）`）、运行模式（`20 例 UniXcoder 预计算缓存 + 静态启发式预览`）、Colab 会话连接状态及 20 例真实缓存规模，支持点击 **“刷新状态”** 实时拉取 `/api/health`，并提供一键复制的远程 Colab 会话启动命令 `VULDETECT_COLAB_SESSION=<name> uv run python scripts/run_web.py`；
2. **AI 解释大模型接口（OpenAI 兼容）**：按需填写 `API Key`（密码掩码输入，支持按需显隐）、`Base URL` 与 `模型` 名称，支持选择 **“保存在本机浏览器（localStorage，刷新后仍在）”** 或 **“仅本次会话（只在内存中，刷新即清除）”**，点击 **“测试连接”** 可即时探测接口连通性与响应时延；不配置密钥时全程零阻力运行于离线内置规则引擎。

![推理后端 Colab 远端状态与 OpenAI 兼容接口设置弹窗](screenshots/07_settings_colab.png)

> **图 11-8** 推理后端与接口设置弹窗（Colab 远端运行状态诊断、挂载启动命令复制与 OpenAI 兼容 API 安全配置）

---

## 12. 安全与隐私保护设计

代码安全审计系统直接处理敏感源码资产与第三方 API 凭据，系统在架构与实现层面落实四项纵深防护措施：

1. **API Key 零持久化与零泄漏（三不原则）**：
   - **不落盘**：服务端不将前端传入的 `api_key` 写入 `.env` 或任何磁盘文件；
   - **不入库**：SQLite `scans` 表无任何密钥或鉴权头字段，仅存储解释输出文本与模式标识；
   - **不记录、不回显**：`app.py` 对 `/api/llm/test` 异常文本执行 `_scrub()` 密钥脱敏，并重写全局 `RequestValidationError`（HTTP 422）处理器剔除原始 `input`/`ctx` 载荷，防止校验错误日志或响应泄漏密钥；前端提供“仅本次会话（纯内存）”存储选项以适配公共答辩演示机。
2. **分层源码隐私边界控制**：
   - 默认零本地模型模式下，内置 20 例演示分析与未挂载 Colab 时的静态启发式预览、文件/Diff 解析及离线规则解释**全部在宿主机本地闭环完成，源码零外发**；
   - 仅当用户主动挂载**自己账号鉴权的私有 Google Colab 会话**时，自定义代码才通过加密通道发送至该私有 Colab 运行时，并在任务结束后通过 `colab stop` 即时销毁实例；
   - 在线 LLM 解释通道默认关闭，仅当用户显式配置 API Key 并主动触发解释时才发送当前函数片段（且支持指向内网 Ollama / vLLM 等私有部署模型）。
3. **Web 安全基础防护**：
   - **防 SQL 注入**：`web/db.py` 所有 SQL 读写与模糊查询均采用参数化占位符绑定；
   - **防 XSS 跨站脚本**：前端 C/C++ 语法高亮、代码热力块与轻量 Markdown 渲染器（`ui.js`、`markdown.js`）对 `<stdio.h>`、`<script>` 等尖括号及属性内容执行严格 HTML 实体转义；
   - **输入边界与资源保护**：限制上传文件扩展名为白名单 C/C++ 后缀、单文件上限 `2 MB`、单段代码上限 `400,000` 字符、Diff 上限 `2,000,000` 字符，防止畸形大载荷导致服务阻塞。

---

## 13. 系统局限性与未来展望

### 13.1 当前系统局限性

结合四阶段实证实验结论（见 [experiment_report.md](experiment_report.md)）与系统架构现状，客观总结现阶段的适用边界：

1. **单函数上下文视野局限**：当前 `UniXcoder` 检测器以单个函数为输入单元，无法感知调用方施加的前置值域不变量（如 FFmpeg `ff_h264_check_intra4x4_pred_mode` 引发误报），也难以解析宏定义隐藏的防御检查或跨函数释放副作用（如 `v9fs_string_free` 双重释放引发漏报）。
2. **微小补丁差分敏感度瓶颈**：在 `PrimeVul Paired`（`P-C = 2.30%`）与 `Big-Vul` 成对补丁（`P-C = 4.00%`）评测中，当补丁仅在长函数中修改 1～2 行边界条件时，基于全局池化的判别模型对修复前后版本仍可能给出相近概率，需结合 Diff 局部语义与 AI/人工复核。
3. **极度类别不平衡下的贝叶斯基率效应**：真实大型工程中漏洞函数比例极低（约 3%），默认阈值下绝对误报数仍偏高，系统现阶段定位于**风险排序与高危行辅助审计初筛工作台**，不宜直接充当无人值守的阻断式发布门禁。
4. **远程 Colab 会话的网络往返时延与生命周期依赖**：虽然云端 Tesla T4 GPU 单次神经网络前向推理仅需 `18–46 ms`，但通过 `colab exec` 子进程通信的端到端往返时延（RTT）约为 `2.7–4.9s`；未挂载会话时的静态启发式预览仅覆盖典型 C/C++ 危险原语，不能替代深度语义模型。
5. **词法大括号抽取的极端语法边界与语言范围**：`diff_scanner.py` 采用零原生编译依赖的纯 Python 词法状态机，在面对 `#ifdef` 内部不对称花括号或深层 C++ 模板元编程时精度略逊于完整 AST 编译器前端；且当前系统主要面向 C/C++ 源码。

### 13.2 未来改进与演进方向

1. **常驻 HTTP/WebSocket 云端推理网关**：在现有 `colab exec` 桥接基础上，可通过安全隧道将 Colab 内核内常驻的 `_VULDETECT_DETECTOR` 暴露为轻量微服务端点，将单次远程推理 RTT 从秒级进一步压低至百毫秒内。
2. **引入跨过程代码属性图（CPG）与 `tree-sitter` 语法树解析**：集成 `tree-sitter-c/cpp` 或 Clang AST 提取跨过程调用链摘要与关键数据流切片，将宏展开与上下游不变量注入检测上下文，降低单函数视野导致的误报与漏报。
3. **面向成对补丁与多类 CWE 的参数高效增量微调（LoRA / 对比学习）**：引入成对补丁对比损失（Pairwise Contrastive Loss）与覆盖命令注入、路径穿越等多源均衡 CWE 数据，提升细粒度补丁区分度与跨域泛化能力。
4. **工程生态扩展与代理式复核**：围绕现有 REST API 与 `cli.py` 开发 VS Code 侧边栏插件、GitHub Actions 自动化 PR 审查机器人及 SARIF 2.1.0 报告格式导出，并逐步扩展支持 Java、Python、Go 与 Rust 等语言。
