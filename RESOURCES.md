# 毕设资源清单

更新于 2026-11-24。选题：基于预训练代码语言模型的 C/C++ 函数级漏洞检测系统。
下面的数字都是在本地实际加载数据后统计的，不是抄的论文数据。

## 目录

```
finalDesign/
├── RESOURCES.md                    本文件
├── pyproject.toml, uv.lock, .venv/ 本地 Python 环境（uv 管理）
├── notebooks/00_colab_setup.ipynb  Colab 初始化（挂载 Drive、下载数据、检查 GPU 和模型）
├── data/raw/
│   ├── devign/     主数据集
│   ├── bigvul/     辅助数据集（有 CWE/CVE、修复后的代码）
│   ├── primevul/   辅助数据集（标签更干净，可做泛化分析）
│   └── juliet/     NIST Juliet C/C++ 1.3 合成测试用例（已解压到 C/）
├── models/         codebert-base、unixcoder-base、graphcodebert-base
└── refs/
    ├── papers/                 27 篇论文 PDF
    ├── references_gbt7714.md   30 条参考文献初稿（GB/T 7714）
    └── code/                   CodeXGLUE、PrimeVul、LineVul 官方代码（只作阅读参考）
```

## 1 数据集

| 数据集 | 来源 | 函数数 train / valid / test | 漏洞占比 | 主要字段 | 用途 |
|---|---|---|---|---|---|
| **Devign** | HF `google/code_x_glue_cc_defect_detection`（Zhou 等，NeurIPS 2019；划分来自 CodeXGLUE） | 21,854 / 2,732 / 2,732 | 45.8% / 43.4% / 45.9% | `func` `target` `project` `commit_id` | **主实验** |
| BigVul | HF `bstee615/bigvul`（Fan 等，MSR 2020） | 150,908 / 33,049 / 33,050 | 5.8% / 3.5% / 3.1% | `func_before` `func_after` `vul` `CWE ID` `CVE ID` `commit_message` | 案例分析（漏洞代码和修复代码对比、CWE 类型），讨论类别不平衡 |
| PrimeVul | HF `colin/PrimeVul`（Ding 等，ICSE 2025） | 175,797 / 23,948 / 24,788 | 2.8% / 2.5% / 2.2% | `func` `target` `cwe` `cve` `cve_desc`；`*_paired` 是漏洞/修复成对样本 | 可选：泛化能力与适用范围分析 |
| Juliet C/C++ 1.3 | NIST SARD | 118 个 CWE 目录，约 10 万个 .c/.cpp 文件 | 每个用例都有 `bad()` / `good()` 函数 | 按 CWE 分目录 | 典型样例、系统功能测试 |

### 数据特点（可直接用在数据清洗那一章）

- **Devign 只来自两个项目**：QEMU 17,549 条、FFmpeg 9,769 条，标签是人工判定的漏洞修复 commit。
- **重复样本**：去掉空白后完全相同的函数，Devign train 有 58 条；BigVul 每个划分各有约 1.4k–1.6k 条。去重是清洗的第一步。
- **函数偏长，512 token 截断会丢信息**（各数据集抽样 5,000 条统计）：

  | 数据集 | UniXcoder token 中位数 / P90 / 超过 512 | CodeBERT token 中位数 / P90 / 超过 512 |
  |---|---|---|
  | Devign | 346 / 1604 / **36.8%** | 478 / 2463 / **47.5%** |
  | BigVul | 139 / 652 / 14.0% | 174 / 856 / 18.8% |
  | PrimeVul | 176 / 941 / 19.6% | 214 / 1234 / 24.9% |

  可选的处理方法：去注释、压缩空白后重新统计；长函数切成几段分别编码再池化；或者直接截断，在论文里作为局限性说明。
- **训练集和测试集需要自己划分**（任务书要求）：Devign 自带 CodeXGLUE 官方划分，可以用来对照。做法：合并三个划分 → 去重 → 按 8:1:1 分层随机划分（固定随机种子），最后报告和官方划分的结果差异。
- BigVul 和 PrimeVul 的类别**极不平衡**，要用的话需要类别加权或欠采样，F1 会明显低于 Devign，正好用来讨论适用范围。PrimeVul 论文指出，旧数据集的标签噪声较大，在更接近真实的设置下模型性能会大幅下降，文献综述里值得引用。
- PrimeVul 的 jsonl 里有超大整数字段，`pandas.read_json` 会报错，需要用 `json.loads` 逐行读取。

## 2 预训练模型

| 模型 | HF ID | 参数量 | 隐层维度 | 本地路径 |
|---|---|---|---|---|
| UniXcoder | `microsoft/unixcoder-base` | 126M | 768 | `models/unixcoder-base` |
| CodeBERT | `microsoft/codebert-base` | 125M | 768 | `models/codebert-base` |
| GraphCodeBERT | `microsoft/graphcodebert-base` | 125M | 768 | `models/graphcodebert-base` |

- 三个模型都已在本地用 transformers 5.24 加载，并在 GPU 上完成了前向计算。
- 建议用 UniXcoder 做主特征提取器，CodeBERT 做对比基线。UniXcoder 的 tokenizer 切 C 代码更省 token，Devign 超过 512 的比例为 36.8%，CodeBERT 是 47.5%。
- **GraphCodeBERT 的 checkpoint 里没有 pooler 权重**，加载后的 `pooler_output` 是随机初始化的。句向量要从 `last_hidden_state` 取：用 [CLS] 位置，或者做均值池化。
- 加载方式：本地用 `AutoModel.from_pretrained("models/unixcoder-base")`，Colab 直接写 HF ID。

## 3 性能参照

CodeXGLUE Defect-detection 官方 README 给出的 Devign 测试集准确率：BiLSTM 59.37%、TextCNN 60.69%、RoBERTa 61.05%、CodeBERT（全量微调）**62.08%**。
所以 Devign 上准确率只有 60% 出头是正常水平，并不是实现有问题。冻结特征加简单分类器通常比全量微调低一些，「冻结特征 vs. 微调」可以作为一组对比实验，这也不违反任务书「不从头预训练」的约束。

## 4 参考代码（`refs/code/`，只读）

- `CodeXGLUE/Code-Code/Defect-detection/`：`code/run.py`、`model.py` 是 CodeBERT 在 Devign 上微调的官方脚本；`dataset/{train,valid,test}.txt` 是官方划分的 id。
- `PrimeVul/`：数据处理和评测脚本，包括成对（漏洞/修复）评测。
- `LineVul/`：BigVul 上的函数级和行级检测。它用注意力定位可疑代码行，Web 界面上高亮可疑行可以参考这个做法。

## 5 论文

`refs/papers/` 下有 27 篇 PDF；`refs/references_gbt7714.md` 整理了 30 条参考文献，分成 5 组，并附出处与 DOI。建议先读这几篇：
1. PrimeVul（`2025_PrimeVul_HowFarAreWe_2403.18624.pdf`）：数据质量与真实场景下的表现
2. ReVeal（`2021_ReVeal_AreWeThereYet_2009.07235.pdf`）：深度学习漏洞检测存在的问题
3. CodeXGLUE（`2021_CodeXGLUE_2102.04664.pdf`）：Devign 任务的设定与基线
4. UniXcoder（`2022_UniXcoder_2203.03850.pdf`）：特征提取模型
5. Sheng 等 2025，ACM Computing Surveys（`2025_LLM_SoftwareSecurity_Survey_2502.07049.pdf`）：LLM 漏洞检测综述，可以支撑「LLM 辅助解释」那部分

## 6 计算环境

**本地**（数据清洗、Web 系统、模型推理；RTX 4060 8GB 跑推理足够）
- Python 3.12、torch 2.11.0+cu128、transformers 5.24.0、pandas、pyarrow、scikit-learn、matplotlib
- 运行脚本用 `uv run python xxx.py`，添加依赖用 `uv add 包名`

**Colab**（训练）
- 把 `notebooks/00_colab_setup.ipynb` 上传到 Colab 打开，或放进 Drive 后用 Colab 打开。Colab 自带 torch 和 transformers，不需要另装环境。
- 建议流程：本地清洗、划分 → 上传 `data/processed/` 到 Drive 的 `finalDesign/data/processed/` → 在 Colab 提特征、训练分类器，checkpoint 存进 Drive → 训练好的权重下载回本地 `models/`，供 Web 系统加载推理。
- Colab 上的 transformers 版本可能和本地不同。分类器保存成 `state_dict`（`.pt`），两边都能加载。

## 7 待定事项

- **LLM 接口**（生成漏洞原因和修改建议）：建议统一走 OpenAI 兼容接口（`openai` SDK 加 `base_url`），这样 DeepSeek、通义千问、智谱等可以随时切换。API Key 放在 `.env`，不要提交进 git。
- **Web 框架**：FastAPI 或 Flask，配 SQLite 存检测记录，都是轻量方案。
- **中文文献**：检索建议见 `refs/references_gbt7714.md` 末尾。
- 项目目前还不是 git 仓库。`.gitignore` 已写好（排除 data/、models/、.venv/、.env 等大文件和密钥），需要时执行 `git init`。
