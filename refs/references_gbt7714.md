# 参考文献初稿（GB/T 7714-2015 风格）

> 出处（会议/期刊、卷期、页码、DOI）由 OpenAlex 与 arXiv 元数据核对后整理，2026-11-24 生成。
> 定稿前请对照学校模板调整格式（作者姓是否大写、是否写出版地/出版者等），并在 Google Scholar 或知网上逐条复核。
> 标注的本地 PDF 都在 `refs/papers/` 下；BigVul、LineVul、Juliet 三篇不在 arXiv 上，没有本地 PDF，可凭 DOI 通过学校图书馆下载。

## 预训练语言模型基础

[1] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems 30 (NeurIPS 2017). 2017: 5998-6008.  
　　本地 PDF：`2017_Transformer_1706.03762.pdf`

[2] Devlin J, Chang M W, Lee K, et al. BERT: pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies. 2019: 4171-4186. DOI: 10.18653/v1/N19-1423.  
　　本地 PDF：`2018_BERT_1810.04805.pdf`

[3] Liu Y, Ott M, Goyal N, et al. RoBERTa: a robustly optimized BERT pretraining approach[J]. arXiv preprint arXiv:1907.11692, 2019.  
　　本地 PDF：`2019_RoBERTa_1907.11692.pdf`

## 预训练代码模型（特征提取器候选）

[4] Feng Z, Guo D, Tang D, et al. CodeBERT: a pre-trained model for programming and natural languages[C]//Findings of the Association for Computational Linguistics: EMNLP 2020. 2020: 1536-1547. DOI: 10.18653/v1/2020.findings-emnlp.139.  
　　本地 PDF：`2020_CodeBERT_2002.08155.pdf`

[5] Guo D, Ren S, Lu S, et al. GraphCodeBERT: pre-training code representations with data flow[C]//International Conference on Learning Representations (ICLR 2021). 2021.  
　　本地 PDF：`2021_GraphCodeBERT_2009.08366.pdf`

[6] Guo D, Lu S, Duan N, et al. UniXcoder: unified cross-modal pre-training for code representation[C]//Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2022: 7212-7225. DOI: 10.18653/v1/2022.acl-long.499.  
　　本地 PDF：`2022_UniXcoder_2203.03850.pdf`

[7] Wang Y, Wang W, Joty S, et al. CodeT5: identifier-aware unified pre-trained encoder-decoder models for code understanding and generation[C]//Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing. 2021: 8696-8708. DOI: 10.18653/v1/2021.emnlp-main.685.  
　　本地 PDF：`2021_CodeT5_2109.00859.pdf`

[8] Wang Y, Le H, Gotmare A D, et al. CodeT5+: open code large language models for code understanding and generation[C]//Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing. 2023: 1069-1088. DOI: 10.18653/v1/2023.emnlp-main.68.  
　　本地 PDF：`2023_CodeT5plus_2305.07922.pdf`

[9] Zhang Z, Chen C, Liu B, et al. Unifying the perspectives of NLP and software engineering: a survey on language models for code[J]. arXiv preprint arXiv:2311.07989, 2023.  
　　本地 PDF：`2023_CodeLM_Survey_2311.07989.pdf`

## 漏洞数据集与基准

[10] Lu S, Guo D, Ren S, et al. CodeXGLUE: a machine learning benchmark dataset for code understanding and generation[C]//Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1 (NeurIPS 2021). 2021.  
　　本地 PDF：`2021_CodeXGLUE_2102.04664.pdf`

[11] Fan J, Li Y, Wang S, et al. A C/C++ code vulnerability dataset with code changes and CVE summaries[C]//Proceedings of the 17th International Conference on Mining Software Repositories (MSR 2020). 2020: 508-512. DOI: 10.1145/3379597.3387501.

[12] Chen Y, Ding Z, Alowain L, et al. DiverseVul: a new vulnerable source code dataset for deep learning based vulnerability detection[C]//Proceedings of the 26th International Symposium on Research in Attacks, Intrusions and Defenses (RAID 2023). 2023: 654-668. DOI: 10.1145/3607199.3607242.  
　　本地 PDF：`2023_DiverseVul_2304.00409.pdf`

[13] Ding Y, Fu Y, Ibrahim O, et al. Vulnerability detection with code language models: how far are we?[C]//2025 IEEE/ACM 47th International Conference on Software Engineering (ICSE). 2025: 1729-1741. DOI: 10.1109/ICSE55347.2025.00038.  
　　本地 PDF：`2025_PrimeVul_HowFarAreWe_2403.18624.pdf`

[14] Croft R, Babar M A, Kholoosi M M. Data quality for software vulnerability datasets[C]//2023 IEEE/ACM 45th International Conference on Software Engineering (ICSE). 2023: 121-133. DOI: 10.1109/ICSE48619.2023.00022.  
　　本地 PDF：`2023_DataQuality_VulDatasets_2301.05456.pdf`

[15] Boland T, Black P E. Juliet 1.1 C/C++ and Java test suite[J]. Computer, 2012, 45(10): 88-90. DOI: 10.1109/MC.2012.345.

## 基于深度学习的漏洞检测

[16] Li Z, Zou D, Xu S, et al. VulDeePecker: a deep learning-based system for vulnerability detection[C]//Network and Distributed System Security Symposium (NDSS 2018). 2018. DOI: 10.14722/ndss.2018.23158.  
　　本地 PDF：`2018_VulDeePecker_1801.01681.pdf`

[17] Li Z, Zou D, Xu S, et al. SySeVR: a framework for using deep learning to detect software vulnerabilities[J]. IEEE Transactions on Dependable and Secure Computing, 2022, 19(4): 2244-2258. DOI: 10.1109/TDSC.2021.3051525.  
　　本地 PDF：`2021_SySeVR_1807.06756.pdf`

[18] Russell R, Kim L, Hamilton L, et al. Automated vulnerability detection in source code using deep representation learning[C]//2018 17th IEEE International Conference on Machine Learning and Applications (ICMLA). 2018: 757-762. DOI: 10.1109/ICMLA.2018.00120.  
　　本地 PDF：`2018_Russell_DeepRepLearning_1807.04320.pdf`

[19] Zhou Y, Liu S, Siow J, et al. Devign: effective vulnerability identification by learning comprehensive program semantics via graph neural networks[C]//Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019: 10197-10207.  
　　本地 PDF：`2019_Devign_1909.03496.pdf`

[20] Chakraborty S, Krishna R, Ding Y, et al. Deep learning based vulnerability detection: are we there yet?[J]. IEEE Transactions on Software Engineering, 2022, 48(9): 3280-3296. DOI: 10.1109/TSE.2021.3087402.  
　　本地 PDF：`2021_ReVeal_AreWeThereYet_2009.07235.pdf`

[21] Nguyen V A, Nguyen D Q, Nguyen V, et al. ReGVD: revisiting graph neural networks for vulnerability detection[C]//Proceedings of the ACM/IEEE 44th International Conference on Software Engineering: Companion Proceedings (ICSE-Companion). 2022: 178-182. DOI: 10.1145/3510454.3516865.  
　　本地 PDF：`2022_ReGVD_2110.07317.pdf`

[22] Hanif H, Maffeis S. VulBERTa: simplified source code pre-training for vulnerability detection[C]//2022 International Joint Conference on Neural Networks (IJCNN). 2022: 1-8. DOI: 10.1109/IJCNN55064.2022.9892280.  
　　本地 PDF：`2022_VulBERTa_2205.12424.pdf`

[23] Fu M, Tantithamthavorn C. LineVul: a transformer-based line-level vulnerability prediction[C]//Proceedings of the 19th International Conference on Mining Software Repositories (MSR 2022). 2022: 608-620. DOI: 10.1145/3524842.3528452.

## 大语言模型与漏洞检测

[24] Zhou X, Zhang T, Lo D. Large language model for vulnerability detection: emerging results and future directions[C]//Proceedings of the 2024 ACM/IEEE 44th International Conference on Software Engineering: New Ideas and Emerging Results (ICSE-NIER). 2024: 47-51. DOI: 10.1145/3639476.3639762.  
　　本地 PDF：`2024_LLM4VD_EmergingResults_2401.15468.pdf`

[25] Khare A, Dutta S, Li Z, et al. Understanding the effectiveness of large language models in detecting security vulnerabilities[C]//2025 IEEE Conference on Software Testing, Verification and Validation (ICST). 2025: 103-114. DOI: 10.1109/ICST62969.2025.10988968.  
　　本地 PDF：`2023_LLM_VulnDetection_Effectiveness_2311.16169.pdf`

[26] Ullah S, Han M, Pujar S, et al. LLMs cannot reliably identify and reason about security vulnerabilities (yet?): a comprehensive evaluation, framework, and benchmarks[C]//2024 IEEE Symposium on Security and Privacy (SP). 2024: 862-880. DOI: 10.1109/SP54263.2024.00210.  
　　本地 PDF：`2024_LLMs_CannotReliably_Reason_2312.12575.pdf`

[27] Xu H, Wang S, Li N, et al. Large language models for cyber security: a systematic literature review[J]. ACM Transactions on Software Engineering and Methodology, 2026, 35(11): 1-61. DOI: 10.1145/3769676.  
　　本地 PDF：`2024_LLM4Security_SLR_2405.04760.pdf`

[28] Sheng Z, Chen Z, Gu S, et al. LLMs in software security: a survey of vulnerability detection techniques and insights[J]. ACM Computing Surveys, 2025, 58(5): 1-35. DOI: 10.1145/3769082.  
　　本地 PDF：`2025_LLM_SoftwareSecurity_Survey_2502.07049.pdf`

[29] Kaniewski S, Schmidt F, Enzweiler M, et al. A systematic literature review on detecting software vulnerabilities with large language models[J]. ACM Transactions on Software Engineering and Methodology, 2026. DOI: 10.1145/3815425.  
　　本地 PDF：`2025_SLR_LLM_VulnDetection_2507.22659.pdf`

[30] Basic E, Giaretta A. From vulnerabilities to remediation: a systematic literature review of LLMs in code security[J]. arXiv preprint arXiv:2412.15004, 2024.  
　　本地 PDF：`2025_LLM_CodeSecurity_Review_2412.15004.pdf`

## 还需要你自己补充的
- **中文文献**：学校一般要求一定比例的中文参考文献，可在知网/万方检索：「源代码漏洞检测 深度学习」「代码预训练模型 漏洞」「软件漏洞 静态检测 综述」「大语言模型 漏洞检测」，优先选《软件学报》《计算机研究与发展》《计算机学报》《网络与信息安全学报》上的综述。
- 如果用到具体的 LLM 接口（DeepSeek、通义千问等），引用其官方技术报告或 API 文档。
