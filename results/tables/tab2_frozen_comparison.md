# 表 4-1 实验一：冻结预训练代码编码器 × 池化策略 × 轻量分类头全矩阵对比结果

## （a）自主去重划分（`devign_custom`，Test $n = 2,715$）

| 冻结编码器 | 池化表示 | 下游分类器 | 可训练参数量 | Val F1(%) | Test Acc(%) | Precision(%) | Recall(%) | F1(%) | ROC-AUC(%) | PR-AUC(%) | 端到端吞吐(samples/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CodeBERT | [CLS] | LogisticRegression | 769 | 56.97 | 59.82 | 55.84 | 56.43 | 56.13 | 64.03 | 62.59 | 279.3 |
| CodeBERT | [CLS] | MLP | 199,426 | 61.75 | 49.28 | 46.97 | 87.87 | 61.22 | 58.51 | 55.54 | 279.8 |
| CodeBERT | [CLS] | GatedResMLP | 593,154 | 62.64 | 46.70 | 46.02 | 98.22 | 62.68 | 59.17 | 56.13 | 279.7 |
| CodeBERT | Mean Pooling | LogisticRegression | 769 | 56.49 | 59.45 | 55.11 | 59.26 | 57.11 | 63.57 | 61.47 | 278.5 |
| CodeBERT | Mean Pooling | MLP | 199,426 | 62.55 | 45.49 | 45.51 | 99.52 | 62.46 | 55.82 | 50.70 | 279.8 |
| CodeBERT | Mean Pooling | GatedResMLP | 593,154 | 63.09 | 50.53 | 47.73 | 90.30 | 62.45 | 60.63 | 58.26 | 279.7 |
| CodeBERT | Seq-16 Segments | BiGRU_Attn | 466,083 | 63.06 | 47.22 | 46.20 | 96.20 | 62.42 | 57.14 | 52.20 | 276.4 |
| GraphCodeBERT | [CLS] | LogisticRegression | 769 | 57.11 | 60.07 | 55.70 | 60.47 | 57.98 | 66.08 | 63.95 | 280.3 |
| GraphCodeBERT | [CLS] | MLP | 199,426 | 61.94 | 59.08 | 53.42 | 79.55 | 63.92 | 66.99 | 64.44 | 281.4 |
| GraphCodeBERT | [CLS] | GatedResMLP | 593,154 | 62.49 | 56.43 | 51.31 | 85.37 | 64.10 | 65.56 | 62.73 | 281.4 |
| GraphCodeBERT | Mean Pooling | LogisticRegression | 769 | 58.70 | 59.01 | 54.63 | 59.18 | 56.81 | 63.71 | 60.07 | 281.0 |
| GraphCodeBERT | Mean Pooling | MLP | 199,426 | 64.49 | 57.68 | 52.21 | 83.91 | 64.37 | 67.35 | 63.98 | 281.4 |
| GraphCodeBERT | Mean Pooling | GatedResMLP | 593,154 | 62.61 | 55.54 | 50.72 | 85.04 | 63.55 | 64.48 | 60.80 | 281.4 |
| GraphCodeBERT | Seq-16 Segments | BiGRU_Attn | 466,083 | 64.07 | 59.56 | 53.73 | 80.84 | 64.56 | 68.54 | 65.09 | 278.0 |
| UniXcoder | [CLS] | LogisticRegression | 769 | 58.89 | 62.21 | 58.17 | 60.71 | 59.41 | 66.71 | 62.43 | 313.9 |
| UniXcoder | [CLS] | MLP | 199,426 | 64.15 | 61.47 | 55.56 | 77.20 | 64.61 | 69.92 | 66.77 | 315.3 |
| UniXcoder | [CLS] | GatedResMLP | 593,154 | 65.64 | 59.34 | 53.34 | 85.77 | 65.78 | 69.97 | 66.68 | 315.2 |
| UniXcoder | Mean Pooling | LogisticRegression | 769 | 58.61 | 60.92 | 56.79 | 59.50 | 58.11 | 66.30 | 62.31 | 314.1 |
| UniXcoder | Mean Pooling | MLP | 199,426 | 63.93 | 61.44 | 55.71 | 74.94 | 63.91 | 69.95 | 67.56 | 315.3 |
| UniXcoder | Mean Pooling | GatedResMLP | 593,154 | 65.11 | 62.39 | 56.48 | 76.07 | 64.83 | 70.44 | 67.72 | 315.2 |
| UniXcoder | Seq-16 Segments | BiGRU_Attn | 466,083 | 63.16 | 60.15 | 54.44 | 76.88 | 63.74 | 68.36 | 65.43 | 311.0 |
| UniXcoder | Chunk3 Mean+Max (3×512) | LogisticRegression | 1,537 | 59.45 | 62.03 | 57.92 | 60.87 | 59.36 | 67.15 | 62.93 | 187.5 |
| UniXcoder | Chunk3 Mean+Max (3×512) | MLP | 397,570 | 63.84 | 62.80 | 57.56 | 69.85 | 63.11 | 70.38 | 67.94 | 188.4 |
| UniXcoder | Chunk3 Seq-32 (3×512) | BiGRU_Attn | 466,083 | 62.40 | 57.42 | 52.09 | 81.57 | 63.58 | 64.35 | 60.00 | 184.9 |

## （b）CodeXGLUE 官方划分（`devign_official`，Test $n = 2,732$）

| 冻结编码器 | 池化表示 | 下游分类器 | 可训练参数量 | Val F1(%) | Test Acc(%) | Precision(%) | Recall(%) | F1(%) | ROC-AUC(%) | PR-AUC(%) | 端到端吞吐(samples/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CodeBERT | [CLS] | LogisticRegression | 769 | 55.91 | 59.92 | 56.19 | 57.85 | 57.01 | 63.82 | 62.75 | 278.8 |
| CodeBERT | [CLS] | MLP | 199,426 | 61.06 | 54.14 | 50.05 | 84.38 | 62.83 | 62.42 | 61.06 | 279.8 |
| CodeBERT | [CLS] | GatedResMLP | 593,154 | 60.83 | 54.98 | 50.62 | 81.43 | 62.43 | 62.35 | 60.85 | 279.7 |
| CodeBERT | Mean Pooling | LogisticRegression | 769 | 57.05 | 60.14 | 56.53 | 57.29 | 56.91 | 64.49 | 63.21 | 278.9 |
| CodeBERT | Mean Pooling | MLP | 199,426 | 60.79 | 46.71 | 46.27 | 99.36 | 63.14 | 55.31 | 52.27 | 279.8 |
| CodeBERT | Mean Pooling | GatedResMLP | 593,154 | 61.21 | 50.29 | 47.83 | 90.60 | 62.61 | 60.03 | 58.48 | 279.8 |
| CodeBERT | Seq-16 Segments | BiGRU_Attn | 466,083 | 60.89 | 48.72 | 47.18 | 97.21 | 63.53 | 60.92 | 60.62 | 276.4 |
| GraphCodeBERT | [CLS] | LogisticRegression | 769 | 57.94 | 59.63 | 55.70 | 59.20 | 57.40 | 64.94 | 62.35 | 280.9 |
| GraphCodeBERT | [CLS] | MLP | 199,426 | 64.09 | 57.17 | 51.93 | 91.08 | 66.15 | 68.35 | 65.67 | 281.4 |
| GraphCodeBERT | [CLS] | GatedResMLP | 593,154 | 62.65 | 59.08 | 53.66 | 80.00 | 64.24 | 67.32 | 65.63 | 281.4 |
| GraphCodeBERT | Mean Pooling | LogisticRegression | 769 | 56.70 | 59.77 | 55.79 | 59.84 | 57.75 | 65.06 | 61.83 | 280.5 |
| GraphCodeBERT | Mean Pooling | MLP | 199,426 | 62.92 | 52.38 | 49.03 | 92.59 | 64.11 | 65.18 | 62.45 | 281.4 |
| GraphCodeBERT | Mean Pooling | GatedResMLP | 593,154 | 62.08 | 53.70 | 49.78 | 88.21 | 63.64 | 63.05 | 59.74 | 281.4 |
| GraphCodeBERT | Seq-16 Segments | BiGRU_Attn | 466,083 | 63.65 | 58.78 | 53.18 | 85.98 | 65.71 | 68.29 | 64.18 | 278.0 |
| UniXcoder | [CLS] | LogisticRegression | 769 | 59.32 | 61.27 | 57.46 | 60.48 | 58.93 | 65.74 | 63.22 | 314.1 |
| UniXcoder | [CLS] | MLP | 199,426 | 63.67 | 61.02 | 55.46 | 76.89 | 64.44 | 69.18 | 66.97 | 315.3 |
| UniXcoder | [CLS] | GatedResMLP | 593,154 | 63.79 | 59.22 | 53.80 | 79.52 | 64.18 | 67.49 | 65.29 | 315.2 |
| UniXcoder | Mean Pooling | LogisticRegression | 769 | 58.04 | 60.25 | 56.28 | 60.32 | 58.23 | 65.63 | 63.75 | 314.1 |
| UniXcoder | Mean Pooling | MLP | 199,426 | 62.74 | 61.71 | 56.46 | 72.75 | 63.58 | 69.26 | 67.34 | 315.3 |
| UniXcoder | Mean Pooling | GatedResMLP | 593,154 | 63.49 | 59.11 | 53.77 | 78.41 | 63.79 | 68.30 | 66.81 | 315.2 |
| UniXcoder | Seq-16 Segments | BiGRU_Attn | 466,083 | 63.15 | 60.18 | 55.43 | 67.89 | 61.03 | 67.16 | 65.46 | 311.1 |
| UniXcoder | Chunk3 Mean+Max (3×512) | LogisticRegression | 1,537 | 57.66 | 60.36 | 56.56 | 59.04 | 57.78 | 65.83 | 64.45 | 187.6 |
| UniXcoder | Chunk3 Mean+Max (3×512) | MLP | 397,570 | 62.53 | 61.42 | 56.18 | 72.83 | 63.43 | 69.24 | 67.98 | 188.4 |
| UniXcoder | Chunk3 Seq-32 (3×512) | BiGRU_Attn | 466,083 | 63.33 | 61.27 | 55.59 | 78.01 | 64.92 | 69.85 | 67.85 | 185.4 |
