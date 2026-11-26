# Colab Session: vd-frozen

## Session Created: 2026-11-26 10:32:07
- Endpoint: `gpu-l4-s-ass1b0-1dk3j1fnc3m77`

*File Operation*: `upload` on `/content/processed_bundle.tar.gz`

*File Operation*: `upload` on `/content/frozen_code_bundle.tar.gz`

### Execution (2026-11-26 10:33:26)
```python
import os, tarfile, torch, transformers, pandas, pyarrow, sklearn
with tarfile.open("/content/processed_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")
with tarfile.open("/content/frozen_code_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")
open("/content/src/vuldetect/__init__.py", "a").close()
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
print("Unpacked dirs:", os.listdir("/content/data/processed"))

```

**Output**:
```
/tmp/ipykernel_851/1233637157.py:3: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

**Output**:
```
GPU: NVIDIA L4
VRAM GB: 23.66
Unpacked dirs: ['dataset_stats.json', 'eval_cross', 'devign_official', 'devign_custom']
```

**Output**:
```
/tmp/ipykernel_851/1233637157.py:5: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

*File Operation*: `upload` on `/content/frozen_code_bundle.tar.gz`

*File Operation*: `upload` on `/content/frozen_code_bundle.tar.gz`

*File Operation*: `upload` on `/content/frozen_code_bundle.tar.gz`

*File Operation*: `download` on `/content/frozen_deliverables.tar.gz`


## Full Remote GPU Execution Output (`scripts/02_frozen_experiments.py` on `vd-frozen`)

```text
================================================================================
[Experiment 1] Frozen Pre-trained Code LM + Lightweight Neural Classifiers
Device: NVIDIA L4 (22.03 GB) | AMP: torch.bfloat16
PyTorch: 2.14.1+cu130 | Transformers: 5.22.1
================================================================================
[Data] devign_custom: train=21713 (0.456 pos), valid=2714 (0.456 pos), test=2715 (0.456 pos)
[Data] devign_official: train=21854 (0.458 pos), valid=2732 (0.434 pos), test=2732 (0.459 pos)
[Data] Deduplicated catalog across both splits: 27258 unique C/C++ functions.

--------------------------------------------------------------------------------
[Encoder] Loading frozen codebert (microsoft/codebert-base) ...
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]Loading weights: 100%|██████████| 197/197 [00:00<00:00, 17295.19it/s]
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/codebert-base
Key                 | Status     |  | 
--------------------+------------+--+-
pooler.dense.bias   | UNEXPECTED |  | 
pooler.dense.weight | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
[Encoder] Extracting single-window (max_length=512) cls, mean, seq16 on 27258 functions...
    [extract_single] 6400/27258 functions encoded...
[W1126 11:09:54.168975609 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 266338304 bytes (free: 74579968, total: 23659151360).
    [extract_single] 12800/27258 functions encoded...
    [extract_single] 19200/27258 functions encoded...
    [extract_single] 25600/27258 functions encoded...
    [extract_single] 27258/27258 functions encoded...
[Encoder] codebert extracted in 97.39s (279.9 samples/s | GPU forward 312.4 samples/s)
  [devign_custom] codebert      | cls   | LogisticRegression -> Val F1=0.5697 | Test Acc=0.5982, Prec=0.5584, Rec=0.5643, F1=0.5613, AUC=0.6403
  [devign_custom] codebert      | cls   | MLP                -> Val F1=0.6175 | Test Acc=0.4928, Prec=0.4697, Rec=0.8787, F1=0.6122, AUC=0.5851
  [devign_custom] codebert      | cls   | GatedResMLP        -> Val F1=0.6264 | Test Acc=0.4670, Prec=0.4602, Rec=0.9822, F1=0.6268, AUC=0.5917
  [devign_custom] codebert      | mean  | LogisticRegression -> Val F1=0.5649 | Test Acc=0.5945, Prec=0.5511, Rec=0.5926, F1=0.5711, AUC=0.6357
  [devign_custom] codebert      | mean  | MLP                -> Val F1=0.6255 | Test Acc=0.4549, Prec=0.4551, Rec=0.9951, F1=0.6246, AUC=0.5582
  [devign_custom] codebert      | mean  | GatedResMLP        -> Val F1=0.6309 | Test Acc=0.5053, Prec=0.4773, Rec=0.9030, F1=0.6245, AUC=0.6063
  [devign_custom] codebert      | seq16 | BiGRU_Attn         -> Val F1=0.6306 | Test Acc=0.4722, Prec=0.4620, Rec=0.9620, F1=0.6242, AUC=0.5714
  [devign_official] codebert      | cls   | LogisticRegression -> Val F1=0.5591 | Test Acc=0.5992, Prec=0.5619, Rec=0.5785, F1=0.5701, AUC=0.6382
  [devign_official] codebert      | cls   | MLP                -> Val F1=0.6106 | Test Acc=0.5414, Prec=0.5005, Rec=0.8438, F1=0.6283, AUC=0.6242
  [devign_official] codebert      | cls   | GatedResMLP        -> Val F1=0.6083 | Test Acc=0.5498, Prec=0.5062, Rec=0.8143, F1=0.6243, AUC=0.6235
  [devign_official] codebert      | mean  | LogisticRegression -> Val F1=0.5705 | Test Acc=0.6014, Prec=0.5653, Rec=0.5729, F1=0.5691, AUC=0.6449
  [devign_official] codebert      | mean  | MLP                -> Val F1=0.6079 | Test Acc=0.4671, Prec=0.4627, Rec=0.9936, F1=0.6314, AUC=0.5531
  [devign_official] codebert      | mean  | GatedResMLP        -> Val F1=0.6121 | Test Acc=0.5029, Prec=0.4783, Rec=0.9060, F1=0.6261, AUC=0.6003
  [devign_official] codebert      | seq16 | BiGRU_Attn         -> Val F1=0.6089 | Test Acc=0.4872, Prec=0.4718, Rec=0.9721, F1=0.6353, AUC=0.6092

--------------------------------------------------------------------------------
[Encoder] Loading frozen graphcodebert (microsoft/graphcodebert-base) ...
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]Loading weights: 100%|██████████| 197/197 [00:00<00:00, 17334.02it/s]
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/graphcodebert-base
Key                       | Status     |  | 
--------------------------+------------+--+-
lm_head.layer_norm.weight | UNEXPECTED |  | 
lm_head.layer_norm.bias   | UNEXPECTED |  | 
lm_head.dense.weight      | UNEXPECTED |  | 
lm_head.dense.bias        | UNEXPECTED |  | 
lm_head.bias              | UNEXPECTED |  | 
lm_head.decoder.bias      | UNEXPECTED |  | 
lm_head.decoder.weight    | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
[Encoder] Extracting single-window (max_length=512) cls, mean, seq16 on 27258 functions...
    [extract_single] 6400/27258 functions encoded...
[W1126 11:14:43.119494229 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 266338304 bytes (free: 45219840, total: 23659151360).
    [extract_single] 12800/27258 functions encoded...
    [extract_single] 19200/27258 functions encoded...
    [extract_single] 25600/27258 functions encoded...
    [extract_single] 27258/27258 functions encoded...
[Encoder] graphcodebert extracted in 96.83s (281.5 samples/s | GPU forward 311.9 samples/s)
  [devign_custom] graphcodebert | cls   | LogisticRegression -> Val F1=0.5711 | Test Acc=0.6007, Prec=0.5570, Rec=0.6047, F1=0.5798, AUC=0.6608
  [devign_custom] graphcodebert | cls   | MLP                -> Val F1=0.6194 | Test Acc=0.5908, Prec=0.5342, Rec=0.7955, F1=0.6392, AUC=0.6699
  [devign_custom] graphcodebert | cls   | GatedResMLP        -> Val F1=0.6249 | Test Acc=0.5643, Prec=0.5131, Rec=0.8537, F1=0.6410, AUC=0.6556
  [devign_custom] graphcodebert | mean  | LogisticRegression -> Val F1=0.5870 | Test Acc=0.5901, Prec=0.5463, Rec=0.5918, F1=0.5681, AUC=0.6371
  [devign_custom] graphcodebert | mean  | MLP                -> Val F1=0.6449 | Test Acc=0.5768, Prec=0.5221, Rec=0.8391, F1=0.6437, AUC=0.6735
  [devign_custom] graphcodebert | mean  | GatedResMLP        -> Val F1=0.6261 | Test Acc=0.5554, Prec=0.5072, Rec=0.8504, F1=0.6355, AUC=0.6448
  [devign_custom] graphcodebert | seq16 | BiGRU_Attn         -> Val F1=0.6407 | Test Acc=0.5956, Prec=0.5373, Rec=0.8084, F1=0.6456, AUC=0.6854
  [devign_official] graphcodebert | cls   | LogisticRegression -> Val F1=0.5794 | Test Acc=0.5963, Prec=0.5570, Rec=0.5920, F1=0.5740, AUC=0.6494
  [devign_official] graphcodebert | cls   | MLP                -> Val F1=0.6409 | Test Acc=0.5717, Prec=0.5193, Rec=0.9108, F1=0.6615, AUC=0.6835
  [devign_official] graphcodebert | cls   | GatedResMLP        -> Val F1=0.6265 | Test Acc=0.5908, Prec=0.5366, Rec=0.8000, F1=0.6424, AUC=0.6732
  [devign_official] graphcodebert | mean  | LogisticRegression -> Val F1=0.5670 | Test Acc=0.5977, Prec=0.5579, Rec=0.5984, F1=0.5775, AUC=0.6506
  [devign_official] graphcodebert | mean  | MLP                -> Val F1=0.6292 | Test Acc=0.5238, Prec=0.4903, Rec=0.9259, F1=0.6411, AUC=0.6518
  [devign_official] graphcodebert | mean  | GatedResMLP        -> Val F1=0.6208 | Test Acc=0.5370, Prec=0.4978, Rec=0.8821, F1=0.6364, AUC=0.6305
  [devign_official] graphcodebert | seq16 | BiGRU_Attn         -> Val F1=0.6365 | Test Acc=0.5878, Prec=0.5318, Rec=0.8598, F1=0.6571, AUC=0.6829

--------------------------------------------------------------------------------
[Encoder] Loading frozen unixcoder (microsoft/unixcoder-base) ...
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]Loading weights: 100%|██████████| 197/197 [00:00<00:00, 15080.27it/s]
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
Key                 | Status     |  | 
--------------------+------------+--+-
pooler.dense.bias   | UNEXPECTED |  | 
pooler.dense.weight | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
[Encoder] Extracting single-window (max_length=512) cls, mean, seq16 on 27258 functions...
    [extract_single] 6400/27258 functions encoded...
[W1126 11:18:47.665405327 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 245366784 bytes (free: 101842944, total: 23659151360).
    [extract_single] 12800/27258 functions encoded...
[W1126 11:19:02.558419790 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 396361728 bytes (free: 313655296, total: 23659151360).
    [extract_single] 19200/27258 functions encoded...
    [extract_single] 25600/27258 functions encoded...
    [extract_single] 27258/27258 functions encoded...
[Encoder] unixcoder extracted in 86.42s (315.4 samples/s | GPU forward 346.9 samples/s)
[Encoder] Extracting multi-chunk (3x512, stride=256) representations on unixcoder...
    [extract_chunks] 10240/44409 chunks encoded...
    [extract_chunks] 20480/44409 chunks encoded...
    [extract_chunks] 30720/44409 chunks encoded...
    [extract_chunks] 40960/44409 chunks encoded...
    [extract_chunks] 44409/44409 chunks encoded...
[Encoder] unixcoder chunk3 extracted (44409 chunks, 188.5 funcs/s)
  [devign_custom] unixcoder     | cls   | LogisticRegression -> Val F1=0.5889 | Test Acc=0.6221, Prec=0.5817, Rec=0.6071, F1=0.5941, AUC=0.6671
  [devign_custom] unixcoder     | cls   | MLP                -> Val F1=0.6415 | Test Acc=0.6147, Prec=0.5556, Rec=0.7720, F1=0.6461, AUC=0.6992
  [devign_custom] unixcoder     | cls   | GatedResMLP        -> Val F1=0.6564 | Test Acc=0.5934, Prec=0.5334, Rec=0.8577, F1=0.6578, AUC=0.6997
  [devign_custom] unixcoder     | mean  | LogisticRegression -> Val F1=0.5861 | Test Acc=0.6092, Prec=0.5679, Rec=0.5950, F1=0.5811, AUC=0.6630
  [devign_custom] unixcoder     | mean  | MLP                -> Val F1=0.6393 | Test Acc=0.6144, Prec=0.5571, Rec=0.7494, F1=0.6391, AUC=0.6995
  [devign_custom] unixcoder     | mean  | GatedResMLP        -> Val F1=0.6511 | Test Acc=0.6239, Prec=0.5648, Rec=0.7607, F1=0.6483, AUC=0.7044
  [devign_custom] unixcoder     | seq16 | BiGRU_Attn         -> Val F1=0.6316 | Test Acc=0.6015, Prec=0.5444, Rec=0.7688, F1=0.6374, AUC=0.6836
  [devign_custom] unixcoder     | chunk3_mean_max | LogisticRegression -> Val F1=0.5945 | Test Acc=0.6203, F1=0.5936, AUC=0.6715 (>512 F1=0.6046)
  [devign_custom] unixcoder     | chunk3_mean_max | MLP                -> Val F1=0.6384 | Test Acc=0.6280, F1=0.6311, AUC=0.7038 (>512 F1=0.6026)
  [devign_custom] unixcoder     | chunk3_seq32    | BiGRU_Attn         -> Val F1=0.6240 | Test Acc=0.5742, F1=0.6358, AUC=0.6435 (>512 F1=0.6519)
  [devign_official] unixcoder     | cls   | LogisticRegression -> Val F1=0.5932 | Test Acc=0.6127, Prec=0.5746, Rec=0.6048, F1=0.5893, AUC=0.6574
  [devign_official] unixcoder     | cls   | MLP                -> Val F1=0.6367 | Test Acc=0.6102, Prec=0.5546, Rec=0.7689, F1=0.6444, AUC=0.6918
  [devign_official] unixcoder     | cls   | GatedResMLP        -> Val F1=0.6379 | Test Acc=0.5922, Prec=0.5380, Rec=0.7952, F1=0.6418, AUC=0.6749
  [devign_official] unixcoder     | mean  | LogisticRegression -> Val F1=0.5804 | Test Acc=0.6025, Prec=0.5628, Rec=0.6032, F1=0.5823, AUC=0.6563
  [devign_official] unixcoder     | mean  | MLP                -> Val F1=0.6274 | Test Acc=0.6171, Prec=0.5646, Rec=0.7275, F1=0.6358, AUC=0.6926
  [devign_official] unixcoder     | mean  | GatedResMLP        -> Val F1=0.6349 | Test Acc=0.5911, Prec=0.5377, Rec=0.7841, F1=0.6379, AUC=0.6830
  [devign_official] unixcoder     | seq16 | BiGRU_Attn         -> Val F1=0.6315 | Test Acc=0.6018, Prec=0.5543, Rec=0.6789, F1=0.6103, AUC=0.6716
  [devign_official] unixcoder     | chunk3_mean_max | LogisticRegression -> Val F1=0.5766 | Test Acc=0.6036, F1=0.5778, AUC=0.6583 (>512 F1=0.5836)
  [devign_official] unixcoder     | chunk3_mean_max | MLP                -> Val F1=0.6253 | Test Acc=0.6142, F1=0.6343, AUC=0.6924 (>512 F1=0.6127)
  [devign_official] unixcoder     | chunk3_seq32    | BiGRU_Attn         -> Val F1=0.6333 | Test Acc=0.6127, F1=0.6492, AUC=0.6985 (>512 F1=0.6293)

[Checkpoint] Saved best frozen UniXcoder (cls) + MLP to /content/checkpoints/frozen_best/best_frozen_mlp.pt & /content/checkpoints/frozen_best/config.json

[Cross-Dataset] Evaluating best frozen UniXcoder (cls) + MLP on eval_cross/ ...
    [extract_single] 480/480 functions encoded...
  [Cross] juliet_raw: Acc=0.4688, F1=0.6310, ROC-AUC=0.3960
    [extract_single] 480/480 functions encoded...
  [Cross] juliet_clean: Acc=0.5479, F1=0.6697, ROC-AUC=0.6680
    [extract_single] 870/870 functions encoded...
  [Cross] primevul_paired_test: Acc=0.4977, F1=0.6415, ROC-AUC=0.5074 | P-C=0.0161, P-V=0.8828, P-B=0.0805, P-R=0.0207 (435 pairs)
    [extract_single] 4000/4000 functions encoded...
  [Cross] bigvul_test_imb: Acc=0.1890, Prec=0.0310, Rec=0.8306, F1=0.0597, ROC-AUC=0.5029, PR-AUC=0.0330
    [extract_single] 150/150 functions encoded...
    [extract_single] 150/150 functions encoded...
  [Cross] bigvul_paired_cases (150 CVE patches): prob_before=0.7261 -> prob_after=0.7290 (P-C=0.0333)

[Cross-Dataset] Evaluating frozen UniXcoder (chunk3_mean_max) + MLP on eval_cross/ ...
    [extract_chunks] 481/481 chunks encoded...
  [Cross] juliet_raw: Acc=0.4229, F1=0.5835, ROC-AUC=0.3250
    [extract_chunks] 480/480 chunks encoded...
  [Cross] juliet_clean: Acc=0.6271, F1=0.6413, ROC-AUC=0.6752
    [extract_chunks] 1923/1923 chunks encoded...
  [Cross] primevul_paired_test: Acc=0.5034, F1=0.6442, ROC-AUC=0.5095 | P-C=0.0230, P-V=0.8759, P-B=0.0851, P-R=0.0161 (435 pairs)
    [extract_chunks] 4881/4881 chunks encoded...
  [Cross] bigvul_test_imb: Acc=0.2998, Prec=0.0318, Rec=0.7339, F1=0.0610, ROC-AUC=0.5140, PR-AUC=0.0318
    [extract_chunks] 254/254 chunks encoded...
    [extract_chunks] 263/263 chunks encoded...
  [Cross] bigvul_paired_cases (150 CVE patches): prob_before=0.6854 -> prob_after=0.6897 (P-C=0.0533)

================================================================================
[Done] Experiment 1 artifacts written successfully:
  - /content/results/frozen/frozen_metrics.csv (48 rows)
  - /content/results/frozen/frozen_metrics.json
  - /content/results/frozen/frozen_curves.json (34 training curves)
  - /content/results/frozen/frozen_test_preds.parquet (5447 rows, 34 columns)
================================================================================
```
