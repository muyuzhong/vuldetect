# Colab Session: vd-finetune

## Session Created: 2026-11-26 10:35:55
- Endpoint: `gpu-t4-s-euw4b0-1aqg9skqsh3tz`

*File Operation*: `upload` on `/content/processed_bundle.tar.gz`

*File Operation*: `upload` on `/content/finetune_code_bundle.tar.gz`

### Execution (2026-11-26 10:36:43)
```python
import os, tarfile, torch, transformers, sklearn, pyarrow
with tarfile.open("/content/processed_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")
with tarfile.open("/content/finetune_code_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")
os.makedirs("/content/src/vuldetect", exist_ok=True)
init_p = "/content/src/vuldetect/__init__.py"
if not os.path.exists(init_p):
    open(init_p, "w").close()
print("PyTorch:", torch.__version__, "Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2), "GiB", "BF16:", torch.cuda.is_bf16_supported())
print("Extracted data/processed:", sorted(os.listdir("/content/data/processed")))

```

**Output**:
```
/tmp/ipykernel_591/1882924805.py:3: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

**Output**:
```
/tmp/ipykernel_591/1882924805.py:5: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

**Output**:
```
PyTorch: 2.14.1+cu130 Transformers: 5.22.1
CUDA available: True
```

**Output**:
```
GPU: Tesla T4 14.56 GiB BF16: True
Extracted data/processed: ['dataset_stats.json', 'devign_custom', 'devign_official', 'eval_cross']
```

*File Operation*: `upload` on `/content/finetune_code_bundle.tar.gz`

*File Operation*: `upload` on `/content/finetune_code_bundle.tar.gz`

### Execution (2026-11-26 15:54:52)
```python
import os, signal, subprocess, sys, tarfile

# Ensure any prior orphan python worker from disconnected exec is terminated
subprocess.run(["pkill", "-9", "-f", "03_finetune_and_ablation.py"], check=False)

with tarfile.open("/content/finetune_code_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")

env = os.environ.copy()
env["PYTHONPATH"] = "/content/src:/content"
env["PYTHONUNBUFFERED"] = "1"

proc = subprocess.Popen(
    [sys.executable, "-u", "/content/scripts/03_finetune_and_ablation.py"],
    cwd="/content",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()

rc = proc.wait()
if rc != 0:
    raise SystemExit(f"03_finetune_and_ablation.py exited with non-zero status {rc}")
print("=== REMOTE COLAB PIPELINE SUCCEEDED ===")

```

**Output**:
```
/tmp/ipykernel_1845/71314927.py:7: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

**Output**:
```
GPU: Tesla T4 (SM 7.5, 14.6 GB) | PyTorch 2.14.1+cu130 | AMP dtype: torch.float16 | Seed: 42
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[START] A1_codebert_custom_head512 | backbone=microsoft/codebert-base | split=devign_custom | strategy=head | bs=16x2 | lr=2e-05 | epochs=5
```

**Output**:
```
================================================================================
```

**Output**:
```
[A1_codebert_custom_head512] Pre-tokenized train=21713, valid=2714, test=2715 in 39.1s (test >512 ratio: 0.487)
```

**Output**:
```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 21732.72it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/codebert-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
  [A1_codebert_custom_head512] ep 1/5 opt_step 200/3395 loss=0.6885 lr=1.18e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 1/5 opt_step 400/3395 loss=0.6526 lr=2.00e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 1/5 opt_step 600/3395 loss=0.6396 lr=1.96e-05
```

**Output**:
```
[A1_codebert_custom_head512] Epoch 1/5 (549.4s) | train_loss=0.6596 train_acc=0.5813 | val_loss=0.6210 val_acc=0.6197 val_f1=0.4761 val_auc=0.6555  <-- BEST
```

**Output**:
```
  [A1_codebert_custom_head512] ep 2/5 opt_step 800/3395 loss=0.6148 lr=1.89e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 2/5 opt_step 1000/3395 loss=0.6159 lr=1.78e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 2/5 opt_step 1200/3395 loss=0.5925 lr=1.63e-05
```

**Output**:
```
[A1_codebert_custom_head512] Epoch 2/5 (554.7s) | train_loss=0.6055 train_acc=0.6352 | val_loss=0.5857 val_acc=0.6466 val_f1=0.5491 val_auc=0.7117  <-- BEST
```

**Output**:
```
  [A1_codebert_custom_head512] ep 3/5 opt_step 1400/3395 loss=0.5450 lr=1.46e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 3/5 opt_step 1600/3395 loss=0.5422 lr=1.27e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 3/5 opt_step 1800/3395 loss=0.5473 lr=1.07e-05
```

**Output**:
```
  [A1_codebert_custom_head512] ep 3/5 opt_step 2000/3395 loss=0.5574 lr=8.64e-06
```

**Output**:
```
[A1_codebert_custom_head512] Epoch 3/5 (554.7s) | train_loss=0.5412 train_acc=0.6963 | val_loss=0.6423 val_acc=0.6492 val_f1=0.4420 val_auc=0.7276
```

**Output**:
```
  [A1_codebert_custom_head512] ep 4/5 opt_step 2200/3395 loss=0.4823 lr=6.64e-06
```

**Output**:
```
  [A1_codebert_custom_head512] ep 4/5 opt_step 2400/3395 loss=0.4788 lr=4.79e-06
```

**Output**:
```
  [A1_codebert_custom_head512] ep 4/5 opt_step 2600/3395 loss=0.4833 lr=3.16e-06
```

**Output**:
```
[A1_codebert_custom_head512] Epoch 4/5 (554.6s) | train_loss=0.4730 train_acc=0.7481 | val_loss=0.6051 val_acc=0.6669 val_f1=0.5776 val_auc=0.7416  <-- BEST
```

**Output**:
```
  [A1_codebert_custom_head512] ep 5/5 opt_step 2800/3395 loss=0.4477 lr=1.81e-06
```

**Output**:
```
  [A1_codebert_custom_head512] ep 5/5 opt_step 3000/3395 loss=0.4354 lr=8.13e-07
```

**Output**:
```
  [A1_codebert_custom_head512] ep 5/5 opt_step 3200/3395 loss=0.4425 lr=2.00e-07
```

**Output**:
```
[A1_codebert_custom_head512] Epoch 5/5 (554.5s) | train_loss=0.4322 train_acc=0.7778 | val_loss=0.6297 val_acc=0.6632 val_f1=0.5819 val_auc=0.7425  <-- BEST
```

**Output**:
```
[DONE] A1_codebert_custom_head512 (best_epoch=5, train=2768.8s) | TEST @0.50: Acc=0.6593 Prec=0.6660 Rec=0.5061 F1=0.5751 AUC=0.7290 | TEST @0.30: Acc=0.6420 F1=0.6416
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[START] A2_graphcodebert_custom_head512 | backbone=microsoft/graphcodebert-base | split=devign_custom | strategy=head | bs=16x2 | lr=2e-05 | epochs=5
```

**Output**:
```
================================================================================
```

**Output**:
```
[A2_graphcodebert_custom_head512] Pre-tokenized train=21713, valid=2714, test=2715 in 38.1s (test >512 ratio: 0.487)
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 21067.77it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/graphcodebert-base
```

**Output**:
```
Key                       | Status     |  | 
```

**Output**:
```
--------------------------+------------+--+-
```

**Output**:
```
lm_head.layer_norm.weight | UNEXPECTED |  | 
```

**Output**:
```
lm_head.decoder.weight    | UNEXPECTED |  | 
```

**Output**:
```
lm_head.dense.weight      | UNEXPECTED |  | 
```

**Output**:
```
lm_head.dense.bias        | UNEXPECTED |  | 
```

**Output**:
```
lm_head.decoder.bias      | UNEXPECTED |  | 
```

**Output**:
```
lm_head.bias              | UNEXPECTED |  | 
```

**Output**:
```
lm_head.layer_norm.bias   | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 1/5 opt_step 200/3395 loss=0.6895 lr=1.18e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 1/5 opt_step 400/3395 loss=0.6794 lr=2.00e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 1/5 opt_step 600/3395 loss=0.6600 lr=1.96e-05
```

**Output**:
```
[A2_graphcodebert_custom_head512] Epoch 1/5 (553.7s) | train_loss=0.6776 train_acc=0.5589 | val_loss=0.6592 val_acc=0.5888 val_f1=0.6181 val_auc=0.6427  <-- BEST
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 2/5 opt_step 800/3395 loss=0.6191 lr=1.89e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 2/5 opt_step 1000/3395 loss=0.5993 lr=1.78e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 2/5 opt_step 1200/3395 loss=0.5699 lr=1.63e-05
```

**Output**:
```
[A2_graphcodebert_custom_head512] Epoch 2/5 (554.7s) | train_loss=0.5936 train_acc=0.6571 | val_loss=0.5950 val_acc=0.6618 val_f1=0.5722 val_auc=0.7294
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 3/5 opt_step 1400/3395 loss=0.4998 lr=1.46e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 3/5 opt_step 1600/3395 loss=0.5070 lr=1.27e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 3/5 opt_step 1800/3395 loss=0.5030 lr=1.07e-05
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 3/5 opt_step 2000/3395 loss=0.5165 lr=8.64e-06
```

**Output**:
```
[A2_graphcodebert_custom_head512] Epoch 3/5 (554.7s) | train_loss=0.4980 train_acc=0.7349 | val_loss=0.6235 val_acc=0.6676 val_f1=0.5233 val_auc=0.7404
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 4/5 opt_step 2200/3395 loss=0.4093 lr=6.64e-06
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 4/5 opt_step 2400/3395 loss=0.4401 lr=4.79e-06
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 4/5 opt_step 2600/3395 loss=0.4387 lr=3.16e-06
```

**Output**:
```
[A2_graphcodebert_custom_head512] Epoch 4/5 (554.8s) | train_loss=0.4231 train_acc=0.7862 | val_loss=0.6325 val_acc=0.6691 val_f1=0.6072 val_auc=0.7450
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 5/5 opt_step 2800/3395 loss=0.3821 lr=1.81e-06
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 5/5 opt_step 3000/3395 loss=0.3801 lr=8.13e-07
```

**Output**:
```
  [A2_graphcodebert_custom_head512] ep 5/5 opt_step 3200/3395 loss=0.3926 lr=2.00e-07
```

**Output**:
```
[A2_graphcodebert_custom_head512] Epoch 5/5 (554.8s) | train_loss=0.3763 train_acc=0.8176 | val_loss=0.6763 val_acc=0.6688 val_f1=0.6100 val_auc=0.7450
```

**Output**:
```
[DONE] A2_graphcodebert_custom_head512 (best_epoch=1, train=2773.1s) | TEST @0.50: Acc=0.5897 Prec=0.5370 Rec=0.7219 F1=0.6159 AUC=0.6565 | TEST @0.33: Acc=0.5363 F1=0.6462
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[START] A3_unixcoder_custom_head512 | backbone=microsoft/unixcoder-base | split=devign_custom | strategy=head | bs=16x2 | lr=2e-05 | epochs=5
```

**Output**:
```
================================================================================
```

**Output**:
```
[A3_unixcoder_custom_head512] Pre-tokenized train=21713, valid=2714, test=2715 in 35.8s (test >512 ratio: 0.376)
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 19011.94it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 1/5 opt_step 200/3395 loss=0.6887 lr=1.18e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 1/5 opt_step 400/3395 loss=0.6484 lr=2.00e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 1/5 opt_step 600/3395 loss=0.6191 lr=1.96e-05
```

**Output**:
```
[A3_unixcoder_custom_head512] Epoch 1/5 (553.7s) | train_loss=0.6579 train_acc=0.5805 | val_loss=0.6086 val_acc=0.6268 val_f1=0.6170 val_auc=0.6983  <-- BEST
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 2/5 opt_step 800/3395 loss=0.5702 lr=1.89e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 2/5 opt_step 1000/3395 loss=0.5935 lr=1.78e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 2/5 opt_step 1200/3395 loss=0.5533 lr=1.63e-05
```

**Output**:
```
[A3_unixcoder_custom_head512] Epoch 2/5 (554.7s) | train_loss=0.5710 train_acc=0.6662 | val_loss=0.5830 val_acc=0.6562 val_f1=0.5851 val_auc=0.7351
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 3/5 opt_step 1400/3395 loss=0.5055 lr=1.46e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 3/5 opt_step 1600/3395 loss=0.4871 lr=1.27e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 3/5 opt_step 1800/3395 loss=0.5092 lr=1.07e-05
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 3/5 opt_step 2000/3395 loss=0.5019 lr=8.64e-06
```

**Output**:
```
[A3_unixcoder_custom_head512] Epoch 3/5 (554.6s) | train_loss=0.4919 train_acc=0.7293 | val_loss=0.6371 val_acc=0.6750 val_f1=0.5599 val_auc=0.7470
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 4/5 opt_step 2200/3395 loss=0.4038 lr=6.64e-06
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 4/5 opt_step 2400/3395 loss=0.4214 lr=4.79e-06
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 4/5 opt_step 2600/3395 loss=0.4346 lr=3.16e-06
```

**Output**:
```
[A3_unixcoder_custom_head512] Epoch 4/5 (554.5s) | train_loss=0.4128 train_acc=0.7844 | val_loss=0.6438 val_acc=0.6603 val_f1=0.6424 val_auc=0.7516  <-- BEST
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 5/5 opt_step 2800/3395 loss=0.3710 lr=1.81e-06
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 5/5 opt_step 3000/3395 loss=0.3627 lr=8.13e-07
```

**Output**:
```
  [A3_unixcoder_custom_head512] ep 5/5 opt_step 3200/3395 loss=0.3779 lr=2.00e-07
```

**Output**:
```
[A3_unixcoder_custom_head512] Epoch 5/5 (554.7s) | train_loss=0.3646 train_acc=0.8187 | val_loss=0.6995 val_acc=0.6640 val_f1=0.6290 val_auc=0.7492
```

**Output**:
```
[DONE] A3_unixcoder_custom_head512 (best_epoch=4, train=2772.7s) | TEST @0.50: Acc=0.6630 Prec=0.6282 Rec=0.6378 F1=0.6330 AUC=0.7522 | TEST @0.30: Acc=0.6527 F1=0.6826
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[START] A4_unixcoder_official_head512 | backbone=microsoft/unixcoder-base | split=devign_official | strategy=head | bs=16x2 | lr=2e-05 | epochs=5
```

**Output**:
```
================================================================================
```

**Output**:
```
[A4_unixcoder_official_head512] Pre-tokenized train=21854, valid=2732, test=2732 in 35.9s (test >512 ratio: 0.383)
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 21529.43it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 1/5 opt_step 200/3415 loss=0.6849 lr=1.17e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 1/5 opt_step 400/3415 loss=0.6504 lr=2.00e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 1/5 opt_step 600/3415 loss=0.6178 lr=1.97e-05
```

**Output**:
```
[A4_unixcoder_official_head512] Epoch 1/5 (557.3s) | train_loss=0.6539 train_acc=0.5875 | val_loss=0.5938 val_acc=0.6501 val_f1=0.4641 val_auc=0.7022  <-- BEST
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 2/5 opt_step 800/3415 loss=0.6032 lr=1.89e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 2/5 opt_step 1000/3415 loss=0.5827 lr=1.78e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 2/5 opt_step 1200/3415 loss=0.5594 lr=1.64e-05
```

**Output**:
```
[A4_unixcoder_official_head512] Epoch 2/5 (558.0s) | train_loss=0.5809 train_acc=0.6589 | val_loss=0.5742 val_acc=0.6636 val_f1=0.6030 val_auc=0.7439  <-- BEST
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 3/5 opt_step 1400/3415 loss=0.5304 lr=1.47e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 3/5 opt_step 1600/3415 loss=0.5038 lr=1.28e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 3/5 opt_step 1800/3415 loss=0.5046 lr=1.08e-05
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 3/5 opt_step 2000/3415 loss=0.4833 lr=8.76e-06
```

**Output**:
```
[A4_unixcoder_official_head512] Epoch 3/5 (557.9s) | train_loss=0.4970 train_acc=0.7293 | val_loss=0.5839 val_acc=0.6676 val_f1=0.6374 val_auc=0.7612  <-- BEST
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 4/5 opt_step 2200/3415 loss=0.4047 lr=6.77e-06
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 4/5 opt_step 2400/3415 loss=0.4155 lr=4.91e-06
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 4/5 opt_step 2600/3415 loss=0.4102 lr=3.27e-06
```

**Output**:
```
[A4_unixcoder_official_head512] Epoch 4/5 (557.9s) | train_loss=0.4221 train_acc=0.7795 | val_loss=0.6296 val_acc=0.6826 val_f1=0.6229 val_auc=0.7654  <-- BEST
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 5/5 opt_step 2800/3415 loss=0.3793 lr=1.91e-06
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 5/5 opt_step 3000/3415 loss=0.3470 lr=8.86e-07
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 5/5 opt_step 3200/3415 loss=0.3769 lr=2.40e-07
```

**Output**:
```
  [A4_unixcoder_official_head512] ep 5/5 opt_step 3400/3415 loss=0.3724 lr=1.17e-09
```

**Output**:
```
[A4_unixcoder_official_head512] Epoch 5/5 (558.1s) | train_loss=0.3718 train_acc=0.8109 | val_loss=0.6763 val_acc=0.6805 val_f1=0.6255 val_auc=0.7630
```

**Output**:
```
[DONE] A4_unixcoder_official_head512 (best_epoch=4, train=2790.2s) | TEST @0.50: Acc=0.6768 Prec=0.6615 Rec=0.6072 F1=0.6332 AUC=0.7580 | TEST @0.30: Acc=0.6493 F1=0.6728
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[START] B2_unixcoder_custom_headtail | backbone=microsoft/unixcoder-base | split=devign_custom | strategy=head_tail | bs=16x2 | lr=2e-05 | epochs=5
```

**Output**:
```
================================================================================
```

**Output**:
```
[B2_unixcoder_custom_headtail] Pre-tokenized train=21713, valid=2714, test=2715 in 35.9s (test >512 ratio: 0.376)
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 16125.01it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 1/5 opt_step 200/3395 loss=0.6872 lr=1.18e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 1/5 opt_step 400/3395 loss=0.6270 lr=2.00e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 1/5 opt_step 600/3395 loss=0.5965 lr=1.96e-05
```

**Output**:
```
[B2_unixcoder_custom_headtail] Epoch 1/5 (554.0s) | train_loss=0.6396 train_acc=0.5983 | val_loss=0.5890 val_acc=0.6411 val_f1=0.6222 val_auc=0.7204  <-- BEST
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 2/5 opt_step 800/3395 loss=0.5590 lr=1.89e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 2/5 opt_step 1000/3395 loss=0.5566 lr=1.78e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 2/5 opt_step 1200/3395 loss=0.5442 lr=1.63e-05
```

**Output**:
```
[B2_unixcoder_custom_headtail] Epoch 2/5 (554.5s) | train_loss=0.5494 train_acc=0.6857 | val_loss=0.5600 val_acc=0.6828 val_f1=0.6092 val_auc=0.7533
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 3/5 opt_step 1400/3395 loss=0.4763 lr=1.46e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 3/5 opt_step 1600/3395 loss=0.4632 lr=1.27e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 3/5 opt_step 1800/3395 loss=0.4807 lr=1.07e-05
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 3/5 opt_step 2000/3395 loss=0.4772 lr=8.64e-06
```

**Output**:
```
[B2_unixcoder_custom_headtail] Epoch 3/5 (554.3s) | train_loss=0.4683 train_acc=0.7461 | val_loss=0.6227 val_acc=0.6997 val_f1=0.5831 val_auc=0.7656
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 4/5 opt_step 2200/3395 loss=0.3713 lr=6.64e-06
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 4/5 opt_step 2400/3395 loss=0.3944 lr=4.79e-06
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 4/5 opt_step 2600/3395 loss=0.4089 lr=3.16e-06
```

**Output**:
```
[B2_unixcoder_custom_headtail] Epoch 4/5 (554.4s) | train_loss=0.3879 train_acc=0.8020 | val_loss=0.6252 val_acc=0.6728 val_f1=0.6515 val_auc=0.7716  <-- BEST
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 5/5 opt_step 2800/3395 loss=0.3448 lr=1.81e-06
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 5/5 opt_step 3000/3395 loss=0.3345 lr=8.13e-07
```

**Output**:
```
  [B2_unixcoder_custom_headtail] ep 5/5 opt_step 3200/3395 loss=0.3497 lr=2.00e-07
```

**Output**:
```
[B2_unixcoder_custom_headtail] Epoch 5/5 (554.6s) | train_loss=0.3361 train_acc=0.8341 | val_loss=0.6827 val_acc=0.6713 val_f1=0.6438 val_auc=0.7682
```

**Output**:
```
[DONE] B2_unixcoder_custom_headtail (best_epoch=4, train=2772.3s) | TEST @0.50: Acc=0.6947 Prec=0.6643 Rec=0.6669 F1=0.6656 AUC=0.7726 | TEST @0.30: Acc=0.6508 F1=0.6778
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[START] B3_unixcoder_custom_sliding3x512 | backbone=microsoft/unixcoder-base | split=devign_custom | strategy=sliding_window | bs=8x4 | lr=2e-05 | epochs=5
```

**Output**:
```
================================================================================
```

**Output**:
```
[B3_unixcoder_custom_sliding3x512] Pre-tokenized train=21713, valid=2714, test=2715 in 38.2s (test >512 ratio: 0.376)
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 23428.54it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 1/5 opt_step 200/3395 loss=0.6878 lr=1.18e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 1/5 opt_step 400/3395 loss=0.6423 lr=2.00e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 1/5 opt_step 600/3395 loss=0.6132 lr=1.96e-05
```

**Output**:
```
[B3_unixcoder_custom_sliding3x512] Epoch 1/5 (897.7s) | train_loss=0.6498 train_acc=0.5856 | val_loss=0.5924 val_acc=0.6408 val_f1=0.6211 val_auc=0.7148  <-- BEST
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 2/5 opt_step 800/3395 loss=0.5658 lr=1.89e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 2/5 opt_step 1000/3395 loss=0.5830 lr=1.78e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 2/5 opt_step 1200/3395 loss=0.5530 lr=1.63e-05
```

**Output**:
```
[B3_unixcoder_custom_sliding3x512] Epoch 2/5 (892.5s) | train_loss=0.5662 train_acc=0.6721 | val_loss=0.5683 val_acc=0.6654 val_f1=0.6143 val_auc=0.7464
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 3/5 opt_step 1400/3395 loss=0.4937 lr=1.46e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 3/5 opt_step 1600/3395 loss=0.4786 lr=1.27e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 3/5 opt_step 1800/3395 loss=0.5044 lr=1.07e-05
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 3/5 opt_step 2000/3395 loss=0.4901 lr=8.64e-06
```

**Output**:
```
[B3_unixcoder_custom_sliding3x512] Epoch 3/5 (892.9s) | train_loss=0.4832 train_acc=0.7391 | val_loss=0.6209 val_acc=0.6776 val_f1=0.5459 val_auc=0.7536
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 4/5 opt_step 2200/3395 loss=0.3970 lr=6.64e-06
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 4/5 opt_step 2400/3395 loss=0.4140 lr=4.79e-06
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 4/5 opt_step 2600/3395 loss=0.4326 lr=3.16e-06
```

**Output**:
```
[B3_unixcoder_custom_sliding3x512] Epoch 4/5 (892.8s) | train_loss=0.4045 train_acc=0.7887 | val_loss=0.6334 val_acc=0.6787 val_f1=0.6441 val_auc=0.7631  <-- BEST
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 5/5 opt_step 2800/3395 loss=0.3674 lr=1.81e-06
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 5/5 opt_step 3000/3395 loss=0.3470 lr=8.13e-07
```

**Output**:
```
  [B3_unixcoder_custom_sliding3x512] ep 5/5 opt_step 3200/3395 loss=0.3639 lr=2.00e-07
```

**Output**:
```
[B3_unixcoder_custom_sliding3x512] Epoch 5/5 (893.6s) | train_loss=0.3509 train_acc=0.8255 | val_loss=0.7012 val_acc=0.6772 val_f1=0.6341 val_auc=0.7605
```

**Output**:
```
[DONE] B3_unixcoder_custom_sliding3x512 (best_epoch=4, train=4470.1s) | TEST @0.50: Acc=0.6858 Prec=0.6635 Rec=0.6297 F1=0.6462 AUC=0.7638 | TEST @0.31: Acc=0.6567 F1=0.6753
```

**Output**:
```

```

**Output**:
```
[BEST DETECTOR] Selected B2_unixcoder_custom_headtail (val_f1=0.6515, test_f1=0.6656, test_acc=0.6947)
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 12102.03it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[SMOKE CHECK] Loaded best_detector: prob_vul=0.4156, top_line={'rank': 1, 'line_no': 1, 'code': 'void vuln(char *s) {', 'score': 0.497908, 'raw_score': 0.141226}
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[SUITE C] Loading best detector from checkpoints/best_detector
```

**Output**:
```
================================================================================
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 21233.98it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[Suite C - Juliet] n=480 | raw F1=0.6667 Acc=0.5000 | clean F1=0.6667 Acc=0.5000
```

**Output**:
```
[Suite C - PrimeVul Paired] samples=870 pairs=435 | F1=0.6667 Acc=0.5000 AUC=0.4981 | P-C=0.0000 P-V=1.0000 P-B=0.0000 P-R=0.0000
```

**Output**:
```
[Suite C - BigVul Imbalanced] n=4000 pos_ratio=0.0310 | Prec=0.0361 Rec=0.5565 F1=0.0677 AUC=0.5541 PR-AUC=0.0440
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 19762.69it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[Suite C - BigVul CVE Patches] pairs=150 | mean_before=0.4795 mean_after=0.5201 mean_drop=-0.0407 prob_decreased=0.327 P-C=0.027
```

**Output**:
```

```

**Output**:
```
[ALL SUITES COMPLETE] Saved all outputs to: results/finetune and checkpoints/best_detector
```

**Output**:
```
=== REMOTE COLAB PIPELINE SUCCEEDED ===
```

### Execution (2026-11-26 15:55:43)
```python
import json, pandas as pd, numpy as np
print("=== ablation_longcode.csv ===")
ab = pd.read_csv("/content/results/finetune/ablation_longcode.csv")
print(ab[["strategy_label", "subset", "n_samples", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))

print("\n=== cross_predictions summary ===")
cp = pd.read_parquet("/content/results/finetune/cross_predictions.parquet")
for ds, grp in cp.groupby("dataset"):
    print(ds, "n=", len(grp), "min=", grp["prob_vul"].min(), "mean=", grp["prob_vul"].mean(), "max=", grp["prob_vul"].max(), "pos_pred_rate=", (grp["prob_vul"]>=0.5).mean())

with open("/content/results/finetune/cross_dataset_metrics.json") as f:
    cm = json.load(f)
print("\nJuliet raw:", cm["juliet"]["raw_func"])
print("Juliet clean:", cm["juliet"]["anonymized_func_clean"])
print("PrimeVul:", {k: v for k, v in cm["primevul_paired"].items() if k != "pairwise"}, cm["primevul_paired"]["pairwise"])

```

**Output**:
```
=== ablation_longcode.csv ===
                    strategy_label       subset  n_samples  accuracy  precision   recall       f1  roc_auc
                          Head-512      overall       2715  0.662983   0.628185 0.637833 0.632972 0.752176
                          Head-512 <=512_tokens       1694  0.716647   0.676389 0.663488 0.669876 0.807277
                          Head-512  >512_tokens       1021  0.573947   0.563433 0.600398 0.581328 0.629804
               Head+Tail (256+256)      overall       2715  0.694659   0.664251 0.666936 0.665591 0.772600
               Head+Tail (256+256) <=512_tokens       1694  0.733766   0.689933 0.700272 0.695064 0.810571
               Head+Tail (256+256)  >512_tokens       1021  0.629775   0.625755 0.618290 0.622000 0.689308
Sliding-Window (3x512, stride=256)      overall       2715  0.685820   0.663543 0.629749 0.646205 0.763779
Sliding-Window (3x512, stride=256) <=512_tokens       1694  0.739079   0.710983 0.670300 0.690042 0.810785
Sliding-Window (3x512, stride=256)  >512_tokens       1021  0.597453   0.595436 0.570577 0.582741 0.657180

=== cross_predictions summary ===
bigvul_cve_after n= 150 min= 0.0073 mean= 0.52012756 max= 0.999873 pos_pred_rate= 0.5733333333333334
bigvul_cve_before n= 150 min= 0.003308 mean= 0.47945886000000004 max= 0.985038 pos_pred_rate= 0.5466666666666666
bigvul_imbalanced n= 4000 min= 0.001223179162479937 mean= 0.48269058730683173 max= 0.9999384880065918 pos_pred_rate= 0.47825
juliet_clean n= 480 min= 0.9997791647911072 mean= 0.999917409196496 max= 0.9999525547027588 pos_pred_rate= 1.0
juliet_raw n= 480 min= 0.9998316764831543 mean= 0.9999258371690909 max= 0.9999464750289917 pos_pred_rate= 1.0
primevul_paired n= 870 min= 0.6101341247558594 mean= 0.9977895808630977 max= 0.9999556541442871 pos_pred_rate= 1.0

Juliet raw: {'n_samples': 480, 'pos_ratio': 0.5, 'threshold': 0.5, 'accuracy': 0.5, 'precision': 0.5, 'recall': 1.0, 'f1': 0.666667, 'roc_auc': 0.486519, 'pr_auc': 0.481576, 'tp': 240, 'fp': 240, 'tn': 0, 'fn': 0}
Juliet clean: {'n_samples': 480, 'pos_ratio': 0.5, 'threshold': 0.5, 'accuracy': 0.5, 'precision': 0.5, 'recall': 1.0, 'f1': 0.666667, 'roc_auc': 0.331589, 'pr_auc': 0.388836, 'tp': 240, 'fp': 240, 'tn': 0, 'fn': 0}
PrimeVul: {'n_samples': 870, 'pos_ratio': 0.5, 'threshold': 0.5, 'accuracy': 0.5, 'precision': 0.5, 'recall': 1.0, 'f1': 0.666667, 'roc_auc': 0.498121, 'pr_auc': 0.501569, 'tp': 435, 'fp': 435, 'tn': 0, 'fn': 0, 'vd_s': 0.997701, 'vd_s_threshold': 0.999956} {'n_pairs': 435, 'P-C': 0.0, 'P-V': 1.0, 'P-B': 0.0, 'P-R': 0.0, 'P-C_count': 0, 'P-V_count': 435, 'P-B_count': 0, 'P-R_count': 0, 'mean_prob_vul_before': 0.998287, 'mean_prob_vul_after': 0.997292, 'mean_prob_drop': 0.000995, 'prob_decreased_ratio': 0.328736}
```

### Execution (2026-11-26 15:58:00)
```python
import re, pandas as pd, numpy as np, torch
from vuldetect.inference import VulnerabilityDetector
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

det = VulnerabilityDetector("/content/checkpoints/best_detector", device="cuda")

vul_c = "void copy_input(const char *user_str) {\n    char buf[16];\n    strcpy(buf, user_str);\n}\n"
ben_c = "int safe_add(int a, int b) {\n    if (a > 1000 || b > 1000) return -1;\n    return a + b;\n}\n"

def to_devign_fmt(s: str) -> str:
    lines = [ln for ln in s.splitlines()]
    return "\n\n".join(lines) + "\n"

print("RAW vul_c:", det.predict(vul_c)["prob_vul"], "| DEVIGN-FMT vul_c:", det.predict(to_devign_fmt(vul_c))["prob_vul"])
print("RAW ben_c:", det.predict(ben_c)["prob_vul"], "| DEVIGN-FMT ben_c:", det.predict(to_devign_fmt(ben_c))["prob_vul"])

jdf = pd.read_parquet("/content/data/processed/eval_cross/juliet_samples.parquet")
probs_j = [det.predict(to_devign_fmt(c))["prob_vul"] for c in jdf["func_clean"]]
yj = jdf["target"].to_numpy()
pj = np.array(probs_j)
print("Juliet clean (Devign-fmt): min=", pj.min(), "mean=", pj.mean(), "max=", pj.max(),
      "Acc=", accuracy_score(yj, pj>=0.5), "F1=", f1_score(yj, pj>=0.5), "AUC=", roc_auc_score(yj, pj))

pdf = pd.read_parquet("/content/data/processed/eval_cross/primevul_paired_test.parquet")
probs_p = [det.predict(to_devign_fmt(c))["prob_vul"] for c in pdf["func"]]
yp = pdf["target"].to_numpy()
pp = np.array(probs_p)
print("PrimeVul (Devign-fmt): min=", pp.min(), "mean=", pp.mean(), "max=", pp.max(),
      "Acc=", accuracy_score(yp, pp>=0.5), "F1=", f1_score(yp, pp>=0.5), "AUC=", roc_auc_score(yp, pp))

```

### Execution (2026-11-26 15:59:32)
```python
import sys; sys.path.insert(0, "/content/src")
import pandas as pd, numpy as np
from vuldetect.inference import VulnerabilityDetector
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

det = VulnerabilityDetector("/content/checkpoints/best_detector", device="cuda")

vul_c = "void copy_input(const char *user_str)\n{\n    char buf[16];\n    strcpy(buf, user_str);\n}\n"
ben_c = "int safe_add(int a, int b)\n{\n    if (a > 1000 || b > 1000)\n        return -1;\n    return a + b;\n}\n"

def to_devign_fmt(s: str) -> str:
    lines = [ln for ln in s.splitlines() if ln.strip() != ""]
    return "\n\n".join(lines) + "\n"

print("RAW vul_c:", det.predict(vul_c)["prob_vul"], "| DEVIGN-FMT vul_c:", det.predict(to_devign_fmt(vul_c))["prob_vul"])
print("RAW ben_c:", det.predict(ben_c)["prob_vul"], "| DEVIGN-FMT ben_c:", det.predict(to_devign_fmt(ben_c))["prob_vul"])

jdf = pd.read_parquet("/content/data/processed/eval_cross/juliet_samples.parquet")
yj = jdf["target"].to_numpy()
for col in ["func", "func_clean"]:
    pj = np.array([det.predict(to_devign_fmt(c))["prob_vul"] for c in jdf[col]])
    print(f"Juliet {col} (Devign-fmt): min={pj.min():.4f} mean={pj.mean():.4f} max={pj.max():.4f} Acc={accuracy_score(yj, pj>=0.5):.4f} F1={f1_score(yj, pj>=0.5):.4f} AUC={roc_auc_score(yj, pj):.4f}")

pdf = pd.read_parquet("/content/data/processed/eval_cross/primevul_paired_test.parquet")
yp = pdf["target"].to_numpy()
pp = np.array([det.predict(to_devign_fmt(c))["prob_vul"] for c in pdf["func"]])
print(f"PrimeVul (Devign-fmt): min={pp.min():.4f} mean={pp.mean():.4f} max={pp.max():.4f} Acc={accuracy_score(yp, pp>=0.5):.4f} F1={f1_score(yp, pp>=0.5):.4f} AUC={roc_auc_score(yp, pp):.4f}")

```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
  warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")
```

**Output**:
```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
Key                 | Status     |  | 
--------------------+------------+--+-
pooler.dense.weight | UNEXPECTED |  | 
pooler.dense.bias   | UNEXPECTED |  | 

Notes:
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
RAW vul_c: 0.547646 | DEVIGN-FMT vul_c: 0.522825
RAW ben_c: 0.989044 | DEVIGN-FMT ben_c: 0.991307
```

**Output**:
```
Juliet func (Devign-fmt): min=0.0965 mean=0.7903 max=0.9941 Acc=0.4708 F1=0.6220 AUC=0.6385
```

**Output**:
```
Juliet func_clean (Devign-fmt): min=0.0817 mean=0.7758 max=0.9977 Acc=0.4667 F1=0.6098 AUC=0.5073
```

**Output**:
```
PrimeVul (Devign-fmt): min=0.0031 mean=0.5300 max=0.9999 Acc=0.5000 F1=0.5328 AUC=0.4982
```

*File Operation*: `upload` on `/content/finetune_code_bundle.tar.gz`

### Execution (2026-11-26 16:05:43)
```python
import os, subprocess, sys, tarfile

with tarfile.open("/content/finetune_code_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")

runner_code = """
import json, shutil, tarfile
from pathlib import Path
import torch

import sys
sys.path.insert(0, "/content/src")
sys.path.insert(0, "/content/scripts")
import importlib.util

# Keep backup of unadapted formatting-artifact cross metrics for thesis analysis
orig_cm_path = Path("/content/results/finetune/cross_dataset_metrics.json")
unadapted_backup = None
if orig_cm_path.exists():
    with open(orig_cm_path, "r", encoding="utf-8") as f:
        old_cm = json.load(f)
    unadapted_backup = {
        "note": "Raw unadapted single-newline cross-dataset evaluation demonstrating Devign double-newline scraping shortcut (100% of benign Devign samples have \\\\n\\\\n vs 94.4% of vulnerable samples).",
        "juliet_raw_unadapted": old_cm.get("juliet", {}).get("raw_func"),
        "juliet_clean_unadapted": old_cm.get("juliet", {}).get("anonymized_func_clean"),
        "primevul_paired_unadapted": old_cm.get("primevul_paired"),
    }

spec = importlib.util.spec_from_file_location("ft_runner", "/content/scripts/03_finetune_and_ablation.py")
ft_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft_mod)

device = torch.device("cuda")
amp_dtype = torch.float16
cross_metrics, cross_preds_df = ft_mod.evaluate_suite_c_cross_datasets(
    best_ckpt_dir=Path("/content/checkpoints/best_detector"),
    eval_cross_dir=Path("/content/data/processed/eval_cross"),
    device=device,
    amp_dtype=amp_dtype,
)
if unadapted_backup is not None:
    cross_metrics["formatting_artifact_ablation"] = unadapted_backup

with open("/content/results/finetune/cross_dataset_metrics.json", "w", encoding="utf-8") as f:
    json.dump(cross_metrics, f, indent=2, ensure_ascii=False)
cross_preds_df.to_parquet("/content/results/finetune/cross_predictions.parquet", index=False)

with tarfile.open("/content/deliverables.tar.gz", "w:gz") as tf:
    tf.add("/content/results/finetune", arcname="results/finetune")
    tf.add("/content/checkpoints/best_detector", arcname="checkpoints/best_detector")

print("Deliverables archive size MB:", round(Path("/content/deliverables.tar.gz").stat().st_size / (1024*1024), 2))
"""

proc = subprocess.Popen(
    [sys.executable, "-u", "-c", runner_code],
    cwd="/content",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(f"Suite C refresh failed with {rc}")

```

**Output**:
```
/tmp/ipykernel_1845/1684106826.py:4: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[SUITE C] Loading best detector from /content/checkpoints/best_detector
```

**Output**:
```
================================================================================
```

**Output**:
```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 22295.08it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[Suite C - Juliet] n=480 | raw F1=0.6667 Acc=0.5000 | clean F1=0.6667 Acc=0.5000
```

**Output**:
```
[Suite C - PrimeVul Paired] samples=870 pairs=435 | F1=0.6656 Acc=0.4989 AUC=0.4989 | P-C=0.0000 P-V=0.9977 P-B=0.0000 P-R=0.0023
```

**Output**:
```
[Suite C - BigVul Imbalanced] n=4000 pos_ratio=0.0310 | Prec=0.0369 Rec=0.5000 F1=0.0687 AUC=0.5524 PR-AUC=0.0362
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 21215.99it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[Suite C - BigVul CVE Patches] pairs=150 | mean_before=0.4351 mean_after=0.4786 mean_drop=-0.0435 prob_decreased=0.333 P-C=0.027
```

**Output**:
```
Deliverables archive size MB: 221.59
```

*File Operation*: `upload` on `/content/finetune_code_bundle.tar.gz`

### Execution (2026-11-26 16:18:26)
```python
import glob, os, subprocess, sys, tarfile

with tarfile.open("/content/finetune_code_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content")

runner_code = """
import glob, json, os, tarfile
from pathlib import Path
import torch

import sys
sys.path.insert(0, "/content/src")
sys.path.insert(0, "/content/scripts")
import importlib.util

orig_cm_path = Path("/content/results/finetune/cross_dataset_metrics.json")
unadapted_backup = None
if orig_cm_path.exists():
    with open(orig_cm_path, "r", encoding="utf-8") as f:
        old_cm = json.load(f)
    unadapted_backup = old_cm.get("formatting_artifact_ablation") or {
        "note": "Raw unadapted single-newline cross-dataset evaluation demonstrating Devign double-newline scraping shortcut.",
        "juliet_raw_unadapted": old_cm.get("juliet", {}).get("raw_func"),
        "juliet_clean_unadapted": old_cm.get("juliet", {}).get("anonymized_func_clean"),
        "primevul_paired_unadapted": old_cm.get("primevul_paired"),
    }

spec = importlib.util.spec_from_file_location("ft_runner", "/content/scripts/03_finetune_and_ablation.py")
ft_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft_mod)

device = torch.device("cuda")
amp_dtype = torch.float16
cross_metrics, cross_preds_df = ft_mod.evaluate_suite_c_cross_datasets(
    best_ckpt_dir=Path("/content/checkpoints/best_detector"),
    eval_cross_dir=Path("/content/data/processed/eval_cross"),
    device=device,
    amp_dtype=amp_dtype,
)
if unadapted_backup is not None:
    cross_metrics["formatting_artifact_ablation"] = unadapted_backup

with open("/content/results/finetune/cross_dataset_metrics.json", "w", encoding="utf-8") as f:
    json.dump(cross_metrics, f, indent=2, ensure_ascii=False)
cross_preds_df.to_parquet("/content/results/finetune/cross_predictions.parquet", index=False)

for old_p in glob.glob("/content/deliv_part_*"):
    os.remove(old_p)

archive_path = Path("/content/deliverables.tar.gz")
with tarfile.open(archive_path, "w:gz") as tf:
    tf.add("/content/results/finetune", arcname="results/finetune")
    tf.add("/content/checkpoints/best_detector", arcname="checkpoints/best_detector")

chunk_bytes = 25 * 1024 * 1024
data = archive_path.read_bytes()
n_parts = (len(data) + chunk_bytes - 1) // chunk_bytes
for idx in range(n_parts):
    part_path = Path(f"/content/deliv_part_{idx:02d}")
    part_path.write_bytes(data[idx * chunk_bytes : (idx + 1) * chunk_bytes])
print(f"SPLIT_PARTS={n_parts} TOTAL_MB={len(data)/(1024*1024):.2f}")
"""

proc = subprocess.Popen(
    [sys.executable, "-u", "-c", runner_code],
    cwd="/content",
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(f"Suite C refresh failed with {rc}")

```

**Output**:
```
/tmp/ipykernel_1845/3227707354.py:4: DeprecationWarning: Python 3.14 will, by default, filter extracted tar archives and reject files or modify their metadata. Use the filter argument to control this behavior.
  tf.extractall("/content")
```

**Output**:
```

```

**Output**:
```
================================================================================
```

**Output**:
```
[SUITE C] Loading best detector from /content/checkpoints/best_detector
```

**Output**:
```
================================================================================
```

**Output**:
```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 20894.10it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[Suite C - Juliet] n=480 | raw F1=0.6220 Acc=0.4708 | clean F1=0.6076 Acc=0.4646
```

**Output**:
```
[Suite C - PrimeVul Paired] samples=870 pairs=435 | F1=0.5328 Acc=0.5000 AUC=0.4982 | P-C=0.0230 P-V=0.5471 P-B=0.4069 P-R=0.0230
```

**Output**:
```
[Suite C - BigVul Imbalanced] n=4000 pos_ratio=0.0310 | Prec=0.0372 Rec=0.5242 F1=0.0694 AUC=0.5566 PR-AUC=0.0378
```

**Output**:
```

```

**Output**:
```
Loading weights:   0%|          | 0/197 [00:00<?, ?it/s]
```

**Output**:
```
Loading weights: 100%|██████████| 197/197 [00:00<00:00, 22431.87it/s]
```

**Output**:
```
[transformers] [1mRobertaModel LOAD REPORT[0m from: microsoft/unixcoder-base
```

**Output**:
```
Key                 | Status     |  | 
```

**Output**:
```
--------------------+------------+--+-
```

**Output**:
```
pooler.dense.bias   | UNEXPECTED |  | 
```

**Output**:
```
pooler.dense.weight | UNEXPECTED |  | 
```

**Output**:
```

```

**Output**:
```
Notes:
```

**Output**:
```
- UNEXPECTED:	can be ignored when loading from different task/architecture; not ok if you expect identical arch.
```

**Output**:
```
[Suite C - BigVul CVE Patches] pairs=150 | mean_before=0.4494 mean_after=0.4922 mean_drop=-0.0428 prob_decreased=0.380 P-C=0.040
```

**Output**:
```
SPLIT_PARTS=9 TOTAL_MB=221.59
```

*File Operation*: `download` on `/content/deliv_part_00`

*File Operation*: `download` on `/content/deliv_part_01`

*File Operation*: `download` on `/content/deliv_part_02`

*File Operation*: `download` on `/content/deliv_part_03`

*File Operation*: `download` on `/content/deliv_part_04`

*File Operation*: `download` on `/content/deliv_part_05`

*File Operation*: `download` on `/content/deliv_part_06`

*File Operation*: `download` on `/content/deliv_part_07`

*File Operation*: `download` on `/content/deliv_part_08`

