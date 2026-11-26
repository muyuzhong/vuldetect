#!/usr/bin/env python3
"""01_prepare_data.py: Build cleaned Devign dual splits, cross-dataset evaluation sets,
CPU tokenizer length statistics, and the Colab upload bundle (`processed_bundle.tar.gz`).

Run with:
    uv run python scripts/01_prepare_data.py
"""

from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vuldetect.data import (  # noqa: E402
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    compute_tokenizer_and_code_stats,
    prepare_bigvul_sets,
    prepare_devign_splits,
    prepare_juliet_samples,
    prepare_primevul_paired,
)


def build_tar_bundle(processed_dir: Path, bundle_path: Path) -> int:
    """Create processed_bundle.tar.gz containing devign_custom/, devign_official/, eval_cross/, and dataset_stats.json."""
    include_items = [
        "devign_custom",
        "devign_official",
        "eval_cross",
        "dataset_stats.json",
    ]
    tmp_path = bundle_path.with_suffix(".tmp.tar.gz")
    if tmp_path.exists():
        tmp_path.unlink()

    with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tar:
        for rel_name in include_items:
            target = processed_dir / rel_name
            if not target.exists():
                raise FileNotFoundError(f"Missing required artifact for bundle: {target}")
            tar.add(target, arcname=f"data/processed/{rel_name}")

    tmp_path.replace(bundle_path)
    return bundle_path.stat().st_size


def verify_all_outputs(processed_dir: Path) -> dict[str, dict[str, object]]:
    """Verify Parquet schemas, row counts, non-null constraints, and strict zero norm_hash overlap."""
    expected_files = [
        "devign_official/train.parquet",
        "devign_official/valid.parquet",
        "devign_official/test.parquet",
        "devign_custom/train.parquet",
        "devign_custom/valid.parquet",
        "devign_custom/test.parquet",
        "eval_cross/primevul_paired_test.parquet",
        "eval_cross/juliet_samples.parquet",
        "eval_cross/bigvul_test_imb.parquet",
        "eval_cross/bigvul_paired_cases.parquet",
    ]

    summary: dict[str, dict[str, object]] = {}
    custom_hashes: dict[str, set[str]] = {}

    for rel in expected_files:
        fpath = processed_dir / rel
        assert fpath.exists(), f"Missing output parquet: {fpath}"
        df = pd.read_parquet(fpath)
        assert len(df) > 0, f"Empty output parquet: {fpath}"
        assert int(df.isna().sum().sum()) == 0, f"Unexpected NaN/null values in {fpath}"

        summary[rel] = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
            "size_bytes": int(fpath.stat().st_size),
        }
        if "target" in df.columns:
            summary[rel]["target_counts"] = {
                str(k): int(v) for k, v in df["target"].value_counts().sort_index().to_dict().items()
            }

        if rel.startswith("devign_custom/"):
            split = Path(rel).stem
            hset = set(df["norm_hash"])
            assert len(hset) == len(df), f"Duplicate norm_hash inside {rel}"
            custom_hashes[split] = hset

    assert len(custom_hashes["train"] & custom_hashes["valid"]) == 0, "Train/valid hash leakage!"
    assert len(custom_hashes["train"] & custom_hashes["test"]) == 0, "Train/test hash leakage!"
    assert len(custom_hashes["valid"] & custom_hashes["test"]) == 0, "Valid/test hash leakage!"
    return summary


def main() -> None:
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Preparing Devign official & custom (8:1:1 zero-leakage) splits...")
    devign_info = prepare_devign_splits(
        raw_devign_dir=RAW_DIR / "devign",
        out_official_dir=PROCESSED_DIR / "devign_official",
        out_custom_dir=PROCESSED_DIR / "devign_custom",
        seed=42,
    )
    print(f"      Cleaned Devign: {devign_info['cleaning_summary']['clean_deduplicated_rows']} unique functions")

    print("[2/5] Preparing cross-dataset evaluation & case sets (PrimeVul, Juliet, Big-Vul)...")
    primevul_info = prepare_primevul_paired(
        raw_jsonl_path=RAW_DIR / "primevul" / "primevul_test_paired.jsonl",
        out_parquet_path=PROCESSED_DIR / "eval_cross" / "primevul_paired_test.parquet",
    )
    juliet_info = prepare_juliet_samples(
        raw_juliet_dir=RAW_DIR / "juliet",
        out_parquet_path=PROCESSED_DIR / "eval_cross" / "juliet_samples.parquet",
        per_cwe_pairs=30,
        seed=42,
    )
    bigvul_info = prepare_bigvul_sets(
        raw_bigvul_dir=RAW_DIR / "bigvul",
        out_imb_path=PROCESSED_DIR / "eval_cross" / "bigvul_test_imb.parquet",
        out_paired_path=PROCESSED_DIR / "eval_cross" / "bigvul_paired_cases.parquet",
        imb_size=4000,
        paired_size=150,
        seed=42,
    )
    print(
        f"      PrimeVul={primevul_info['rows']} rows ({primevul_info['pairs']} pairs), "
        f"Juliet={juliet_info['rows']} rows, "
        f"BigVul imb={bigvul_info['bigvul_test_imb']['rows']} rows, "
        f"BigVul paired={bigvul_info['bigvul_paired_cases']['rows']} cases"
    )

    print("[3/5] Computing CPU tokenizer & length distributions (CodeBERT, GraphCodeBERT, UniXcoder)...")
    dev_custom_dfs = [
        pd.read_parquet(PROCESSED_DIR / "devign_custom" / f"{s}.parquet")
        for s in ("train", "valid", "test")
    ]
    dev_custom_all = pd.concat(dev_custom_dfs, ignore_index=True)
    pv_df = pd.read_parquet(PROCESSED_DIR / "eval_cross" / "primevul_paired_test.parquet")
    bv_imb_df = pd.read_parquet(PROCESSED_DIR / "eval_cross" / "bigvul_test_imb.parquet")
    jul_df = pd.read_parquet(PROCESSED_DIR / "eval_cross" / "juliet_samples.parquet")

    length_distributions = compute_tokenizer_and_code_stats(
        datasets_for_stats={
            "devign_custom": dev_custom_all["func"].tolist(),
            "devign_custom_train": dev_custom_dfs[0]["func"].tolist(),
            "devign_custom_valid": dev_custom_dfs[1]["func"].tolist(),
            "devign_custom_test": dev_custom_dfs[2]["func"].tolist(),
            "bigvul_test_imb": bv_imb_df["func"].tolist(),
            "primevul_paired_test": pv_df["func"].tolist(),
            "juliet_samples_raw": jul_df["func"].tolist(),
            "juliet_samples_clean": jul_df["func_clean"].tolist(),
        },
        models_dir=MODELS_DIR,
        seed=42,
    )

    print("[4/5] Verifying Parquet schemas & saving dataset_stats.json...")
    file_manifest = verify_all_outputs(PROCESSED_DIR)
    stats_payload = {
        "seed": 42,
        "devign": devign_info,
        "eval_cross": {
            "primevul_paired_test": primevul_info,
            "juliet_samples": juliet_info,
            "bigvul": bigvul_info,
        },
        "length_distributions": length_distributions,
        "files": file_manifest,
    }
    stats_path = PROCESSED_DIR / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[5/5] Creating Colab upload archive processed_bundle.tar.gz...")
    bundle_path = PROCESSED_DIR / "processed_bundle.tar.gz"
    bundle_bytes = build_tar_bundle(PROCESSED_DIR, bundle_path)
    elapsed = time.time() - t0
    print(
        f"Done in {elapsed:.1f}s! Bundle: {bundle_path} "
        f"({bundle_bytes / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
