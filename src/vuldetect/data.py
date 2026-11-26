"""Data cleaning, deduplication, splitting, cross-dataset sampling, and tokenizer statistics.

Owned exclusively by data-prep. Uses CPU-only processing with deterministic seeds.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Broken ASCII control chars excluding \t (\x09) and \n (\x0a); \r is normalized separately.
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

# Lexer regex matching C/C++ string literals, char literals, block comments, and line comments.
_C_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r"|/\*[\s\S]*?\*/"
    r"|//[^\n]*"
)

# Identifier leakage pattern for Juliet anonymization.
_JULIET_LEAK_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_JULIET_LEAK_SUBSTR_RE = re.compile(r"(?:cwe_?\d+|bad|good|g2b|b2g)", re.IGNORECASE)
_JULIET_STRING_LEAK_RE = re.compile(r"(?:cwe_?\d+|bad|good|g2b|b2g|flaw|fix|benign)", re.IGNORECASE)
_JULIET_EXTERNAL_HELPER_CALL_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:helper|sink|source)[A-Za-z0-9_]*\s*\(",
    re.IGNORECASE,
)

# 8 representative C/C++ vulnerability CWEs present in NIST Juliet C/C++ 1.3.
JULIET_REPRESENTATIVE_CWES: list[tuple[str, str]] = [
    ("CWE-121", "CWE121_Stack_Based_Buffer_Overflow"),
    ("CWE-122", "CWE122_Heap_Based_Buffer_Overflow"),
    ("CWE-190", "CWE190_Integer_Overflow"),
    ("CWE-415", "CWE415_Double_Free"),
    ("CWE-416", "CWE416_Use_After_Free"),
    ("CWE-476", "CWE476_NULL_Pointer_Dereference"),
    ("CWE-78", "CWE78_OS_Command_Injection"),
    ("CWE-134", "CWE134_Uncontrolled_Format_String"),
]

# Single-function Juliet flow variants (01..18) contain both source and sink in one function.
_JULIET_SINGLE_FN_FILE_RE = re.compile(r"_(?:0[1-9]|1[0-8])\.(?:c|cpp)$")


def clean_code_preserve_lines(code: Any) -> str:
    """Clean C/C++ source code while preserving original line breaks for line-level attribution."""
    if code is None:
        return ""
    text = str(code)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL_CHARS_RE.sub("", text)
    return text


def normalize_whitespace_strip(code: str) -> str:
    """Strip all whitespace characters to produce canonical code text for exact/near-dup hashing."""
    return _WHITESPACE_RE.sub("", code)


def compute_norm_hash(code: str) -> str:
    """Compute SHA-256 hex digest of whitespace-stripped code."""
    norm = normalize_whitespace_strip(code)
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()


def is_empty_code(code: str) -> bool:
    """Return True if the function has zero non-whitespace characters."""
    return len(normalize_whitespace_strip(code)) == 0


def strip_c_comments(code: str, sanitize_string_leaks: bool = False) -> str:
    """Remove C/C++ /* ... */ and // ... comments without corrupting string or char literals."""

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("/*") or tok.startswith("//"):
            return ""
        if sanitize_string_leaks and tok.startswith('"'):
            inner = tok[1:-1]
            if _JULIET_STRING_LEAK_RE.search(inner):
                inner = _JULIET_STRING_LEAK_RE.sub("sample_val", inner)
                return f'"{inner}"'
        return tok

    stripped = _C_COMMENT_OR_STRING_RE.sub(_repl, code)
    # Remove lines that became whitespace-only due to comment removal while preserving structure
    out_lines: list[str] = []
    blank_run = 0
    for line in stripped.split("\n"):
        rline = line.rstrip()
        if rline.strip() == "":
            blank_run += 1
            if blank_run <= 1 and out_lines:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(rline)
    while out_lines and out_lines[-1] == "":
        out_lines.pop()
    return "\n".join(out_lines)


def anonymize_juliet_function(code: str) -> str:
    """Strip comments and neutralize leaked identifiers (bad/good/G2B/B2G/CWE*) in Juliet code."""
    no_comments = strip_c_comments(code, sanitize_string_leaks=True)
    # Normalize leading 'static ' on the outer function definition so bad() vs static goodG2B()
    # cannot be distinguished by the storage-class keyword on line 1.
    no_comments = re.sub(r"^\s*static\s+", "", no_comments, count=1)

    # Identify the outer function signature name (identifier immediately preceding the first '(')
    first_paren = no_comments.find("(")
    outer_fn_name: str | None = None
    if first_paren != -1:
        prefix = no_comments[:first_paren]
        ident_matches = list(_JULIET_LEAK_IDENT_RE.finditer(prefix))
        if ident_matches:
            outer_fn_name = ident_matches[-1].group(0)

    rename_map: dict[str, str] = {}
    if outer_fn_name:
        rename_map[outer_fn_name] = "target_fn"

    helper_counter = 0

    def _replace_ident_outside_strings(segment: str) -> str:
        nonlocal helper_counter

        def _ident_repl(m: re.Match[str]) -> str:
            nonlocal helper_counter
            ident = m.group(0)
            if ident in rename_map:
                return rename_map[ident]
            if _JULIET_LEAK_SUBSTR_RE.search(ident):
                helper_counter += 1
                replacement = f"helper_fn_{helper_counter}"
                rename_map[ident] = replacement
                return replacement
            return ident

        return _JULIET_LEAK_IDENT_RE.sub(_ident_repl, segment)

    # Apply identifier replacement only outside string/character literals
    pieces: list[str] = []
    last_end = 0
    for m in _C_COMMENT_OR_STRING_RE.finditer(no_comments):
        pieces.append(_replace_ident_outside_strings(no_comments[last_end : m.start()]))
        pieces.append(m.group(0))
        last_end = m.end()
    pieces.append(_replace_ident_outside_strings(no_comments[last_end:]))
    return "".join(pieces).strip()


def _extract_functions_from_c_block(block: str) -> list[tuple[str, str]]:
    """Extract top-level brace-balanced C/C++ function definitions from an #ifndef block.

    Returns list of (func_name, full_func_source).
    """
    results: list[tuple[str, str]] = []
    # Scan keeping track of brace depth while ignoring comments/strings and preprocessor lines
    n = len(block)
    i = 0
    # Mask comments & strings with spaces (preserving newlines) for accurate brace/header scanning
    masked_chars = list(block)
    for m in _C_COMMENT_OR_STRING_RE.finditer(block):
        for pos in range(m.start(), m.end()):
            if masked_chars[pos] != "\n":
                masked_chars[pos] = " "
    masked = "".join(masked_chars)

    # Also blank out preprocessor directives (#ifdef, #endif, #define, etc.) in masked view
    for m in re.finditer(r"(?m)^\s*#[^\n]*", masked):
        for pos in range(m.start(), m.end()):
            masked_chars[pos] = " "
    masked = "".join(masked_chars)

    # Find top-level '{' and trace backwards for signature and forwards for matching '}'
    depth = 0
    last_top_end = 0
    while i < n:
        ch = masked[i]
        if ch == "{":
            if depth == 0:
                open_brace = i
                # Find signature start after last_top_end (skip leading whitespace/semicolons)
                header_region = masked[last_top_end:open_brace]
                # Take after any stray ';'
                semi_pos = header_region.rfind(";")
                sig_offset = last_top_end + (semi_pos + 1 if semi_pos != -1 else 0)
                # Advance sig_offset to first non-whitespace in original block (keep aligned with masked)
                while sig_offset < open_brace and masked[sig_offset].isspace():
                    sig_offset += 1
                sig_text = masked[sig_offset:open_brace]
                # Must look like a function signature with '(' and ')'
                paren_open = sig_text.find("(")
                paren_close = sig_text.rfind(")")
                fn_name = ""
                if paren_open != -1 and paren_close != -1 and paren_open < paren_close:
                    idents = list(_JULIET_LEAK_IDENT_RE.finditer(sig_text[:paren_open]))
                    if idents:
                        fn_name = idents[-1].group(0)
                depth = 1
                j = open_brace + 1
                while j < n and depth > 0:
                    if masked[j] == "{":
                        depth += 1
                    elif masked[j] == "}":
                        depth -= 1
                    j += 1
                if depth == 0 and fn_name and fn_name not in {"if", "for", "while", "switch", "namespace"}:
                    # Map sig_offset back cleanly on original block (avoiding leading comments before sig)
                    raw_func = block[sig_offset:j].strip()
                    results.append((fn_name, raw_func))
                last_top_end = j
                i = j
                continue
            else:
                depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
        i += 1
    return results


def parse_juliet_single_file(file_path: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Extract (bad_funcs, good_impl_funcs) from a single-file Juliet C/C++ testcase."""
    text = clean_code_preserve_lines(file_path.read_text(encoding="utf-8", errors="replace"))

    bad_funcs: list[tuple[str, str]] = []
    good_funcs: list[tuple[str, str]] = []

    for m in re.finditer(r"#ifndef\s+OMITBAD\b([\s\S]*?)#endif", text):
        for fn_name, fn_src in _extract_functions_from_c_block(m.group(1)):
            low = fn_name.lower()
            if (
                "bad" in low
                and "sink" not in low
                and "source" not in low
                and "helper" not in low
                and not _JULIET_EXTERNAL_HELPER_CALL_RE.search(fn_src)
            ):
                bad_funcs.append((fn_name, fn_src))

    for m in re.finditer(r"#ifndef\s+OMITGOOD\b([\s\S]*?)#endif", text):
        for fn_name, fn_src in _extract_functions_from_c_block(m.group(1)):
            low = fn_name.lower()
            # Keep actual goodG2B / goodB2G / good1 / good2 implementations (declared static),
            # skipping the 4-line dispatcher function (`void ..._good()` or `void good()`).
            is_good_impl = bool(
                re.search(r"good(?:g2b\d*|b2g\d*|\d+)$", low)
                and fn_src.lstrip().startswith("static ")
            )
            if (
                is_good_impl
                and "sink" not in low
                and "source" not in low
                and "helper" not in low
                and not _JULIET_EXTERNAL_HELPER_CALL_RE.search(fn_src)
            ):
                good_funcs.append((fn_name, fn_src))

    return bad_funcs, good_funcs


def prepare_devign_splits(
    raw_devign_dir: Path = RAW_DIR / "devign",
    out_official_dir: Path = PROCESSED_DIR / "devign_official",
    out_custom_dir: Path = PROCESSED_DIR / "devign_custom",
    seed: int = 42,
) -> dict[str, Any]:
    """Clean Devign and produce both official CodeXGLUE splits and deduplicated 8:1:1 custom splits."""
    out_official_dir.mkdir(parents=True, exist_ok=True)
    out_custom_dir.mkdir(parents=True, exist_ok=True)

    file_map = {
        "train": raw_devign_dir / "train-00000-of-00001.parquet",
        "valid": raw_devign_dir / "validation-00000-of-00001.parquet",
        "test": raw_devign_dir / "test-00000-of-00001.parquet",
    }

    official_dfs: dict[str, pd.DataFrame] = {}
    raw_stats: dict[str, Any] = {}

    for split_name, pq_path in file_map.items():
        df = pd.read_parquet(pq_path)
        raw_nul_count = int(df["func"].apply(lambda s: "\x00" in str(s)).sum())
        df = pd.DataFrame(
            {
                "id": df["id"].astype("int64"),
                "func": df["func"].map(clean_code_preserve_lines),
                "target": df["target"].astype("int64"),
                "project": df["project"].astype(str),
                "commit_id": df["commit_id"].astype(str),
            }
        )
        df["norm_hash"] = df["func"].map(compute_norm_hash)
        out_path = out_official_dir / f"{split_name}.parquet"
        df.to_parquet(out_path, index=False)
        official_dfs[split_name] = df

        within_dup_rows = int(df["norm_hash"].duplicated(keep="first").sum())
        within_dup_groups = int(df["norm_hash"][df["norm_hash"].duplicated(keep=False)].nunique())
        grp_lbl = df.groupby("norm_hash")["target"].nunique()
        within_conflict_groups = int((grp_lbl > 1).sum())
        raw_stats[split_name] = {
            "rows": int(len(df)),
            "vul_count": int(df["target"].sum()),
            "benign_count": int((df["target"] == 0).sum()),
            "vul_ratio": round(float(df["target"].mean()), 6),
            "nul_char_rows": raw_nul_count,
            "empty_rows": int(df["func"].map(is_empty_code).sum()),
            "unique_norm_hashes": int(df["norm_hash"].nunique()),
            "within_split_extra_dup_rows": within_dup_rows,
            "within_split_dup_hash_groups": within_dup_groups,
            "within_split_conflict_hash_groups": within_conflict_groups,
        }

    # Cross-split overlap diagnostics on official CodeXGLUE split
    h_train = set(official_dfs["train"]["norm_hash"])
    h_valid = set(official_dfs["valid"]["norm_hash"])
    h_test = set(official_dfs["test"]["norm_hash"])
    cross_overlap = {
        "train_valid_shared_hashes": int(len(h_train & h_valid)),
        "train_test_shared_hashes": int(len(h_train & h_test)),
        "valid_test_shared_hashes": int(len(h_valid & h_test)),
        "any_cross_split_shared_hashes": int(len((h_train & h_valid) | (h_train & h_test) | (h_valid & h_test))),
    }

    # Merge all 3 splits in deterministic order (train -> valid -> test) for custom deduplicated split
    merged = pd.concat(
        [official_dfs["train"], official_dfs["valid"], official_dfs["test"]],
        ignore_index=True,
    )
    total_merged = len(merged)

    empty_mask = merged["func"].map(is_empty_code)
    dropped_empty = int(empty_mask.sum())
    merged = merged[~empty_mask].reset_index(drop=True)

    # Identify conflicting labels on identical whitespace-normalized code
    label_nunique = merged.groupby("norm_hash")["target"].nunique()
    conflict_hashes = set(label_nunique[label_nunique > 1].index)
    conflict_mask = merged["norm_hash"].isin(conflict_hashes)
    dropped_conflict_rows = int(conflict_mask.sum())
    dropped_conflict_groups = int(len(conflict_hashes))

    non_conflict = merged[~conflict_mask].reset_index(drop=True)
    before_same_label_dedup = len(non_conflict)
    dedup_df = non_conflict.drop_duplicates(subset=["norm_hash"], keep="first").reset_index(drop=True)
    dropped_same_label_dups = int(before_same_label_dedup - len(dedup_df))

    # Deterministic sort by original id before stratified 8:1:1 split
    dedup_df = dedup_df.sort_values("id", kind="mergesort").reset_index(drop=True)

    train_df, holdout_df = train_test_split(
        dedup_df,
        test_size=0.2,
        random_state=seed,
        stratify=dedup_df["target"],
    )
    valid_df, test_df = train_test_split(
        holdout_df,
        test_size=0.5,
        random_state=seed,
        stratify=holdout_df["target"],
    )

    custom_dfs = {
        "train": train_df.reset_index(drop=True),
        "valid": valid_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }

    # Strict zero-leakage assertions
    ch_train = set(custom_dfs["train"]["norm_hash"])
    ch_valid = set(custom_dfs["valid"]["norm_hash"])
    ch_test = set(custom_dfs["test"]["norm_hash"])
    assert len(ch_train) == len(custom_dfs["train"]), "Duplicate norm_hash inside custom train!"
    assert len(ch_valid) == len(custom_dfs["valid"]), "Duplicate norm_hash inside custom valid!"
    assert len(ch_test) == len(custom_dfs["test"]), "Duplicate norm_hash inside custom test!"
    assert len(ch_train & ch_valid) == 0, "Hash leakage between custom train and valid!"
    assert len(ch_train & ch_test) == 0, "Hash leakage between custom train and test!"
    assert len(ch_valid & ch_test) == 0, "Hash leakage between custom valid and test!"

    custom_split_stats: dict[str, Any] = {}
    for split_name, sdf in custom_dfs.items():
        sdf.to_parquet(out_custom_dir / f"{split_name}.parquet", index=False)
        custom_split_stats[split_name] = {
            "rows": int(len(sdf)),
            "vul_count": int(sdf["target"].sum()),
            "benign_count": int((sdf["target"] == 0).sum()),
            "vul_ratio": round(float(sdf["target"].mean()), 6),
            "projects": {k: int(v) for k, v in sdf["project"].value_counts().to_dict().items()},
        }

    return {
        "official_splits": raw_stats,
        "official_cross_split_overlap": cross_overlap,
        "cleaning_summary": {
            "raw_total_rows": int(total_merged),
            "raw_unique_norm_hashes": int(merged["norm_hash"].nunique()),
            "dropped_empty_rows": dropped_empty,
            "conflicting_hash_groups_dropped": dropped_conflict_groups,
            "conflicting_rows_dropped": dropped_conflict_rows,
            "same_label_duplicate_rows_dropped": dropped_same_label_dups,
            "clean_deduplicated_rows": int(len(dedup_df)),
            "clean_vul_count": int(dedup_df["target"].sum()),
            "clean_benign_count": int((dedup_df["target"] == 0).sum()),
            "clean_vul_ratio": round(float(dedup_df["target"].mean()), 6),
            "clean_projects": {k: int(v) for k, v in dedup_df["project"].value_counts().to_dict().items()},
            "split_seed": seed,
            "zero_norm_hash_overlap_verified": True,
        },
        "custom_splits": custom_split_stats,
    }


def prepare_primevul_paired(
    raw_jsonl_path: Path = RAW_DIR / "primevul" / "primevul_test_paired.jsonl",
    out_parquet_path: Path = PROCESSED_DIR / "eval_cross" / "primevul_paired_test.parquet",
) -> dict[str, Any]:
    """Parse PrimeVul paired test JSONL line-by-line (avoiding int128 overflow) into Parquet."""
    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with raw_jsonl_path.open("r", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cwe_raw = obj.get("cwe")
            if isinstance(cwe_raw, list):
                cwe_str = ";".join(str(x) for x in cwe_raw if x)
            elif cwe_raw is None:
                cwe_str = ""
            else:
                cwe_str = str(cwe_raw)

            func_clean = clean_code_preserve_lines(obj["func"])
            records.append(
                {
                    "pair_id": int(line_idx // 2),
                    "idx": int(obj["idx"]),
                    "project": str(obj.get("project") or ""),
                    "commit_id": str(obj.get("commit_id") or ""),
                    "target": int(obj["target"]),
                    "func": func_clean,
                    "cwe": cwe_str,
                    "cve": str(obj.get("cve") or ""),
                    "cve_desc": str(obj.get("cve_desc") or ""),
                    "norm_hash": compute_norm_hash(func_clean),
                }
            )

    df = pd.DataFrame(records)
    assert len(df) % 2 == 0, "PrimeVul paired test must contain an even number of rows!"
    pair_targets = df.groupby("pair_id")["target"].apply(set)
    assert all(s == {0, 1} for s in pair_targets), "Every PrimeVul pair_id must have one target=1 and one target=0!"

    df.to_parquet(out_parquet_path, index=False)
    return {
        "rows": int(len(df)),
        "pairs": int(df["pair_id"].nunique()),
        "vul_count": int((df["target"] == 1).sum()),
        "benign_count": int((df["target"] == 0).sum()),
        "unique_projects": int(df["project"].nunique()),
        "unique_cwes": int(df["cwe"].nunique()),
        "top_cwes": {k: int(v) for k, v in df["cwe"].value_counts().head(10).to_dict().items()},
    }


def prepare_juliet_samples(
    raw_juliet_dir: Path = RAW_DIR / "juliet",
    out_parquet_path: Path = PROCESSED_DIR / "eval_cross" / "juliet_samples.parquet",
    per_cwe_pairs: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample 480 balanced C/C++ functions (240 bad + 240 good G2B/B2G) across 8 CWEs with anonymization."""
    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    rows: list[dict[str, Any]] = []
    pair_id = 0
    row_id = 0
    per_cwe_counts: dict[str, dict[str, int]] = {}

    for cwe_code, cwe_dirname in JULIET_REPRESENTATIVE_CWES:
        cwe_root = raw_juliet_dir / "C" / "testcases" / cwe_dirname
        all_files = sorted(
            Path(p)
            for p in glob.glob(str(cwe_root / "**" / "*.*"), recursive=True)
            if _JULIET_SINGLE_FN_FILE_RE.search(p)
        )

        # Group by testcase stem without flow-variant number (_01.._18) so we diversify across distinct sub-patterns first
        candidates_by_stem: dict[str, list[Path]] = {}
        for fp in all_files:
            stem = re.sub(r"_(?:0[1-9]|1[0-8])$", "", fp.stem)
            candidates_by_stem.setdefault(stem, []).append(fp)

        stems = sorted(candidates_by_stem.keys())
        rng.shuffle(stems)
        for st in stems:
            rng.shuffle(candidates_by_stem[st])

        # Round-robin across stems so every CWE gets maximum semantic diversity across sinks/types/flows
        ordered_files: list[Path] = []
        round_idx = 0
        while True:
            added = False
            for st in stems:
                flist = candidates_by_stem[st]
                if round_idx < len(flist):
                    ordered_files.append(flist[round_idx])
                    added = True
            if not added:
                break
            round_idx += 1

        seen_clean_hashes: set[str] = set()
        selected_for_cwe = 0
        cwe_label_desc = cwe_dirname.split("_", 1)[1] if "_" in cwe_dirname else cwe_dirname

        for fp in ordered_files:
            if selected_for_cwe >= per_cwe_pairs:
                break
            bad_list, good_list = parse_juliet_single_file(fp)
            if not bad_list or not good_list:
                continue

            bad_name, bad_func = bad_list[0]
            bad_clean = anonymize_juliet_function(bad_func)
            bad_hash = compute_norm_hash(bad_clean)
            if is_empty_code(bad_clean) or bad_hash in seen_clean_hashes:
                continue

            # Prefer alternating B2G and G2B when both exist so both safe-sink and safe-source fixes are tested
            prefer_b2g = (selected_for_cwe % 2 == 1)
            sorted_goods = sorted(
                good_list,
                key=lambda item: (
                    0 if ("b2g" in item[0].lower()) == prefer_b2g else 1,
                    item[0],
                ),
            )

            chosen_good: tuple[str, str, str, str] | None = None
            for g_name, g_func in sorted_goods:
                g_clean = anonymize_juliet_function(g_func)
                g_hash = compute_norm_hash(g_clean)
                if not is_empty_code(g_clean) and g_hash != bad_hash and g_hash not in seen_clean_hashes:
                    chosen_good = (g_name, g_func, g_clean, g_hash)
                    break

            if chosen_good is None:
                continue

            g_name, g_func, g_clean, g_hash = chosen_good
            # Verify zero identifier leakage in both anonymized functions
            assert not _JULIET_LEAK_SUBSTR_RE.search(bad_clean), f"Leakage in bad_clean: {fp}"
            assert not _JULIET_LEAK_SUBSTR_RE.search(g_clean), f"Leakage in good_clean: {fp}"

            seen_clean_hashes.add(bad_hash)
            seen_clean_hashes.add(g_hash)
            rel_path = fp.relative_to(raw_juliet_dir).as_posix()

            g_kind = "goodB2G" if "b2g" in g_name.lower() else ("goodG2B" if "g2b" in g_name.lower() else "good")

            rows.append(
                {
                    "id": row_id,
                    "pair_id": pair_id,
                    "cwe": cwe_code,
                    "cwe_name": cwe_label_desc,
                    "variant_kind": "bad",
                    "target": 1,
                    "func": bad_func,
                    "func_clean": bad_clean,
                    "file_path": rel_path,
                    "norm_hash": bad_hash,
                }
            )
            row_id += 1
            rows.append(
                {
                    "id": row_id,
                    "pair_id": pair_id,
                    "cwe": cwe_code,
                    "cwe_name": cwe_label_desc,
                    "variant_kind": g_kind,
                    "target": 0,
                    "func": g_func,
                    "func_clean": g_clean,
                    "file_path": rel_path,
                    "norm_hash": g_hash,
                }
            )
            row_id += 1
            pair_id += 1
            selected_for_cwe += 1

        assert selected_for_cwe == per_cwe_pairs, (
            f"Expected {per_cwe_pairs} pairs for {cwe_code}, got {selected_for_cwe}"
        )
        per_cwe_counts[cwe_code] = {"bad": selected_for_cwe, "good": selected_for_cwe, "total": selected_for_cwe * 2}

    df = pd.DataFrame(rows)
    df["id"] = df["id"].astype("int64")
    df["pair_id"] = df["pair_id"].astype("int64")
    df["target"] = df["target"].astype("int64")
    df.to_parquet(out_parquet_path, index=False)

    return {
        "rows": int(len(df)),
        "vul_count": int((df["target"] == 1).sum()),
        "benign_count": int((df["target"] == 0).sum()),
        "cwe_count": int(df["cwe"].nunique()),
        "per_cwe": per_cwe_counts,
        "variant_kinds": {k: int(v) for k, v in df["variant_kind"].value_counts().to_dict().items()},
        "zero_identifier_leakage_verified": True,
    }


def prepare_bigvul_sets(
    raw_bigvul_dir: Path = RAW_DIR / "bigvul",
    out_imb_path: Path = PROCESSED_DIR / "eval_cross" / "bigvul_test_imb.parquet",
    out_paired_path: Path = PROCESSED_DIR / "eval_cross" / "bigvul_paired_cases.parquet",
    imb_size: int = 4000,
    paired_size: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract Big-Vul 4,000-row realistic imbalanced test subset and 150 CVE paired patch cases."""
    out_imb_path.parent.mkdir(parents=True, exist_ok=True)
    out_paired_path.parent.mkdir(parents=True, exist_ok=True)

    test_files = sorted(glob.glob(str(raw_bigvul_dir / "test-*.parquet")))
    raw_df = pd.concat([pd.read_parquet(f) for f in test_files], ignore_index=True)

    # 1. Stratified 4,000-sample subset preserving Big-Vul's realistic ~3.1% positive rate
    valid_imb = raw_df[raw_df["func_before"].notna()].copy()
    valid_imb["func"] = valid_imb["func_before"].map(clean_code_preserve_lines)
    valid_imb = valid_imb[~valid_imb["func"].map(is_empty_code)].reset_index(drop=True)
    valid_imb["target"] = valid_imb["vul"].astype("int64")

    imb_sample, _ = train_test_split(
        valid_imb,
        train_size=imb_size,
        random_state=seed,
        stratify=valid_imb["target"],
    )
    imb_sample = imb_sample.reset_index(drop=True)
    imb_out = pd.DataFrame(
        {
            "id": np.arange(len(imb_sample), dtype="int64"),
            "func": imb_sample["func"],
            "target": imb_sample["target"].astype("int64"),
            "vul": imb_sample["target"].astype("int64"),
            "project": imb_sample["project"].fillna("").astype(str),
            "commit_id": imb_sample["commit_id"].fillna("").astype(str),
            "cwe": imb_sample["CWE ID"].fillna("").astype(str).str.strip(),
            "cve": imb_sample["CVE ID"].fillna("").astype(str).str.strip(),
            "lang": imb_sample["lang"].fillna("").astype(str),
            "norm_hash": imb_sample["func"].map(compute_norm_hash),
        }
    )
    imb_out.to_parquet(out_imb_path, index=False)

    # 2. ~150 vulnerable paired rows with non-empty func_before, func_after, CWE ID, CVE ID, commit_message
    cand = raw_df[raw_df["vul"] == 1].copy()
    for col in ["func_before", "func_after", "CWE ID", "CVE ID", "commit_message"]:
        cand = cand[cand[col].notna() & (cand[col].astype(str).str.strip() != "")]

    cand["func_before"] = cand["func_before"].map(clean_code_preserve_lines)
    cand["func_after"] = cand["func_after"].map(clean_code_preserve_lines)
    cand = cand[(~cand["func_before"].map(is_empty_code)) & (~cand["func_after"].map(is_empty_code))]
    cand["norm_hash_before"] = cand["func_before"].map(compute_norm_hash)
    cand["norm_hash_after"] = cand["func_after"].map(compute_norm_hash)
    # Require that the security patch actually modified code tokens (not just comments/whitespace)
    cand = cand[cand["norm_hash_before"] != cand["norm_hash_after"]]
    cand = cand.drop_duplicates(subset=["norm_hash_before", "norm_hash_after"], keep="first").reset_index(drop=True)

    # Stratified-like proportional sampling across CWE IDs with deterministic seed=42
    cand["cwe_clean"] = cand["CWE ID"].astype(str).str.strip()
    cand = cand.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    # Prioritize valid CWE-* identifiers while preserving realistic CWE diversity
    has_cwe_prefix = cand["cwe_clean"].str.startswith("CWE-")
    prioritized = pd.concat([cand[has_cwe_prefix], cand[~has_cwe_prefix]], ignore_index=True)
    paired_sel = prioritized.iloc[:paired_size].reset_index(drop=True)

    paired_out = pd.DataFrame(
        {
            "case_id": np.arange(len(paired_sel), dtype="int64"),
            "project": paired_sel["project"].fillna("").astype(str),
            "commit_id": paired_sel["commit_id"].fillna("").astype(str),
            "target": np.ones(len(paired_sel), dtype="int64"),
            "func_before": paired_sel["func_before"],
            "func_after": paired_sel["func_after"],
            "cwe": paired_sel["cwe_clean"],
            "cve": paired_sel["CVE ID"].astype(str).str.strip(),
            "CWE ID": paired_sel["cwe_clean"],
            "CVE ID": paired_sel["CVE ID"].astype(str).str.strip(),
            "commit_message": paired_sel["commit_message"].astype(str).str.strip(),
            "codeLink": paired_sel["codeLink"].fillna("").astype(str),
            "lang": paired_sel["lang"].fillna("").astype(str),
            "norm_hash_before": paired_sel["norm_hash_before"],
            "norm_hash_after": paired_sel["norm_hash_after"],
        }
    )
    paired_out.to_parquet(out_paired_path, index=False)

    return {
        "raw_test_rows": int(len(raw_df)),
        "raw_test_vul_ratio": round(float(raw_df["vul"].mean()), 6),
        "bigvul_test_imb": {
            "rows": int(len(imb_out)),
            "vul_count": int(imb_out["target"].sum()),
            "benign_count": int((imb_out["target"] == 0).sum()),
            "vul_ratio": round(float(imb_out["target"].mean()), 6),
        },
        "bigvul_paired_cases": {
            "eligible_vul_paired_rows": int(len(cand)),
            "rows": int(len(paired_out)),
            "unique_projects": int(paired_out["project"].nunique()),
            "unique_cwes": int(paired_out["cwe"].nunique()),
            "top_cwes": {k: int(v) for k, v in paired_out["cwe"].value_counts().head(10).to_dict().items()},
        },
    }


def _summarize_lengths(
    lengths: np.ndarray,
    max_sample_save: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute distribution percentiles, >512 ratio, histograms, and sampled array for plotting."""
    arr = np.asarray(lengths, dtype=np.int64)
    n = len(arr)
    bucket_edges = [0, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 4096, 100000]
    bucket_counts, _ = np.histogram(arr, bins=bucket_edges)

    fine_edges = list(range(0, 2049, 32)) + [100000]
    fine_counts, _ = np.histogram(arr, bins=fine_edges)

    if n <= max_sample_save:
        sampled = arr.tolist()
    else:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_sample_save, replace=False))
        sampled = arr[idx].tolist()

    return {
        "count": int(n),
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "min": int(np.min(arr)),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "median": round(float(np.percentile(arr, 50)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(np.max(arr)),
        "gt_512_count": int(np.sum(arr > 512)),
        "gt_512_ratio": round(float(np.mean(arr > 512)), 6),
        "gt_1024_count": int(np.sum(arr > 1024)),
        "gt_1024_ratio": round(float(np.mean(arr > 1024)), 6),
        "histogram_buckets": {
            "bin_edges": bucket_edges,
            "counts": [int(x) for x in bucket_counts],
        },
        "histogram_fine_32": {
            "bin_edges": fine_edges,
            "counts": [int(x) for x in fine_counts],
        },
        "sampled_lengths": sampled,
    }


def _batch_token_lengths(tokenizer: Any, texts: list[str], batch_size: int = 1024) -> np.ndarray:
    """Compute token sequence lengths (including special tokens, without truncation) on CPU."""
    out = np.empty(len(texts), dtype=np.int64)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(batch, add_special_tokens=True, truncation=False, verbose=False)
        for offset, ids in enumerate(enc["input_ids"]):
            out[start + offset] = len(ids)
    return out


def compute_tokenizer_and_code_stats(
    datasets_for_stats: dict[str, list[str]],
    models_dir: Path = MODELS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute character, line, and 3-model CPU tokenizer length distributions across datasets."""
    tokenizer_names = ["codebert-base", "graphcodebert-base", "unixcoder-base"]
    tokenizers = {
        name: AutoTokenizer.from_pretrained(str(models_dir / name), use_fast=True)
        for name in tokenizer_names
    }

    stats_out: dict[str, Any] = {}
    for ds_name, funcs in datasets_for_stats.items():
        char_lens = np.array([len(s) for s in funcs], dtype=np.int64)
        line_lens = np.array([s.count("\n") + 1 if s else 0 for s in funcs], dtype=np.int64)

        ds_entry: dict[str, Any] = {
            "num_functions": int(len(funcs)),
            "char_length": _summarize_lengths(char_lens, max_sample_save=2000, seed=seed),
            "line_count": _summarize_lengths(line_lens, max_sample_save=2000, seed=seed),
            "tokenizers": {},
        }
        # Omit large sampled arrays on char/line to keep dataset_stats.json compact
        ds_entry["char_length"].pop("sampled_lengths", None)
        ds_entry["char_length"].pop("histogram_fine_32", None)
        ds_entry["line_count"].pop("sampled_lengths", None)
        ds_entry["line_count"].pop("histogram_fine_32", None)

        for tok_name, tok in tokenizers.items():
            tok_lens = _batch_token_lengths(tok, funcs)
            ds_entry["tokenizers"][tok_name] = _summarize_lengths(
                tok_lens,
                max_sample_save=5000,
                seed=seed,
            )
        stats_out[ds_name] = ds_entry

    return stats_out


def load_devign_split(split_type: str = "custom", processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Helper to load devign_custom or devign_official {train, valid, test} DataFrames."""
    subdir = processed_dir / f"devign_{split_type}"
    return {
        s: pd.read_parquet(subdir / f"{s}.parquet")
        for s in ("train", "valid", "test")
    }
