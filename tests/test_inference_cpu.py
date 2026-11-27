"""Inference schema, precomputed demo-case invariants, and opt-in local CPU model tests.

By default (``VULDETECT_RUN_LOCAL_MODEL != "1"``), ZERO local PyTorch weights are loaded:
- Fast tests validate ``FakeDetector`` output schema and the 20 precomputed UniXcoder
  inference cases in ``results/cases/web_demo_cases.json``.
- ``@pytest.mark.real_model`` local-checkpoint tests are automatically skipped unless
  ``VULDETECT_RUN_LOCAL_MODEL=1`` is explicitly set (real GPU inference runs on Google Colab).
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

import pytest


_LOCAL_MODEL_OPT_IN = os.environ.get("VULDETECT_RUN_LOCAL_MODEL") == "1"
_SKIP_LOCAL_MODEL_REASON = (
    "Real UniXcoder inference runs on Google Colab GPU by default; local PyTorch model "
    "execution requires explicit opt-in VULDETECT_RUN_LOCAL_MODEL=1."
)

REQUIRED_PREDICT_KEYS = {
    "label",
    "label_text",
    "prob_vul",
    "prob_benign",
    "threshold",
    "strategy",
    "backbone",
    "num_lines",
    "full_token_len",
    "truncated",
    "line_scores",
    "top_suspicious_lines",
}


def _assert_predict_schema(res: dict[str, Any], expected_num_lines: int, top_k: int = 5) -> None:
    assert REQUIRED_PREDICT_KEYS.issubset(res.keys())
    assert res["label"] in (0, 1)
    assert res["label_text"] == ("vulnerable" if res["label"] == 1 else "benign")
    assert 0.0 <= res["prob_vul"] <= 1.0
    assert 0.0 <= res["prob_benign"] <= 1.0
    assert math.isclose(res["prob_vul"] + res["prob_benign"], 1.0, abs_tol=1e-5)
    assert res["label"] == int(res["prob_vul"] >= res["threshold"])

    assert res["num_lines"] == expected_num_lines
    assert len(res["line_scores"]) == expected_num_lines
    for idx, item in enumerate(res["line_scores"], start=1):
        assert item["line_no"] == idx
        assert isinstance(item["code"], str)
        assert 0.0 <= item["score"] <= 1.0

    top_lines = res["top_suspicious_lines"]
    assert 1 <= len(top_lines) <= min(top_k, expected_num_lines)
    for idx, item in enumerate(top_lines):
        assert item["rank"] == idx + 1
        assert 1 <= item["line_no"] <= expected_num_lines
        assert 0.0 <= item["score"] <= 1.0
    scores = [it["score"] for it in top_lines]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Fast zero-PyTorch tests (always executed in default `uv run pytest`)
# ---------------------------------------------------------------------------


def test_zero_local_torch_loaded_by_default() -> None:
    """Default pytest run must never eagerly import torch."""
    if not _LOCAL_MODEL_OPT_IN:
        assert "torch" not in sys.modules


def test_fake_detector_schema_and_invariants(fake_detector) -> None:
    vuln_snippet = """int copy_packet(char *dst, const char *src, int len)
{
    char buf[16];
    strcpy(buf, src);
    memcpy(dst, buf, len);
    return 0;
}
"""
    safe_snippet = """int safe_add(int a, int b)
{
    return a + b;
}
"""
    vuln_res = fake_detector.predict(vuln_snippet, threshold=0.5, top_k=5)
    safe_res = fake_detector.predict(safe_snippet, threshold=0.5, top_k=3)

    _assert_predict_schema(vuln_res, expected_num_lines=len(vuln_snippet.splitlines()), top_k=5)
    _assert_predict_schema(safe_res, expected_num_lines=len(safe_snippet.splitlines()), top_k=3)

    assert vuln_res["prob_vul"] > safe_res["prob_vul"]
    assert vuln_res["label"] == 1
    assert safe_res["label"] == 0

    batch = fake_detector.predict_batch([vuln_snippet, safe_snippet], threshold=0.5, top_k=4)
    assert len(batch) == 2
    assert batch[0]["prob_vul"] == vuln_res["prob_vul"]
    assert batch[1]["prob_vul"] == safe_res["prob_vul"]


def test_precomputed_demo_cases_inference_invariants(demo_cases_payload: dict[str, Any]) -> None:
    """Validate all 20 precomputed UniXcoder cases in web_demo_cases.json without loading torch."""
    cases = demo_cases_payload["cases"]
    assert demo_cases_payload["num_cases"] == 20
    assert len(cases) == 20

    cases_by_id = {c["case_id"]: c for c in cases}

    for case in cases:
        code_lines = case["code"].splitlines()
        assert case["num_lines"] == len(code_lines)
        assert 0.0 <= case["prob_vul"] <= 1.0
        assert 0.0 <= case["prob_benign"] <= 1.0
        assert math.isclose(case["prob_vul"] + case["prob_benign"], 1.0, abs_tol=1e-4)
        assert case["pred_label"] == int(case["prob_vul"] >= case["threshold"])
        assert case["pred_label_text"] == ("vulnerable" if case["pred_label"] == 1 else "benign")

        top_lines = case["top_suspicious_lines"]
        assert 1 <= len(top_lines) <= 5
        for idx, item in enumerate(top_lines):
            assert item["rank"] == idx + 1
            assert 1 <= item["line_no"] <= case["num_lines"]
            assert 0.0 <= item["score"] <= 1.0
            assert isinstance(item["code"], str)
        top_scores = [it["score"] for it in top_lines]
        assert top_scores == sorted(top_scores, reverse=True)

        line_scores = case.get("line_scores", [])
        assert len(line_scores) == case["num_lines"]

    # Devign TP cases
    for tp_id in (
        "devign_tp_ffmpeg_mxf_index",
        "devign_tp_ffmpeg_jpeg2000_cod",
        "devign_tp_ffmpeg_ogm_dshow",
    ):
        tp = cases_by_id[tp_id]
        assert tp["ground_truth"] == 1
        assert tp["pred_label"] == 1
        assert tp["prob_vul"] >= tp["threshold"]

    # Devign long-code Head+Tail rescued TP (>512 tokens)
    long_case = cases_by_id["devign_tp_qemu_long_rescued_pdiscard"]
    assert long_case["truncated"] is True
    assert long_case["full_token_len"] > 512
    assert long_case["pred_label"] == 1
    assert long_case["prob_vul"] >= long_case["threshold"]

    # Devign TN & Juliet TN benign cases
    for tn_id in ("devign_tn_qemu_ppc_fadd", "juliet_cwe190_int_overflow_good"):
        tn = cases_by_id[tn_id]
        assert tn["ground_truth"] == 0
        assert tn["pred_label"] == 0
        assert tn["prob_vul"] < tn["threshold"]

    # CVE Before/After pairs: every pre-patch vulnerable probability exceeds post-patch benign
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for c in cases:
        pg = c.get("pair_group")
        if not pg:
            continue
        bucket = pairs.setdefault(pg, {})
        if str(c["category"]).endswith("Before"):
            bucket["before"] = c
        elif str(c["category"]).endswith("After"):
            bucket["after"] = c

    assert len(pairs) >= 3
    for pg, pair in pairs.items():
        assert "before" in pair and "after" in pair, f"Incomplete CVE pair: {pg}"
        assert pair["before"]["prob_vul"] > pair["after"]["prob_vul"], pg
        assert pair["before"]["pred_label"] == 1, pg
        assert pair["after"]["pred_label"] == 0, pg


# ---------------------------------------------------------------------------
# Opt-in local PyTorch CPU checkpoint tests (skipped unless VULDETECT_RUN_LOCAL_MODEL=1)
# ---------------------------------------------------------------------------


@pytest.mark.real_model
@pytest.mark.skipif(not _LOCAL_MODEL_OPT_IN, reason=_SKIP_LOCAL_MODEL_REASON)
def test_detector_loads_strictly_on_cpu(cpu_detector) -> None:
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_available()
    assert str(cpu_detector.device) == "cpu"
    assert next(cpu_detector.model.parameters()).device.type == "cpu"
    assert cpu_detector.strategy == "head_tail"


@pytest.mark.real_model
@pytest.mark.skipif(not _LOCAL_MODEL_OPT_IN, reason=_SKIP_LOCAL_MODEL_REASON)
def test_predict_schema_and_line_attribution_invariants(cpu_detector) -> None:
    snippet = """int copy_packet(char *dst, const char *src, int len)
{
    if (len < 0) {
        return -1;
    }
    memcpy(dst, src, len);
    return 0;
}
"""
    res = cpu_detector.predict(snippet, threshold=0.5, top_k=5)
    _assert_predict_schema(res, expected_num_lines=len(snippet.splitlines()), top_k=5)


@pytest.mark.real_model
@pytest.mark.skipif(not _LOCAL_MODEL_OPT_IN, reason=_SKIP_LOCAL_MODEL_REASON)
def test_known_devign_tp_and_tn_demo_cases_match_stored_probs(
    cpu_detector,
    demo_cases_payload: dict[str, Any],
) -> None:
    cases_by_id = {c["case_id"]: c for c in demo_cases_payload["cases"]}

    # Known Devign TP case
    tp_case = cases_by_id["devign_tp_ffmpeg_mxf_index"]
    tp_pred = cpu_detector.predict(tp_case["code"], threshold=tp_case["threshold"], top_k=5)
    assert tp_pred["prob_vul"] >= tp_case["threshold"]
    assert tp_pred["label"] == 1
    assert tp_pred["label_text"] == "vulnerable"
    assert math.isclose(tp_pred["prob_vul"], tp_case["prob_vul"], abs_tol=5e-3)

    # Known long-code Head+Tail rescued TP case (>512 tokens)
    long_case = cases_by_id["devign_tp_qemu_long_rescued_pdiscard"]
    long_pred = cpu_detector.predict(long_case["code"], threshold=long_case["threshold"], top_k=5)
    assert long_pred["truncated"] is True
    assert long_pred["prob_vul"] >= long_case["threshold"]
    assert math.isclose(long_pred["prob_vul"], long_case["prob_vul"], abs_tol=5e-3)

    # Known Devign TN benign case
    tn_case = cases_by_id["devign_tn_qemu_ppc_fadd"]
    tn_pred = cpu_detector.predict(tn_case["code"], threshold=tn_case["threshold"], top_k=5)
    assert tn_pred["prob_vul"] < tn_case["threshold"]
    assert tn_pred["label"] == 0
    assert tn_pred["label_text"] == "benign"
    assert math.isclose(tn_pred["prob_vul"], tn_case["prob_vul"], abs_tol=5e-3)


@pytest.mark.real_model
@pytest.mark.skipif(not _LOCAL_MODEL_OPT_IN, reason=_SKIP_LOCAL_MODEL_REASON)
def test_cve_patch_before_scores_higher_than_after(
    cpu_detector,
    demo_cases_payload: dict[str, Any],
) -> None:
    cases_by_id = {c["case_id"]: c for c in demo_cases_payload["cases"]}

    before_case = cases_by_id["cve_2016_8605_guile_before"]
    after_case = cases_by_id["cve_2016_8605_guile_after"]

    before_pred = cpu_detector.predict(before_case["code"], threshold=0.5, top_k=5)
    after_pred = cpu_detector.predict(after_case["code"], threshold=0.5, top_k=5)

    assert before_pred["prob_vul"] > after_pred["prob_vul"]
    assert before_pred["label"] == 1
    assert after_pred["label"] == 0
