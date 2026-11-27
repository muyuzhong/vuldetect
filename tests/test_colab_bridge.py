"""Unit tests for ``vuldetect.web.colab_bridge`` (zero-local-model Colab Remote GPU bridge)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from vuldetect.web import colab_bridge
from vuldetect.web.colab_bridge import (
    ColabRemoteDetector,
    PREVIEW_NOTICE_ZH,
    REMOTE_JSON_MARKER,
    build_remote_bootstrap_script,
    build_remote_predict_script,
    create_colab_detector,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "results" / "cases" / "web_demo_cases.json"

CUSTOM_VULN_CODE = """int copy_user(const char *src)
{
    char buf[32];
    strcpy(buf, src);
    return buf[0];
}
"""

CUSTOM_SAFE_CODE = """int clamp_val(int x, int lo, int hi)
{
    // strcpy(buf, src); -- inside a comment, must not trigger!
    if (x < lo)
        return lo;
    if (x > hi)
        return hi;
    return x;
}
"""

CUSTOM_PATCHED_MEMCPY = """int parse_pkt(char *dst, const char *src, size_t n)
{
    if (n > sizeof(dst) || n > 64)
        return -1;
    memcpy(dst, src, n);
    return 0;
}
"""

CUSTOM_UNCHECKED_MEMCPY = """int parse_pkt_raw(char *dst, const char *src, size_t n)
{
    memcpy(dst, src, n);
    return 0;
}
"""

DOUBLE_FREE_CODE = """void cleanup_twice(char *p)
{
    free(p);
    free(p);
}
"""


@pytest.fixture(autouse=True)
def clean_colab_env(monkeypatch):
    for var in (
        "VULDETECT_COLAB_SESSION",
        "VULDETECT_COLAB_CONFIG",
        "VULDETECT_COLAB_AUTH",
        "VULDETECT_COLAB_BIN",
        "VULDETECT_COLAB_REMOTE_ROOT",
        "VULDETECT_COLAB_REMOTE_CHECKPOINT",
        "VULDETECT_COLAB_TIMEOUT",
    ):
        monkeypatch.delenv(var, raising=False)


# ----------------------------------------------------------------------------- zero-torch isolation
def test_colab_bridge_never_imports_torch_or_local_inference():
    """Verify in a fresh interpreter that colab_bridge + default app never import torch."""
    snippet = f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
from vuldetect.web.colab_bridge import create_colab_detector
from vuldetect.web.app import create_app

det = create_colab_detector()
assert det.runtime_status()["demo_cache_size"] == 20
assert det.runtime_status()["local_model_loaded"] is False
r = det.predict("int f(char *s) {{ char b[8]; strcpy(b, s); return b[0]; }}")
assert r["inference_source"] == "heuristic_preview"
assert "torch" not in sys.modules, "torch was imported!"
assert "vuldetect.inference" not in sys.modules, "vuldetect.inference was imported!"
assert "transformers" not in sys.modules, "transformers was imported!"
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "ZERO_TORCH_OK" in proc.stdout


# ----------------------------------------------------------------------------- Layer A: Demo Cache
def test_demo_cache_exact_match_all_20_cases():
    data = json.loads(DEMO_PATH.read_text("utf-8"))
    det = ColabRemoteDetector()
    st = det.runtime_status()
    assert st["backend"] == "colab"
    assert st["mode"] == "demo_cache_preview"
    assert st["demo_cache_size"] == 20
    assert st["colab_connected"] is False
    assert st["local_model_loaded"] is False
    assert st["device"] == "colab:demo_cache"

    for case in data["cases"]:
        res = det.predict(case["code"])
        assert res["inference_source"] == "demo_cache"
        assert res["cache_case_id"] == case["case_id"]
        assert res["prob_vul"] == pytest.approx(round(float(case["prob_vul"]), 6))
        assert res["prob_benign"] == pytest.approx(round(1.0 - float(case["prob_vul"]), 6))
        assert res["num_lines"] == len(case["code"].splitlines())
        assert len(res["line_scores"]) == res["num_lines"]
        assert len(res["top_suspicious_lines"]) == len(case["top_suspicious_lines"])
        assert res["top_suspicious_lines"][0]["line_no"] == case["top_suspicious_lines"][0]["line_no"]
        assert res["truncated"] is bool(case["truncated"])
        assert res["full_token_len"] == case["full_token_len"]


def test_demo_cache_normalized_match_crlf_trailing_ws_and_leading_blank():
    data = json.loads(DEMO_PATH.read_text("utf-8"))
    case = data["cases"][0]
    raw_code = case["code"]
    # Add CRLF, trailing spaces, drop trailing newline, and prepend a blank line
    mangled = "\r\n" + "\r\n".join(ln + "   " for ln in raw_code.splitlines())

    det = ColabRemoteDetector()
    res = det.predict(mangled)
    assert res["inference_source"] == "demo_cache"
    assert res["cache_case_id"] == case["case_id"]
    assert res["prob_vul"] == pytest.approx(round(float(case["prob_vul"]), 6))
    # Leading blank line shifts line numbers by +1
    orig_top1 = case["top_suspicious_lines"][0]["line_no"]
    assert res["top_suspicious_lines"][0]["line_no"] == orig_top1 + 1
    assert res["num_lines"] == len(mangled.splitlines())
    assert len(res["line_scores"]) == res["num_lines"]


def test_demo_cache_dynamic_threshold_and_top_k():
    data = json.loads(DEMO_PATH.read_text("utf-8"))
    # Wireshark CVE before has prob_vul ~= 0.501574 (between 0.30 and 0.70)
    case = next(c for c in data["cases"] if c["case_id"] == "cve_2016_5356_wireshark_before")
    det = ColabRemoteDetector()

    low_thr = det.predict(case["code"], threshold=0.30, top_k=2)
    assert low_thr["label"] == 1 and low_thr["label_text"] == "vulnerable"
    assert low_thr["threshold"] == 0.30
    assert len(low_thr["top_suspicious_lines"]) == 2
    assert [x["rank"] for x in low_thr["top_suspicious_lines"]] == [1, 2]

    high_thr = det.predict(case["code"], threshold=0.70, top_k=8)
    assert high_thr["label"] == 0 and high_thr["label_text"] == "benign"
    assert high_thr["threshold"] == 0.70
    assert len(high_thr["top_suspicious_lines"]) == 8
    assert [x["rank"] for x in high_thr["top_suspicious_lines"]] == list(range(1, 9))
    assert high_thr["prob_vul"] == low_thr["prob_vul"]


def test_demo_cache_synthesizes_line_scores_when_only_top_lines_present(tmp_path):
    mini = {
        "cases": [
            {
                "case_id": "mini_case",
                "prob_vul": 0.88,
                "code": "int f(char *s)\n{\n    char b[8];\n    strcpy(b, s);\n    return b[0];\n}\n",
                "top_suspicious_lines": [
                    {"rank": 1, "line_no": 4, "code": "    strcpy(b, s);", "score": 0.62, "raw_score": 0.31},
                ],
            }
        ]
    }
    p = tmp_path / "mini_cases.json"
    p.write_text(json.dumps(mini), encoding="utf-8")

    det = ColabRemoteDetector(demo_cases_path=p)
    res = det.predict(mini["cases"][0]["code"])
    assert res["inference_source"] == "demo_cache"
    assert len(res["line_scores"]) == 6
    by_line = {x["line_no"]: x["score"] for x in res["line_scores"]}
    assert by_line[4] == pytest.approx(0.62)
    assert 0.0 < by_line[3] < by_line[4]
    assert by_line[2] < by_line[3]


# ----------------------------------------------------------------------------- Layer B: Remote Colab GPU
def test_remote_colab_gpu_exec_invocation_and_parsing(monkeypatch):
    seen: dict = {}
    remote_payload = {
        "label": 1,
        "label_text": "vulnerable",
        "prob_vul": 0.912345,
        "prob_benign": 0.087655,
        "threshold": 0.5,
        "strategy": "head_tail",
        "backbone": "microsoft/unixcoder-base",
        "num_lines": 6,
        "full_token_len": 42,
        "truncated": False,
        "line_scores": [
            {"line_no": i, "code": ln, "score": 0.7 if i == 4 else 0.06, "raw_score": 0.1}
            for i, ln in enumerate(CUSTOM_VULN_CODE.splitlines(), 1)
        ],
        "top_suspicious_lines": [
            {"rank": 1, "line_no": 4, "code": "    strcpy(buf, src);", "score": 0.7, "raw_score": 0.1},
        ],
        "_remote_device": "cuda",
        "_remote_gpu_name": "Tesla T4",
    }

    def fake_run(cmd, input, text, capture_output, timeout, check):
        seen["cmd"] = cmd
        seen["input"] = input
        seen["timeout"] = timeout
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"Loading tokenizer...\n{REMOTE_JSON_MARKER}{json.dumps(remote_payload)}\n",
            stderr="",
        )

    monkeypatch.setattr(colab_bridge.subprocess, "run", fake_run)

    det = ColabRemoteDetector(
        session_name="vuldetect-gpu",
        config_path="/tmp/colab-test.json",
        auth="adc",
        colab_bin="/usr/local/bin/colab",
        timeout=75,
    )
    res = det.predict(CUSTOM_VULN_CODE, threshold=0.4, top_k=3)

    assert seen["cmd"] == [
        "/usr/local/bin/colab",
        "--config",
        "/tmp/colab-test.json",
        "--auth",
        "adc",
        "exec",
        "-s",
        "vuldetect-gpu",
        "--timeout",
        "75",
    ]
    assert seen["timeout"] == 90.0
    compile(seen["input"], "<remote_predict>", "exec")
    assert "_VULDETECT_DETECTOR" in seen["input"]
    assert REMOTE_JSON_MARKER in seen["input"]

    assert res["inference_source"] == "colab_gpu"
    assert res["colab_session"] == "vuldetect-gpu"
    assert res["colab_gpu_name"] == "Tesla T4"
    assert res["prob_vul"] == pytest.approx(0.912345)
    assert res["label"] == 1 and res["threshold"] == 0.4
    assert "_remote_device" not in res

    st = det.runtime_status()
    assert st["mode"] == "colab_gpu"
    assert st["colab_connected"] is True
    assert st["colab_gpu_name"] == "Tesla T4"
    assert st["device"] == "colab:cuda"
    assert st["local_model_loaded"] is False


def test_remote_colab_cpu_and_force_remote_bypasses_demo_cache(monkeypatch):
    data = json.loads(DEMO_PATH.read_text("utf-8"))
    demo_code = data["cases"][0]["code"]
    calls = 0

    def fake_run(cmd, **kw):
        nonlocal calls
        calls += 1
        payload = {
            "label": 1,
            "label_text": "vulnerable",
            "prob_vul": 0.777,
            "prob_benign": 0.223,
            "threshold": 0.5,
            "line_scores": [],
            "top_suspicious_lines": [],
            "_remote_device": "cpu",
            "_remote_gpu_name": None,
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=REMOTE_JSON_MARKER + json.dumps(payload), stderr="")

    monkeypatch.setattr(colab_bridge.subprocess, "run", fake_run)
    det = ColabRemoteDetector(session_name="cpu-sess")

    # Default uses demo cache (0 remote calls)
    cached = det.predict(demo_code)
    assert cached["inference_source"] == "demo_cache" and calls == 0

    # force_remote=True calls colab exec even for a cached case
    forced = det.predict(demo_code, force_remote=True)
    assert calls == 1
    assert forced["inference_source"] == "colab_cpu"
    assert forced["prob_vul"] == pytest.approx(0.777)
    assert det.device == "colab:cpu"


def test_remote_bootstrap_helper(monkeypatch):
    def fake_run(cmd, input, **kw):
        compile(input, "<remote_bootstrap>", "exec")
        info = {
            "ready": True,
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "backbone": "microsoft/unixcoder-base",
            "strategy": "head_tail",
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=REMOTE_JSON_MARKER + json.dumps(info), stderr="")

    monkeypatch.setattr(colab_bridge.subprocess, "run", fake_run)
    det = ColabRemoteDetector(session_name="boot-sess")
    out = det.bootstrap_remote_session()
    assert out["ready"] is True and out["gpu_name"] == "Tesla T4"
    assert det.runtime_status()["colab_gpu_name"] == "Tesla T4"
    assert det.runtime_status()["colab_connected"] is True

    # Also verify standalone script builders compile cleanly with tricky quotes/newlines
    tricky = 'const char *s = "hello \\"world\\" \'\'\' \\n";\nstrcpy(dst, s);\n'
    compile(build_remote_predict_script(tricky, threshold=0.3, top_k=5), "<predict_tricky>", "exec")
    compile(build_remote_bootstrap_script(), "<bootstrap_default>", "exec")


def test_remote_failure_degrades_gracefully_and_strict_mode_raises(monkeypatch):
    def fake_fail(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: session not found")

    monkeypatch.setattr(colab_bridge.subprocess, "run", fake_fail)

    det = ColabRemoteDetector(session_name="dead-sess")
    res = det.predict(CUSTOM_VULN_CODE)
    assert res["inference_source"] == "heuristic_preview"
    assert res["preview_notice"] == PREVIEW_NOTICE_ZH
    assert "session not found" in res["colab_error"]
    assert res["colab_session"] == "dead-sess"
    assert res["label"] == 1
    assert det.runtime_status()["colab_connected"] is False
    assert det.runtime_status()["mode"] == "demo_cache_preview"

    # Per-call strict_remote=True raises RuntimeError
    with pytest.raises(RuntimeError, match="dead-sess"):
        det.predict(CUSTOM_VULN_CODE, strict_remote=True)

    # Timeout also degrades in non-strict mode
    def fake_timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, timeout=90)

    monkeypatch.setattr(colab_bridge.subprocess, "run", fake_timeout)
    res_to = det.predict(CUSTOM_VULN_CODE)
    assert res_to["inference_source"] == "heuristic_preview"
    assert "TimeoutExpired" in res_to["colab_error"]

    # strict_remote without any session configured also raises
    no_sess = ColabRemoteDetector(session_name="", strict_remote=True)
    with pytest.raises(RuntimeError, match="strict_remote=True"):
        no_sess.predict(CUSTOM_VULN_CODE)


# ----------------------------------------------------------------------------- Layer C: Heuristic Preview
def test_heuristic_preview_distinguishes_vulnerable_vs_safe_and_comments():
    det = ColabRemoteDetector(session_name="")

    vuln = det.predict(CUSTOM_VULN_CODE)
    assert vuln["inference_source"] == "heuristic_preview"
    assert vuln["preview_notice"] == PREVIEW_NOTICE_ZH
    assert vuln["label"] == 1 and vuln["prob_vul"] >= 0.75
    assert vuln["top_suspicious_lines"][0]["line_no"] == 4
    assert "strcpy" in vuln["top_suspicious_lines"][0]["code"]
    assert len(vuln["line_scores"]) == len(CUSTOM_VULN_CODE.splitlines())

    safe = det.predict(CUSTOM_SAFE_CODE)
    assert safe["inference_source"] == "heuristic_preview"
    assert safe["label"] == 0 and safe["prob_vul"] < 0.30

    unchecked = det.predict(CUSTOM_UNCHECKED_MEMCPY)
    patched = det.predict(CUSTOM_PATCHED_MEMCPY)
    assert unchecked["label"] == 1 and patched["label"] == 0
    assert unchecked["prob_vul"] > patched["prob_vul"] + 0.4

    dfree = det.predict(DOUBLE_FREE_CODE)
    assert dfree["label"] == 1 and dfree["prob_vul"] >= 0.80

    batch = det.predict_batch([CUSTOM_VULN_CODE, CUSTOM_SAFE_CODE])
    assert [b["label"] for b in batch] == [1, 0]
    assert det(CUSTOM_SAFE_CODE)["label"] == 0


def test_create_colab_detector_env_resolution(monkeypatch):
    monkeypatch.setenv("VULDETECT_COLAB_SESSION", "env-sess")
    monkeypatch.setenv("VULDETECT_COLAB_CONFIG", "/tmp/env-colab.json")
    monkeypatch.setenv("VULDETECT_COLAB_AUTH", "adc")
    monkeypatch.setenv("VULDETECT_COLAB_TIMEOUT", "120")

    det = create_colab_detector()
    assert det.session_name == "env-sess"
    assert det.config_path == "/tmp/env-colab.json"
    assert det.auth == "adc"
    assert det.timeout == 120.0

    # Explicit empty string overrides env session
    det_off = create_colab_detector(session_name="")
    assert det_off.session_name is None
    assert det_off.runtime_status()["colab_connected"] is False
