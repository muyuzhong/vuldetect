"""Unit and integration tests for the dual-mode AI vulnerability explainer.

Covers:
  * CWE knowledge base completeness (>= 15 CWEs, Chinese metadata, normalization).
  * Contract result schema validation across both fallback and LLM modes.
  * Zero-key fallback accuracy on real cases from ``results/cases/web_demo_cases.json``
    (vulnerable TP/FN/CVE-before/Juliet-bad + benign TN/CVE-after/Juliet-good).
  * Synthetic C/C++ hazard detectors and concrete safe code rewrites.
  * Streaming fallback event sequence (meta -> delta chunks -> single result).
  * Primary OpenAI-compatible LLM mode via ``httpx.MockTransport`` (non-stream,
    SSE streaming, fenced/malformed JSON repair, HTTP error & network fallback,
    connection ping).
  * Strict API key privacy (read-only ``.env``, never logged/persisted/returned).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from vuldetect.web.cwe_knowledge import CWE_DATABASE, get_cwe, list_cwes, normalize_cwe_id
from vuldetect.web.llm_explainer import (
    FALLBACK_MODEL_NAME,
    LLMConfig,
    VALID_RISK_LEVELS,
    VulnExplainer,
    load_llm_config_from_env,
    test_llm_connection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_CASES_PATH = REPO_ROOT / "results" / "cases" / "web_demo_cases.json"

REQUIRED_SCHEMA_KEYS = {
    "mode_used",
    "model",
    "llm_error",
    "verdict_summary",
    "risk_level",
    "cwe_candidates",
    "root_cause",
    "risk_triggers",
    "fix_suggestions",
    "fixed_code",
    "attention_notes",
    "markdown",
}


def _assert_valid_schema(res: dict[str, Any]) -> None:
    """Assert strict conformance to the shared contract explanation schema."""
    assert set(res.keys()) >= REQUIRED_SCHEMA_KEYS
    assert res["mode_used"] in ("llm", "fallback")
    assert isinstance(res["model"], str) and res["model"]
    assert res["llm_error"] is None or isinstance(res["llm_error"], str)
    assert isinstance(res["verdict_summary"], str) and res["verdict_summary"].strip()
    assert res["risk_level"] in VALID_RISK_LEVELS
    assert isinstance(res["cwe_candidates"], list)
    for c in res["cwe_candidates"]:
        assert set(c.keys()) >= {"cwe_id", "name", "confidence", "evidence_lines"}
        assert c["cwe_id"].startswith("CWE-")
        assert isinstance(c["name"], str) and c["name"]
        assert 0.0 <= float(c["confidence"]) <= 1.0
        assert isinstance(c["evidence_lines"], list)
    assert isinstance(res["root_cause"], str) and res["root_cause"].strip()
    assert isinstance(res["risk_triggers"], list)
    for tr in res["risk_triggers"]:
        assert set(tr.keys()) >= {"line_no", "code", "reason", "attention_score"}
        assert isinstance(tr["line_no"], int) and tr["line_no"] >= 1
        assert isinstance(tr["code"], str)
        assert isinstance(tr["reason"], str) and tr["reason"].strip()
        assert isinstance(tr["attention_score"], (int, float))
    assert isinstance(res["fix_suggestions"], list) and len(res["fix_suggestions"]) >= 1
    assert all(isinstance(s, str) and s.strip() for s in res["fix_suggestions"])
    assert isinstance(res["fixed_code"], str)
    assert isinstance(res["attention_notes"], str) and res["attention_notes"].strip()
    assert isinstance(res["markdown"], str) and len(res["markdown"]) > 40


def _assert_balanced_braces(code: str, orig_code: str) -> None:
    """Verify rewrites never break brace balance relative to the original snippet."""
    orig_delta = orig_code.count("{") - orig_code.count("}")
    new_delta = code.count("{") - code.count("}")
    assert new_delta == orig_delta


@pytest.fixture(scope="module")
def demo_cases_by_id() -> dict[str, dict[str, Any]]:
    data = json.loads(DEMO_CASES_PATH.read_text(encoding="utf-8"))
    return {c["case_id"]: c for c in data["cases"]}


def _case_detection(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "prob_vul": case["prob_vul"],
        "prob_benign": case.get("prob_benign", 1.0 - case["prob_vul"]),
        "threshold": case.get("threshold", 0.5),
        "label": case["pred_label"],
        "label_text": case["pred_label_text"],
        "top_suspicious_lines": case.get("top_suspicious_lines", []),
        "line_scores": case.get("line_scores", []),
    }


# ---------------------------------------------------------------------------
# 1. CWE Knowledge Base tests
# ---------------------------------------------------------------------------

def test_cwe_knowledge_base_coverage() -> None:
    assert len(CWE_DATABASE) >= 15
    required = {
        "CWE-119", "CWE-120", "CWE-121", "CWE-122", "CWE-125", "CWE-787",
        "CWE-190", "CWE-191", "CWE-369", "CWE-415", "CWE-416", "CWE-476",
        "CWE-401", "CWE-772", "CWE-134", "CWE-78", "CWE-22", "CWE-362",
        "CWE-617", "CWE-835", "CWE-400", "CWE-20",
    }
    assert required.issubset(CWE_DATABASE.keys())
    assert normalize_cwe_id("787") == "CWE-787"
    assert normalize_cwe_id("cwe-125") == "CWE-125"
    entry = get_cwe("CWE-787")
    assert entry is not None and entry.name_zh and entry.fix_patterns_zh
    assert len(list_cwes()) == len(CWE_DATABASE)


# ---------------------------------------------------------------------------
# 2. Demo cases calibration tests (real results/cases/web_demo_cases.json)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("case_id", "expected_cwes"),
    [
        ("devign_tp_ffmpeg_mxf_index", {"CWE-190", "CWE-125", "CWE-191"}),
        ("devign_tp_ffmpeg_jpeg2000_cod", {"CWE-125"}),
        ("devign_tp_ffmpeg_ogm_dshow", {"CWE-125"}),
        ("devign_tp_qemu_long_rescued_pdiscard", {"CWE-835", "CWE-190"}),
        ("devign_fn_qemu_v9fs_mkdir", {"CWE-415"}),
        ("devign_fn_qemu_s390_phys_page", {"CWE-252", "CWE-457"}),
        ("devign_fn_qemu_s390_mchk_oob", {"CWE-193", "CWE-125"}),
        ("cve_2016_8605_guile_before", {"CWE-275", "CWE-362"}),
        ("cve_2016_2495_android_before", {"CWE-20"}),
        ("cve_2016_5356_wireshark_before", {"CWE-119", "CWE-787"}),
        ("juliet_cwe121_stack_overflow_bad", {"CWE-121", "CWE-787"}),
        ("juliet_cwe415_double_free_bad", {"CWE-415"}),
    ],
)
def test_fallback_on_vulnerable_demo_cases(
    demo_cases_by_id: dict[str, dict[str, Any]],
    case_id: str,
    expected_cwes: set[str],
) -> None:
    case = demo_cases_by_id[case_id]
    explainer = VulnExplainer(env_config=LLMConfig(api_key=None))
    res = explainer.explain(case["code"], _case_detection(case), mode="fallback")

    _assert_valid_schema(res)
    assert res["mode_used"] == "fallback"
    assert res["model"] == FALLBACK_MODEL_NAME
    assert res["llm_error"] is None
    assert res["risk_level"] in ("高危", "中危")

    found_cwes = {c["cwe_id"] for c in res["cwe_candidates"]}
    assert found_cwes & expected_cwes, f"{case_id}: expected overlap with {expected_cwes}, got {found_cwes}"
    assert res["risk_triggers"], f"{case_id}: expected non-empty risk_triggers"
    assert res["fixed_code"].strip() != case["code"].strip(), f"{case_id}: fixed_code should differ"
    _assert_balanced_braces(res["fixed_code"], case["code"])


@pytest.mark.parametrize(
    "case_id",
    [
        "devign_tn_qemu_ppc_fadd",
        "juliet_cwe190_int_overflow_good",
        "cve_2016_8605_guile_after",
        "cve_2016_2495_android_after",
        "cve_2016_5356_wireshark_after",
    ],
)
def test_fallback_on_benign_and_patched_demo_cases(
    demo_cases_by_id: dict[str, dict[str, Any]],
    case_id: str,
) -> None:
    case = demo_cases_by_id[case_id]
    explainer = VulnExplainer(env_config=LLMConfig(api_key=None))
    res = explainer.explain(case["code"], _case_detection(case), mode="fallback")

    _assert_valid_schema(res)
    assert res["risk_level"] == "未见明显风险"
    assert res["cwe_candidates"] == []
    assert res["risk_triggers"] == []
    assert res["fixed_code"] == case["code"]
    assert "未见明显" in res["verdict_summary"]


# ---------------------------------------------------------------------------
# 3. Synthetic classic C/C++ hazard detectors & safe rewrites
# ---------------------------------------------------------------------------

def test_classic_unsafe_string_apis_and_rewrites() -> None:
    code = """\
int handle_user(const char *input) {
    char buf[64];
    char msg[128];
    strcpy(buf, input);
    sprintf(msg, "user=%s", buf);
    return 0;
}
"""
    det = {
        "prob_vul": 0.94,
        "threshold": 0.5,
        "top_suspicious_lines": [
            {"rank": 1, "line_no": 4, "code": "    strcpy(buf, input);", "score": 0.42},
            {"rank": 2, "line_no": 5, "code": '    sprintf(msg, "user=%s", buf);', "score": 0.31},
        ],
    }
    explainer = VulnExplainer(env_config=LLMConfig(api_key=None))
    res = explainer.explain(code, det, mode="fallback")
    _assert_valid_schema(res)
    assert res["risk_level"] == "高危"
    assert {"CWE-121", "CWE-120"} & {c["cwe_id"] for c in res["cwe_candidates"]}
    assert "snprintf(buf, sizeof(buf)" in res["fixed_code"]
    assert "snprintf(msg, sizeof(msg)" in res["fixed_code"]
    assert "strcpy(" not in res["fixed_code"]
    assert "sprintf(" not in res["fixed_code"]
    _assert_balanced_braces(res["fixed_code"], code)


def test_alloc_overflow_null_check_uaf_format_cmd_path_div_obo() -> None:
    explainer = VulnExplainer(env_config=LLMConfig(api_key=None))

    # (a) malloc size overflow + missing NULL check
    code_alloc = """\
void *alloc_table(int n, int elem) {
    char *p = malloc(n * elem);
    p[0] = 0;
    return p;
}
"""
    res_alloc = explainer.analyze_static(code_alloc)
    _assert_valid_schema(res_alloc)
    cwes_alloc = {c["cwe_id"] for c in res_alloc["cwe_candidates"]}
    assert "CWE-190" in cwes_alloc and "CWE-476" in cwes_alloc
    assert "SIZE_MAX" in res_alloc["fixed_code"]
    assert "if (p == NULL)" in res_alloc["fixed_code"]

    # (b) Use-after-free
    code_uaf = """\
int log_and_drop(char *buf) {
    free(buf);
    printf("%s", buf);
    return 0;
}
"""
    res_uaf = explainer.analyze_static(code_uaf)
    assert "CWE-416" in {c["cwe_id"] for c in res_uaf["cwe_candidates"]}
    assert "buf = NULL;" in res_uaf["fixed_code"]

    # (c) Safe early-return error cleanup MUST NOT be false-flagged as double free
    code_safe_free = """\
int safe_work(int cond) {
    char *p = malloc(32);
    if (p == NULL) {
        return -1;
    }
    if (cond) {
        free(p);
        return -1;
    }
    p[0] = 'a';
    free(p);
    return 0;
}
"""
    res_safe = explainer.explain(code_safe_free, {"prob_vul": 0.08, "threshold": 0.5}, mode="fallback")
    assert res_safe["risk_level"] == "未见明显风险"
    assert res_safe["cwe_candidates"] == []

    # (d) Format string + command injection
    code_fmt_cmd = """\
int run_cmd(const char *arg) {
    char cmd[128];
    printf(arg);
    snprintf(cmd, sizeof(cmd), "ls %s", arg);
    system(cmd);
    return 0;
}
"""
    res_fc = explainer.analyze_static(code_fmt_cmd)
    cwes_fc = {c["cwe_id"] for c in res_fc["cwe_candidates"]}
    assert "CWE-134" in cwes_fc and "CWE-78" in cwes_fc
    assert 'printf("%s", arg)' in res_fc["fixed_code"]

    # (e) Path traversal
    code_path = """\
FILE *open_user_file(const char *name) {
    char path[256];
    snprintf(path, sizeof(path), "/var/data/%s", name);
    return fopen(path, "r");
}
"""
    res_path = explainer.analyze_static(code_path)
    assert "CWE-22" in {c["cwe_id"] for c in res_path["cwe_candidates"]}
    assert 'strstr(path, "..")' in res_path["fixed_code"]

    # (f) Off-by-one loop & divide by zero & signed memcpy
    code_misc = """\
int copy_and_div(const char *src, int len, int denom) {
    char dst[16];
    if (len < 16) {
        memcpy(dst, src, len);
    }
    for (int i = 0; i <= 16; i++) {
        dst[i] = 0;
    }
    return 100 / denom;
}
"""
    res_misc = explainer.analyze_static(code_misc)
    cwes_misc = {c["cwe_id"] for c in res_misc["cwe_candidates"]}
    assert "CWE-193" in cwes_misc
    assert "CWE-369" in cwes_misc
    assert "CWE-191" in cwes_misc
    assert "i < 16" in res_misc["fixed_code"]
    assert "if (denom == 0)" in res_misc["fixed_code"]


# ---------------------------------------------------------------------------
# 4. Streaming in fallback mode
# ---------------------------------------------------------------------------

def test_fallback_stream_emits_meta_deltas_and_single_result() -> None:
    code = "void f(const char *s) { char b[16]; strcpy(b, s); }\n"
    det = {"prob_vul": 0.91, "threshold": 0.5, "top_suspicious_lines": []}
    explainer = VulnExplainer(env_config=LLMConfig(api_key=None))

    events = list(explainer.stream_explain(code, det, mode="fallback"))
    assert events[0]["event"] == "meta"
    assert events[0]["data"] == {"mode_used": "fallback", "model": FALLBACK_MODEL_NAME}

    deltas = [e["data"]["text"] for e in events if e["event"] == "delta"]
    results = [e["data"] for e in events if e["event"] == "result"]
    assert len(deltas) >= 2
    assert len(results) == 1
    assert events[-1]["event"] == "result"
    _assert_valid_schema(results[0])
    assert "".join(deltas) == results[0]["markdown"]


# ---------------------------------------------------------------------------
# 5. Primary OpenAI-compatible LLM mode with httpx.MockTransport
# ---------------------------------------------------------------------------

def test_llm_non_stream_fenced_json_and_missing_field_fill() -> None:
    captured_req: dict[str, Any] = {}
    secret_key = "sk-unit-test-secret-99887766"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_req["url"] = str(request.url)
        captured_req["auth"] = request.headers.get("Authorization")
        captured_req["body"] = json.loads(request.content.decode("utf-8"))
        # Intentionally wrap in ```json fence, add trailing comma + raw newline in fixed_code,
        # and omit `attention_notes` & `markdown` so repair + fallback gap-fill are both exercised.
        llm_payload = r"""```json
{
  "verdict_summary": "strcpy 拷贝外部字符串至定长栈缓冲区导致栈溢出。",
  "risk_level": "高危",
  "cwe_candidates": [
    {"cwe_id": "121", "name": "栈缓冲区溢出", "confidence": 0.95, "evidence_lines": [3]}
  ],
  "root_cause": "第 3 行调用 strcpy 未检查 src 长度，结合模型高概率 0.95 判定为高危栈溢出。",
  "risk_triggers": [
    {"line_no": 3, "code": "strcpy(buf, src);", "reason": "无边界拷贝"}
  ],
  "fix_suggestions": ["使用 snprintf(buf, sizeof(buf), \"%s\", src) 替代 strcpy"],
  "fixed_code": "void f(const char *src) {
    char buf[32];
    snprintf(buf, sizeof(buf), \"%s\", src);
}",
}
```"""
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-mock",
                "choices": [{"message": {"role": "assistant", "content": llm_payload}}],
            },
        )

    code = "void f(const char *src) {\n    char buf[32];\n    strcpy(buf, src);\n}\n"
    det = {
        "prob_vul": 0.95,
        "threshold": 0.5,
        "label": 1,
        "label_text": "vulnerable",
        "top_suspicious_lines": [{"rank": 1, "line_no": 3, "code": "    strcpy(buf, src);", "score": 0.51}],
    }
    explainer = VulnExplainer(
        env_config=LLMConfig(api_key=None),
        transport=httpx.MockTransport(handler),
    )
    res = explainer.explain(
        code,
        det,
        mode="auto",
        llm_config=LLMConfig(api_key=secret_key, base_url="https://mock.llm.local/v1", model="gpt-4o-mini"),
    )

    _assert_valid_schema(res)
    assert captured_req["url"] == "https://mock.llm.local/v1/chat/completions"
    assert captured_req["auth"] == f"Bearer {secret_key}"
    # Verify attention-guided prompt injected prob_vul, top line, and numbered code
    user_prompt = captured_req["body"]["messages"][1]["content"]
    assert "0.9500" in user_prompt and "L3" in user_prompt and "strcpy(buf, src);" in user_prompt

    assert res["mode_used"] == "llm"
    assert res["model"] == "gpt-4o-mini-mock"
    assert res["llm_error"] is None
    assert res["cwe_candidates"][0]["cwe_id"] == "CWE-121"
    # Missing fields filled from fallback / rendered cleanly
    assert res["attention_notes"].strip()
    assert res["risk_triggers"][0]["attention_score"] == pytest.approx(0.51)
    assert secret_key not in json.dumps(res, ensure_ascii=False)


def test_llm_sse_streaming_success() -> None:
    secret_key = "sk-stream-test-12345678"
    llm_json = json.dumps(
        {
            "verdict_summary": "存在格式化字符串漏洞。",
            "risk_level": "高危",
            "cwe_candidates": [
                {"cwe_id": "CWE-134", "name": "格式化字符串漏洞", "confidence": 0.92, "evidence_lines": [2]}
            ],
            "root_cause": "直接将外部字符串作为 printf 格式串。",
            "risk_triggers": [
                {"line_no": 2, "code": "printf(msg);", "reason": "非常量格式串", "attention_score": 0.77}
            ],
            "fix_suggestions": ['改为 printf("%s", msg);'],
            "fixed_code": 'void show(const char *msg) {\n    printf("%s", msg);\n}\n',
            "attention_notes": "模型注意力聚焦第 2 行，与规则命中一致。",
        },
        ensure_ascii=False,
    )
    chunks = [llm_json[i : i + 40] for i in range(0, len(llm_json), 40)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        sse_lines = [
            f"data: {json.dumps({'model': 'mock-stream-model', 'choices': [{'delta': {'content': ch}}]})}\n\n"
            for ch in chunks
        ]
        sse_lines.append("data: [DONE]\n\n")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content="".join(sse_lines).encode("utf-8"),
        )

    code = "void show(const char *msg) {\n    printf(msg);\n}\n"
    det = {"prob_vul": 0.88, "threshold": 0.5, "top_suspicious_lines": [{"rank": 1, "line_no": 2, "code": "    printf(msg);", "score": 0.77}]}
    explainer = VulnExplainer(
        env_config=LLMConfig(api_key=secret_key, base_url="https://mock.llm.local/v1", model="mock-stream-model"),
        transport=httpx.MockTransport(handler),
    )
    events = list(explainer.stream_explain(code, det, mode="auto"))
    assert events[0] == {"event": "meta", "data": {"mode_used": "llm", "model": "mock-stream-model"}}
    deltas = [e["data"]["text"] for e in events if e["event"] == "delta"]
    results = [e["data"] for e in events if e["event"] == "result"]
    assert "".join(deltas) == llm_json
    assert len(results) == 1
    assert events[-1]["event"] == "result"
    _assert_valid_schema(results[0])
    assert results[0]["mode_used"] == "llm"
    assert results[0]["cwe_candidates"][0]["cwe_id"] == "CWE-134"
    assert secret_key not in json.dumps(events, ensure_ascii=False)


def test_llm_malformed_json_falls_back_cleanly() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "抱歉，我无法输出 JSON，这是一段普通文本。"}}]},
        )

    code = "void f(const char *s) { char b[16]; gets(b); }\n"
    det = {"prob_vul": 0.96, "threshold": 0.5}
    explainer = VulnExplainer(
        env_config=LLMConfig(api_key="sk-malformed-test-1111", base_url="https://mock.llm.local/v1"),
        transport=httpx.MockTransport(handler),
    )
    res = explainer.explain(code, det, mode="auto")
    _assert_valid_schema(res)
    assert res["mode_used"] == "fallback"
    assert res["model"] == FALLBACK_MODEL_NAME
    assert res["llm_error"] is not None and "JSON" in res["llm_error"]
    assert "CWE-121" in {c["cwe_id"] for c in res["cwe_candidates"]}


def test_llm_http_error_falls_back_and_never_leaks_api_key(caplog: pytest.LogCaptureFixture) -> None:
    secret_key = "sk-super-secret-do-not-leak-424242"

    def handler(_request: httpx.Request) -> httpx.Response:
        # Simulate an upstream error that dangerously echoes back the key & Bearer header
        return httpx.Response(
            401,
            text=f"Unauthorized: invalid key {secret_key} in header Bearer {secret_key}",
        )

    code = "void f(const char *s) { char b[8]; strcpy(b, s); }\n"
    det = {"prob_vul": 0.92, "threshold": 0.5}
    cfg = LLMConfig(api_key=secret_key, base_url="https://mock.llm.local/v1", model="gpt-4o-mini")
    assert secret_key not in repr(cfg)

    explainer = VulnExplainer(env_config=cfg, transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.DEBUG):
        res = explainer.explain(code, det, mode="auto")
        stream_events = list(explainer.stream_explain(code, det, mode="auto"))
        ping_res = explainer.test_connection()

    _assert_valid_schema(res)
    assert res["mode_used"] == "fallback"
    assert res["llm_error"] is not None and "401" in res["llm_error"]

    # Stream emits error event AND ends with exactly one fallback result event
    error_events = [e for e in stream_events if e["event"] == "error"]
    result_events = [e for e in stream_events if e["event"] == "result"]
    assert len(error_events) == 1
    assert len(result_events) == 1
    assert stream_events[-1]["event"] == "result"
    assert result_events[0]["data"]["mode_used"] == "fallback"
    assert result_events[0]["data"]["llm_error"] is not None

    # Connection test reports failure cleanly
    assert ping_res["ok"] is False
    assert ping_res["error"] and "401" in ping_res["error"]

    # Key NEVER appears anywhere in output, stream, ping, or logs
    all_text = "\n".join([
        json.dumps(res, ensure_ascii=False),
        json.dumps(stream_events, ensure_ascii=False),
        json.dumps(ping_res, ensure_ascii=False),
        caplog.text,
    ])
    assert secret_key not in all_text
    assert "[REDACTED]" in res["llm_error"]


def test_load_llm_config_from_dotenv_readonly_and_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv = tmp_path / ".env"
    original_content = (
        "# comment line\n"
        'OPENAI_API_KEY="sk-from-dotenv-123456"\n'
        "OPENAI_BASE_URL=https://dotenv.example/v1/\n"
        "export OPENAI_MODEL='deepseek-chat'\n"
    )
    dotenv.write_text(original_content, encoding="utf-8")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    cfg = load_llm_config_from_env(project_root=tmp_path)
    assert cfg.api_key == "sk-from-dotenv-123456"
    assert cfg.base_url == "https://dotenv.example/v1"
    assert cfg.model == "deepseek-chat"
    assert dotenv.read_text(encoding="utf-8") == original_content

    # Environment variable takes precedence over .env
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-override")
    cfg2 = load_llm_config_from_env(project_root=tmp_path)
    assert cfg2.model == "gpt-4o-override"


def test_test_llm_connection_success() -> None:
    secret_key = "sk-ping-ok-123456"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "qwen-plus", "choices": [{"message": {"content": "pong"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = test_llm_connection(
            LLMConfig(api_key=secret_key, base_url="https://mock.llm.local/v1", model="qwen-plus"),
            http_client=client,
        )
    assert res["ok"] is True
    assert res["model"] == "qwen-plus"
    assert res["error"] is None
    assert res["latency_ms"] >= 0.0
    assert secret_key not in json.dumps(res, ensure_ascii=False)


def test_fallback_reflects_colab_inference_sources() -> None:
    code = "void f(const char *s) { char b[16]; strcpy(b, s); }\n"
    explainer = VulnExplainer(env_config=LLMConfig(api_key=None))

    res_preview = explainer.explain(
        code,
        {"prob_vul": 0.85, "threshold": 0.5, "inference_source": "heuristic_preview"},
        mode="fallback",
    )
    _assert_valid_schema(res_preview)
    assert "静态启发式预览" in res_preview["root_cause"]

    res_colab = explainer.explain(
        code,
        {"prob_vul": 0.91, "threshold": 0.5, "inference_source": "colab_gpu"},
        mode="fallback",
    )
    _assert_valid_schema(res_colab)
    assert "Colab GPU" in res_colab["root_cause"]
