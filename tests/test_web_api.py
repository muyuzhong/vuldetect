"""End-to-end tests for the VulDetect FastAPI backend (``vuldetect.web.app``).

Uses FastAPI's TestClient with a deterministic fake detector (no torch / no GPU), a temporary
SQLite DB, the real ``diff_scanner`` and the real ``llm_explainer`` in zero-key fallback mode.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import pytest
from fastapi.testclient import TestClient

from vuldetect.web import app as app_module
from vuldetect.web import llm_explainer
from vuldetect.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-test-SECRET-should-never-leak-1234567890"

HAZARDS = ("strcpy(", "gets(", "memcpy(", "sprintf(", "free(")

VULN_CODE = """int copy_name(char *src)
{
    char buf[16];
    strcpy(buf, src);
    return buf[0];
}
"""

SAFE_CODE = """int add(int a, int b)
{
    int c = a + b;
    return c;
}
"""

FIXED_CODE = """int copy_name(char *src)
{
    char buf[16];
    strncpy(buf, src, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\\0';
    return buf[0];
}
"""

FILE_SOURCE = """#include <stdio.h>
#include <string.h>

/* helper: unsafe copy */
static int copy_name(char *src)
{
    char buf[16];
    strcpy(buf, src);
    return buf[0];
}

int add(int a, int b)
{
    return a + b;
}
"""

DIFF_TEXT = """diff --git a/src/foo.c b/src/foo.c
index 1111111..2222222 100644
--- a/src/foo.c
+++ b/src/foo.c
@@ -1,10 +1,11 @@
 #include <string.h>
 void copy(char *dst, const char *src, size_t n)
 {
-    strcpy(dst, src);
+    strncpy(dst, src, n - 1);
+    dst[n - 1] = '\\0';
 }
 
 int add(int a, int b)
 {
     return a + b;
 }
"""


class FakeDetector:
    """Deterministic stand-in for ``VulnerabilityDetector`` (same output schema)."""

    def __init__(self, delay: float = 0.0):
        self.meta = json.loads((ROOT / "checkpoints" / "best_detector" / "config.json").read_text("utf-8"))
        self.device = "cpu"
        self.threshold = 0.5
        self.calls = 0
        self.delay = delay
        self._active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def predict(self, code, threshold=None, top_k=None):
        with self._guard:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            self.calls += 1
        try:
            if self.delay:
                time.sleep(self.delay)
            thr = 0.5 if threshold is None else float(threshold)
            k = 5 if top_k is None else int(top_k)
            hazardous = any(h in code for h in HAZARDS)
            prob = 0.9 if hazardous else 0.1
            lines = code.splitlines() or [""]
            line_scores = []
            for i, ln in enumerate(lines, 1):
                raw = 0.5 if any(h in ln for h in HAZARDS) else (0.05 if ln.strip() else 0.0)
                line_scores.append({"line_no": i, "code": ln, "score": raw, "raw_score": raw / 10})
            ranked = sorted((ls for ls in line_scores if ls["score"] > 0), key=lambda d: -d["score"])[:k]
            top = [{"rank": r, **ls} for r, ls in enumerate(ranked, 1)]
            label = int(prob >= thr)
            return {
                "label": label,
                "label_text": "vulnerable" if label else "benign",
                "prob_vul": prob,
                "prob_benign": round(1 - prob, 6),
                "threshold": thr,
                "strategy": "head_tail",
                "backbone": "microsoft/unixcoder-base",
                "num_lines": len(lines),
                "full_token_len": len(code.split()),
                "truncated": False,
                "line_scores": line_scores,
                "top_suspicious_lines": top,
            }
        finally:
            with self._guard:
                self._active -= 1


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        name, data_lines = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        events.append((name, json.loads("\n".join(data_lines)) if data_lines else {}))
    return events


@pytest.fixture(autouse=True)
def no_llm_env(monkeypatch):
    """Guarantee no real LLM is ever contacted: env config has no key."""
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm_explainer, "load_llm_config_from_env", lambda: llm_explainer.LLMConfig(api_key=None))


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "history.db"


@pytest.fixture
def client(detector, db_path):
    app = create_app(
        detector=detector,
        db_path=db_path,
        load_model=False,
        explainer=llm_explainer.VulnExplainer(llm_explainer.LLMConfig(api_key=None)),
    )
    with TestClient(app) as c:
        yield c


def detect(client, code=VULN_CODE, **kw):
    r = client.post("/api/detect", json={"code": code, **kw})
    assert r.status_code == 200, r.text
    return r.json()


# ----------------------------------------------------------------------------- meta
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["model_loaded"] is True and d["device"] == "cpu"
    assert d["default_threshold"] == 0.5 and d["val_opt_threshold"] == 0.3
    assert d["run_id"] == "B2_unixcoder_custom_headtail"
    assert d["llm_env_configured"] is False
    assert {"backbone", "strategy", "llm_model", "version"} <= d.keys()


def test_model_info(client):
    d = client.get("/api/model").json()
    assert [p["key"] for p in d["threshold_presets"]] == ["high_recall", "balanced", "low_fp"]
    assert [p["threshold"] for p in d["threshold_presets"]] == [0.30, 0.50, 0.70]
    assert d["test_metrics"]["f1"] == pytest.approx(0.665591)
    assert "val_metrics" in d and d["backbone_name"] == "microsoft/unixcoder-base"


def test_model_not_loaded_returns_503(db_path):
    app = create_app(detector=None, db_path=db_path, load_model=False)
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["model_loaded"] is False
        assert h["default_threshold"] == 0.5  # read from checkpoint config even without the model
        r = c.post("/api/detect", json={"code": VULN_CODE})
        assert r.status_code == 503 and "detail" in r.json()
        assert c.get("/api/demo/cases").status_code == 200  # demo works without model


def test_index_serves_template_or_fallback(client, monkeypatch, tmp_path):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    monkeypatch.setattr(app_module, "TEMPLATES_DIR", tmp_path / "missing")
    r = client.get("/")
    assert r.status_code == 200 and "VulDetect" in r.text and "/docs" in r.text


def test_static_mount_missing_file_404(client):
    assert client.get("/static/definitely-not-here.js").status_code == 404


# ----------------------------------------------------------------------------- detect
def test_detect_vulnerable_saves_history(client):
    d = detect(client, title="strcpy 溢出")
    assert d["verdict"] == "vulnerable" and d["label"] == 1 and d["prob_vul"] == 0.9
    assert isinstance(d["history_id"], int) and d["elapsed_ms"] >= 0
    assert d["top_suspicious_lines"][0]["line_no"] == 4
    assert {"line_scores", "threshold", "num_lines", "truncated"} <= d.keys()
    row = client.get(f"/api/history/{d['history_id']}").json()
    assert row["kind"] == "detect" and row["title"] == "strcpy 溢出" and row["code"] == VULN_CODE
    assert row["result"]["prob_vul"] == 0.9 and row["verdict"] == "vulnerable"


def test_detect_threshold_topk_and_nosave(client):
    d = detect(client, threshold=0.95, top_k=1, save=False)
    assert d["verdict"] == "benign" and d["threshold"] == 0.95
    assert len(d["top_suspicious_lines"]) == 1 and d["history_id"] is None
    assert client.get("/api/history").json()["total"] == 0
    d2 = detect(client, SAFE_CODE)
    assert d2["verdict"] == "benign" and d2["threshold"] == 0.5


@pytest.mark.parametrize(
    "body",
    [{"code": ""}, {"code": "int x;", "threshold": 1.5}, {"code": "int x;", "top_k": 0}, {}],
)
def test_detect_validation(client, body):
    assert client.post("/api/detect", json=body).status_code == 422


def test_concurrent_predicts_are_serialised(db_path):
    det = FakeDetector(delay=0.05)
    app = create_app(detector=det, db_path=db_path, load_model=False)
    with TestClient(app) as c:
        with ThreadPoolExecutor(max_workers=4) as pool:
            codes = [r.status_code for r in pool.map(lambda _: c.post("/api/detect", json={"code": VULN_CODE}), range(6))]
    assert codes == [200] * 6
    assert det.calls == 6 and det.max_active == 1


# ----------------------------------------------------------------------------- file scan
def _check_file_result(d, filename="demo.c"):
    assert d["filename"] == filename and d["num_functions"] == 2
    names = [f["name"] for f in d["functions"]]
    assert names == ["copy_name", "add"]
    copy_fn = d["functions"][0]
    assert copy_fn["verdict"] == "vulnerable" and copy_fn["start_line"] == 5
    top = copy_fn["top_suspicious_lines"][0]
    assert top["file_line_no"] == 8 and "strcpy" in top["code"]
    assert all("file_line_no" in ln for ln in copy_fn["line_scores"])
    assert d["functions"][1]["verdict"] == "benign"
    s = d["summary"]
    assert s["max_prob"] == 0.9 and s["num_vulnerable"] == 1 and s["threshold"] == 0.5


def test_scan_file_json(client):
    r = client.post("/api/scan/file", json={"filename": "demo.c", "content": FILE_SOURCE})
    assert r.status_code == 200, r.text
    d = r.json()
    _check_file_result(d)
    assert isinstance(d["history_id"], int) and d["elapsed_ms"] >= 0
    row = client.get(f"/api/history/{d['history_id']}").json()
    assert row["kind"] == "file" and row["verdict"] == "vulnerable" and row["prob_vul"] == 0.9


def test_scan_file_multipart(client):
    r = client.post(
        "/api/scan/file",
        files={"file": ("demo.c", FILE_SOURCE.encode("utf-8"), "text/x-c")},
        data={"threshold": "0.5", "top_k": "3"},
    )
    assert r.status_code == 200, r.text
    _check_file_result(r.json())


def test_scan_file_rejects_bad_extension_and_empty(client):
    r = client.post("/api/scan/file", files={"file": ("evil.py", b"print(1)", "text/plain")})
    assert r.status_code == 400
    assert client.post("/api/scan/file", json={"filename": "a.txt", "content": "int x;"}).status_code == 400
    assert client.post("/api/scan/file", files={"file": ("e.c", b"   ", "text/x-c")}).status_code == 400
    assert client.post("/api/scan/file", json={"filename": "a.c", "content": ""}).status_code == 422


def test_scan_file_stream(client):
    with client.stream("POST", "/api/scan/file/stream", json={"filename": "demo.c", "content": FILE_SOURCE}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    events = parse_sse(text)
    names = [e[0] for e in events]
    assert names == ["start", "function", "function", "done"]
    assert events[0][1]["num_functions"] == 2
    fn = events[1][1]
    assert fn["name"] == "copy_name" and fn["verdict"] == "vulnerable"
    assert fn["top_suspicious_lines"][0]["file_line_no"] == 8
    done = events[-1][1]
    assert done["summary"]["num_vulnerable"] == 1 and isinstance(done["history_id"], int)
    row = client.get(f"/api/history/{done['history_id']}").json()
    assert row["kind"] == "file" and len(row["result"]["functions"]) == 2


def test_scan_file_stream_no_functions_falls_back_to_whole_file(client):
    with client.stream("POST", "/api/scan/file/stream",
                       json={"filename": "snip.c", "content": "strcpy(a, b);\n", "save": False}) as r:
        events = parse_sse("".join(r.iter_text()))
    assert [e[0] for e in events] == ["start", "function", "done"]
    assert events[1][1]["verdict"] == "vulnerable" and events[-1][1]["history_id"] is None


# ----------------------------------------------------------------------------- diff & compare
def test_scan_diff(client):
    r = client.post("/api/scan/diff", json={"diff": DIFF_TEXT})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["files"] and d["files"][0]["new_path"].endswith("src/foo.c")
    fns = {f["name"]: f for f in d["functions"]}
    assert "copy" in fns and "add" not in fns
    f = fns["copy"]
    assert f["status"] == "modified"
    assert f["before"]["prob_vul"] == 0.9 and f["before"]["verdict"] == "vulnerable"
    assert f["after"]["prob_vul"] == 0.1 and f["after"]["verdict"] == "benign"
    assert f["delta"] == pytest.approx(-0.8)
    assert d["summary"]["num_fixed"] == 1 and d["summary"]["num_introduced"] == 0
    row = client.get(f"/api/history/{d['history_id']}").json()
    assert row["kind"] == "diff" and row["code"] == DIFF_TEXT


def test_scan_diff_validation(client):
    assert client.post("/api/scan/diff", json={"diff": ""}).status_code == 422


def test_compare(client):
    r = client.post("/api/compare", json={"code_before": VULN_CODE, "code_after": FIXED_CODE, "title": "修复对比"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["before"]["verdict"] == "vulnerable" and d["after"]["verdict"] == "benign"
    assert d["delta"] == pytest.approx(-0.8) and d["verdict_change"] == "vulnerable→benign"
    row = client.get(f"/api/history/{d['history_id']}").json()
    assert row["kind"] == "compare" and row["code_after"] == FIXED_CODE and row["title"] == "修复对比"


# ----------------------------------------------------------------------------- demo
def test_demo_cases(client):
    d = client.get("/api/demo/cases").json()
    assert d["num_cases"] == 20 and sum(d["categories_summary"].values()) == 20
    first = d["cases"][0]
    assert "code" not in first and "line_scores" not in first
    assert {"case_id", "title", "category", "project", "cve_id", "cwe_id", "pair_group", "ground_truth",
            "prob_vul", "num_lines"} <= first.keys()
    tp = client.get("/api/demo/cases", params={"category": "Devign_TP"}).json()
    assert tp["num_cases"] == 3 and all(c["category"] == "Devign_TP" for c in tp["cases"])


def test_demo_case_detail_and_404(client):
    cid = client.get("/api/demo/cases").json()["cases"][0]["case_id"]
    d = client.get(f"/api/demo/cases/{cid}").json()
    assert d["case_id"] == cid and d["code"] and d["top_suspicious_lines"]
    assert client.get("/api/demo/cases/no_such_case").status_code == 404


def test_demo_pairs(client):
    pairs = client.get("/api/demo/pairs").json()
    assert len(pairs) == 3
    for p in pairs:
        assert p["before_case_id"].endswith("_before") and p["after_case_id"].endswith("_after")
        assert p["prob_before"] > p["prob_after"] and p["cve_id"].startswith("CVE-")
        assert {"pair_group", "title", "cwe_id"} <= p.keys()


# ----------------------------------------------------------------------------- explain
EXPLAIN_KEYS = {"mode_used", "model", "llm_error", "verdict_summary", "risk_level", "cwe_candidates", "root_cause",
                "risk_triggers", "fix_suggestions", "fixed_code", "attention_notes", "markdown"}


def test_explain_fallback_stored_on_history(client):
    det = detect(client)
    r = client.post("/api/explain", json={"code": VULN_CODE, "detection": det, "mode": "fallback",
                                          "history_id": det["history_id"]})
    assert r.status_code == 200, r.text
    e = r.json()
    assert EXPLAIN_KEYS <= e.keys() and e["mode_used"] == "fallback" and e["stored"] is True
    row = client.get(f"/api/history/{det['history_id']}").json()
    assert row["has_explanation"] is True and row["explanation_mode"] == "fallback"
    assert row["explanation"]["verdict_summary"] == e["verdict_summary"]
    items = client.get("/api/history").json()["items"]
    assert items[0]["has_explanation"] is True


def test_explain_auto_without_key_runs_detection_first(client, detector):
    before = detector.calls
    r = client.post("/api/explain", json={"code": VULN_CODE})
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["mode_used"] == "fallback" and detector.calls == before + 1
    assert e["detection"]["prob_vul"] == 0.9 and e["stored"] is False


def test_explain_stream(client):
    det = detect(client)
    with client.stream("POST", "/api/explain/stream",
                       json={"code": VULN_CODE, "detection": det, "mode": "fallback",
                             "history_id": det["history_id"]}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = parse_sse("".join(r.iter_text()))
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "result" and names.count("result") == 1
    assert set(names) <= {"meta", "delta", "result", "error"}
    result = events[-1][1]
    assert EXPLAIN_KEYS <= result.keys() and result["stored"] is True
    assert client.get(f"/api/history/{det['history_id']}").json()["has_explanation"] is True


def test_llm_key_never_leaks(client, db_path):
    det = detect(client)
    body = {"code": VULN_CODE, "detection": det, "mode": "fallback", "history_id": det["history_id"],
            "llm": {"api_key": SECRET, "base_url": "http://127.0.0.1:9/v1", "model": "fake-model"}}
    r1 = client.post("/api/explain", json=body)
    with client.stream("POST", "/api/explain/stream", json=body) as r2:
        t2 = "".join(r2.iter_text())
    r3 = client.post("/api/explain", json={"code": VULN_CODE, "llm": {"api_key": [SECRET]}})  # invalid → 422
    assert r1.status_code == 200 and r3.status_code == 422
    for text in (r1.text, t2, r3.text, client.get(f"/api/history/{det['history_id']}").text,
                 client.get(f"/api/history/{det['history_id']}/report.md").text):
        assert SECRET not in text
    assert SECRET.encode() not in Path(db_path).read_bytes()


def test_llm_test_without_key(client):
    d = client.post("/api/llm/test", json={}).json()
    assert d["ok"] is False and d["error"] and "api_key" not in d


def test_llm_test_with_key_uses_override_and_hides_key(client, monkeypatch):
    seen = {}

    async def fake_ping(cfg):
        seen.update(api_key=cfg.api_key, base_url=cfg.base_url, model=cfg.model)
        return {"ok": True, "latency_ms": 12.3, "model": cfg.model}

    monkeypatch.setattr(app_module, "_ping_openai_compatible", fake_ping)
    monkeypatch.delattr(llm_explainer, "test_llm_connection", raising=False)
    r = client.post("/api/llm/test", json={"api_key": SECRET, "base_url": "https://example.invalid/v1",
                                           "model": "deepseek-chat"})
    d = r.json()
    assert d["ok"] is True and d["model"] == "deepseek-chat" and d["latency_ms"] == 12.3
    assert seen == {"api_key": SECRET, "base_url": "https://example.invalid/v1", "model": "deepseek-chat"}
    assert SECRET not in r.text


# ----------------------------------------------------------------------------- history
def test_history_list_search_filter_paginate(client):
    a = detect(client, title="alpha strcpy")["history_id"]
    b = detect(client, SAFE_CODE, title="beta add")["history_id"]
    client.post("/api/compare", json={"code_before": VULN_CODE, "code_after": FIXED_CODE, "title": "gamma"})
    all_items = client.get("/api/history").json()
    assert all_items["total"] == 3 and all_items["items"][0]["title"] == "gamma"  # newest first
    item = all_items["items"][-1]
    assert {"id", "created_at", "kind", "title", "verdict", "prob_vul", "threshold", "num_lines",
            "has_explanation", "snippet"} <= item.keys()
    assert item["snippet"].startswith("int copy_name")
    assert [i["id"] for i in client.get("/api/history", params={"q": "beta"}).json()["items"]] == [b]
    assert client.get("/api/history", params={"q": "a + b"}).json()["total"] == 1  # code search
    vul = client.get("/api/history", params={"verdict": "vulnerable"}).json()
    assert vul["total"] == 1 and vul["items"][0]["id"] == a
    assert client.get("/api/history", params={"kind": "compare"}).json()["total"] == 1
    page = client.get("/api/history", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 3 and len(page["items"]) == 1 and page["items"][0]["id"] == b
    assert client.get("/api/history", params={"verdict": "bogus"}).status_code == 422
    assert client.get("/api/history", params={"kind": "bogus"}).status_code == 422


def test_history_get_delete_clear(client):
    hid = detect(client)["history_id"]
    detect(client, SAFE_CODE)
    assert client.get("/api/history/999999").status_code == 404
    assert client.delete(f"/api/history/{hid}").json()["deleted"] is True
    assert client.get(f"/api/history/{hid}").status_code == 404
    assert client.delete(f"/api/history/{hid}").status_code == 404
    assert client.delete("/api/history").status_code == 400  # needs confirm
    assert client.get("/api/history").json()["total"] == 1
    r = client.delete("/api/history", params={"confirm": "true"})
    assert r.status_code == 200 and r.json()["deleted"] is True
    assert client.get("/api/history").json()["total"] == 0


def test_history_persists_across_app_instances(detector, db_path):
    for _ in range(2):
        app = create_app(detector=detector, db_path=db_path, load_model=False)
        with TestClient(app) as c:
            detect(c)
            total = c.get("/api/history").json()["total"]
    assert total == 2


# ----------------------------------------------------------------------------- report
def _report(client, hid):
    r = client.get(f"/api/history/{hid}/report.md")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert f'vuldetect_report_{hid}.md' in r.headers["content-disposition"]
    assert "attachment" in r.headers["content-disposition"]
    return r.text


def test_report_detect_with_explanation(client):
    det = detect(client, title="报告测试")
    md = _report(client, det["history_id"])
    assert "# VulDetect 代码漏洞检测审计报告" in md and "报告测试" in md
    assert "0.9000" in md and "| 排名 | 行号 |" in md and "strcpy(buf, src);" in md
    assert "4 |     strcpy(buf, src);" in md  # numbered code listing
    assert "尚未生成 AI 解释" in md
    client.post("/api/explain", json={"code": VULN_CODE, "detection": det, "mode": "fallback",
                                      "history_id": det["history_id"]})
    md2 = _report(client, det["history_id"])
    assert "尚未生成 AI 解释" not in md2 and "解释引擎：fallback" in md2
    assert client.get("/api/history/424242/report.md").status_code == 404


def test_report_other_kinds(client):
    f = client.post("/api/scan/file", json={"filename": "demo.c", "content": FILE_SOURCE}).json()
    assert "copy_name" in _report(client, f["history_id"]) and "文件级扫描" in _report(client, f["history_id"])
    d = client.post("/api/scan/diff", json={"diff": DIFF_TEXT}).json()
    md = _report(client, d["history_id"])
    assert "补丁差分扫描" in md and "-0.8000" in md and "```diff" in md
    c = client.post("/api/compare", json={"code_before": VULN_CODE, "code_after": FIXED_CODE}).json()
    md = _report(client, c["history_id"])
    assert "修复前后对比" in md and "vulnerable→benign" in md and "strncpy" in md


def test_openapi_lists_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/api/health", "/api/model", "/api/detect", "/api/scan/file", "/api/scan/file/stream",
              "/api/scan/diff", "/api/compare", "/api/demo/cases", "/api/demo/cases/{case_id}", "/api/demo/pairs",
              "/api/explain", "/api/explain/stream", "/api/llm/test", "/api/history", "/api/history/{scan_id}",
              "/api/history/{scan_id}/report.md"):
        assert p in paths, p


# ----------------------------------------------------------------------------- default Colab zero-local-model mode
def test_default_colab_mode_startup_and_routes(tmp_path, monkeypatch):
    """Default create_app() starts instantly in colab mode with ZERO local PyTorch loading."""
    for var in ("VULDETECT_BACKEND", "VULDETECT_COLAB_SESSION", "VULDETECT_COLAB_CONFIG", "VULDETECT_COLAB_AUTH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        app_module,
        "_load_real_detector",
        lambda: (_ for _ in ()).throw(AssertionError("local PyTorch loader must never run in default colab mode")),
    )

    t0 = time.perf_counter()
    app = create_app(
        db_path=tmp_path / "colab_default.db",
        explainer=llm_explainer.VulnExplainer(llm_explainer.LLMConfig(api_key=None)),
    )
    with TestClient(app) as c:
        startup_s = time.perf_counter() - t0
        assert startup_s < 2.0

        h = c.get("/api/health").json()
        assert h["status"] == "ok" and h["model_loaded"] is True and h["model_loading"] is False
        assert h["backend"] == "colab" and h["inference_mode"] == "demo_cache_preview"
        assert h["colab_session"] is None and h["colab_connected"] is False
        assert h["demo_cache_size"] == 20 and h["local_model_loaded"] is False
        assert h["device"] == "colab:demo_cache"

        m = c.get("/api/model").json()
        assert m["backend"] == "colab" and m["inference_mode"] == "demo_cache_preview"
        assert m["local_model_loaded"] is False and m["demo_cache_size"] == 20

        # Built-in demo case hits real UniXcoder precomputed cache
        demo_case = c.get("/api/demo/cases/devign_tp_ffmpeg_mxf_index").json()
        d_cache = c.post("/api/detect", json={"code": demo_case["code"], "source": "demo"}).json()
        assert d_cache["inference_source"] == "demo_cache"
        assert d_cache["cache_case_id"] == "devign_tp_ffmpeg_mxf_index"
        assert d_cache["prob_vul"] == pytest.approx(round(float(demo_case["prob_vul"]), 6))
        assert d_cache["verdict"] == "vulnerable"

        # Custom uncached C code uses zero-local-model static heuristic preview
        d_custom = c.post("/api/detect", json={"code": VULN_CODE}).json()
        assert d_custom["inference_source"] == "heuristic_preview"
        assert d_custom["preview_notice"]
        assert d_custom["verdict"] == "vulnerable"

        # Real CVE before/after pair uses demo_cache on both sides
        pairs = c.get("/api/demo/pairs").json()
        b_case = c.get(f"/api/demo/cases/{pairs[0]['before_case_id']}").json()
        a_case = c.get(f"/api/demo/cases/{pairs[0]['after_case_id']}").json()
        cmp_res = c.post("/api/compare", json={"code_before": b_case["code"], "code_after": a_case["code"]}).json()
        assert cmp_res["inference_source"] == "demo_cache"
        assert cmp_res["before"]["inference_source"] == "demo_cache"
        assert cmp_res["after"]["inference_source"] == "demo_cache"
        assert cmp_res["delta"] < 0 and cmp_res["risk_reduced"] is True

        # File scan, SSE file stream, and diff scan propagate inference_source cleanly
        fs = c.post("/api/scan/file", json={"filename": "demo.c", "content": FILE_SOURCE}).json()
        assert fs["inference_source"] == "heuristic_preview"
        assert fs["summary"]["inference_source"] == "heuristic_preview"
        assert fs["functions"][0]["inference_source"] == "heuristic_preview"

        with c.stream("POST", "/api/scan/file/stream", json={"filename": "demo.c", "content": FILE_SOURCE}) as r:
            evs = parse_sse("".join(r.iter_text()))
        assert evs[1][1]["inference_source"] == "heuristic_preview"
        assert evs[-1][1]["inference_source"] == "heuristic_preview"

        ds = c.post("/api/scan/diff", json={"diff": DIFF_TEXT}).json()
        assert ds["inference_source"] == "heuristic_preview"
        assert ds["functions"][0]["before"]["inference_source"] == "heuristic_preview"
        assert ds["functions"][0]["after"]["inference_source"] == "heuristic_preview"


def test_colab_mode_remote_gpu_and_error_passthrough(tmp_path, monkeypatch):
    """When VULDETECT_COLAB_SESSION is set, /api/detect returns colab_gpu or degrades with colab_error."""
    import subprocess
    from vuldetect.web import colab_bridge

    monkeypatch.delenv("VULDETECT_BACKEND", raising=False)
    monkeypatch.setenv("VULDETECT_COLAB_SESSION", "gpu-t4")
    monkeypatch.setenv("VULDETECT_COLAB_CONFIG", str(tmp_path / "colab.json"))

    remote_ok = {
        "label": 1,
        "label_text": "vulnerable",
        "prob_vul": 0.94,
        "prob_benign": 0.06,
        "threshold": 0.5,
        "strategy": "head_tail",
        "backbone": "microsoft/unixcoder-base",
        "num_lines": 6,
        "full_token_len": 32,
        "truncated": False,
        "line_scores": [
            {"line_no": i, "code": ln, "score": 0.8 if i == 4 else 0.04, "raw_score": 0.1}
            for i, ln in enumerate(VULN_CODE.splitlines(), 1)
        ],
        "top_suspicious_lines": [
            {"rank": 1, "line_no": 4, "code": "    strcpy(buf, src);", "score": 0.8, "raw_score": 0.1},
        ],
        "_remote_device": "cuda",
        "_remote_gpu_name": "Tesla T4",
    }

    monkeypatch.setattr(
        colab_bridge.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout=colab_bridge.REMOTE_JSON_MARKER + json.dumps(remote_ok), stderr=""
        ),
    )

    app = create_app(db_path=tmp_path / "colab_gpu.db")
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["backend"] == "colab" and h["inference_mode"] == "colab_gpu"
        assert h["colab_session"] == "gpu-t4" and h["colab_connected"] is True

        d = c.post("/api/detect", json={"code": VULN_CODE}).json()
        assert d["inference_source"] == "colab_gpu"
        assert d["colab_session"] == "gpu-t4"
        assert d["colab_gpu_name"] == "Tesla T4"
        assert d["prob_vul"] == pytest.approx(0.94)

        # Now simulate remote failure -> HTTP 200 graceful fallback with colab_error
        monkeypatch.setattr(
            colab_bridge.subprocess,
            "run",
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="VM stopped"),
        )
        d_fb = c.post("/api/detect", json={"code": VULN_CODE}).json()
        assert d_fb["inference_source"] == "heuristic_preview"
        assert "VM stopped" in d_fb["colab_error"]
        assert d_fb["preview_notice"]
        h2 = c.get("/api/health").json()
        assert h2["colab_connected"] is False and h2["inference_mode"] == "demo_cache_preview"


def test_run_web_cli_defaults_to_colab(monkeypatch):
    import importlib.util

    monkeypatch.delenv("VULDETECT_BACKEND", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_SESSION", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_CONFIG", raising=False)

    spec = importlib.util.spec_from_file_location("run_web_mod", ROOT / "scripts" / "run_web.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args([])
    assert args.backend == "colab" and args.colab_session is None and args.colab_config is None

    args2 = mod.parse_args(["--backend", "colab", "--colab-session", "s1", "--colab-config", "/tmp/c.json", "--colab-auth", "adc"])
    assert args2.backend == "colab" and args2.colab_session == "s1" and args2.colab_config == "/tmp/c.json" and args2.colab_auth == "adc"
