"""VulDetect Web workbench — FastAPI REST + SSE backend.

App factory ``create_app(detector=None, db_path=None, load_model=True, explainer=None)``.
The module-level ``app = create_app()`` is lazy and defaults to ``VULDETECT_BACKEND=colab``
(zero local PyTorch weights: 20-case real UniXcoder cache + live remote Colab GPU bridge +
static heuristic preview). Local PyTorch model loading only occurs when explicitly opted in
via ``VULDETECT_BACKEND=local``.

Concurrency model: the detector is shared and guarded by a ``threading.Lock``; every predict
call runs in Starlette's threadpool so the event loop (and SSE streams) stays responsive.

Security: LLM runtime config (``api_key`` / ``base_url`` / ``model``) sent in request bodies
overrides environment config for that request only. It is never logged, persisted, or returned;
422 validation errors are scrubbed of raw input values for the same reason.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import dataclasses
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, AsyncIterator, Callable, Iterable, Iterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from . import __version__
from .db import HistoryDB
from .schemas import (
    CompareRequest,
    DetectRequest,
    DiffRequest,
    ExplainRequest,
    LLMOverride,
    ScanFileRequest,
)

logger = logging.getLogger("vuldetect.web")

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parents[2]
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_detector"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "vuldetect_history.db"
DEFAULT_DEMO_CASES = PROJECT_ROOT / "results" / "cases" / "web_demo_cases.json"

ALLOWED_EXTENSIONS = (".c", ".cpp", ".h", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".c++")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024

THRESHOLD_PRESETS = [
    {"key": "high_recall", "label": "高召回审计", "threshold": 0.30},
    {"key": "balanced", "label": "均衡", "threshold": 0.50},
    {"key": "low_fp", "label": "低误报门禁", "threshold": 0.70},
]

DEMO_LIST_FIELDS = (
    "case_id", "title", "category", "project", "cve_id", "cwe_id", "pair_group",
    "ground_truth", "pred_label", "prob_vul", "num_lines", "dataset",
)

FALLBACK_INDEX_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>VulDetect</title></head>
<body style="font-family:sans-serif;max-width:720px;margin:4rem auto;line-height:1.6">
<h1>VulDetect 代码漏洞检测系统</h1>
<p>前端页面 <code>templates/index.html</code> 尚未部署。后端 API 已运行：
<a href="/docs">/docs</a>（OpenAPI）、<a href="/api/health">/api/health</a>。</p>
</body></html>"""


# ---------------------------------------------------------------------------- helpers
def sse(event: str, data: Any) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _sse_response(gen: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        gen,
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


def _verdict(pred: dict[str, Any] | None) -> str | None:
    if not pred:
        return None
    if pred.get("verdict") in ("vulnerable", "benign"):
        return pred["verdict"]
    if pred.get("label_text") in ("vulnerable", "benign"):
        return pred["label_text"]
    return "vulnerable" if int(pred.get("label", 0)) == 1 else "benign"


def _num_lines(code: str | None) -> int:
    return len(code.splitlines()) if code else 0


def _elapsed_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _check_filename(filename: str) -> str:
    name = os.path.basename(filename.replace("\\", "/")) or "upload.c"
    if not name.lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型：{name}（仅支持 {', '.join(ALLOWED_EXTENSIONS)}）",
        )
    return name


def _jsonable(obj: Any) -> Any:
    """Convert dataclasses / tuples / numpy scalars to JSON-friendly structures."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item) and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            return str(obj)
    return obj


class LockedDetector:
    """Proxy that serialises ``predict`` on a shared detector (exposes ``meta``/``device``/``threshold``)."""

    def __init__(self, detector: Any, lock: threading.Lock):
        self._detector = detector
        self._lock = lock

    def predict(
        self,
        code: str,
        threshold: float | None = None,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            return self._detector.predict(code, threshold=threshold, top_k=top_k, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._detector, item)


def _aggregate_inference_meta(preds: Iterable[dict[str, Any] | None]) -> dict[str, Any]:
    """Summarize ``inference_source`` / ``preview_notice`` / ``colab_error`` across predictions."""
    sources: list[str] = []
    preview_notice: str | None = None
    colab_error: str | None = None
    colab_session: str | None = None
    for pred in preds:
        if not isinstance(pred, dict):
            continue
        src = pred.get("inference_source")
        if src:
            sources.append(str(src))
        if not preview_notice and pred.get("preview_notice"):
            preview_notice = str(pred["preview_notice"])
        if not colab_error and pred.get("colab_error"):
            colab_error = str(pred["colab_error"])
        if not colab_session and pred.get("colab_session"):
            colab_session = str(pred["colab_session"])
    unique = set(sources)
    if not unique:
        agg_source = None
    elif len(unique) == 1:
        agg_source = next(iter(unique))
    elif "heuristic_preview" in unique:
        agg_source = "heuristic_preview"
    elif "colab_gpu" in unique:
        agg_source = "colab_gpu"
    elif "colab_cpu" in unique:
        agg_source = "colab_cpu"
    elif "demo_cache" in unique:
        agg_source = "demo_cache"
    else:
        agg_source = sources[0]
    out: dict[str, Any] = {}
    if agg_source:
        out["inference_source"] = agg_source
    if preview_notice:
        out["preview_notice"] = preview_notice
    if colab_error:
        out["colab_error"] = colab_error
    if colab_session:
        out["colab_session"] = colab_session
    return out


def _normalize_function(item: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Ensure a per-function scan result carries ``verdict`` and ``file_line_no`` on every line."""
    out = dict(item)
    start = int(out.get("start_line") or 1)
    out.setdefault("label", 1 if float(out.get("prob_vul", 0.0)) >= threshold else 0)
    out["verdict"] = _verdict(out)
    out.setdefault("inference_source", "local")
    for key in ("top_suspicious_lines", "line_scores"):
        lines = out.get(key) or []
        fixed = []
        for ln in lines:
            ln = dict(ln)
            if "file_line_no" not in ln and "line_no" in ln:
                ln["file_line_no"] = start + int(ln["line_no"]) - 1
            fixed.append(ln)
        out[key] = fixed
    return out


def _file_summary(functions: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    probs = [float(f.get("prob_vul", 0.0)) for f in functions]
    vul = [f for f in functions if f.get("verdict") == "vulnerable"]
    top = max(functions, key=lambda f: float(f.get("prob_vul", 0.0)), default=None)
    summary = {
        "max_prob": round(max(probs), 6) if probs else 0.0,
        "mean_prob": round(sum(probs) / len(probs), 6) if probs else 0.0,
        "num_vulnerable": len(vul),
        "num_benign": len(functions) - len(vul),
        "num_functions": len(functions),
        "threshold": threshold,
        "most_suspicious_function": top.get("name") if top else None,
        "verdict": "vulnerable" if vul else "benign",
    }
    summary.update(_aggregate_inference_meta(functions))
    return summary


def _slim_pred(pred: dict[str, Any] | None, threshold: float) -> dict[str, Any] | None:
    if not pred:
        return None
    out = dict(pred)
    out.setdefault("label", 1 if float(out.get("prob_vul", 0.0)) >= threshold else 0)
    out["verdict"] = _verdict(out)
    out.setdefault("inference_source", "local")
    return out


# ---------------------------------------------------------------------------- Markdown report
def _md_escape_cell(text: Any) -> str:
    s = "" if text is None else str(text)
    return s.replace("|", "\\|").replace("\n", " ").replace("`", "'").strip()


def _code_block(code: str | None, start: int = 1) -> str:
    if not code:
        return "_（无代码）_\n"
    lines = code.splitlines()
    width = len(str(start + len(lines) - 1))
    body = "\n".join(f"{str(i).rjust(width)} | {ln}" for i, ln in enumerate(lines, start))
    fence = "````" if "```" in code else "```"
    return f"{fence}c\n{body}\n{fence}\n"


def _verdict_zh(v: str | None) -> str:
    return {"vulnerable": "⚠️ 疑似存在漏洞", "benign": "✅ 未见明显漏洞"}.get(v or "", "—")


def _top_lines_table(lines: list[dict[str, Any]], use_file_line: bool = False) -> str:
    if not lines:
        return "_（无可疑行）_\n"
    rows = ["| 排名 | 行号 | 注意力分数 | 代码 |", "|---:|---:|---:|---|"]
    for i, ln in enumerate(lines, 1):
        line_no = ln.get("file_line_no") if use_file_line and ln.get("file_line_no") else ln.get("line_no")
        score = ln.get("score")
        score_s = f"{float(score):.4f}" if isinstance(score, (int, float)) else "—"
        rows.append(f"| {ln.get('rank', i)} | {line_no} | {score_s} | `{_md_escape_cell(ln.get('code'))}` |")
    return "\n".join(rows) + "\n"


def _explanation_md(expl: dict[str, Any] | None) -> str:
    if not expl:
        return "_尚未生成 AI 解释，可在工作台中点击“AI 解释”后重新导出。_\n"
    if expl.get("markdown"):
        head = f"> 解释引擎：{expl.get('mode_used', '—')}（{expl.get('model', '—')}）\n\n"
        return head + str(expl["markdown"]).strip() + "\n"
    parts = [f"- **结论**：{expl.get('verdict_summary', '—')}", f"- **风险等级**：{expl.get('risk_level', '—')}"]
    if expl.get("root_cause"):
        parts.append(f"\n**根因分析**\n\n{expl['root_cause']}")
    fixes = expl.get("fix_suggestions") or []
    if fixes:
        parts.append("\n**修复建议**\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(fixes, 1)))
    if expl.get("fixed_code"):
        parts.append("\n**修复后代码**\n\n```c\n" + str(expl["fixed_code"]).rstrip() + "\n```")
    return "\n".join(parts) + "\n"


def build_markdown_report(row: dict[str, Any], model_meta: dict[str, Any] | None = None) -> str:
    """Render a Chinese audit report (Markdown) for one history row."""
    meta = model_meta or {}
    res = row.get("result") or {}
    kind = row.get("kind")
    kind_zh = {"detect": "函数级检测", "file": "文件级扫描", "diff": "补丁差分扫描", "compare": "修复前后对比"}.get(
        kind, kind
    )
    thr = row.get("threshold")
    prob = row.get("prob_vul")
    out: list[str] = [
        f"# VulDetect 代码漏洞检测审计报告 #{row.get('id')}",
        "",
        "## 1. 基本信息",
        "",
        "| 项目 | 内容 |",
        "|---|---|",
        f"| 报告编号 | {row.get('id')} |",
        f"| 检测时间 | {row.get('created_at')} |",
        f"| 检测类型 | {kind_zh} |",
        f"| 标题 | {_md_escape_cell(row.get('title') or '未命名')} |",
        f"| 来源 | {_md_escape_cell(row.get('source') or '—')} |",
        f"| 检测模型 | {_md_escape_cell(meta.get('backbone_name') or res.get('backbone') or '—')}"
        f"（{_md_escape_cell(meta.get('strategy_label') or res.get('strategy') or '—')}） |",
        *(
            [f"| 推理来源 | {_md_escape_cell(res.get('inference_source'))} |"]
            if res.get("inference_source")
            else []
        ),
        f"| 判定阈值 | {thr if thr is not None else '—'} |",
        f"| 代码行数 | {row.get('num_lines') if row.get('num_lines') is not None else '—'} |",
        "",
        "## 2. 检测结论",
        "",
        f"- **判定**：{_verdict_zh(row.get('verdict'))}",
        f"- **漏洞概率 prob_vul**：{prob:.4f}" if isinstance(prob, (int, float)) else "- **漏洞概率 prob_vul**：—",
        "",
    ]

    if kind == "detect":
        if res.get("truncated"):
            out += [f"> 注意：函数共 {res.get('full_token_len')} 个 token，超过模型窗口，已采用 Head+Tail 截断策略。", ""]
        out += ["## 3. 注意力 Top-K 可疑代码行", "", _top_lines_table(res.get("top_suspicious_lines") or []),
                "## 4. 被测代码", "", _code_block(row.get("code"))]
    elif kind == "file":
        funcs = res.get("functions") or []
        out += [f"## 3. 函数扫描结果（共 {len(funcs)} 个函数，文件 `{_md_escape_cell(res.get('filename'))}`）", "",
                "| # | 函数 | 行范围 | prob_vul | 判定 |", "|---:|---|---|---:|---|"]
        for i, f in enumerate(funcs, 1):
            out.append(
                f"| {i} | `{_md_escape_cell(f.get('name'))}` | {f.get('start_line')}–{f.get('end_line')} | "
                f"{float(f.get('prob_vul', 0)):.4f} | {_verdict_zh(f.get('verdict'))} |"
            )
        out.append("")
        flagged = [f for f in funcs if f.get("verdict") == "vulnerable"]
        if flagged:
            out += ["## 4. 可疑函数 Top-K 行（文件行号）", ""]
            for f in flagged:
                out += [f"### `{_md_escape_cell(f.get('name'))}`（prob_vul={float(f.get('prob_vul', 0)):.4f}）", "",
                        _top_lines_table(f.get("top_suspicious_lines") or [], use_file_line=True)]
        out += ["## 5. 被测文件", "", _code_block(row.get("code"))]
    elif kind == "diff":
        funcs = res.get("functions") or []
        out += [f"## 3. 变更函数风险变化（共 {len(funcs)} 个）", "",
                "| # | 文件 | 函数 | 状态 | 修改前 | 修改后 | Δ |", "|---:|---|---|---|---:|---:|---:|"]
        for i, f in enumerate(funcs, 1):
            b, a = f.get("before") or {}, f.get("after") or {}
            pb = f"{float(b['prob_vul']):.4f}" if b.get("prob_vul") is not None else "—"
            pa = f"{float(a['prob_vul']):.4f}" if a.get("prob_vul") is not None else "—"
            d = f.get("delta")
            ds = f"{float(d):+.4f}" if isinstance(d, (int, float)) else "—"
            out.append(f"| {i} | `{_md_escape_cell(f.get('file'))}` | `{_md_escape_cell(f.get('name'))}` | "
                       f"{f.get('status')} | {pb} | {pa} | {ds} |")
        out += ["", "## 4. 补丁内容", "", "```diff\n" + (row.get("code") or "").rstrip() + "\n```", ""]
    elif kind == "compare":
        b, a = res.get("before") or {}, res.get("after") or {}
        d = res.get("delta")
        out += ["## 3. 修复前后对比", "", "| 版本 | prob_vul | 判定 |", "|---|---:|---|",
                f"| 修复前 | {float(b.get('prob_vul', 0)):.4f} | {_verdict_zh(_verdict(b))} |",
                f"| 修复后 | {float(a.get('prob_vul', 0)):.4f} | {_verdict_zh(_verdict(a))} |", "",
                f"- 概率变化 Δ = {float(d):+.4f}" if isinstance(d, (int, float)) else "- 概率变化 Δ = —",
                f"- 判定变化：{res.get('verdict_change', '—')}", "",
                "### 修复前 Top-K 可疑行", "", _top_lines_table(b.get("top_suspicious_lines") or []),
                "### 修复后 Top-K 可疑行", "", _top_lines_table(a.get("top_suspicious_lines") or []),
                "## 4. 修复前代码", "", _code_block(row.get("code")),
                "## 5. 修复后代码", "", _code_block(row.get("code_after"))]

    out += ["## AI 漏洞解释", "", _explanation_md(row.get("explanation")), "---", "",
            f"_本报告由 VulDetect v{__version__} 自动生成；深度学习检测结果仅供安全审计参考，请结合人工复核。_", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------- lazy module imports
def _import_diff_scanner():
    from . import diff_scanner  # owned by `scanner`

    return diff_scanner


def _import_llm_explainer():
    from . import llm_explainer  # owned by `explainer`

    return llm_explainer


def _load_real_detector() -> Any:
    """Explicit opt-in local PyTorch detector loader (ONLY used when VULDETECT_BACKEND=local)."""
    from vuldetect.inference import load_detector

    checkpoint = os.environ.get("VULDETECT_CHECKPOINT") or str(DEFAULT_CHECKPOINT)
    device = os.environ.get("VULDETECT_DEVICE") or "cpu"
    return load_detector(checkpoint_dir=checkpoint, device=device)


def _resolve_backend_name(backend: str | None = None) -> str:
    raw = (backend if backend is not None else os.environ.get("VULDETECT_BACKEND", "colab")) or "colab"
    norm = str(raw).strip().lower()
    return "local" if norm == "local" else "colab"


# ---------------------------------------------------------------------------- app factory
def create_app(
    detector: Any = None,
    db_path: str | os.PathLike | None = None,
    load_model: bool = True,
    explainer: Any = None,
    demo_cases_path: str | os.PathLike | None = None,
    backend: str | None = None,
    colab_session: str | None = None,
    colab_config: str | os.PathLike | None = None,
) -> FastAPI:
    """Build the VulDetect FastAPI application.

    Args:
        detector: pre-built detector (any object with ``predict(code, threshold, top_k)``,
            ``meta`` and ``device``). When ``None`` and ``load_model`` is true:
            - ``backend="colab"`` (default): instantiates ``ColabRemoteDetector`` immediately
              (zero local PyTorch weights, 20-case UniXcoder cache + remote Colab GPU bridge).
            - ``backend="local"``: lazily loads local PyTorch ``VulnerabilityDetector`` in a
              background thread (respecting ``VULDETECT_DEVICE`` and ``VULDETECT_CHECKPOINT``).
        db_path: SQLite path (default ``$VULDETECT_DB`` or ``<root>/data/vuldetect_history.db``).
        load_model: initialize the configured detector at startup when ``detector`` is not supplied.
        explainer: ``VulnExplainer``-compatible object; default built lazily from env.
        demo_cases_path: override for ``results/cases/web_demo_cases.json``.
        backend: ``"colab"`` (default, via ``VULDETECT_BACKEND``) or ``"local"``.
        colab_session: optional override for ``VULDETECT_COLAB_SESSION``.
        colab_config: optional override for ``VULDETECT_COLAB_CONFIG``.
    """

    resolved_db = Path(db_path or os.environ.get("VULDETECT_DB") or DEFAULT_DB_PATH)
    demo_path = Path(demo_cases_path or DEFAULT_DEMO_CASES)
    configured_backend = backend

    state: dict[str, Any] = {
        "detector": detector,
        "backend": _resolve_backend_name(configured_backend),
        "load_error": None,
        "loading": False,
        "explainer": explainer,
        "db": None,
        "demo": None,
    }
    predict_lock = threading.Lock()

    def _background_load_local() -> None:
        t0 = time.perf_counter()
        try:
            det = _load_real_detector()
            state["detector"] = det
            logger.warning("VulDetect local detector loaded in %.1fs on %s", time.perf_counter() - t0, det.device)
        except Exception as exc:  # noqa: BLE001
            state["load_error"] = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to load local detector")
        finally:
            state["loading"] = False

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["db"] = HistoryDB(resolved_db)
        active_backend = _resolve_backend_name(configured_backend)
        state["backend"] = active_backend
        if state["detector"] is None and load_model:
            if active_backend == "colab":
                try:
                    from .colab_bridge import create_colab_detector

                    det = create_colab_detector(
                        session_name=colab_session,
                        config_path=colab_config,
                        demo_cases_path=demo_path,
                    )
                    state["detector"] = det
                    status = det.runtime_status()
                    logger.info(
                        "VulDetect Colab bridge ready (mode=%s, session=%s, demo_cache=%d, local_model_loaded=False)",
                        status["mode"],
                        status["colab_session"],
                        status["demo_cache_size"],
                    )
                except Exception as exc:  # noqa: BLE001
                    state["load_error"] = f"{type(exc).__name__}: {exc}"
                    logger.exception("Failed to initialize ColabRemoteDetector")
            else:
                # Explicit local opt-in only: load off the event loop so UI/health respond immediately.
                state["loading"] = True
                threading.Thread(
                    target=_background_load_local, name="vuldetect-model-loader", daemon=True
                ).start()
        yield

    app = FastAPI(
        title="VulDetect 代码漏洞检测系统 API",
        version=__version__,
        description="基于深度学习（UniXcoder 微调）与预训练大语言模型的 C/C++ 函数级漏洞检测与 AI 解释服务。",
        lifespan=lifespan,
    )
    app.state.vd = state

    # ------------------------------------------------------------------ error handling
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_req: Request, exc: RequestValidationError):
        # Strip raw `input`/`ctx` values: they may contain an LLM API key.
        errors = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    # ------------------------------------------------------------------ dependencies
    def get_db() -> HistoryDB:
        if state["db"] is None:  # app used without lifespan (should not happen with TestClient ctx)
            state["db"] = HistoryDB(resolved_db)
        return state["db"]

    def get_detector() -> LockedDetector:
        det = state["detector"]
        if det is None:
            if state["loading"]:
                msg = "检测模型正在加载中（CPU 首次加载约需数十秒），请稍后重试"
            elif state["load_error"]:
                msg = f"检测模型加载失败：{state['load_error']}"
            else:
                msg = "检测模型未加载（已禁用模型加载）"
            raise HTTPException(status_code=503, detail=msg)
        return LockedDetector(det, predict_lock)

    def model_meta() -> dict[str, Any]:
        det = state["detector"]
        meta = getattr(det, "meta", None) if det is not None else None
        if isinstance(meta, dict) and meta:
            return meta
        ckpt = Path(os.environ.get("VULDETECT_CHECKPOINT") or DEFAULT_CHECKPOINT)
        return _read_json(ckpt / "config.json") or {}

    def default_threshold() -> float:
        return float(model_meta().get("threshold", 0.5))

    def get_demo() -> dict[str, Any]:
        if state["demo"] is None:
            data = _read_json(demo_path)
            if data is None:
                raise HTTPException(status_code=404, detail=f"演示用例文件不存在：{demo_path.name}")
            state["demo"] = data
        return state["demo"]

    def get_explainer():
        if state["explainer"] is None:
            try:
                mod = _import_llm_explainer()
            except ImportError as exc:
                raise HTTPException(status_code=503, detail=f"LLM 解释模块不可用：{exc}") from exc
            state["explainer"] = mod.VulnExplainer(mod.load_llm_config_from_env())
        return state["explainer"]

    def env_llm_config():
        try:
            mod = _import_llm_explainer()
            return mod, mod.load_llm_config_from_env()
        except Exception:  # noqa: BLE001
            return None, None

    def resolve_llm_config(override: LLMOverride | None):
        """Merge request-level LLM config over env config. Result lives only for this request."""
        mod, env_cfg = env_llm_config()
        if mod is None:
            return None
        if override is None:
            return env_cfg
        updates = {k: v.strip() for k, v in override.model_dump().items() if isinstance(v, str) and v.strip()}
        if not updates:
            return env_cfg
        if env_cfg is None:
            return mod.LLMConfig(**updates)
        return dataclasses.replace(env_cfg, **updates)

    async def run_predict(det: LockedDetector, code: str, threshold: float, top_k: int) -> dict[str, Any]:
        try:
            return _jsonable(await run_in_threadpool(det.predict, code, threshold, top_k))
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("predict failed")
            raise HTTPException(status_code=500, detail=f"模型推理失败：{type(exc).__name__}: {exc}") from exc

    async def run_sync(fn: Callable, *args, **kwargs):
        try:
            return _jsonable(await run_in_threadpool(fn, *args, **kwargs))
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("scan failed")
            raise HTTPException(status_code=500, detail=f"扫描失败：{type(exc).__name__}: {exc}") from exc

    def _save(**kwargs) -> int | None:
        try:
            return get_db().add_scan(**kwargs)
        except Exception:  # noqa: BLE001
            logger.exception("failed to save history")
            return None

    def _runtime_info() -> dict[str, Any]:
        det = state["detector"]
        if det is not None and callable(getattr(det, "runtime_status", None)):
            rs = dict(det.runtime_status())
            return {
                "backend": rs.get("backend", "colab"),
                "inference_mode": rs.get("mode", "demo_cache_preview"),
                "colab_session": rs.get("colab_session"),
                "colab_config": rs.get("colab_config"),
                "colab_connected": bool(rs.get("colab_connected", False)),
                "colab_available": bool(rs.get("colab_available", False)),
                "colab_gpu_name": rs.get("colab_gpu_name"),
                "colab_error": rs.get("colab_error"),
                "demo_cache_size": int(rs.get("demo_cache_size", 0)),
                "local_model_loaded": bool(rs.get("local_model_loaded", False)),
                "device": str(rs.get("device") or getattr(det, "device", "colab:demo_cache")),
            }

        demo_cnt = 0
        try:
            demo_data = state["demo"] or _read_json(demo_path)
            if isinstance(demo_data, dict):
                demo_cnt = len(demo_data.get("cases") or [])
        except Exception:  # noqa: BLE001
            demo_cnt = 0

        if det is None:
            return {
                "backend": state["backend"],
                "inference_mode": "unloaded",
                "colab_session": None,
                "colab_config": None,
                "colab_connected": False,
                "colab_available": False,
                "colab_gpu_name": None,
                "colab_error": None,
                "demo_cache_size": demo_cnt,
                "local_model_loaded": False,
                "device": str(os.environ.get("VULDETECT_DEVICE") or "cpu"),
            }

        is_local_torch = type(det).__module__.startswith("vuldetect.inference")
        return {
            "backend": "local",
            "inference_mode": "local",
            "colab_session": None,
            "colab_config": None,
            "colab_connected": False,
            "colab_available": False,
            "colab_gpu_name": None,
            "colab_error": None,
            "demo_cache_size": demo_cnt,
            "local_model_loaded": is_local_torch,
            "device": str(getattr(det, "device", None) or os.environ.get("VULDETECT_DEVICE") or "cpu"),
        }

    # ------------------------------------------------------------------ meta endpoints
    @app.get("/api/health", tags=["meta"])
    async def health():
        det = state["detector"]
        meta = model_meta()
        rt = _runtime_info()
        _mod, env_cfg = env_llm_config()
        return {
            "status": "ok",
            "model_loaded": det is not None,
            "model_loading": bool(state["loading"]),
            "load_error": state["load_error"],
            "device": rt["device"],
            "backend": rt["backend"],
            "inference_mode": rt["inference_mode"],
            "colab_session": rt["colab_session"],
            "colab_config": rt["colab_config"],
            "colab_connected": rt["colab_connected"],
            "colab_available": rt["colab_available"],
            "colab_gpu_name": rt["colab_gpu_name"],
            "colab_error": rt["colab_error"],
            "demo_cache_size": rt["demo_cache_size"],
            "local_model_loaded": rt["local_model_loaded"],
            "run_id": meta.get("run_id"),
            "backbone": meta.get("backbone_name"),
            "strategy": meta.get("strategy_label") or meta.get("strategy"),
            "default_threshold": float(meta.get("threshold", 0.5)),
            "val_opt_threshold": float(meta.get("val_opt_threshold", 0.3)),
            "llm_env_configured": bool(env_cfg is not None and getattr(env_cfg, "api_key", None)),
            "llm_model": getattr(env_cfg, "model", None) if env_cfg is not None else None,
            "llm_base_url": getattr(env_cfg, "base_url", None) if env_cfg is not None else None,
            "version": __version__,
        }

    @app.get("/api/model", tags=["meta"])
    async def model_info():
        meta = model_meta()
        rt = _runtime_info()
        keys = (
            "run_id", "backbone_name", "strategy", "strategy_label", "pooling", "hierarchical", "max_length",
            "stride", "max_chunks", "hidden_size", "classifier_hidden_size", "dropout", "unixcoder_mode",
            "threshold", "val_opt_threshold", "best_epoch", "val_metrics", "test_metrics", "saved_dtype",
            "created_at",
        )
        info = {k: meta.get(k) for k in keys if k in meta}
        info["threshold_presets"] = THRESHOLD_PRESETS
        info["model_loaded"] = state["detector"] is not None
        info["device"] = rt["device"]
        info["backend"] = rt["backend"]
        info["inference_mode"] = rt["inference_mode"]
        info["colab_session"] = rt["colab_session"]
        info["colab_connected"] = rt["colab_connected"]
        info["colab_available"] = rt["colab_available"]
        info["colab_gpu_name"] = rt["colab_gpu_name"]
        info["demo_cache_size"] = rt["demo_cache_size"]
        info["local_model_loaded"] = rt["local_model_loaded"]
        return info

    # ------------------------------------------------------------------ detection
    @app.post("/api/detect", tags=["detect"])
    async def detect(body: DetectRequest):
        det = get_detector()
        thr = body.threshold if body.threshold is not None else default_threshold()
        t0 = time.perf_counter()
        pred = await run_predict(det, body.code, thr, body.top_k)
        elapsed = _elapsed_ms(t0)
        verdict = _verdict(pred)
        pred.setdefault("inference_source", "local")
        pred.update({"verdict": verdict, "elapsed_ms": elapsed})
        history_id = None
        if body.save:
            history_id = _save(
                kind="detect", title=body.title or _auto_title(body.code), source=body.source, code=body.code,
                result=pred, threshold=thr, prob_vul=pred.get("prob_vul"), verdict=verdict,
                num_lines=pred.get("num_lines", _num_lines(body.code)),
            )
        pred["history_id"] = history_id
        return pred

    async def _parse_scan_file_request(request: Request) -> ScanFileRequest:
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="缺少上传文件字段 file")
            filename = _check_filename(getattr(upload, "filename", None) or "upload.c")
            raw = await upload.read()
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="文件过大（上限 2MB）")
            content = _decode_bytes(raw)
            if not content.strip():
                raise HTTPException(status_code=400, detail="上传文件为空")
            fields: dict[str, Any] = {"filename": filename, "content": content}
            for key in ("threshold", "top_k", "save"):
                val = form.get(key)
                if isinstance(val, str) and val.strip() != "":
                    fields[key] = val
            try:
                return ScanFileRequest(**fields)
            except ValidationError as exc:
                raise RequestValidationError(exc.errors()) from exc
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="请求体需为 JSON 或 multipart/form-data") from exc
        try:
            req = ScanFileRequest(**(payload if isinstance(payload, dict) else {}))
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc
        req.filename = _check_filename(req.filename)
        return req

    @app.post("/api/scan/file", tags=["scan"])
    async def scan_file(request: Request):
        req = await _parse_scan_file_request(request)
        det = get_detector()
        ds = _import_diff_scanner()
        thr = req.threshold if req.threshold is not None else default_threshold()
        t0 = time.perf_counter()
        raw = await run_sync(ds.scan_source, det, req.content, thr, req.top_k)
        functions = [_normalize_function(f, thr) for f in raw]
        summary = _file_summary(functions, thr)
        result = {"filename": req.filename, "num_functions": len(functions), "functions": functions,
                  "summary": summary, "elapsed_ms": _elapsed_ms(t0)}
        result.update(_aggregate_inference_meta(functions))
        history_id = None
        if req.save:
            history_id = _save(
                kind="file", title=req.filename, source="upload", code=req.content, result=result, threshold=thr,
                prob_vul=summary["max_prob"], verdict=summary["verdict"], num_lines=_num_lines(req.content),
            )
        result["history_id"] = history_id
        return result

    @app.post("/api/scan/file/stream", tags=["scan"])
    async def scan_file_stream(request: Request):
        req = await _parse_scan_file_request(request)
        det = get_detector()
        ds = _import_diff_scanner()
        thr = req.threshold if req.threshold is not None else default_threshold()
        try:
            spans = await run_in_threadpool(ds.extract_functions, req.content)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"函数抽取失败：{exc}") from exc
        units = [(s.name, int(s.start_line), int(s.end_line), s.code, getattr(s, "signature", "")) for s in spans]
        if not units:  # no function found → treat whole file as one snippet
            n = max(1, _num_lines(req.content))
            units = [(f"<{req.filename}>", 1, n, req.content, "")]

        async def gen() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            yield sse("start", {"filename": req.filename, "num_functions": len(units), "threshold": thr})
            functions: list[dict[str, Any]] = []
            for idx, (name, start, end, code, sig) in enumerate(units):
                if await request.is_disconnected():
                    return
                try:
                    pred = _jsonable(await run_in_threadpool(det.predict, code, thr, req.top_k))
                except Exception as exc:  # noqa: BLE001
                    yield sse("error", {"message": f"函数 {name} 推理失败：{type(exc).__name__}: {exc}",
                                        "index": idx})
                    continue
                item = _normalize_function(
                    {**pred, "name": name, "start_line": start, "end_line": end, "signature": sig, "code": code}, thr)
                item["index"] = idx
                functions.append(item)
                yield sse("function", item)
            summary = _file_summary(functions, thr)
            inf_meta = _aggregate_inference_meta(functions)
            result = {"filename": req.filename, "num_functions": len(functions), "functions": functions,
                      "summary": summary, "elapsed_ms": _elapsed_ms(t0), **inf_meta}
            history_id = None
            if req.save:
                history_id = _save(
                    kind="file", title=req.filename, source="upload", code=req.content, result=result,
                    threshold=thr, prob_vul=summary["max_prob"], verdict=summary["verdict"],
                    num_lines=_num_lines(req.content),
                )
            yield sse("done", {"summary": summary, "history_id": history_id, "elapsed_ms": result["elapsed_ms"],
                               "filename": req.filename, "num_functions": len(functions), **inf_meta})

        return _sse_response(gen())

    @app.post("/api/scan/diff", tags=["scan"])
    async def scan_diff(body: DiffRequest):
        det = get_detector()
        ds = _import_diff_scanner()
        thr = body.threshold if body.threshold is not None else default_threshold()
        t0 = time.perf_counter()
        try:
            patches = ds.parse_unified_diff(body.diff)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"无法解析 unified diff：{exc}") from exc
        raw = await run_sync(ds.scan_diff, det, body.diff, thr, body.top_k)
        functions = []
        for f in raw:
            item = dict(f)
            item["before"] = _slim_pred(item.get("before"), thr)
            item["after"] = _slim_pred(item.get("after"), thr)
            if item.get("delta") is None and item["before"] and item["after"]:
                item["delta"] = round(float(item["after"]["prob_vul"]) - float(item["before"]["prob_vul"]), 6)
            functions.append(item)
        files = []
        for p in patches:
            fn_count = sum(1 for f in functions if f.get("file") in (p.new_path, p.old_path))
            files.append({"old_path": p.old_path, "new_path": p.new_path, "num_hunks": len(p.hunks or []),
                          "num_functions": fn_count})
        after_probs = [float(f["after"]["prob_vul"]) for f in functions if f.get("after")]
        deltas = [float(f["delta"]) for f in functions if isinstance(f.get("delta"), (int, float))]
        introduced = sum(1 for f in functions if f.get("after") and f["after"]["verdict"] == "vulnerable"
                         and (not f.get("before") or f["before"]["verdict"] == "benign"))
        fixed = sum(1 for f in functions if f.get("before") and f["before"]["verdict"] == "vulnerable"
                    and (not f.get("after") or f["after"]["verdict"] == "benign"))
        num_vul_after = sum(1 for f in functions if f.get("after") and f["after"]["verdict"] == "vulnerable")
        inf_meta = _aggregate_inference_meta(
            pred for f in functions for pred in (f.get("before"), f.get("after"))
        )
        summary = {
            "num_files": len(files),
            "num_functions": len(functions),
            "num_vulnerable_after": num_vul_after,
            "num_introduced": introduced,
            "num_fixed": fixed,
            "max_prob_after": round(max(after_probs), 6) if after_probs else None,
            "max_delta": round(max(deltas), 6) if deltas else None,
            "min_delta": round(min(deltas), 6) if deltas else None,
            "threshold": thr,
            "verdict": "vulnerable" if num_vul_after else "benign",
            **inf_meta,
        }
        result = {"files": files, "functions": functions, "summary": summary, "elapsed_ms": _elapsed_ms(t0), **inf_meta}
        history_id = None
        if body.save:
            title = body.title or (f"补丁扫描：{files[0]['new_path']}" + (f" 等 {len(files)} 个文件" if len(files) > 1 else "")
                                   if files else "补丁扫描")
            history_id = _save(
                kind="diff", title=title, source="diff", code=body.diff, result=result, threshold=thr,
                prob_vul=summary["max_prob_after"], verdict=summary["verdict"], num_lines=_num_lines(body.diff),
            )
        result["history_id"] = history_id
        return result

    @app.post("/api/compare", tags=["detect"])
    async def compare(body: CompareRequest):
        det = get_detector()
        thr = body.threshold if body.threshold is not None else default_threshold()
        t0 = time.perf_counter()
        before = await run_predict(det, body.code_before, thr, body.top_k)
        after = await run_predict(det, body.code_after, thr, body.top_k)
        before.setdefault("inference_source", "local")
        after.setdefault("inference_source", "local")
        before["verdict"], after["verdict"] = _verdict(before), _verdict(after)
        delta = round(float(after["prob_vul"]) - float(before["prob_vul"]), 6)
        inf_meta = _aggregate_inference_meta((before, after))
        result = {
            "before": before,
            "after": after,
            "delta": delta,
            "verdict_change": f"{before['verdict']}→{after['verdict']}",
            "risk_reduced": delta < 0,
            "threshold": thr,
            "elapsed_ms": _elapsed_ms(t0),
            **inf_meta,
        }
        history_id = None
        if body.save:
            history_id = _save(
                kind="compare", title=body.title or ("修复前后对比：" + _auto_title(body.code_before)), source="compare",
                code=body.code_before, code_after=body.code_after, result=result, threshold=thr,
                prob_vul=after.get("prob_vul"), verdict=after["verdict"], num_lines=after.get("num_lines"),
            )
        result["history_id"] = history_id
        return result

    # ------------------------------------------------------------------ demo cases
    @app.get("/api/demo/cases", tags=["demo"])
    async def demo_cases(category: str | None = Query(None)):
        data = get_demo()
        cases = data.get("cases", [])
        if category:
            cases = [c for c in cases if c.get("category") == category]
        return {
            "num_cases": len(cases),
            "categories_summary": data.get("categories_summary", {}),
            "detector_model": data.get("detector_model"),
            "cases": [{k: c.get(k) for k in DEMO_LIST_FIELDS} for c in cases],
        }

    @app.get("/api/demo/cases/{case_id}", tags=["demo"])
    async def demo_case(case_id: str):
        for c in get_demo().get("cases", []):
            if c.get("case_id") == case_id:
                return c
        raise HTTPException(status_code=404, detail=f"演示用例不存在：{case_id}")

    @app.get("/api/demo/pairs", tags=["demo"])
    async def demo_pairs():
        groups: dict[str, dict[str, Any]] = {}
        for c in get_demo().get("cases", []):
            pg = c.get("pair_group")
            if not pg:
                continue
            g = groups.setdefault(pg, {"pair_group": pg, "title": None, "cve_id": c.get("cve_id"),
                                       "cwe_id": c.get("cwe_id"), "project": c.get("project"),
                                       "before_case_id": None, "after_case_id": None,
                                       "prob_before": None, "prob_after": None})
            cat = str(c.get("category", ""))
            if cat.endswith("Before"):
                g["before_case_id"], g["prob_before"] = c.get("case_id"), c.get("prob_vul")
                g["title"] = c.get("title")
            elif cat.endswith("After"):
                g["after_case_id"], g["prob_after"] = c.get("case_id"), c.get("prob_vul")
                g["title"] = g["title"] or c.get("title")
            g["cve_id"] = g["cve_id"] or c.get("cve_id")
            g["cwe_id"] = g["cwe_id"] or c.get("cwe_id")
        pairs = []
        for g in groups.values():
            if g["prob_before"] is not None and g["prob_after"] is not None:
                g["delta"] = round(float(g["prob_after"]) - float(g["prob_before"]), 6)
            pairs.append(g)
        return pairs

    # ------------------------------------------------------------------ AI explanation
    async def _prepare_explain(body: ExplainRequest) -> dict[str, Any]:
        detection = body.detection
        if not detection and body.history_id is not None:
            row = get_db().get(body.history_id)
            if row and row.get("kind") == "detect" and isinstance(row.get("result"), dict):
                detection = row["result"]
        if not detection:
            det = get_detector()
            thr = body.threshold if body.threshold is not None else default_threshold()
            detection = await run_predict(det, body.code, thr, body.top_k)
            detection["verdict"] = _verdict(detection)
        return detection

    def _store_explanation(history_id: int | None, result: dict[str, Any]) -> bool:
        if history_id is None:
            return False
        try:
            return get_db().set_explanation(history_id, result, result.get("mode_used"))
        except Exception:  # noqa: BLE001
            logger.exception("failed to store explanation")
            return False

    @app.post("/api/explain", tags=["explain"])
    async def explain(body: ExplainRequest):
        expl = get_explainer()
        detection = await _prepare_explain(body)
        cfg = resolve_llm_config(body.llm)
        try:
            result = _jsonable(await run_in_threadpool(expl.explain, body.code, detection, body.mode, cfg))
        except Exception as exc:  # noqa: BLE001
            logger.error("explain failed: %s", type(exc).__name__)
            raise HTTPException(status_code=502, detail=f"解释生成失败：{type(exc).__name__}") from exc
        result["stored"] = _store_explanation(body.history_id, result)
        det_summary = {k: detection.get(k) for k in ("prob_vul", "label", "verdict", "threshold")}
        if "inference_source" in detection:
            det_summary["inference_source"] = detection.get("inference_source")
        result["detection"] = det_summary
        return result

    @app.post("/api/explain/stream", tags=["explain"])
    async def explain_stream(body: ExplainRequest, request: Request):
        expl = get_explainer()
        detection = await _prepare_explain(body)
        cfg = resolve_llm_config(body.llm)

        async def gen() -> AsyncIterator[str]:
            got_result = False
            try:
                iterator: Iterator[dict] = expl.stream_explain(body.code, detection, body.mode, cfg)
                async for ev in iterate_in_threadpool(iterator):
                    if await request.is_disconnected():
                        return
                    name = ev.get("event", "delta") if isinstance(ev, dict) else "delta"
                    data = _jsonable(ev.get("data") if isinstance(ev, dict) else {"text": str(ev)})
                    if name == "result" and isinstance(data, dict):
                        got_result = True
                        data["stored"] = await run_in_threadpool(_store_explanation, body.history_id, data)
                    yield sse(name, data)
            except Exception as exc:  # noqa: BLE001
                logger.error("explain stream failed: %s", type(exc).__name__)
                yield sse("error", {"message": f"解释生成失败：{type(exc).__name__}"})
            if not got_result:
                # Contract: always end with exactly one result → fall back to the static engine.
                try:
                    data = _jsonable(await run_in_threadpool(expl.analyze_static, body.code, detection))
                    data["stored"] = await run_in_threadpool(_store_explanation, body.history_id, data)
                    yield sse("result", data)
                except Exception as exc:  # noqa: BLE001
                    yield sse("error", {"message": f"兜底解释失败：{type(exc).__name__}"})

        return _sse_response(gen())

    @app.post("/api/llm/test", tags=["explain"])
    async def llm_test(body: LLMOverride):
        cfg = resolve_llm_config(body)
        if cfg is None or not getattr(cfg, "api_key", None):
            return {"ok": False, "model": getattr(cfg, "model", None), "latency_ms": None,
                    "error": "未配置 API Key（可在设置中填写，或在环境变量 OPENAI_API_KEY 中配置）"}
        mod = _import_llm_explainer()
        tester = getattr(mod, "test_llm_connection", None)
        t0 = time.perf_counter()
        try:
            if callable(tester):
                res = await run_in_threadpool(tester, cfg)
                res = dict(res) if isinstance(res, dict) else {"ok": bool(res)}
            else:
                res = await _ping_openai_compatible(cfg)
        except Exception as exc:  # noqa: BLE001
            res = {"ok": False, "error": f"{type(exc).__name__}: {_scrub(str(exc), cfg.api_key)}"}
        res.setdefault("latency_ms", _elapsed_ms(t0))
        res["model"] = res.get("model") or cfg.model
        res.pop("api_key", None)
        if res.get("error"):
            res["error"] = _scrub(str(res["error"]), cfg.api_key)
        res.setdefault("error", None)
        return res

    # ------------------------------------------------------------------ history
    @app.get("/api/history", tags=["history"])
    async def history_list(
        q: str | None = Query(None, max_length=200),
        verdict: str | None = Query(None, pattern="^(vulnerable|benign)$"),
        kind: str | None = Query(None, pattern="^(detect|file|diff|compare)$"),
        limit: int = Query(20, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ):
        return await run_in_threadpool(get_db().list, q=q, verdict=verdict, kind=kind, limit=limit, offset=offset)

    @app.get("/api/history/{scan_id}", tags=["history"])
    async def history_get(scan_id: int):
        row = await run_in_threadpool(get_db().get, scan_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"历史记录不存在：{scan_id}")
        return row

    @app.delete("/api/history/{scan_id}", tags=["history"])
    async def history_delete(scan_id: int):
        if not await run_in_threadpool(get_db().delete, scan_id):
            raise HTTPException(status_code=404, detail=f"历史记录不存在：{scan_id}")
        return {"deleted": True, "id": scan_id}

    @app.delete("/api/history", tags=["history"])
    async def history_clear(confirm: bool = Query(False)):
        if not confirm:
            raise HTTPException(status_code=400, detail="清空历史需要 confirm=true")
        n = await run_in_threadpool(get_db().clear)
        return {"deleted": True, "count": n}

    @app.get("/api/history/{scan_id}/report.md", tags=["history"])
    async def history_report(scan_id: int):
        row = await run_in_threadpool(get_db().get, scan_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"历史记录不存在：{scan_id}")
        md = build_markdown_report(row, model_meta())
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="vuldetect_report_{scan_id}.md"'},
        )

    # ------------------------------------------------------------------ frontend
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        index_file = TEMPLATES_DIR / "index.html"
        try:
            return HTMLResponse(index_file.read_text(encoding="utf-8"))
        except OSError:
            return HTMLResponse(FALLBACK_INDEX_HTML)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")
    return app


# ---------------------------------------------------------------------------- misc
def _auto_title(code: str) -> str:
    """Derive a short title from the first meaningful line (usually the function signature)."""
    for line in code.splitlines():
        s = line.strip()
        if s and not s.startswith(("//", "/*", "*", "#")):
            return s[:80]
    return "代码片段"


def _scrub(text: str, secret: str | None) -> str:
    if secret and secret in text:
        text = text.replace(secret, "***")
    return text


async def _ping_openai_compatible(cfg: Any) -> dict[str, Any]:
    """Minimal OpenAI-compatible chat completion probe (1 token)."""
    import httpx

    url = str(cfg.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    payload = {"model": cfg.model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=min(float(getattr(cfg, "timeout", 20) or 20), 30.0)) as client:
        resp = await client.post(url, json=payload, headers={"Authorization": f"Bearer {cfg.api_key}"})
    latency = _elapsed_ms(t0)
    if resp.status_code >= 400:
        snippet = resp.text[:200]
        return {"ok": False, "latency_ms": latency, "error": f"HTTP {resp.status_code}: {snippet}"}
    model = None
    try:
        model = resp.json().get("model")
    except ValueError:
        pass
    return {"ok": True, "latency_ms": latency, "model": model or cfg.model}


app = create_app()
