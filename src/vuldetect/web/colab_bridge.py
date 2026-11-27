"""Zero-local-model Colab Remote GPU Bridge & 3-tier vulnerability detector.

Provides ``ColabRemoteDetector`` (fully drop-in compatible with ``VulnerabilityDetector``)
without ever importing ``torch`` or loading local model weights on the host machine:

* **Layer A (``demo_cache``)**: Exact and whitespace/newline-normalized lookup against
  the 20 curated precomputed UniXcoder cases in ``results/cases/web_demo_cases.json``.
  Dynamically recomputes ``label`` / ``label_text`` for any requested threshold and
  respects ``top_k`` while preserving real UniXcoder probabilities and line scores.
* **Layer B (``colab_gpu`` / ``colab_cpu``)**: Live remote neural inference on a rented
  Google Colab GPU VM via ``colab [--config ...] [--auth ...] exec -s <session>``.
  Reuses a persistent ``_VULDETECT_DETECTOR`` instance inside the remote Jupyter kernel.
* **Layer C (``heuristic_preview``)**: Deterministic, comment/string-aware C/C++ CWE
  pattern & safe-guard preview scorer used when code is outside the 20-case cache and no
  live Colab session is attached (or remote execution fails in non-strict mode).
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Any

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_detector"
DEFAULT_DEMO_CASES = PROJECT_ROOT / "results" / "cases" / "web_demo_cases.json"

DEFAULT_COLAB_BIN = "/home/muyuzhong/.local/bin/colab"
DEFAULT_REMOTE_ROOT = "/content/vuldetect_remote"
DEFAULT_REMOTE_CHECKPOINT = f"{DEFAULT_REMOTE_ROOT}/checkpoints/best_detector"
REMOTE_JSON_MARKER = "__VULDETECT_JSON__"

PREVIEW_NOTICE_ZH = (
    "未连接远程 Colab GPU 会话，当前返回轻量级静态启发式预览；"
    "内置 20 个案例返回真实 UniXcoder 推理结果。"
)

_TRIVIAL_LINE_RE = re.compile(
    r"^\s*(?:[\{\}\(\)\[\];,]+|//.*|/\*.*\*/|\*.*|\*/|#\s*(?:endif|else|pragma)\b.*)?\s*$"
)
_HAS_IDENT_OR_OP_RE = re.compile(r"[A-Za-z0-9_]")
_TOKEN_EST_RE = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _clean_env_str(val: str | os.PathLike | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _normalize_code(code: str) -> str:
    """Normalize line endings, per-line trailing spaces, and outer blank lines."""
    lines = code.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    stripped = [ln.rstrip(" \t") for ln in lines]
    while stripped and stripped[0] == "":
        stripped.pop(0)
    while stripped and stripped[-1] == "":
        stripped.pop()
    return "\n".join(stripped)


def _is_meaningful_line(line: str) -> bool:
    s = line.strip()
    if not s or _TRIVIAL_LINE_RE.match(s):
        return False
    return bool(_HAS_IDENT_OR_OP_RE.search(s))


def _estimate_token_len(code: str) -> int:
    return len(_TOKEN_EST_RE.findall(code))


def _resolve_colab_bin(colab_bin: str | os.PathLike | None = None) -> str:
    explicit = _clean_env_str(colab_bin)
    if explicit:
        return explicit
    env_bin = _clean_env_str(os.environ.get("VULDETECT_COLAB_BIN"))
    if env_bin:
        return env_bin
    if Path(DEFAULT_COLAB_BIN).is_file():
        return DEFAULT_COLAB_BIN
    found = shutil.which("colab")
    return found or DEFAULT_COLAB_BIN


def _format_timeout_arg(timeout: float) -> str:
    t = float(timeout)
    return str(int(t)) if t.is_integer() else f"{t:.2f}"


# ---------------------------------------------------------------------------
# Remote Colab Jupyter kernel script builders (zero local torch!)
# ---------------------------------------------------------------------------
def build_remote_bootstrap_script(
    remote_root: str = DEFAULT_REMOTE_ROOT,
    remote_checkpoint: str | None = None,
    device: str = "cuda",
) -> str:
    """Return a self-contained Python snippet that pre-loads ``_VULDETECT_DETECTOR`` on Colab."""
    root = (remote_root or DEFAULT_REMOTE_ROOT).rstrip("/")
    ckpt = remote_checkpoint or f"{root}/checkpoints/best_detector"
    payload_b64 = base64.b64encode(
        json.dumps(
            {
                "remote_root": root,
                "remote_checkpoint": ckpt,
                "device": device,
            },
            ensure_ascii=False,
        ).encode("utf-8")
    ).decode("ascii")

    return f"""import base64, json, os, sys
from pathlib import Path
_p = json.loads(base64.b64decode({payload_b64!r}).decode("utf-8"))
_root = Path(_p["remote_root"])
_src = str(_root / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
import torch
from vuldetect.inference import VulnerabilityDetector
_ckpt = _p["remote_checkpoint"]
_req_dev = _p.get("device") or "cuda"
_target_dev = "cuda" if (_req_dev == "cuda" and torch.cuda.is_available()) else "cpu"
_cur = globals().get("_VULDETECT_DETECTOR")
if _cur is None or getattr(_cur, "_vd_ckpt", None) != _ckpt:
    _base_dir = _root / "models" / "unixcoder-base"
    _base_arg = str(_base_dir) if (_base_dir / "config.json").is_file() else None
    _cur = VulnerabilityDetector(checkpoint_dir=_ckpt, base_model_dir=_base_arg, device=_target_dev)
    _cur._vd_ckpt = _ckpt
    globals()["_VULDETECT_DETECTOR"] = _cur
_dev_type = str(getattr(_cur.device, "type", _cur.device))
_gpu_name = torch.cuda.get_device_name(0) if (_dev_type == "cuda" and torch.cuda.is_available()) else None
print({REMOTE_JSON_MARKER!r} + json.dumps({{
    "ready": True,
    "device": _dev_type,
    "gpu_name": _gpu_name,
    "backbone": _cur.backbone_name,
    "strategy": _cur.strategy,
    "checkpoint": _ckpt,
}}, ensure_ascii=False), flush=True)
"""


def build_remote_predict_script(
    code: str,
    threshold: float | None = None,
    top_k: int | None = None,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    remote_checkpoint: str | None = None,
    device: str = "cuda",
) -> str:
    """Return a self-contained Python snippet executed on the persistent Colab kernel.

    Reuses ``_VULDETECT_DETECTOR`` across calls so model weights stay resident on Colab GPU,
    and prints one JSON line prefixed with ``__VULDETECT_JSON__``.
    """
    root = (remote_root or DEFAULT_REMOTE_ROOT).rstrip("/")
    ckpt = remote_checkpoint or f"{root}/checkpoints/best_detector"
    payload_b64 = base64.b64encode(
        json.dumps(
            {
                "code": code,
                "threshold": threshold,
                "top_k": top_k,
                "remote_root": root,
                "remote_checkpoint": ckpt,
                "device": device,
            },
            ensure_ascii=False,
        ).encode("utf-8")
    ).decode("ascii")

    return f"""import base64, json, sys
from pathlib import Path
_p = json.loads(base64.b64decode({payload_b64!r}).decode("utf-8"))
_root = Path(_p["remote_root"])
_src = str(_root / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
import torch
from vuldetect.inference import VulnerabilityDetector
_ckpt = _p["remote_checkpoint"]
_req_dev = _p.get("device") or "cuda"
_target_dev = "cuda" if (_req_dev == "cuda" and torch.cuda.is_available()) else "cpu"
_det = globals().get("_VULDETECT_DETECTOR")
if _det is None or getattr(_det, "_vd_ckpt", None) != _ckpt:
    _base_dir = _root / "models" / "unixcoder-base"
    _base_arg = str(_base_dir) if (_base_dir / "config.json").is_file() else None
    _det = VulnerabilityDetector(checkpoint_dir=_ckpt, base_model_dir=_base_arg, device=_target_dev)
    _det._vd_ckpt = _ckpt
    globals()["_VULDETECT_DETECTOR"] = _det
_res = _det.predict(_p["code"], threshold=_p["threshold"], top_k=_p["top_k"])
_dev_type = str(getattr(_det.device, "type", _det.device))
_gpu_name = torch.cuda.get_device_name(0) if (_dev_type == "cuda" and torch.cuda.is_available()) else None
_res["_remote_device"] = _dev_type
_res["_remote_gpu_name"] = _gpu_name
print({REMOTE_JSON_MARKER!r} + json.dumps(_res, ensure_ascii=False), flush=True)
"""


def _parse_remote_json(stdout: str) -> dict[str, Any]:
    """Extract the delimited JSON object from ``colab exec`` stdout."""
    for line in reversed(stdout.splitlines()):
        idx = line.find(REMOTE_JSON_MARKER)
        if idx != -1:
            raw = line[idx + len(REMOTE_JSON_MARKER) :].strip()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Remote JSON payload is not an object")
            return parsed
    raise ValueError(f"Missing {REMOTE_JSON_MARKER} marker in colab exec output")


# ---------------------------------------------------------------------------
# Layer C — lightweight, comment/string-aware static heuristic preview
# ---------------------------------------------------------------------------
def _mask_c_comments_and_strings(code: str) -> str:
    """Replace C/C++ comment and literal contents with spaces while preserving line numbers."""
    n = len(code)
    out: list[str] = []
    i = 0
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = code[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if code[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


_CRITICAL_PATTERNS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\bgets\s*\("), 0.94, "CWE-120"),
    (re.compile(r"\bstrcpy\s*\("), 0.89, "CWE-120"),
    (re.compile(r"\bstrcat\s*\("), 0.85, "CWE-120"),
    (re.compile(r"\bv?sprintf\s*\("), 0.86, "CWE-120"),
    (re.compile(r"\b(?:system|popen)\s*\("), 0.90, "CWE-78"),
    (re.compile(r"\b(?:mktemp|tmpnam|tempnam)\s*\("), 0.78, "CWE-362"),
    (re.compile(r"\bumask\s*\(\s*0\s*\)"), 0.78, "CWE-275"),
    (re.compile(r"\balloca\s*\("), 0.68, "CWE-121"),
)

_MEMCOPY_RE = re.compile(r"\b(memcpy|memmove|bcopy)\s*\(([^;]*)\)")
_SCANF_RE = re.compile(r"\b(?:f|s)?scanf\s*\(")
_UNBOUNDED_FMT_S_RE = re.compile(r'"[^"]*%s[^"]*"')
_PRINTF_VAR_RE = re.compile(r"\b(?:printf|syslog)\s*\(\s*([A-Za-z_]\w*)\s*\)")
_FPRINTF_VAR_RE = re.compile(r"\bfprintf\s*\([^,]+,\s*([A-Za-z_]\w*)\s*\)")
_FREE_RE = re.compile(r"\b(?:free|av_free|g_free|kfree|delete)\s*\(\s*([A-Za-z_][\w\->\.]*)\s*\)")
_ALLOC_RE = re.compile(
    r"\b(?:malloc|calloc|realloc|av_malloc|av_mallocz|av_calloc|g_malloc)\s*\(([^;]*)\)"
)
_BOUNDS_GUARD_RE = re.compile(
    r"\bsizeof\s*\(|\b(?:MIN|min|std::min)\s*\(|(?:<|<=|>|>=)\s*(?:sizeof\b|[A-Z][A-Z0-9_]+|\w*(?:size|len|max|cap|limit)\w*)"
)
_NULL_CHECK_RE = re.compile(r"==\s*(?:NULL|nullptr|0)\b|!=\s*(?:NULL|nullptr|0)\b|!\s*\(?\s*[A-Za-z_]\w*")
_SAFE_STRING_RE = re.compile(r"\b(?:strncpy|snprintf|vsnprintf|fgets|strlcpy|strlcat|memcpy_s|strncat)\s*\(")
_CALL_OR_DEREF_RE = re.compile(r"[A-Za-z_]\w*\s*\(|->|\[\s*[^\]]+\s*\]")


def _heuristic_preview_score(
    code: str,
    threshold: float,
    top_k: int,
    strategy: str,
    backbone: str,
    max_length: int,
    session_name: str | None = None,
    colab_error: str | None = None,
) -> dict[str, Any]:
    """Deterministic zero-torch C/C++ hazard preview matching ``VulnerabilityDetector.predict``."""
    raw_lines = code.replace("\r\n", "\n").replace("\r", "\n").splitlines() or [""]
    masked = _mask_c_comments_and_strings(code).replace("\r\n", "\n").replace("\r", "\n").splitlines()
    while len(masked) < len(raw_lines):
        masked.append("")

    n_lines = len(raw_lines)
    line_weights = [0.0] * n_lines
    hazard_probs: list[float] = []
    freed_ptrs: dict[str, int] = {}
    alloc_vars: list[tuple[str, int]] = []
    safe_signals = 0

    for idx, (rln, mln) in enumerate(zip(raw_lines, masked)):
        stripped = mln.strip()
        if not stripped:
            continue

        # Base structural salience for non-trivial lines
        if _is_meaningful_line(rln):
            base = 0.045 if _CALL_OR_DEREF_RE.search(mln) else 0.018
            if idx == 0 and n_lines >= 4 and ";" not in rln:
                base *= 0.6
            line_weights[idx] += base
        else:
            line_weights[idx] += 0.002

        if _SAFE_STRING_RE.search(mln):
            safe_signals += 1

        # 1. Critical unsafe APIs
        for pat, weight, _cwe in _CRITICAL_PATTERNS:
            if pat.search(mln):
                hazard_probs.append(weight)
                line_weights[idx] += weight * 1.4

        # 2. Unbounded %s in scanf/fscanf/sscanf
        if _SCANF_RE.search(mln) and _UNBOUNDED_FMT_S_RE.search(rln):
            hazard_probs.append(0.84)
            line_weights[idx] += 1.15

        # 3. Non-literal format string printf(msg) / fprintf(fp, msg)
        if _PRINTF_VAR_RE.search(mln) or _FPRINTF_VAR_RE.search(mln):
            hazard_probs.append(0.83)
            line_weights[idx] += 1.1

        # 4. memcpy / memmove / bcopy bounds check inspection
        m_mc = _MEMCOPY_RE.search(mln)
        if m_mc:
            args_txt = m_mc.group(2)
            parts = [p.strip() for p in args_txt.split(",")]
            len_arg = parts[2] if len(parts) >= 3 else ""
            is_const = bool(re.fullmatch(r"\d+|sizeof\s*\([^)]+\)", len_arg))
            prev_ctx = "\n".join(masked[max(0, idx - 8) : idx])
            has_guard = is_const or bool(_BOUNDS_GUARD_RE.search(prev_ctx))
            # Recognize safe malloc(len + 1) followed by memcpy(..., len)
            if not has_guard and len_arg and re.search(rf"\b(?:malloc|calloc)\s*\([^)]*\b{re.escape(len_arg)}\b", prev_ctx):
                has_guard = True
            if has_guard:
                safe_signals += 1
                line_weights[idx] += 0.08
            else:
                hazard_probs.append(0.82)
                line_weights[idx] += 1.15

        # 5. Pointer free lifecycle (double-free & use-after-free)
        m_free = _FREE_RE.search(mln)
        if m_free:
            ptr = m_free.group(1)
            if ptr in freed_ptrs:
                hazard_probs.append(0.90)
                line_weights[idx] += 1.35
                line_weights[freed_ptrs[ptr]] += 0.65
            else:
                freed_ptrs[ptr] = idx
        else:
            # Reset cleared/reassigned pointers or detect UAF dereference
            for ptr in list(freed_ptrs):
                esc = re.escape(ptr)
                if re.search(rf"\b{esc}\s*=", mln):
                    del freed_ptrs[ptr]
                elif re.search(rf"(?:\*\s*{esc}\b|\b{esc}\s*(?:->|\[))", mln):
                    hazard_probs.append(0.87)
                    line_weights[idx] += 1.25
                    line_weights[freed_ptrs[ptr]] += 0.55

        # 6. Dynamic allocation overflow / missing NULL check
        m_al = _ALLOC_RE.search(mln)
        if m_al:
            al_args = m_al.group(1)
            if "*" in al_args and not _BOUNDS_GUARD_RE.search("\n".join(masked[max(0, idx - 5) : idx])):
                hazard_probs.append(0.72)
                line_weights[idx] += 0.90
            m_lhs = re.search(r"([A-Za-z_]\w*)\s*=\s*(?:\([^)]+\)\s*)?(?:malloc|calloc|realloc|av_malloc\w*|av_calloc|g_malloc)\s*\(", mln)
            inline_checked = bool(re.search(r"\bif\s*\(", mln[: m_al.start()]))
            if m_lhs and not inline_checked:
                alloc_vars.append((m_lhs.group(1), idx))

        # 7. Unbounded external loop-index array write (e.g., while (n < count) ... out[n] without max guard)
        if re.search(r"\b(?:while|for)\s*\([^)]*<\s*([A-Za-z_]\w*)", mln):
            loop_lim = re.search(r"\b(?:while|for)\s*\([^)]*<\s*([A-Za-z_]\w*)", mln).group(1)  # type: ignore[union-attr]
            prev_ctx = "\n".join(masked[max(0, idx - 6) : idx])
            body_ctx = "\n".join(masked[idx : min(n_lines, idx + 8)])
            has_ext = bool(re.search(rf"\b(?:f|s)?scanf\s*\([^)]*&\s*{re.escape(loop_lim)}\b|\b{re.escape(loop_lim)}\s*=\s*(?:avio_r|recv|read|atoi)", prev_ctx))
            has_arr_write = bool(re.search(r"[A-Za-z_]\w*\s*\[[^\]]+\]", body_ctx))
            has_cap_check = bool(re.search(rf"\b{re.escape(loop_lim)}\s*(?:>|>=|<|<=)\s*(?:max|size|cap|len|sizeof|[A-Z][A-Z0-9_]+)", prev_ctx + "\n" + mln, re.IGNORECASE))
            if has_ext and has_arr_write and not has_cap_check:
                hazard_probs.append(0.74)
                line_weights[idx] += 0.95

    # Check whether dynamic allocations had nearby NULL checks
    for var, a_idx in alloc_vars:
        window = "\n".join(masked[a_idx + 1 : min(n_lines, a_idx + 5)])
        esc = re.escape(var)
        checked = bool(
            re.search(rf"\b{esc}\s*(?:==|!=)\s*(?:NULL|nullptr|0)\b|!\s*\(?\s*{esc}\b|\bif\s*\(\s*{esc}\s*\)", window)
        )
        if checked:
            safe_signals += 1
        elif re.search(rf"\b{esc}\s*(?:->|\[)|(?:memcpy|strcpy|memset)\s*\(\s*{esc}\b", "\n".join(masked[a_idx + 1 :])):
            hazard_probs.append(0.62)
            line_weights[a_idx] += 0.72

    # Aggregate probability cleanly in [0.05, 0.96]
    if hazard_probs:
        surv = 1.0
        for p in hazard_probs:
            surv *= 1.0 - max(0.0, min(0.95, p))
        prob_vul = 1.0 - surv
        # Mild damping if safe APIs/checks coexist with lower-severity findings
        if safe_signals > 0 and max(hazard_probs) < 0.85:
            prob_vul = max(0.38, prob_vul - 0.08 * min(2, safe_signals))
        prob_vul = min(0.96, max(0.52, prob_vul))
    else:
        # Clean / guarded code stays well below 0.30
        meaningful_cnt = sum(1 for ln in raw_lines if _is_meaningful_line(ln))
        complexity_term = min(0.08, 0.015 * math.log1p(meaningful_cnt))
        safe_bonus = min(0.04, 0.015 * safe_signals)
        prob_vul = max(0.05, min(0.22, 0.08 + complexity_term - safe_bonus))

    prob_vul = round(prob_vul, 6)
    prob_benign = round(1.0 - prob_vul, 6)
    thr = float(threshold)
    label = int(prob_vul >= thr)

    tot_w = sum(line_weights)
    line_scores = [
        {
            "line_no": idx + 1,
            "code": raw_lines[idx],
            "score": round(line_weights[idx] / tot_w if tot_w > 1e-12 else 0.0, 6),
            "raw_score": round(line_weights[idx], 6),
        }
        for idx in range(n_lines)
    ]

    meaningful = [it for it in line_scores if _is_meaningful_line(it["code"]) and it["score"] > 0.0]
    if not meaningful:
        meaningful = [it for it in line_scores if it["code"].strip()]
    ranked = sorted(meaningful, key=lambda d: (d["score"], d["raw_score"]), reverse=True)[: max(1, int(top_k))]
    top_suspicious = [
        {
            "rank": r_i + 1,
            "line_no": it["line_no"],
            "code": it["code"],
            "score": it["score"],
            "raw_score": it["raw_score"],
        }
        for r_i, it in enumerate(ranked)
    ]

    tok_len = _estimate_token_len(code)
    result: dict[str, Any] = {
        "label": label,
        "label_text": "vulnerable" if label == 1 else "benign",
        "prob_vul": prob_vul,
        "prob_benign": prob_benign,
        "threshold": thr,
        "strategy": strategy,
        "backbone": backbone,
        "num_lines": n_lines,
        "full_token_len": tok_len,
        "truncated": tok_len > max_length,
        "line_scores": line_scores,
        "top_suspicious_lines": top_suspicious,
        "inference_source": "heuristic_preview",
        "preview_notice": PREVIEW_NOTICE_ZH,
        "colab_session": session_name,
    }
    if colab_error:
        result["colab_error"] = colab_error
    return result


# ---------------------------------------------------------------------------
# ColabRemoteDetector
# ---------------------------------------------------------------------------
class ColabRemoteDetector:
    """Drop-in ``VulnerabilityDetector`` replacement powered by Demo Cache + Colab GPU.

    Never imports ``torch`` or loads local weights on the host machine.
    """

    def __init__(
        self,
        session_name: str | None = None,
        config_path: str | os.PathLike | None = None,
        colab_bin: str | os.PathLike | None = None,
        auth: str | None = None,
        remote_root: str | None = None,
        remote_checkpoint: str | None = None,
        checkpoint_dir: str | os.PathLike | None = None,
        demo_cases_path: str | os.PathLike | None = None,
        timeout: float = 90.0,
        top_k_lines: int = 5,
        strict_remote: bool = False,
    ) -> None:
        # Resolve env vars ONLY when caller passes None (empty string "" explicitly disables)
        if session_name is None:
            session_name = os.environ.get("VULDETECT_COLAB_SESSION")
        self.session_name: str | None = _clean_env_str(session_name)

        if config_path is None:
            config_path = os.environ.get("VULDETECT_COLAB_CONFIG")
        self.config_path: str | None = _clean_env_str(config_path)

        if auth is None:
            auth = os.environ.get("VULDETECT_COLAB_AUTH")
        self.auth: str | None = _clean_env_str(auth)

        self.colab_bin: str = _resolve_colab_bin(colab_bin)
        self.remote_root: str = (
            _clean_env_str(remote_root)
            or _clean_env_str(os.environ.get("VULDETECT_COLAB_REMOTE_ROOT"))
            or DEFAULT_REMOTE_ROOT
        ).rstrip("/")
        self.remote_checkpoint: str = (
            _clean_env_str(remote_checkpoint)
            or _clean_env_str(os.environ.get("VULDETECT_COLAB_REMOTE_CHECKPOINT"))
            or f"{self.remote_root}/checkpoints/best_detector"
        )
        self.timeout: float = float(timeout)
        self.top_k_lines: int = int(top_k_lines)
        self.strict_remote: bool = bool(strict_remote)

        ckpt_dir = Path(checkpoint_dir or os.environ.get("VULDETECT_CHECKPOINT") or DEFAULT_CHECKPOINT)
        if not ckpt_dir.is_absolute() and not ckpt_dir.exists():
            ckpt_dir = PROJECT_ROOT / ckpt_dir
        self.checkpoint_dir = ckpt_dir
        self.meta: dict[str, Any] = _read_json(self.checkpoint_dir / "config.json") or {
            "run_id": "B2_unixcoder_custom_headtail",
            "backbone_name": "microsoft/unixcoder-base",
            "strategy": "head_tail",
            "strategy_label": "Head+Tail (256+256)",
            "max_length": 512,
            "threshold": 0.5,
            "val_opt_threshold": 0.3,
        }
        self.backbone_name: str = str(self.meta.get("backbone_name", "microsoft/unixcoder-base"))
        self.strategy: str = str(self.meta.get("strategy", "head_tail"))
        self.max_length: int = int(self.meta.get("max_length", 512))
        self.threshold: float = float(self.meta.get("threshold", 0.5))

        self._lock = threading.Lock()
        self._remote_device: str | None = "cuda" if self.session_name else None
        self._remote_gpu_name: str | None = None
        self._last_colab_ok: bool | None = None
        self._last_colab_error: str | None = None
        self.device: str = "colab:cuda" if self.session_name else "colab:demo_cache"

        # Layer A: precomputed 20-case demo cache
        self.demo_cases_path = Path(demo_cases_path or DEFAULT_DEMO_CASES)
        self._cases_by_id: dict[str, dict[str, Any]] = {}
        self._exact_cache: dict[str, dict[str, Any]] = {}
        self._norm_cache: dict[str, dict[str, Any]] = {}
        self._load_demo_cache()

    def _load_demo_cache(self) -> None:
        data = _read_json(self.demo_cases_path)
        if not data:
            return
        for case in data.get("cases") or []:
            if not isinstance(case, dict):
                continue
            code = case.get("code")
            if not isinstance(code, str) or not code.strip():
                continue
            cid = str(case.get("case_id") or "")
            if cid:
                self._cases_by_id[cid] = case
            self._exact_cache.setdefault(code, case)
            self._norm_cache.setdefault(_normalize_code(code), case)

    def _lookup_demo_case(self, code: str) -> dict[str, Any] | None:
        hit = self._exact_cache.get(code)
        if hit is not None:
            return hit
        return self._norm_cache.get(_normalize_code(code))

    def _colab_bin_available(self) -> bool:
        return Path(self.colab_bin).is_file() or bool(shutil.which(self.colab_bin))

    def _build_colab_exec_cmd(self, timeout: float | None = None) -> list[str]:
        t = self.timeout if timeout is None else float(timeout)
        cmd = [self.colab_bin]
        if self.config_path:
            cmd.extend(["--config", self.config_path])
        if self.auth:
            cmd.extend(["--auth", self.auth])
        cmd.extend(["exec", "-s", str(self.session_name), "--timeout", _format_timeout_arg(t)])
        return cmd

    def _run_remote_script(self, script: str, timeout: float | None = None) -> dict[str, Any]:
        if not self.session_name:
            raise RuntimeError("No Colab session configured (session_name is None)")
        t = self.timeout if timeout is None else float(timeout)
        cmd = self._build_colab_exec_cmd(timeout=t)
        proc = subprocess.run(
            cmd,
            input=script,
            text=True,
            capture_output=True,
            timeout=t + 15.0,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()
            if len(err_tail) > 400:
                err_tail = err_tail[-400:]
            raise RuntimeError(f"colab exec exited {proc.returncode}: {err_tail or 'no error output'}")
        return _parse_remote_json(proc.stdout or "")

    # ------------------------------------------------------------------ public helpers
    def bootstrap_remote_session(self, timeout: float | None = None) -> dict[str, Any]:
        """Pre-load ``VulnerabilityDetector`` into the persistent Colab kernel and verify GPU."""
        t = max(self.timeout, 120.0) if timeout is None else float(timeout)
        script = build_remote_bootstrap_script(
            remote_root=self.remote_root,
            remote_checkpoint=self.remote_checkpoint,
            device="cuda",
        )
        try:
            info = self._run_remote_script(script, timeout=t)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._last_colab_ok = False
                self._last_colab_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(
                f"Colab remote bootstrap failed (session={self.session_name}): {exc}"
            ) from exc

        dev = str(info.get("device") or "cuda")
        gpu_name = info.get("gpu_name")
        with self._lock:
            self._remote_device = dev
            self._remote_gpu_name = str(gpu_name) if gpu_name else None
            self._last_colab_ok = True
            self._last_colab_error = None
            self.device = f"colab:{dev}"
        return info

    def runtime_status(self) -> dict[str, Any]:
        """Return instantaneous runtime status for ``/api/health`` and ``/api/model``."""
        with self._lock:
            colab_available = self._colab_bin_available()
            connected = bool(self.session_name) and (self._last_colab_ok is not False)
            return {
                "backend": "colab",
                "mode": "colab_gpu" if connected else "demo_cache_preview",
                "colab_session": self.session_name,
                "colab_config": self.config_path,
                "colab_auth": self.auth,
                "colab_connected": connected,
                "colab_available": colab_available,
                "colab_gpu_name": self._remote_gpu_name,
                "colab_error": self._last_colab_error,
                "demo_cache_size": len(self._cases_by_id),
                "local_model_loaded": False,
                "device": self.device,
            }

    # ------------------------------------------------------------------ Layer A
    def _predict_from_cache(
        self,
        case: dict[str, Any],
        code: str,
        thr: float,
        k_lines: int,
    ) -> dict[str, Any]:
        prob_vul = round(float(case["prob_vul"]), 6)
        prob_benign = round(1.0 - prob_vul, 6)
        label = int(prob_vul >= thr)

        input_lines = code.replace("\r\n", "\n").replace("\r", "\n").splitlines() or [""]
        case_lines = (case.get("code") or "").replace("\r\n", "\n").replace("\r", "\n").splitlines() or [""]

        in_lead = 0
        while in_lead < len(input_lines) and input_lines[in_lead].strip() == "":
            in_lead += 1
        ca_lead = 0
        while ca_lead < len(case_lines) and case_lines[ca_lead].strip() == "":
            ca_lead += 1
        lead_offset = in_lead - ca_lead

        stored_ls = case.get("line_scores")
        stored_top = case.get("top_suspicious_lines") or []

        if isinstance(stored_ls, list) and stored_ls:
            score_map: dict[int, tuple[float, float]] = {}
            for item in stored_ls:
                ln_no = int(item["line_no"]) + lead_offset
                sc = round(float(item.get("score", 0.0)), 6)
                raw = round(float(item.get("raw_score", sc)), 6)
                score_map[ln_no] = (sc, raw)
            line_scores = [
                {
                    "line_no": idx + 1,
                    "code": input_lines[idx],
                    "score": score_map.get(idx + 1, (0.0, 0.0))[0],
                    "raw_score": score_map.get(idx + 1, (0.0, 0.0))[1],
                }
                for idx in range(len(input_lines))
            ]
        else:
            # Synthesize complete line_scores from top_suspicious_lines + low background weights
            top_map: dict[int, tuple[float, float]] = {}
            for item in stored_top:
                ln_no = int(item["line_no"]) + lead_offset
                sc = round(float(item.get("score", 0.0)), 6)
                raw = round(float(item.get("raw_score", sc)), 6)
                top_map[ln_no] = (sc, raw)
            min_top = min((v[0] for v in top_map.values() if v[0] > 0), default=0.05)
            bg_code = round(min(min_top * 0.2, 0.012), 6)
            bg_triv = round(bg_code * 0.15, 6)
            line_scores = []
            for idx, ln in enumerate(input_lines):
                ln_no = idx + 1
                if ln_no in top_map:
                    sc, raw = top_map[ln_no]
                elif not ln.strip():
                    sc, raw = 0.0, 0.0
                elif _is_meaningful_line(ln):
                    sc, raw = bg_code, round(bg_code * 0.2, 6)
                else:
                    sc, raw = bg_triv, round(bg_triv * 0.2, 6)
                line_scores.append({"line_no": ln_no, "code": ln, "score": sc, "raw_score": raw})

        # Build top_suspicious_lines respecting requested top_k
        top_suspicious: list[dict[str, Any]] = []
        seen_lines: set[int] = set()
        n_lines = len(input_lines)
        for item in stored_top:
            if len(top_suspicious) >= k_lines:
                break
            ln_no = int(item["line_no"]) + lead_offset
            if 1 <= ln_no <= n_lines and ln_no not in seen_lines:
                seen_lines.add(ln_no)
                sc = round(float(item.get("score", 0.0)), 6)
                raw = round(float(item.get("raw_score", sc)), 6)
                top_suspicious.append(
                    {
                        "rank": len(top_suspicious) + 1,
                        "line_no": ln_no,
                        "code": input_lines[ln_no - 1],
                        "score": sc,
                        "raw_score": raw,
                    }
                )

        if len(top_suspicious) < k_lines:
            remaining = [
                it
                for it in line_scores
                if it["line_no"] not in seen_lines and _is_meaningful_line(it["code"]) and it["score"] > 0.0
            ]
            if not remaining:
                remaining = [it for it in line_scores if it["line_no"] not in seen_lines and it["code"].strip()]
            remaining.sort(key=lambda d: (d["score"], d["raw_score"]), reverse=True)
            for it in remaining:
                if len(top_suspicious) >= k_lines:
                    break
                seen_lines.add(it["line_no"])
                top_suspicious.append(
                    {
                        "rank": len(top_suspicious) + 1,
                        "line_no": it["line_no"],
                        "code": it["code"],
                        "score": it["score"],
                        "raw_score": it["raw_score"],
                    }
                )

        return {
            "label": label,
            "label_text": "vulnerable" if label == 1 else "benign",
            "prob_vul": prob_vul,
            "prob_benign": prob_benign,
            "threshold": thr,
            "strategy": self.strategy,
            "backbone": self.backbone_name,
            "num_lines": n_lines,
            "full_token_len": int(case.get("full_token_len") or _estimate_token_len(code)),
            "truncated": bool(case.get("truncated", False)),
            "line_scores": line_scores,
            "top_suspicious_lines": top_suspicious,
            "inference_source": "demo_cache",
            "cache_case_id": case.get("case_id"),
            "colab_session": self.session_name,
        }

    # ------------------------------------------------------------------ Layer B
    def _predict_remote(self, code: str, thr: float, k_lines: int) -> dict[str, Any]:
        script = build_remote_predict_script(
            code=code,
            threshold=thr,
            top_k=k_lines,
            remote_root=self.remote_root,
            remote_checkpoint=self.remote_checkpoint,
            device="cuda",
        )
        raw = self._run_remote_script(script, timeout=self.timeout)
        remote_dev = str(raw.pop("_remote_device", None) or "cuda")
        remote_gpu_name = raw.pop("_remote_gpu_name", None)

        if "prob_vul" not in raw:
            raise ValueError("Remote prediction missing required key 'prob_vul'")

        prob_vul = round(float(raw["prob_vul"]), 6)
        prob_benign = round(1.0 - prob_vul, 6)
        label = int(prob_vul >= thr)
        source = "colab_gpu" if remote_dev == "cuda" else "colab_cpu"

        with self._lock:
            self._remote_device = remote_dev
            self._remote_gpu_name = str(remote_gpu_name) if remote_gpu_name else None
            self._last_colab_ok = True
            self._last_colab_error = None
            self.device = f"colab:{remote_dev}"

        raw["prob_vul"] = prob_vul
        raw["prob_benign"] = prob_benign
        raw["label"] = label
        raw["label_text"] = "vulnerable" if label == 1 else "benign"
        raw["threshold"] = thr
        raw.setdefault("strategy", self.strategy)
        raw.setdefault("backbone", self.backbone_name)
        raw.setdefault("line_scores", [])
        raw.setdefault("top_suspicious_lines", [])
        raw.setdefault("num_lines", len(raw["line_scores"]) or len(code.splitlines()) or 1)
        raw.setdefault("full_token_len", _estimate_token_len(code))
        raw.setdefault("truncated", False)
        raw["inference_source"] = source
        raw["colab_session"] = self.session_name
        if remote_gpu_name:
            raw["colab_gpu_name"] = str(remote_gpu_name)
        return raw

    # ------------------------------------------------------------------ main predict
    def predict(
        self,
        code: str,
        threshold: float | None = None,
        top_k: int | None = None,
        *,
        force_remote: bool = False,
        strict_remote: bool | None = None,
    ) -> dict[str, Any]:
        """Predict vulnerability probability and per-line scores using the 3-tier pipeline."""
        thr = float(self.threshold if threshold is None else threshold)
        k_lines = max(1, int(self.top_k_lines if top_k is None else top_k))
        use_strict = self.strict_remote if strict_remote is None else bool(strict_remote)

        # Layer A: precomputed 20-case UniXcoder cache
        if not force_remote:
            cached = self._lookup_demo_case(code)
            if cached is not None:
                return self._predict_from_cache(cached, code, thr, k_lines)

        # Layer B: live remote Colab GPU inference
        if self.session_name:
            try:
                return self._predict_remote(code, thr, k_lines)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._last_colab_ok = False
                    self._last_colab_error = err_msg
                if use_strict:
                    raise RuntimeError(
                        f"Colab remote inference failed (session={self.session_name}): {err_msg}"
                    ) from exc
                return _heuristic_preview_score(
                    code=code,
                    threshold=thr,
                    top_k=k_lines,
                    strategy=self.strategy,
                    backbone=self.backbone_name,
                    max_length=self.max_length,
                    session_name=self.session_name,
                    colab_error=err_msg,
                )

        if use_strict:
            raise RuntimeError(
                "strict_remote=True requires an active Colab session (set session_name or VULDETECT_COLAB_SESSION)"
            )

        # Layer C: zero-local-model static heuristic preview
        return _heuristic_preview_score(
            code=code,
            threshold=thr,
            top_k=k_lines,
            strategy=self.strategy,
            backbone=self.backbone_name,
            max_length=self.max_length,
            session_name=None,
            colab_error=None,
        )

    def predict_batch(
        self,
        codes: list[str],
        threshold: float | None = None,
        top_k: int | None = None,
        *,
        force_remote: bool = False,
        strict_remote: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Run prediction + line-level attribution over a list of C/C++ functions."""
        return [
            self.predict(
                c,
                threshold=threshold,
                top_k=top_k,
                force_remote=force_remote,
                strict_remote=strict_remote,
            )
            for c in codes
        ]

    def __call__(self, code: str, **kwargs: Any) -> dict[str, Any]:
        return self.predict(code, **kwargs)


def create_colab_detector(
    session_name: str | None = None,
    config_path: str | os.PathLike | None = None,
    colab_bin: str | os.PathLike | None = None,
    auth: str | None = None,
    remote_root: str | None = None,
    remote_checkpoint: str | None = None,
    checkpoint_dir: str | os.PathLike | None = None,
    demo_cases_path: str | os.PathLike | None = None,
    timeout: float | None = None,
    top_k_lines: int = 5,
    strict_remote: bool = False,
) -> ColabRemoteDetector:
    """Factory for ``ColabRemoteDetector`` reading ``VULDETECT_COLAB_*`` defaults."""
    resolved_timeout = timeout
    if resolved_timeout is None:
        env_to = _clean_env_str(os.environ.get("VULDETECT_COLAB_TIMEOUT"))
        if env_to:
            try:
                resolved_timeout = float(env_to)
            except ValueError:
                resolved_timeout = 90.0
        else:
            resolved_timeout = 90.0

    return ColabRemoteDetector(
        session_name=session_name,
        config_path=config_path,
        colab_bin=colab_bin,
        auth=auth,
        remote_root=remote_root,
        remote_checkpoint=remote_checkpoint,
        checkpoint_dir=checkpoint_dir,
        demo_cases_path=demo_cases_path,
        timeout=resolved_timeout,
        top_k_lines=top_k_lines,
        strict_remote=strict_remote,
    )


__all__ = [
    "ColabRemoteDetector",
    "DEFAULT_CHECKPOINT",
    "DEFAULT_COLAB_BIN",
    "DEFAULT_DEMO_CASES",
    "DEFAULT_REMOTE_CHECKPOINT",
    "DEFAULT_REMOTE_ROOT",
    "PREVIEW_NOTICE_ZH",
    "REMOTE_JSON_MARKER",
    "build_remote_bootstrap_script",
    "build_remote_predict_script",
    "create_colab_detector",
]
