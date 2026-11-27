"""Dual-mode AI vulnerability explanation & remediation engine for VulDetect.

Implements two complementary modes sharing an identical structured result schema:
  (A) Primary mode — OpenAI-compatible Chat Completions client via ``httpx``
      (supports both non-streaming and SSE streaming ``stream: true``), driven
      by an attention-guided prompt that injects UniXcoder detection metrics,
      Top-K suspicious lines with attention scores, and static-rule hints.
  (B) Zero-key offline fallback mode — C/C++ CWE knowledge base (>=25 CWEs),
      comment/string-aware lexical & lightweight AST-ish hazard detectors,
      rule-attention fusion ranking, Chinese root-cause reasoning, and concrete
      source-level safe rewrites to synthesize ``fixed_code``.

Security invariants:
  * API keys are never logged, never written to disk/DB, never echoed in errors
    or response payloads, and hidden from ``repr(LLMConfig)``.
  * ``.env`` under the project root is accessed read-only.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Iterator

import httpx

from .cwe_knowledge import CWE_DATABASE, format_cwe_name, get_cwe, normalize_cwe_id

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT = 60.0
FALLBACK_MODEL_NAME = "builtin-rules-v1"

VALID_RISK_LEVELS = ("高危", "中危", "低危", "未见明显风险")
VALID_MODES = ("auto", "llm", "fallback")


@dataclass
class LLMConfig:
    """Runtime configuration for an OpenAI-compatible chat completions endpoint."""

    api_key: str | None = field(default=None, repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT


def _find_project_root(start: Path | None = None) -> Path:
    """Locate repository root containing ``pyproject.toml`` or ``RESOURCES.md``."""
    cur = (start or Path(__file__).resolve()).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").exists() or (parent / "RESOURCES.md").exists():
            return parent
    return Path.cwd()


def _read_dotenv_readonly(env_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a ``.env`` file strictly read-only."""
    result: dict[str, str] = {}
    if not env_path.is_file():
        return result
    try:
        text = env_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return result
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        result[key] = val
    return result


def load_llm_config_from_env(project_root: str | Path | None = None) -> LLMConfig:
    """Load OpenAI-compatible LLM settings from env vars with ``<root>/.env`` fallback.

    Precedence: ``os.environ`` > ``<project_root>/.env`` (read-only) > defaults.
    """
    root = Path(project_root) if project_root is not None else _find_project_root()
    dotenv_vals = _read_dotenv_readonly(root / ".env")

    def _get(name: str, default: str | None = None) -> str | None:
        v = os.environ.get(name)
        if v is not None and v.strip() != "":
            return v.strip()
        dv = dotenv_vals.get(name)
        if dv is not None and dv.strip() != "":
            return dv.strip()
        return default

    api_key = _get("OPENAI_API_KEY", None)
    base_url = (_get("OPENAI_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL).rstrip("/")
    model = _get("OPENAI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
    timeout_raw = _get("OPENAI_TIMEOUT", None)
    timeout = DEFAULT_TIMEOUT
    if timeout_raw:
        try:
            parsed = float(timeout_raw)
            if parsed > 0:
                timeout = parsed
        except ValueError:
            pass
    return LLMConfig(api_key=api_key, base_url=base_url, model=model, timeout=timeout)


_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"',;]+", re.IGNORECASE)
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}\b")


def _redact_secret(text: str, api_key: str | None = None) -> str:
    """Scrub API keys and bearer tokens from any error or diagnostic message."""
    out = str(text or "")
    if api_key:
        k = api_key.strip()
        if len(k) >= 4:
            out = out.replace(k, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _SK_TOKEN_RE.sub("[REDACTED]", out)
    return out


def _chat_completions_url(base_url: str) -> str:
    clean = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


# ---------------------------------------------------------------------------
# Lightweight C/C++ lexical helpers (comment/string masking, arg splitting)
# ---------------------------------------------------------------------------

def _mask_comments_and_strings(code: str) -> str:
    """Replace C/C++ comment bodies and string/char literal contents with spaces.

    Preserves exact line numbers, newlines, and outer quote delimiters ``""`` / ``''``
    so callers can still tell whether an argument is a literal string vs a variable.
    """
    n = len(code)
    out: list[str] = []
    i = 0
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment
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
        # Double-quoted string literal
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                c = code[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if code[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        # Single-quoted char literal
        if ch == "'":
            out.append("'")
            i += 1
            while i < n:
                c = code[i]
                if c == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c == "'":
                    out.append("'")
                    i += 1
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int] | None:
    """Extract substring inside balanced ``(...)`` starting at ``open_idx``."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    in_str: str | None = None
    i = open_idx
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1 : i], i
        i += 1
    return None


def _split_c_args(arg_str: str) -> list[str]:
    """Split a C argument list on top-level commas, respecting parens/brackets/strings."""
    args: list[str] = []
    buf: list[str] = []
    depth_p = depth_b = depth_c = 0
    in_str: str | None = None
    i = 0
    while i < len(arg_str):
        ch = arg_str[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(arg_str):
                buf.append(arg_str[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
                buf.append(ch)
            elif ch == "(":
                depth_p += 1
                buf.append(ch)
            elif ch == ")":
                depth_p = max(0, depth_p - 1)
                buf.append(ch)
            elif ch == "[":
                depth_b += 1
                buf.append(ch)
            elif ch == "]":
                depth_b = max(0, depth_b - 1)
                buf.append(ch)
            elif ch == "{":
                depth_c += 1
                buf.append(ch)
            elif ch == "}":
                depth_c = max(0, depth_c - 1)
                buf.append(ch)
            elif ch == "," and depth_p == 0 and depth_b == 0 and depth_c == 0:
                args.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail or args:
        args.append(tail)
    return [a for a in args if a != ""]


def _norm_expr(expr: str) -> str:
    """Normalize a C pointer/lvalue expression for lifecycle tracking."""
    s = re.sub(r"\s+", "", expr.strip())
    while s.startswith("(") and s.endswith(")"):
        inner = _extract_balanced_parens(s, 0)
        if inner and inner[1] == len(s) - 1:
            s = inner[0].strip()
        else:
            break
    return s


def _line_indent(line: str) -> str:
    m = re.match(r"^([ \t]*)", line)
    return m.group(1) if m else ""


def _indent_width(line: str) -> int:
    ind = _line_indent(line)
    return len(ind.replace("\t", "    "))


def _infer_error_return(raw_lines: list[str], masked_lines: list[str]) -> str:
    """Infer an idiomatic error return statement for the given C/C++ function."""
    joined_raw = "\n".join(raw_lines)
    joined_masked = "\n".join(masked_lines)

    if "AVERROR_INVALIDDATA" in joined_raw or "AVERROR(" in joined_raw:
        return "return AVERROR_INVALIDDATA;"
    if "ERROR_MALFORMED" in joined_raw or "ERROR_OUT_OF_RANGE" in joined_raw:
        return "return ERROR_MALFORMED;"
    if re.search(r"\breturn\s+FALSE\s*;", joined_masked):
        return "return FALSE;"
    if re.search(r"\breturn\s+false\s*;", joined_masked):
        return "return false;"
    if re.search(r"\breturn\s+-E[A-Z]+\s*;", joined_masked):
        return "return -EINVAL;"

    # Inspect function header before first '{'
    header_lines: list[str] = []
    for ln in masked_lines:
        if "{" in ln:
            header_lines.append(ln.split("{", 1)[0])
            break
        header_lines.append(ln)
    header = " ".join(header_lines).strip()
    pre_paren = header.split("(", 1)[0].strip()
    if re.search(r"\bvoid\b", pre_paren) and "*" not in pre_paren:
        return "return;"
    if "*" in pre_paren:
        return "return NULL;"
    if re.search(r"\bbool\b", pre_paren):
        return "return false;"
    if re.search(r"\breturn\s*;", joined_masked) and not re.search(r"\breturn\s+[^;\s]", joined_masked):
        return "return;"
    return "return -1;"


# ---------------------------------------------------------------------------
# Static hazard detector data structures & rules
# ---------------------------------------------------------------------------

@dataclass
class _RuleHit:
    rule_id: str
    cwe_id: str
    secondary_cwes: tuple[str, ...]
    line_no: int
    code: str
    reason_zh: str
    severity: float  # 0.0..1.0
    fix_hint_zh: str
    rewrite_kind: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


_C_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "return",
    "sizeof", "typeof", "alignof", "break", "continue", "goto", "struct",
    "union", "enum", "typedef", "static", "const", "volatile", "extern",
    "inline", "register", "unsigned", "signed", "void", "int", "char", "short",
    "long", "float", "double", "bool", "size_t", "ssize_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "NULL",
    "nullptr", "true", "false", "TRUE", "FALSE", "new", "delete",
}

_EXTERNAL_READ_RE = re.compile(
    r"\b(?:avio_r[bl]?(?:8|16|24|32|64)|bytestream2_get_\w+|AV_R[LB](?:16|32|64)|"
    r"U(?:16|32|64)_AT|recv|recvfrom|read|fread|fgets|scanf|fscanf|sscanf|"
    r"getenv|atoi|atol|atoll|strtol|strtoul|ntohl|ntohs|be\d+_to_cpu|le\d+_to_cpu)\s*\("
)

_ALLOC_CALL_RE = re.compile(
    r"\b(malloc|calloc|realloc|av_malloc|av_mallocz|av_calloc|av_realloc|"
    r"g_malloc|g_malloc0|g_try_malloc|strdup|strndup|g_strdup|fopen)\s*\("
)

_HIGH_OFFSET_READ_RE = re.compile(
    r"\b(AV_R[LB](16|32|64)|U(16|32|64)_AT)\s*\(\s*([A-Za-z_]\w*)\s*\+\s*(\d+)\s*\)"
)

_STACK_ARRAY_DECL_RE = re.compile(
    r"^\s*(?:static\s+)?(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:struct\s+)?"
    r"([A-Za-z_]\w*(?:\s*\*)*)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;)"
)

_SIGNED_VAR_DECL_RE = re.compile(
    r"\b(int|short|long|ssize_t|int32_t|int64_t|int16_t)\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)"
)


def _extract_function_context(raw_lines: list[str], masked_lines: list[str]) -> dict[str, Any]:
    """Collect parameters, local stack arrays, signed vars, tainted vars, and allocations."""
    params: dict[str, str] = {}
    signed_vars: set[str] = set()
    tainted_vars: set[str] = set()
    stack_arrays: dict[str, dict[str, Any]] = {}  # name -> {type, size_expr, size_int, line_no}
    ptr_aliases: dict[str, str] = {}  # ptr -> stack_array_name
    uninit_locals: dict[str, tuple[str, int]] = {}  # var -> (type, line_no)
    allocs: list[dict[str, Any]] = []

    # Parse function parameters from header
    header_parts: list[str] = []
    body_start_idx = 0
    for idx, ln in enumerate(masked_lines):
        if "{" in ln:
            header_parts.append(ln.split("{", 1)[0])
            body_start_idx = idx
            break
        header_parts.append(ln)
    header_text = " ".join(header_parts)
    open_p = header_text.find("(")
    if open_p != -1:
        extracted = _extract_balanced_parens(header_text, open_p)
        if extracted:
            param_list = _split_c_args(extracted[0])
            for p in param_list:
                p_clean = p.strip()
                if not p_clean or p_clean == "void" or p_clean == "...":
                    continue
                m = re.search(r"([A-Za-z_]\w*)\s*(?:\[\s*\])?$", p_clean)
                if m:
                    pname = m.group(1)
                    if pname not in _C_KEYWORDS:
                        ptype = p_clean[: m.start()].strip()
                        params[pname] = ptype
                        tainted_vars.add(pname)
                        if re.search(r"\b(int|short|long|ssize_t|int32_t|int64_t)\b", ptype) and "unsigned" not in ptype and "*" not in ptype:
                            signed_vars.add(pname)

    # Scan function body lines
    for idx in range(body_start_idx, len(masked_lines)):
        line_no = idx + 1
        mln = masked_lines[idx]
        stripped = mln.strip()
        if not stripped:
            continue

        # Local stack array declarations (handles both standalone lines and single-line `{ char b[16]; ... }`)
        arr_scan_line = mln.split("{", 1)[1] if idx == body_start_idx and "{" in mln else mln
        for seg in arr_scan_line.split(";"):
            m_arr = _STACK_ARRAY_DECL_RE.match(seg + ";")
            if m_arr:
                atype, aname, asize = m_arr.group(1).strip(), m_arr.group(2), m_arr.group(3).strip()
                if aname not in _C_KEYWORDS and atype not in ("return", "if", "while", "for", "else"):
                    size_int = int(asize) if asize.isdigit() else None
                    stack_arrays[aname] = {
                        "type": atype,
                        "size_expr": asize,
                        "size_int": size_int,
                        "line_no": line_no,
                    }

        # Signed scalar declarations (skip lines inside for(...) or function calls)
        if not re.match(r"^\s*(?:if|for|while|switch|return)\b", mln) and "(" not in stripped.split("=")[0]:
            m_sig = _SIGNED_VAR_DECL_RE.search(mln)
            if m_sig and "unsigned" not in mln[: m_sig.start()]:
                for part in m_sig.group(2).split(","):
                    v = part.strip().split("=")[0].strip().lstrip("*")
                    if re.fullmatch(r"[A-Za-z_]\w*", v) and v not in _C_KEYWORDS:
                        signed_vars.add(v)

        # Uninitialized scalar local declaration like `target_ulong raddr;`
        m_uninit = re.match(
            r"^\s*(?:unsigned\s+|signed\s+)?([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*;\s*$",
            mln,
        )
        if m_uninit:
            utype, uvar = m_uninit.group(1), m_uninit.group(2)
            if utype not in _C_KEYWORDS or utype in ("int", "short", "long", "char", "size_t", "ssize_t", "uint32_t", "uint64_t", "int32_t", "int64_t"):
                if uvar not in _C_KEYWORDS:
                    uninit_locals[uvar] = (utype, line_no)

        # Pointer aliasing to stack array: `data = helper_fn_1;`
        m_alias = re.match(r"^\s*([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*;\s*$", mln)
        if m_alias and m_alias.group(2) in stack_arrays:
            ptr_aliases[m_alias.group(1)] = m_alias.group(2)

        # Tainted variable assignments from external input functions
        m_taint = re.search(r"([A-Za-z_][\w\->\.]*)\s*=\s*(.+);", mln)
        if m_taint and _EXTERNAL_READ_RE.search(m_taint.group(2)):
            lhs = _norm_expr(m_taint.group(1))
            tainted_vars.add(lhs)
            if "->" in lhs:
                tainted_vars.add(lhs.split("->")[-1])

        # Heap/resource allocations
        for m_al in _ALLOC_CALL_RE.finditer(mln):
            afunc = m_al.group(1)
            paren_pos = m_al.end() - 1
            extracted = _extract_balanced_parens(mln, paren_pos)
            args = _split_c_args(extracted[0]) if extracted else []
            # Find LHS pointer being assigned
            prefix = mln[: m_al.start()]
            m_lhs = re.search(r"([A-Za-z_][\w\->\.]*)\s*=\s*(?:\([^)]+\)\s*)?$", prefix)
            ptr_expr = _norm_expr(m_lhs.group(1)) if m_lhs else None
            # Recognize both single-line `if (!(p = alloc(...)))` and multi-line `if (... || !(p = alloc(...)))`
            prev_joined = " ".join(masked_lines[max(body_start_idx, idx - 3) : idx])
            inline_checked = bool(re.search(r"\bif\s*\(", prefix)) or (
                bool(re.search(r"!\s*\(\s*$", prefix[: m_lhs.start()] if m_lhs else prefix))
                and bool(re.search(r"\bif\s*\(", prev_joined))
            )
            allocs.append({
                "func": afunc,
                "args": args,
                "ptr": ptr_expr,
                "line_no": line_no,
                "inline_checked": inline_checked,
                "raw": raw_lines[idx],
            })

    return {
        "params": params,
        "signed_vars": signed_vars,
        "tainted_vars": tainted_vars,
        "stack_arrays": stack_arrays,
        "ptr_aliases": ptr_aliases,
        "uninit_locals": uninit_locals,
        "allocs": allocs,
        "body_start_idx": body_start_idx,
        "err_return": _infer_error_return(raw_lines, masked_lines),
    }


def _has_bounds_check_before(masked_lines: list[str], var: str, before_idx: int, target_size: str | None = None) -> bool:
    """Return True if ``var`` is upper-bound checked before ``before_idx``."""
    esc = re.escape(var)
    pat_upper = re.compile(
        rf"\b{esc}\s*(?:<|<=|>|>=)\s*(?:sizeof\b|[A-Z][A-Z0-9_]+|\d+|[A-Za-z_]\w*(?:size|len|max|cap|limit|bound)\w*)"
        rf"|(?:sizeof\b|[A-Z][A-Z0-9_]+|\d+)\s*(?:>|>=|<|<=)\s*{esc}\b",
        re.IGNORECASE,
    )
    pat_min = re.compile(rf"\b(?:MIN|min|std::min)\s*\([^)]*\b{esc}\b")
    for idx in range(max(0, before_idx)):
        ln = masked_lines[idx]
        if target_size and target_size in ln and re.search(rf"\b{esc}\b", ln) and re.search(r"[<>]=?", ln):
            return True
        if pat_upper.search(ln) or pat_min.search(ln):
            return True
    return False


def _has_nonneg_check_before(masked_lines: list[str], var: str, before_idx: int) -> bool:
    """Return True if signed variable ``var`` has a non-negative guard before ``before_idx``."""
    esc = re.escape(var)
    pat = re.compile(
        rf"\b{esc}\s*(?:<\s*0|<=\s*0|>=\s*0|>\s*0)\b|\b0\s*(?:>|>=|<|<=)\s*{esc}\b|\(\s*unsigned\b[^)]*\)\s*{esc}\b"
    )
    return any(pat.search(masked_lines[i]) for i in range(max(0, before_idx)))


def _has_null_check_between(masked_lines: list[str], ptr: str, start_idx: int, end_idx: int) -> bool:
    """Return True if ``ptr`` is checked against NULL between ``start_idx`` and ``end_idx``."""
    esc = re.escape(ptr)
    pat = re.compile(
        rf"!\s*\(?\s*{esc}\b|\b{esc}\s*(?:==|!=)\s*(?:NULL|nullptr|0)\b|\b(?:NULL|nullptr|0)\s*(?:==|!=)\s*{esc}\b|\bif\s*\(\s*{esc}\s*\)"
    )
    for idx in range(max(0, start_idx), min(len(masked_lines), end_idx + 1)):
        if pat.search(masked_lines[idx]):
            return True
    return False


def _detect_static_hazards(code: str) -> tuple[list[_RuleHit], dict[str, Any]]:
    """Run all C/C++ static hazard detectors and return ``(hits, context)``."""
    raw_lines = code.splitlines()
    if not raw_lines:
        return [], {"err_return": "return -1;"}
    masked_code = _mask_comments_and_strings(code)
    masked_lines = masked_code.splitlines()
    # Align length if code ended with trailing newline edge case
    while len(masked_lines) < len(raw_lines):
        masked_lines.append("")

    ctx = _extract_function_context(raw_lines, masked_lines)
    hits: list[_RuleHit] = []
    joined_masked = "\n".join(masked_lines)

    stack_arrays: dict[str, dict[str, Any]] = ctx["stack_arrays"]
    ptr_aliases: dict[str, str] = ctx["ptr_aliases"]
    signed_vars: set[str] = ctx["signed_vars"]
    tainted_vars: set[str] = ctx["tainted_vars"]
    params: dict[str, str] = ctx["params"]
    uninit_locals: dict[str, tuple[str, int]] = ctx["uninit_locals"]

    # Track whether path concatenation occurred into a local buffer
    path_concat_vars: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Detector 1: Unsafe C string / input APIs (gets, strcpy, strcat, sprintf, scanf %s)
    # ------------------------------------------------------------------
    for idx, mln in enumerate(masked_lines):
        line_no = idx + 1
        rln = raw_lines[idx]

        # gets(buf)
        m_gets = re.search(r"\bgets\s*\(", mln)
        if m_gets:
            ext = _extract_balanced_parens(mln, m_gets.end() - 1)
            arg0 = _split_c_args(ext[0])[0] if ext and _split_c_args(ext[0]) else "buf"
            cwe = "CWE-121" if arg0 in stack_arrays else "CWE-120"
            hits.append(_RuleHit(
                rule_id="unsafe_gets",
                cwe_id=cwe,
                secondary_cwes=("CWE-120", "CWE-787") if cwe == "CWE-121" else ("CWE-787", "CWE-119"),
                line_no=line_no,
                code=rln.strip(),
                reason_zh=f"调用已废弃且完全无长度限制的 gets({arg0})，任意超长输入均会触发缓冲区溢出。",
                severity=0.98,
                fix_hint_zh=f"用 fgets({arg0}, sizeof({arg0}), stdin) 替换 gets({arg0}) 并去除尾部换行符。",
                rewrite_kind="gets",
                meta={"buf": arg0},
            ))

        # strcpy(dst, src)
        m_strcpy = re.search(r"\bstrcpy\s*\(", mln)
        if m_strcpy:
            ext = _extract_balanced_parens(rln, m_strcpy.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            dst = args[0] if len(args) >= 1 else "dst"
            src = args[1] if len(args) >= 2 else "src"
            is_stack = dst in stack_arrays
            hits.append(_RuleHit(
                rule_id="unsafe_strcpy",
                cwe_id="CWE-121" if is_stack else "CWE-120",
                secondary_cwes=("CWE-787", "CWE-119"),
                line_no=line_no,
                code=rln.strip(),
                reason_zh=f"使用无边界检查的 strcpy 将 `{src}` 拷贝至 `{dst}`，当源字符串长度超过目标容量时会触发{'栈' if is_stack else ''}缓冲区溢出。",
                severity=0.92,
                fix_hint_zh=f"将 strcpy({dst}, {src}) 替换为 snprintf({dst}, sizeof({dst}), \"%s\", {src}) 或带容量上限的 strncpy 并强制 NUL 终止。",
                rewrite_kind="strcpy",
                meta={"dst": dst, "src": src, "is_stack": is_stack},
            ))

        # strcat(dst, src)
        m_strcat = re.search(r"\bstrcat\s*\(", mln)
        if m_strcat:
            ext = _extract_balanced_parens(rln, m_strcat.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            dst = args[0] if len(args) >= 1 else "dst"
            src = args[1] if len(args) >= 2 else "src"
            is_stack = dst in stack_arrays
            hits.append(_RuleHit(
                rule_id="unsafe_strcat",
                cwe_id="CWE-121" if is_stack else "CWE-120",
                secondary_cwes=("CWE-787",),
                line_no=line_no,
                code=rln.strip(),
                reason_zh=f"使用无边界检查的 strcat 向 `{dst}` 追加 `{src}`，未校验剩余空间易引发缓冲区溢出。",
                severity=0.89,
                fix_hint_zh=f"将 strcat 替换为 strncat({dst}, {src}, sizeof({dst}) - strlen({dst}) - 1) 或 snprintf。",
                rewrite_kind="strcat",
                meta={"dst": dst, "src": src, "is_stack": is_stack},
            ))
            if "/" in rln or "path" in dst.lower() or "file" in dst.lower():
                path_concat_vars[dst] = line_no

        # sprintf(dst, fmt, ...) / vsprintf
        m_sprintf = re.search(r"\b(v?sprintf)\s*\(", mln)
        if m_sprintf:
            fn = m_sprintf.group(1)
            ext = _extract_balanced_parens(rln, m_sprintf.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            dst = args[0] if args else "buf"
            is_stack = dst in stack_arrays
            hits.append(_RuleHit(
                rule_id="unsafe_sprintf",
                cwe_id="CWE-121" if is_stack else "CWE-120",
                secondary_cwes=("CWE-787",),
                line_no=line_no,
                code=rln.strip(),
                reason_zh=f"调用无输出长度限制的 {fn} 写入缓冲区 `{dst}`，格式化结果超长将引发缓冲区溢出。",
                severity=0.90,
                fix_hint_zh=f"替换为 {'vsnprintf' if fn == 'vsprintf' else 'snprintf'}({dst}, sizeof({dst}), ...) 并检查返回值防止截断。",
                rewrite_kind="sprintf",
                meta={"func": fn, "dst": dst, "is_stack": is_stack},
            ))
            if "/" in rln and any(t in rln for t in tainted_vars):
                path_concat_vars[dst] = line_no

        # snprintf path construction tracking (safe length-wise, but watch for CWE-22 path traversal!)
        m_snp = re.search(r"\bsnprintf\s*\(", mln)
        if m_snp:
            ext = _extract_balanced_parens(rln, m_snp.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            if len(args) >= 4 and ("/" in args[2] or "\\\\" in args[2]):
                dst = args[0].strip()
                if any(re.search(rf"\b{re.escape(t)}\b", " ".join(args[3:])) for t in tainted_vars):
                    path_concat_vars[dst] = line_no

        # scanf / fscanf / sscanf with unbounded %s
        m_scanf = re.search(r"\b(f|s)?scanf\s*\(", mln)
        if m_scanf and re.search(r'"[^"]*%s[^"]*"', rln):
            fn = m_scanf.group(0).split("(")[0].strip()
            hits.append(_RuleHit(
                rule_id="unsafe_scanf_s",
                cwe_id="CWE-120",
                secondary_cwes=("CWE-121", "CWE-787"),
                line_no=line_no,
                code=rln.strip(),
                reason_zh=f"{fn} 使用未限定宽度的 `%s` 格式说明符读取字符串，输入超长会直接溢出目标缓冲区。",
                severity=0.89,
                fix_hint_zh="为 `%s` 指定最大字段宽度（如 `%63s`，不超过目标数组长度减 1），或改用 fgets。",
                rewrite_kind="scanf_s",
            ))

        # ------------------------------------------------------------------
        # Detector 2: Unbounded memcpy / memmove / strncpy + Placement new mismatch
        # ------------------------------------------------------------------
        m_mcpy = re.search(r"\b(memcpy|memmove)\s*\(", mln)
        if m_mcpy:
            fn = m_mcpy.group(1)
            ext = _extract_balanced_parens(mln, m_mcpy.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            if len(args) >= 3:
                dst, src, length_expr = args[0].strip(), args[1].strip(), args[2].strip()
                dst_base = dst.lstrip("&")
                is_const_len = bool(re.fullmatch(r"\d+|sizeof\s*\([^)]+\)", length_expr))
                if not is_const_len:
                    # Identify length variable
                    len_vars = [v for v in re.findall(r"\b[A-Za-z_]\w*\b", length_expr) if v not in _C_KEYWORDS]
                    primary_len = len_vars[0] if len_vars else length_expr
                    has_upper = any(_has_bounds_check_before(masked_lines, v, idx, dst_base) for v in len_vars)
                    is_signed_len = any(v in signed_vars for v in len_vars)
                    has_nonneg = any(_has_nonneg_check_before(masked_lines, v, idx) for v in len_vars)

                    if is_signed_len and not has_nonneg:
                        hits.append(_RuleHit(
                            rule_id="signed_len_memcpy",
                            cwe_id="CWE-191",
                            secondary_cwes=("CWE-787", "CWE-190"),
                            line_no=line_no,
                            code=rln.strip(),
                            reason_zh=f"有符号长度变量 `{primary_len}` 未做非负校验即传入 {fn}(..., {length_expr})，负数隐式转换为 size_t 后将回绕为极大长度导致严重越界写。",
                            severity=0.88,
                            fix_hint_zh=f"在 {fn} 前同时校验 `{primary_len} >= 0` 与 `(size_t){primary_len} <= sizeof({dst_base})`（或目标缓冲区容量）。",
                            rewrite_kind="memcpy_guard",
                            meta={"dst": dst_base, "len_expr": length_expr, "len_var": primary_len, "is_stack": dst_base in stack_arrays, "signed": True},
                        ))
                    elif not has_upper:
                        cwe = "CWE-121" if dst_base in stack_arrays else "CWE-787"
                        hits.append(_RuleHit(
                            rule_id="unbounded_memcpy",
                            cwe_id=cwe,
                            secondary_cwes=("CWE-119", "CWE-120"),
                            line_no=line_no,
                            code=rln.strip(),
                            reason_zh=f"{fn} 的拷贝长度 `{length_expr}` 为非常量表达式且未见与目标缓冲区 `{dst_base}` 容量的上界校验，可能导致缓冲区越界写。",
                            severity=0.84,
                            fix_hint_zh=f"调用 {fn} 前校验 `(size_t)({length_expr}) <= {'sizeof(' + dst_base + ')' if dst_base in stack_arrays else 'dst_capacity'}`。",
                            rewrite_kind="memcpy_guard",
                            meta={"dst": dst_base, "len_expr": length_expr, "len_var": primary_len, "is_stack": dst_base in stack_arrays, "signed": is_signed_len},
                        ))

                    # Check subtraction underflow inside length_expr (e.g., len - 8)
                    m_sub = re.match(r"^([A-Za-z_]\w*)\s*-\s*(\d+)$", length_expr)
                    if m_sub:
                        sv, sval = m_sub.group(1), m_sub.group(2)
                        if not re.search(rf"\b{re.escape(sv)}\s*(?:>=|>|<|<=)\s*{sval}\b", "\n".join(masked_lines[:idx])):
                            hits.append(_RuleHit(
                                rule_id="sub_underflow_copy",
                                cwe_id="CWE-191",
                                secondary_cwes=("CWE-787",),
                                line_no=line_no,
                                code=rln.strip(),
                                reason_zh=f"拷贝长度 `{length_expr}` 执行减法前未校验 `{sv} >= {sval}`，短输入将触发整数下溢并导致巨量越界拷贝。",
                                severity=0.86,
                                fix_hint_zh=f"先校验 `if ({sv} < {sval}) {{ {ctx['err_return']} }}`。",
                                rewrite_kind="underflow_guard",
                                meta={"var": sv, "min_val": sval},
                            ))

        # C++ placement new size mismatch: `TypeB *p = new(buf) TypeB;`
        m_pnew = re.search(r"\bnew\s*\(\s*([A-Za-z_]\w*)\s*\)\s*([A-Za-z_]\w*)", mln)
        if m_pnew:
            buf_var, target_type = m_pnew.group(1), m_pnew.group(2)
            real_arr = ptr_aliases.get(buf_var, buf_var)
            arr_info = stack_arrays.get(real_arr)
            if arr_info:
                size_expr = arr_info["size_expr"]
                m_sz = re.search(r"sizeof\s*\(\s*([A-Za-z_]\w*)\s*\)", size_expr)
                if m_sz and m_sz.group(1) != target_type:
                    src_type = m_sz.group(1)
                    hits.append(_RuleHit(
                        rule_id="placement_new_overflow",
                        cwe_id="CWE-121",
                        secondary_cwes=("CWE-787", "CWE-119"),
                        line_no=line_no,
                        code=rln.strip(),
                        reason_zh=(
                            f"placement new 在指针 `{buf_var}`（指向第 {arr_info['line_no']} 行局部栈数组 `{real_arr}[sizeof({src_type})]`）"
                            f"上构造类型 `{target_type}` 对象，缓冲区尺寸与目标类型不匹配，写入成员字段时将触发栈缓冲区溢出。"
                        ),
                        severity=0.93,
                        fix_hint_zh=f"确保目标栈缓冲区容量至少为 `sizeof({target_type})`（如将 `{real_arr}` 尺寸调整为 `sizeof({target_type})` 或指向匹配大小的缓冲区）。",
                        rewrite_kind="placement_new",
                        meta={
                            "arr_name": real_arr,
                            "arr_line": arr_info["line_no"],
                            "src_type": src_type,
                            "target_type": target_type,
                        },
                    ))
            else:
                hits.append(_RuleHit(
                    rule_id="placement_new_unchecked",
                    cwe_id="CWE-121",
                    secondary_cwes=("CWE-787",),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=f"placement new 在原始缓冲区 `{buf_var}` 上构造 `{target_type}`，缺少显式容量与对齐校验，易导致栈/堆溢出。",
                    severity=0.78,
                    fix_hint_zh=f"使用 `static_assert` 或运行时校验确保 `{buf_var}` 容量 >= `sizeof({target_type})` 且满足 `alignof({target_type})`。",
                ))

        # ------------------------------------------------------------------
        # Detector 3: Broken / Missing-return EOF or bytes_left guard before unchecked read
        # ------------------------------------------------------------------
        m_broken_if = re.match(
            r"^\s*if\s*\(([^;{}]*(?:feof|bytes_left|get_bytes_left|remaining|avail)[^;{}]*)\)\s*$",
            mln,
        )
        if m_broken_if:
            cond = m_broken_if.group(1).strip()
            # Find next non-empty, non-comment code line
            next_idx = idx + 1
            while next_idx < len(masked_lines) and not masked_lines[next_idx].strip():
                next_idx += 1
            if next_idx < len(masked_lines):
                next_mln = masked_lines[next_idx]
                next_stripped = next_mln.strip()
                has_control_exit = bool(re.search(r"\b(?:return|goto|break|continue|abort|exit)\b", next_stripped))
                is_same_or_less_indent = _indent_width(raw_lines[next_idx]) <= _indent_width(raw_lines[idx])
                is_read_stmt = bool(re.search(r"\b(?:bytestream2_get_\w+|avio_r\w+|memcpy|read)\s*\(", next_stripped))
                if not has_control_exit and not next_stripped.startswith("{") and (is_same_or_less_indent or is_read_stmt):
                    hits.append(_RuleHit(
                        rule_id="missing_return_on_eof_or_bounds",
                        cwe_id="CWE-125",
                        secondary_cwes=("CWE-119",),
                        line_no=line_no,
                        code=rln.strip(),
                        reason_zh=(
                            f"边界/流结束判断 `if ({cond})` 缺少错误返回语句（`return`），"
                            f"导致条件成立时仅错误控制紧邻的第 {next_idx + 1} 行，后续无边界检查读取操作仍继续执行并触发缓冲区越界读。"
                        ),
                        severity=0.94,
                        fix_hint_zh=f"在 `if ({cond})` 分支内补全错误返回语句（如 `{ctx['err_return']}`），防止畸形短输入穿透执行。",
                        rewrite_kind="insert_return_after_if",
                        meta={"cond": cond, "next_line": next_idx + 1},
                    ))

        # ------------------------------------------------------------------
        # Detector 4: Format string with non-literal argument (CWE-134)
        # ------------------------------------------------------------------
        for fn_name, fmt_arg_idx in (
            ("printf", 0),
            ("vprintf", 0),
            ("fprintf", 1),
            ("dprintf", 1),
            ("syslog", 1),
            ("sprintf", 1),
            ("snprintf", 2),
        ):
            m_fmt = re.search(rf"\b{fn_name}\s*\(", mln)
            if not m_fmt:
                continue
            ext = _extract_balanced_parens(mln, m_fmt.end() - 1)
            if not ext:
                continue
            args = _split_c_args(ext[0])
            if len(args) > fmt_arg_idx:
                fmt_arg = args[fmt_arg_idx].strip()
                # Safe if string literal (shows as "" in masked line) or gettext/ALL_CAPS macro
                is_literal = (
                    fmt_arg.startswith('"')
                    or '""' in fmt_arg
                    or bool(re.fullmatch(r"[A-Z][A-Z0-9_]+", fmt_arg))
                    or bool(re.match(r"^(?:_|gettext|N_)\s*\(", fmt_arg))
                )
                if not is_literal and re.search(r"[a-z]", fmt_arg):
                    # Extract original raw expression for accurate rewrite
                    ext_raw = _extract_balanced_parens(rln, m_fmt.end() - 1)
                    raw_args = _split_c_args(ext_raw[0]) if ext_raw else args
                    raw_fmt = raw_args[fmt_arg_idx].strip() if len(raw_args) > fmt_arg_idx else fmt_arg
                    hits.append(_RuleHit(
                        rule_id="format_string",
                        cwe_id="CWE-134",
                        secondary_cwes=("CWE-20",),
                        line_no=line_no,
                        code=rln.strip(),
                        reason_zh=f"`{fn_name}` 将非常量变量 `{raw_fmt}` 直接作为格式字符串参数，外部可控输入包含 `%x`/`%n` 时将引发格式化字符串漏洞。",
                        severity=0.93,
                        fix_hint_zh=f"将格式串固定为字面量 `\"%s\"`，例如 `{fn_name}(..., \"%s\", {raw_fmt})`。",
                        rewrite_kind="format_string",
                        meta={"func": fn_name, "fmt_idx": fmt_arg_idx, "fmt_arg": raw_fmt},
                    ))

        # ------------------------------------------------------------------
        # Detector 5: OS Command Injection (CWE-78)
        # ------------------------------------------------------------------
        m_cmd = re.search(r"\b(system|popen)\s*\(", mln)
        if m_cmd:
            fn = m_cmd.group(1)
            ext = _extract_balanced_parens(mln, m_cmd.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            if args and not args[0].strip().startswith('"'):
                ext_raw = _extract_balanced_parens(rln, m_cmd.end() - 1)
                raw_cmd_arg = _split_c_args(ext_raw[0])[0].strip() if ext_raw else args[0].strip()
                hits.append(_RuleHit(
                    rule_id="command_injection",
                    cwe_id="CWE-78",
                    secondary_cwes=("CWE-20",),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=f"将非常量命令字符串 `{raw_cmd_arg}` 直接传入 `{fn}()` 执行 Shell 命令，若包含外部输入将导致操作系统命令注入。",
                    severity=0.94,
                    fix_hint_zh=f"避免使用 `{fn}()` 调用 Shell，改用 `execve`/`posix_spawn` 显式传递参数数组，并对参数实施严格白名单校验。",
                    rewrite_kind="command_injection",
                    meta={"func": fn, "cmd_arg": raw_cmd_arg},
                ))

        # ------------------------------------------------------------------
        # Detector 6: Process-global umask(0) race / permission defect (CWE-275 / CWE-362)
        # ------------------------------------------------------------------
        if re.search(r"\bumask\s*\(\s*0\s*\)", mln):
            hits.append(_RuleHit(
                rule_id="umask_zero_race",
                cwe_id="CWE-275",
                secondary_cwes=("CWE-362",),
                line_no=line_no,
                code=rln.strip(),
                reason_zh="调用 `umask(0)` 临时清空整个进程的权限掩码，在多线程并发窗口内其他线程创建的文件/目录将失去权限掩码保护。",
                severity=0.90,
                fix_hint_zh="删除 `umask(0)` 及其恢复调用，直接向 `mkdir`/`open` 传入 `0777`（或目标默认权限）由内核原子应用当前进程 umask。",
                rewrite_kind="umask_race",
            ))

        # TOCTOU: access/stat followed by open/fopen
        m_toctou = re.search(r"\b(access|stat|lstat)\s*\(", mln)
        if m_toctou:
            ext = _extract_balanced_parens(mln, m_toctou.end() - 1)
            args = _split_c_args(ext[0]) if ext else []
            if args:
                p_arg = _norm_expr(args[0])
                for later_idx in range(idx + 1, min(len(masked_lines), idx + 15)):
                    if re.search(rf"\b(?:fopen|open)\s*\(\s*{re.escape(p_arg)}\b", masked_lines[later_idx]):
                        hits.append(_RuleHit(
                            rule_id="toctou_file_race",
                            cwe_id="CWE-362",
                            secondary_cwes=("CWE-22",),
                            line_no=line_no,
                            code=rln.strip(),
                            reason_zh=f"先调用 `{m_toctou.group(1)}({p_arg}, ...)` 检查文件状态，随后在第 {later_idx + 1} 行打开同一路径，存在检查与使用间竞态条件（TOCTOU）。",
                            severity=0.80,
                            fix_hint_zh="直接以安全标志（如 `O_NOFOLLOW | O_CREAT | O_EXCL`）打开文件句柄，再用 `fstat(fd, ...)` 校验。",
                        ))
                        break

        # ------------------------------------------------------------------
        # Detector 7: Off-by-one loop bound (<=) & guard (> MAX_CONST) (CWE-193)
        # ------------------------------------------------------------------
        m_for = re.search(
            r"\bfor\s*\([^;]*;\s*([A-Za-z_]\w*)\s*<=\s*([A-Za-z_]\w*|\d+|sizeof\s*\([^)]+\))\s*;",
            mln,
        )
        if m_for:
            lvar, bound_expr = m_for.group(1), m_for.group(2).strip()
            # Check if any stack array of size bound_expr is indexed by lvar inside next lines
            matched_arr = None
            for aname, ainfo in stack_arrays.items():
                if ainfo["size_expr"] == bound_expr or bound_expr == f"sizeof({aname})":
                    for scan_i in range(idx + 1, min(len(masked_lines), idx + 15)):
                        if re.search(rf"\b{re.escape(aname)}\s*\[\s*{re.escape(lvar)}\s*\]", masked_lines[scan_i]):
                            matched_arr = aname
                            break
                if matched_arr:
                    break
            if matched_arr or bound_expr.startswith("sizeof("):
                hits.append(_RuleHit(
                    rule_id="loop_off_by_one",
                    cwe_id="CWE-193",
                    secondary_cwes=("CWE-787", "CWE-125"),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=f"循环条件 `{lvar} <= {bound_expr}` 使用了包含等于的比较符，当 `{lvar} == {bound_expr}` 时访问数组将发生差一越界。",
                    severity=0.88,
                    fix_hint_zh=f"将循环终止条件 `{lvar} <= {bound_expr}` 修正为 `{lvar} < {bound_expr}`。",
                    rewrite_kind="loop_off_by_one",
                    meta={"var": lvar, "bound": bound_expr},
                ))

        # Guard off-by-one: `if (... idx > MAX_CONST)` followed by `arr[idx]`
        m_if_hdr = re.search(r"\bif\s*\(", mln)
        if m_if_hdr:
            ext_cond = _extract_balanced_parens(mln, m_if_hdr.end() - 1)
            cond_str = ext_cond[0] if ext_cond else mln[m_if_hdr.end() :]
            for m_guard_obo in re.finditer(
                r"(?<![A-Za-z0-9_>\.])([A-Za-z_][\w\->\.]*)\s*>\s*([A-Z][A-Z0-9_]{2,})\b",
                cond_str,
            ):
                idx_expr, max_const = m_guard_obo.group(1).strip(), m_guard_obo.group(2)
                # Check if idx_expr is used as array subscript shortly after
                for scan_i in range(idx + 1, min(len(masked_lines), idx + 10)):
                    if re.search(rf"\[\s*{re.escape(idx_expr)}\s*\]", masked_lines[scan_i]):
                        hits.append(_RuleHit(
                            rule_id="guard_off_by_one",
                            cwe_id="CWE-193",
                            secondary_cwes=("CWE-125", "CWE-787"),
                            line_no=line_no,
                            code=rln.strip(),
                            reason_zh=(
                                f"数组下标上界检查使用 `{idx_expr} > {max_const}` 而非 `>=`，"
                                f"当 `{idx_expr} == {max_const}` 时绕过检查并在第 {scan_i + 1} 行触发差一越界访问。"
                            ),
                            severity=0.89,
                            fix_hint_zh=f"将上界检查修正为 `{idx_expr} >= {max_const}`。",
                            rewrite_kind="guard_off_by_one",
                            meta={"idx_expr": idx_expr, "max_const": max_const},
                        ))
                        break

        # ------------------------------------------------------------------
        # Detector 8: Division / Modulo by unchecked variable (CWE-369)
        # ------------------------------------------------------------------
        for m_div in re.finditer(r"(?<![/\*])([/%])(?!=)\s*([A-Za-z_][\w\->\.]*)", mln):
            op, denom = m_div.group(1), m_div.group(2).strip()
            if denom in _C_KEYWORDS or re.fullmatch(r"[A-Z][A-Z0-9_]+", denom):
                continue
            # Ignore `sizeof` or pointer dereference artifacts
            if denom == "sizeof":
                continue
            # Check if denom is guarded as non-zero or positive earlier
            esc_d = re.escape(denom)
            guarded = bool(re.search(
                rf"\b{esc_d}\s*(?:!=|==|>|<=|<)\s*0\b|\b0\s*(?:!=|==|<|>=|>)\s*{esc_d}\b|"
                rf"!\s*{esc_d}\b|\bassert\s*\([^)]*{esc_d}|\bMIN_NON_ZERO\b|\bMAX\s*\([^)]*{esc_d}",
                "\n".join(masked_lines[: idx + 1]),
            ))
            # Only flag if denom is a parameter, tainted, or clearly variable denominator
            base_d = denom.split("->")[0].split(".")[0]
            if not guarded and (denom in tainted_vars or base_d in params or denom in signed_vars):
                hits.append(_RuleHit(
                    rule_id="divide_by_zero",
                    cwe_id="CWE-369",
                    secondary_cwes=("CWE-20",),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=f"算术运算 `{op} {denom}` 的除数来自未做零值校验的变量 `{denom}`，输入为 0 时将触发除零异常导致崩溃。",
                    severity=0.80,
                    fix_hint_zh=f"在运算前增加零值防护：`if ({denom} == 0) {{ {ctx['err_return']} }}`。",
                    rewrite_kind="div_zero_guard",
                    meta={"denom": denom},
                ))
                break

        # ------------------------------------------------------------------
        # Detector 9: Subtraction underflow on external length (e.g. avio_skip(pb, length - 11))
        # ------------------------------------------------------------------
        for m_sub_arg in re.finditer(r"\b([A-Za-z_]\w*)\s*-\s*(\d+)\b", mln):
            svar, sval_str = m_sub_arg.group(1), m_sub_arg.group(2)
            sval = int(sval_str)
            if sval < 2 or svar not in tainted_vars:
                continue
            # Only flag when used in skip/copy/alloc/size/read calls
            if not re.search(r"\b(?:skip|avio_skip|memcpy|memmove|read|malloc|calloc|realloc|seek)\w*\s*\(", mln):
                continue
            prior_code = "\n".join(masked_lines[:idx])
            if not re.search(rf"\b{re.escape(svar)}\s*(?:>=|>|<|<=)\s*{sval}\b", prior_code):
                hits.append(_RuleHit(
                    rule_id="length_sub_underflow",
                    cwe_id="CWE-191",
                    secondary_cwes=("CWE-190", "CWE-125"),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=f"对外部输入长度 `{svar}` 执行 `{svar} - {sval}` 前未校验 `{svar} >= {sval}`，畸形短输入将产生负偏移或无符号下溢。",
                    severity=0.82,
                    fix_hint_zh=f"使用 `{svar} - {sval}` 前显式校验 `if ({svar} < {sval}) {{ {ctx['err_return']} }}`。",
                    rewrite_kind="underflow_guard",
                    meta={"var": svar, "min_val": sval_str},
                ))

        # ------------------------------------------------------------------
        # Detector 10: Re-entrancy check via container !vec.empty() (CWE-20)
        # ------------------------------------------------------------------
        m_empty = re.search(r"\bif\s*\([^)]*!\s*([A-Za-z_]\w*)\s*\.\s*empty\s*\(\s*\)", mln)
        if m_empty:
            vec_name = m_empty.group(1)
            # Flag if code parses a count from external data without rejecting count == 0
            has_count_read = bool(re.search(r"\b\w*Count\b|\bcount\b", joined_masked))
            rejects_zero = bool(re.search(r"\b\w*Count\s*(?:==\s*0|<=\s*0|<\s*1)\b", joined_masked))
            if has_count_read and not rejects_zero:
                hits.append(_RuleHit(
                    rule_id="empty_container_reentry",
                    cwe_id="CWE-20",
                    secondary_cwes=("CWE-362",),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=(
                        f"入口仅通过 `!{vec_name}.empty()` 判断是否已初始化，当首次畸形输入中的表项计数为 0 时容器仍为空，"
                        f"攻击者可构造重复数据块绕过重入状态检查。"
                    ),
                    severity=0.82,
                    fix_hint_zh=f"引入独立布尔状态标志（如 `mHas{vec_name.lstrip('m')}`）替代 `!{vec_name}.empty()`，并在解析完成后置为 `true`。",
                    rewrite_kind="reentry_flag",
                    meta={"vec_name": vec_name},
                ))

    # ------------------------------------------------------------------
    # Detector 11: Unchecked high-offset raw buffer reads (CWE-125)
    # ------------------------------------------------------------------
    high_offset_hits: list[tuple[int, str, str, int, int]] = []
    for idx, mln in enumerate(masked_lines):
        for m_ho in _HIGH_OFFSET_READ_RE.finditer(mln):
            macro_name = m_ho.group(1)
            bits = int(m_ho.group(2) or m_ho.group(3) or "32")
            ptr_name = m_ho.group(4)
            offset = int(m_ho.group(5))
            if offset >= 16:
                high_offset_hits.append((idx + 1, macro_name, ptr_name, offset, bits // 8))

    if high_offset_hits:
        max_end = max(off + width for _, _, _, off, width in high_offset_hits)
        first_line = min(ln for ln, _, _, _, _ in high_offset_hits)
        has_size_guard = bool(re.search(
            r"\b(?:psize|pkt_size|buf_size|data_size|size|len|bytes_left|end\s*-\s*p)\s*(?:<|<=|>=|>)\s*\d+",
            joined_masked,
        ))
        if not has_size_guard:
            # Report the highest-offset reads (up to 2 lines) so triggers stay crisp
            sorted_ho = sorted(high_offset_hits, key=lambda x: x[3], reverse=True)
            seen_ho_lines: set[int] = set()
            for ln_no, macro_name, ptr_name, offset, width in sorted_ho[:2]:
                if ln_no in seen_ho_lines:
                    continue
                seen_ho_lines.add(ln_no)
                hits.append(_RuleHit(
                    rule_id="unchecked_high_offset_read",
                    cwe_id="CWE-125",
                    secondary_cwes=("CWE-119",),
                    line_no=ln_no,
                    code=raw_lines[ln_no - 1].strip(),
                    reason_zh=(
                        f"在未校验数据包/缓冲区长度（需至少 {max_end} 字节）的情况下直接通过 "
                        f"`{macro_name}({ptr_name} + {offset})` 解引用高偏移内存，畸形短包将导致堆越界读。"
                    ),
                    severity=0.88,
                    fix_hint_zh=f"在首次固定偏移解引用前增加长度校验（如 `if (os->psize < {max_end}) {{ {ctx['err_return']} }}`）。",
                    rewrite_kind="high_offset_guard" if ln_no == sorted_ho[0][0] else "",
                    meta={"first_line": first_line, "min_size": max_end, "has_os": "os->" in joined_masked},
                ))

    # ------------------------------------------------------------------
    # Detector 12: Heap allocation size overflow & missing NULL check (CWE-190 / CWE-400 / CWE-476)
    # ------------------------------------------------------------------
    for alloc in ctx["allocs"]:
        afunc = alloc["func"]
        args = alloc["args"]
        ptr = alloc["ptr"]
        line_no = alloc["line_no"]
        idx = line_no - 1
        rln = raw_lines[idx]

        # (a) Size arithmetic overflow: malloc(a * b) or malloc(a + b)
        if afunc in ("malloc", "av_malloc", "av_mallocz", "g_malloc", "g_malloc0", "realloc", "av_realloc"):
            size_arg = args[1] if afunc in ("realloc", "av_realloc") and len(args) >= 2 else (args[0] if args else "")
            if size_arg and re.search(r"[\*\+]", size_arg):
                # Ignore pure constant expressions like `sizeof(T) + 1` or `16 * 4`
                sz_vars = [v for v in re.findall(r"\b[A-Za-z_]\w*\b", size_arg) if v not in _C_KEYWORDS and not re.fullmatch(r"[A-Z][A-Z0-9_]+", v)]
                if sz_vars:
                    prior_text = "\n".join(masked_lines[:idx])
                    has_ovf = bool(re.search(r"\b(?:SIZE_MAX|INT_MAX|UINT32_MAX|UINT_MAX|__builtin_\w+_overflow)\b", prior_text))
                    if not has_ovf:
                        hits.append(_RuleHit(
                            rule_id="alloc_size_overflow",
                            cwe_id="CWE-190",
                            secondary_cwes=("CWE-122", "CWE-787"),
                            line_no=line_no,
                            code=rln.strip(),
                            reason_zh=f"内存分配 `{afunc}({size_arg})` 的大小表达式包含算术运算且未见溢出上界检查，整数溢出回绕后可能分配极小缓冲区并导致后续堆溢出。",
                            severity=0.90,
                            fix_hint_zh=f"分配前对 `{size_arg}` 涉及的操作数增加 `SIZE_MAX` 除法溢出校验，或优先使用带溢出检查的 `calloc`。",
                            rewrite_kind="alloc_overflow_guard",
                            meta={"size_arg": size_arg, "vars": sz_vars},
                        ))

        # (b) External untrusted count passed directly to calloc / av_calloc / malloc without upper bound
        if afunc in ("calloc", "av_calloc", "malloc", "av_malloc") and args:
            cnt_arg = _norm_expr(args[0])
            cnt_leaf = cnt_arg.split("->")[-1]
            if cnt_arg in tainted_vars or cnt_leaf in tainted_vars:
                prior_text = "\n".join(masked_lines[:idx])
                has_cap = bool(re.search(
                    rf"{re.escape(cnt_leaf)}\s*(?:>|>=|<|<=)\s*(?:\d+|[A-Z][A-Z0-9_]+)",
                    prior_text,
                ))
                if not has_cap:
                    hits.append(_RuleHit(
                        rule_id="unbounded_external_alloc",
                        cwe_id="CWE-190",
                        secondary_cwes=("CWE-400", "CWE-122"),
                        line_no=line_no,
                        code=rln.strip(),
                        reason_zh=f"直接将来自外部输入的计数 `{cnt_arg}` 传入 `{afunc}` 分配内存，未对最大条目数做上界校验，易导致整数溢出或巨额内存耗尽。",
                        severity=0.85,
                        fix_hint_zh=f"在调用 `{afunc}` 前对 `{cnt_arg}` 施加合法上下界检查（如 `if ({cnt_arg} <= 0 || {cnt_arg} > MAX_ENTRIES) {{ {ctx['err_return']} }}`）。",
                        rewrite_kind="external_alloc_guard",
                        meta={"cnt_arg": cnt_arg},
                    ))

        # (c) Missing NULL check after allocation before dereference
        if ptr and not alloc["inline_checked"] and afunc not in ("g_malloc", "g_malloc0", "g_strdup"):
            # Note: GLib's g_malloc/g_strdup abort on OOM (unless g_try_malloc), so skip to avoid noise
            esc_p = re.escape(ptr)
            deref_pat = re.compile(
                rf"\*\s*{esc_p}\b|\b{esc_p}\s*->|\b{esc_p}\s*\[|\b(?:memcpy|memmove|memset|strcpy|strncpy|sprintf|snprintf|fread|fwrite|fprintf|fgets)\s*\(\s*{esc_p}\b"
            )
            for scan_i in range(idx + 1, min(len(masked_lines), idx + 20)):
                if deref_pat.search(masked_lines[scan_i]):
                    if not _has_null_check_between(masked_lines, ptr, idx + 1, scan_i):
                        hits.append(_RuleHit(
                            rule_id="missing_null_check",
                            cwe_id="CWE-476",
                            secondary_cwes=("CWE-252",),
                            line_no=line_no,
                            code=rln.strip(),
                            reason_zh=f"`{afunc}` 返回指针 `{ptr}` 后未判空，即在第 {scan_i + 1} 行直接解引用或写入，内存分配/打开失败时将触发空指针解引用崩溃。",
                            severity=0.84,
                            fix_hint_zh=f"紧随分配语句后增加 `if ({ptr} == NULL) {{ {ctx['err_return']} }}`。",
                            rewrite_kind="null_check",
                            meta={"ptr": ptr},
                        ))
                    break

    # ------------------------------------------------------------------
    # Detector 13: Buffer reservation macro vs variable loop length mismatch (CWE-119)
    # ------------------------------------------------------------------
    for idx, mln in enumerate(masked_lines):
        m_res = re.search(r"\b(\w*(?:assure_space|reserve|ensure_capacity|alloc_buf)\w*)\s*\(", mln)
        if not m_res:
            continue
        ext = _extract_balanced_parens(mln, m_res.end() - 1)
        args = _split_c_args(ext[0]) if ext else []
        if len(args) >= 2:
            buf_arg, cap_arg = args[0].strip(), args[1].strip()
            if re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", cap_arg):
                # Look for an unchecked length parameter driving a subsequent loop
                len_params = [
                    p for p in params
                    if re.search(r"(?:len|size|count|num)", p, re.IGNORECASE)
                ]
                for lp in len_params:
                    used_in_calc_or_loop = bool(re.search(rf"\b{re.escape(lp)}\b", "\n".join(masked_lines[idx + 1 :])))
                    checked_vs_cap = bool(re.search(rf"\b{re.escape(lp)}\s*(?:>|>=|<|<=)\s*{re.escape(cap_arg)}\b", joined_masked))
                    if used_in_calc_or_loop and not checked_vs_cap:
                        hits.append(_RuleHit(
                            rule_id="fixed_reserve_variable_loop",
                            cwe_id="CWE-119",
                            secondary_cwes=("CWE-787", "CWE-122"),
                            line_no=idx + 1,
                            code=raw_lines[idx].strip(),
                            reason_zh=(
                                f"缓冲区仅按固定常量 `{cap_arg}` 预留空间，但后续写入循环次数由外部参数 `{lp}` 决定且未校验 `{lp} <= {cap_arg}`，"
                                f"当 `{lp} > {cap_arg}` 时将引发堆缓冲区越界写。"
                            ),
                            severity=0.86,
                            fix_hint_zh=f"校验 `{lp} >= 0` 且不超过上限，并改按实际长度调用 `{m_res.group(1)}({buf_arg}, {lp})`。",
                            rewrite_kind="reserve_dynamic_len",
                            meta={"func": m_res.group(1), "buf_arg": buf_arg, "cap_arg": cap_arg, "len_param": lp},
                        ))
                        break

    # ------------------------------------------------------------------
    # Detector 14: Double Free & Use-After-Free lifecycle tracking (CWE-415 / CWE-416)
    # ------------------------------------------------------------------
    free_call_re = re.compile(
        r"\b(free|g_free|av_free|kfree|vfree|[a-zA-Z_]\w*_free)\s*\("
    )
    delete_re = re.compile(r"\bdelete\s*(?:\[\s*\])?\s*([A-Za-z_][\w\->\.]*)\s*;")

    # Track freed expressions: expr -> (free_line_no, free_kind, brace_depth, branch_id)
    freed: dict[str, tuple[int, str, int, int]] = {}
    brace_depth = 0
    branch_counter = 0
    block_stack: list[dict[str, Any]] = []  # track blocks to undo frees on early-return branches
    pending_else = False

    for idx, mln in enumerate(masked_lines):
        line_no = idx + 1
        rln = raw_lines[idx]
        stripped = mln.strip()
        if not stripped:
            continue

        # Simple branch/block tracking
        if re.match(r"^\s*\}\s*else\b", mln):
            # Pop previous if-block; frees done only inside the `if` branch do not hold in `else`
            if block_stack:
                closed = block_stack.pop()
                for expr in closed["freed_here"]:
                    if expr in freed and freed[expr][0] in closed["free_lines"]:
                        freed.pop(expr, None)
            brace_depth = max(0, brace_depth - 1)
            pending_else = True
            if "{" in mln:
                branch_counter += 1
                brace_depth += 1
                block_stack.append({"depth": brace_depth, "freed_here": set(), "free_lines": set(), "exited": False})
                pending_else = False
            continue

        opens = mln.count("{")
        closes = mln.count("}")
        if opens > 0 and closes == 0:
            for _ in range(opens):
                branch_counter += 1
                brace_depth += 1
                block_stack.append({"depth": brace_depth, "freed_here": set(), "free_lines": set(), "exited": False})
            pending_else = False

        # Check for re-assignment / reset to NULL BEFORE UAF check
        for expr in list(freed.keys()):
            esc = re.escape(expr)
            # Assignment to expr (e.g., `ptr = NULL;` or `ptr = malloc(...)` or `init(&x)`)
            if re.search(rf"(?<![=!<>])\b{esc}\s*=\s*(?!=)", mln) or (
                expr.startswith("&") and re.search(rf"\b\w+_init\s*\(\s*{esc}\s*\)", mln)
            ):
                freed.pop(expr, None)

        # Detect free(...) / *_free(...) calls
        free_matches: list[tuple[str, str]] = []
        for m_fr in free_call_re.finditer(mln):
            ffunc = m_fr.group(1)
            if ffunc.endswith("_freep"):
                continue  # av_freep zeroes pointer, safe against double free
            ext = _extract_balanced_parens(mln, m_fr.end() - 1)
            if ext:
                fargs = _split_c_args(ext[0])
                if fargs:
                    free_matches.append((ffunc, _norm_expr(fargs[0])))
        for m_del in delete_re.finditer(mln):
            free_matches.append(("delete", _norm_expr(m_del.group(1))))

        freed_this_line: set[str] = set()
        for ffunc, expr in free_matches:
            if not expr or expr in ("NULL", "nullptr", "0"):
                continue
            freed_this_line.add(expr)
            if expr in freed:
                first_line, first_fn, _, _ = freed[expr]
                hits.append(_RuleHit(
                    rule_id="double_free",
                    cwe_id="CWE-415",
                    secondary_cwes=("CWE-416",),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=(
                        f"对象/指针 `{expr}` 已在第 {first_line} 行经 `{first_fn}` 释放且期间未置空或重新分配，"
                        f"在第 {line_no} 行再次执行 `{ffunc}` 将触发双重释放（Double Free）。"
                    ),
                    severity=0.95,
                    fix_hint_zh=f"在第 {first_line} 行首次释放 `{expr}` 后立即将其置为 `NULL`（或删除第 {line_no} 行冗余释放调用）。",
                    rewrite_kind="double_free",
                    meta={"expr": expr, "first_line": first_line, "second_line": line_no, "func": ffunc},
                ))
            else:
                freed[expr] = (line_no, ffunc, brace_depth, branch_counter)
                if block_stack:
                    block_stack[-1]["freed_here"].add(expr)
                    block_stack[-1]["free_lines"].add(line_no)

        # Detect Use-After-Free on currently freed expressions (excluding lines that just freed or checked NULL)
        for expr, (f_line, f_fn, _, _) in list(freed.items()):
            if expr in freed_this_line or expr.startswith("&"):
                continue
            esc = re.escape(expr)
            # Ignore pure NULL checks
            if re.search(rf"\b{esc}\s*(?:==|!=)\s*(?:NULL|nullptr|0)\b|\bif\s*\(\s*!?\s*{esc}\s*\)", mln):
                continue
            use_pat = re.compile(
                rf"\*\s*{esc}\b|\b{esc}\s*->|\b{esc}\s*\[|\b(?:printf|fprintf|puts|strcpy|memcpy|strlen|strcmp|write|send)\s*\([^)]*\b{esc}\b"
            )
            if use_pat.search(mln):
                hits.append(_RuleHit(
                    rule_id="use_after_free",
                    cwe_id="CWE-416",
                    secondary_cwes=("CWE-415",),
                    line_no=line_no,
                    code=rln.strip(),
                    reason_zh=f"指针 `{expr}` 已在第 {f_line} 行经 `{f_fn}` 释放，第 {line_no} 行仍继续解引用或访问该悬垂指针，触发释放后使用（UAF）。",
                    severity=0.95,
                    fix_hint_zh=f"在释放 `{expr}` 后立即置空 `{expr} = NULL;`，并将所有读取/使用操作移至释放之前或增加非空检查。",
                    rewrite_kind="use_after_free",
                    meta={"expr": expr, "free_line": f_line, "use_line": line_no},
                ))
                freed.pop(expr, None)  # Report once per freed pointer

        # Track early-exit blocks (`if (err) { free(p); return -1; }`)
        if re.search(r"\b(?:return|goto|exit|abort)\b", stripped) and block_stack:
            block_stack[-1]["exited"] = True

        if closes > 0:
            for _ in range(closes):
                brace_depth = max(0, brace_depth - 1)
                if block_stack:
                    closed = block_stack.pop()
                    if closed["exited"]:
                        for expr in closed["freed_here"]:
                            if expr in freed and freed[expr][0] in closed["free_lines"]:
                                freed.pop(expr, None)

    # ------------------------------------------------------------------
    # Detector 15: Modulo-to-zero infinite loop in while loop (CWE-835)
    # ------------------------------------------------------------------
    for idx, mln in enumerate(masked_lines):
        m_while = re.search(r"\bwhile\s*\(\s*([A-Za-z_]\w*)\s*>\s*0\s*\)", mln)
        if not m_while:
            continue
        rem_var = m_while.group(1)
        # Collect all variables modified via `var %= align` within the while loop body
        mod_hits: dict[str, tuple[int, str]] = {}
        matched_mod: tuple[int, str, str] | None = None
        for scan_i in range(idx + 1, min(len(masked_lines), idx + 60)):
            smln = masked_lines[scan_i]
            m_mod = re.search(r"\b([A-Za-z_]\w*)\s*%=\s*([A-Za-z_][\w\->\.]*)", smln)
            if m_mod:
                mod_hits.setdefault(m_mod.group(1), (scan_i + 1, m_mod.group(2)))
            m_dec = re.search(rf"\b{re.escape(rem_var)}\s*-=\s*([A-Za-z_]\w*)\b", smln)
            if m_dec and m_dec.group(1) in mod_hits:
                step_var = m_dec.group(1)
                mod_line, align_expr = mod_hits[step_var]
                matched_mod = (mod_line, step_var, align_expr)
                break
        if matched_mod:
            mod_line, step_var, align_expr = matched_mod
            has_zero_break = bool(re.search(
                rf"\b{re.escape(step_var)}\s*(?:==\s*0|<=\s*0|<\s*1)\b",
                "\n".join(masked_lines[mod_line - 1 : min(len(masked_lines), mod_line + 30)]),
            ))
            if not has_zero_break:
                hits.append(_RuleHit(
                    rule_id="modulo_zero_infinite_loop",
                    cwe_id="CWE-835",
                    secondary_cwes=("CWE-190", "CWE-400"),
                    line_no=mod_line,
                    code=raw_lines[mod_line - 1].strip(),
                    reason_zh=(
                        f"在 `while ({rem_var} > 0)` 循环中执行 `{step_var} %= {align_expr}`，"
                        f"当 `{step_var}` 退化为 0 时，`{rem_var} -= {step_var}` 无法递减，将导致无限循环拒绝服务。"
                    ),
                    severity=0.91,
                    fix_hint_zh=f"在对齐取模后校验 `{step_var} > 0`（或取模前确保 `{rem_var} >= {align_expr}`），避免零步长导致死循环。",
                    rewrite_kind="zero_step_loop_guard",
                    meta={"step_var": step_var, "align_expr": align_expr},
                ))

    # ------------------------------------------------------------------
    # Detector 16: Unchecked return value + uninitialized output variable (CWE-252 / CWE-457)
    # ------------------------------------------------------------------
    for idx, mln in enumerate(masked_lines):
        line_no = idx + 1
        rln = raw_lines[idx]
        # Bare function call statement (return value completely discarded)
        m_bare = re.match(r"^\s*([A-Za-z_]\w*)\s*\((.+)\)\s*;\s*$", mln)
        if not m_bare:
            continue
        cname, carg_str = m_bare.group(1), m_bare.group(2)
        if cname in _C_KEYWORDS or cname.startswith(("print", "av_log", "DPRINTF", "ALOG", "assert", "free", "g_free", "av_free", "av_freep")):
            continue
        # Check if an uninitialized local is passed by address `&var` and then returned/used
        for uvar, (utype, uline) in uninit_locals.items():
            if uline >= line_no:
                continue
            if re.search(rf"&\s*{re.escape(uvar)}\b", carg_str):
                # Ensure uvar wasn't initialized between declaration and this call
                inited = any(
                    re.search(rf"\b{re.escape(uvar)}\s*=(?!=)", masked_lines[k])
                    for k in range(uline, idx)
                )
                returned_or_used = any(
                    re.search(rf"\breturn\s+{re.escape(uvar)}\b", masked_lines[k])
                    for k in range(idx + 1, min(len(masked_lines), idx + 8))
                )
                if not inited and returned_or_used:
                    hits.append(_RuleHit(
                        rule_id="unchecked_outparam_return",
                        cwe_id="CWE-252",
                        secondary_cwes=("CWE-457",),
                        line_no=line_no,
                        code=rln.strip(),
                        reason_zh=(
                            f"调用 `{cname}(..., &{uvar}, ...)` 未检查其错误返回值，而第 {uline} 行声明的局部变量 `{uvar}` 未初始化；"
                            f"若 `{cname}` 执行失败，后续直接返回 `{uvar}` 将泄露未初始化栈内存或返回非法结果。"
                        ),
                        severity=0.87,
                        fix_hint_zh=f"将 `{uvar}` 初始化为默认值，并检查 `if ({cname}(...) != 0) {{ {ctx['err_return']} }}`。",
                        rewrite_kind="check_outparam_call",
                        meta={"call_name": cname, "uvar": uvar, "uline": uline},
                    ))
                    break

        # Security-critical libc calls whose return value must never be ignored
        if cname in ("setuid", "seteuid", "setgid", "setegid", "chroot", "chdir", "fread", "read", "write"):
            hits.append(_RuleHit(
                rule_id="unchecked_security_return",
                cwe_id="CWE-252",
                secondary_cwes=("CWE-20",),
                line_no=line_no,
                code=rln.strip(),
                reason_zh=f"关键系统/I/O 调用 `{cname}(...)` 的返回值被忽略，失败时程序可能继续以异常权限或不完整数据运行。",
                severity=0.78,
                fix_hint_zh=f"检查 `{cname}(...)` 返回值并在失败时立即返回错误。",
                rewrite_kind="check_call_ret",
                meta={"call_name": cname},
            ))

    # ------------------------------------------------------------------
    # Detector 17: Path traversal via concatenated path passed to file API (CWE-22)
    # ------------------------------------------------------------------
    if path_concat_vars:
        has_path_sanitization = bool(re.search(r'"\.\."|\brealpath\b|\bstrstr\s*\([^)]*"\.\."', code))
        if not has_path_sanitization:
            for idx, mln in enumerate(masked_lines):
                m_fapi = re.search(r"\b(fopen|open|unlink|remove|rename|stat)\s*\(", mln)
                if not m_fapi:
                    continue
                ext = _extract_balanced_parens(mln, m_fapi.end() - 1)
                args = _split_c_args(ext[0]) if ext else []
                if args:
                    pvar = args[0].strip()
                    if pvar in path_concat_vars:
                        hits.append(_RuleHit(
                            rule_id="path_traversal",
                            cwe_id="CWE-22",
                            secondary_cwes=("CWE-20",),
                            line_no=idx + 1,
                            code=raw_lines[idx].strip(),
                            reason_zh=(
                                f"路径缓冲区 `{pvar}` 在第 {path_concat_vars[pvar]} 行由外部输入拼接生成，未经 `..` 过滤或 `realpath` 规范化校验即传入 `{m_fapi.group(1)}()`，存在路径遍历风险。"
                            ),
                            severity=0.84,
                            fix_hint_zh="拒绝包含 `..` 或路径分隔符的外部文件名，并使用 `realpath()` 验证目标路径位于受限根目录内。",
                            rewrite_kind="path_traversal_guard",
                            meta={"pvar": pvar},
                        ))
                        break

    # ------------------------------------------------------------------
    # Detector 18: Unchecked external array indexing (CWE-125 / CWE-787)
    # ------------------------------------------------------------------
    if not any(h.rule_id in ("guard_off_by_one", "loop_off_by_one") for h in hits):
        for idx, mln in enumerate(masked_lines):
            # Look for `arr[idx_expr]` where arr is a local stack array and idx_expr is external/nested
            for m_idx in re.finditer(r"\b([A-Za-z_]\w*)\s*\[\s*([^\[\]]+(?:\[[^\]]+\][^\[\]]*)?)\s*\]", mln):
                arr_name, idx_expr = m_idx.group(1), m_idx.group(2).strip()
                if arr_name not in stack_arrays or idx_expr.isdigit():
                    continue
                if idx == stack_arrays[arr_name]["line_no"] - 1:
                    continue  # Declaration line itself
                # Simple loop index with `< size` is safe
                if re.fullmatch(r"[A-Za-z_]\w*", idx_expr):
                    if _has_bounds_check_before(masked_lines, idx_expr, idx, stack_arrays[arr_name]["size_expr"]):
                        continue
                    if idx_expr not in tainted_vars and idx_expr not in params:
                        continue
                    is_write = bool(re.match(rf"^\s*{re.escape(arr_name)}\s*\[[^\]]+\]\s*=(?!=)", mln))
                    hits.append(_RuleHit(
                        rule_id="unchecked_array_index",
                        cwe_id="CWE-787" if is_write else "CWE-125",
                        secondary_cwes=("CWE-119",),
                        line_no=idx + 1,
                        code=raw_lines[idx].strip(),
                        reason_zh=f"数组 `{arr_name}`（长度 `{stack_arrays[arr_name]['size_expr']}`）使用未经局部边界校验的外部下标 `{idx_expr}` 执行{'写入' if is_write else '读取'}，存在越界风险。",
                        severity=0.82 if is_write else 0.76,
                        fix_hint_zh=f"访问前校验 `if ({idx_expr} < 0 || (size_t){idx_expr} >= sizeof({arr_name}) / sizeof({arr_name}[0])) {{ {ctx['err_return']} }}`。",
                        rewrite_kind="array_index_guard",
                        meta={"arr": arr_name, "idx_expr": idx_expr},
                    ))
                elif "[" in idx_expr or "->" in idx_expr:
                    # Nested / indirect index into small static table (note: may have caller invariant)
                    hits.append(_RuleHit(
                        rule_id="nested_array_index",
                        cwe_id="CWE-125",
                        secondary_cwes=("CWE-119",),
                        line_no=idx + 1,
                        code=raw_lines[idx].strip(),
                        reason_zh=f"静态数组 `{arr_name}`（长度 `{stack_arrays[arr_name]['size_expr']}`）使用嵌套/外部结构体下标 `{idx_expr}` 查表且函数内缺少局部值域校验（若依赖调用方前置不变量，建议显式断言）。",
                        severity=0.62,
                        fix_hint_zh=f"在查表前校验索引值位于 `[0, {stack_arrays[arr_name]['size_expr']})` 区间内。",
                    ))
                    break

    # Deduplicate same (rule_id, line_no)
    dedup: dict[tuple[str, int], _RuleHit] = {}
    for h in hits:
        key = (h.rule_id, h.line_no)
        if key not in dedup or h.severity > dedup[key].severity:
            dedup[key] = h
    return sorted(dedup.values(), key=lambda x: (-x.severity, x.line_no)), ctx


# ---------------------------------------------------------------------------
# Concrete source-level safe rewriter (`fixed_code`)
# ---------------------------------------------------------------------------

def _synthesize_fixed_code(
    code: str,
    hits: list[_RuleHit],
    ctx: dict[str, Any],
    risk_level: str,
    top_suspicious: list[dict[str, Any]],
) -> str:
    """Apply safe, syntax-preserving C/C++ rewrites to synthesize ``fixed_code``."""
    if not code or not code.strip():
        return code
    if risk_level == "未见明显风险" and not hits:
        return code

    lines = code.splitlines()
    err_ret = ctx.get("err_return", "return -1;")
    insert_before: dict[int, list[str]] = defaultdict(list)  # 0-based line idx
    insert_after: dict[int, list[str]] = defaultdict(list)
    replace_line: dict[int, str] = {}
    changed = False

    # Process highest-impact hits first; avoid conflicting edits on the same line
    handled_lines: set[int] = set()
    handled_kinds: set[str] = set()

    for h in hits:
        idx = h.line_no - 1
        if idx < 0 or idx >= len(lines):
            continue
        raw = lines[idx]
        ind = _line_indent(raw)
        kind = h.rewrite_kind
        meta = h.meta

        if kind == "gets" and idx not in handled_lines:
            buf = meta.get("buf", "buf")
            new_ln = re.sub(
                r"\bgets\s*\(\s*[^)]+\)",
                f"fgets({buf}, sizeof({buf}), stdin)",
                raw,
                count=1,
            )
            if new_ln != raw:
                replace_line[idx] = new_ln
                insert_after[idx].append(f'{ind}{buf}[strcspn({buf}, "\\r\\n")] = \'\\0\';')
                handled_lines.add(idx)
                changed = True

        elif kind == "strcpy" and idx not in handled_lines:
            dst, src, is_stack = meta["dst"], meta["src"], meta["is_stack"]
            cap = f"sizeof({dst})" if is_stack else f"sizeof({dst}) /* 请替换为实际目标容量 */"
            m = re.search(r"\bstrcpy\s*\(", raw)
            if m:
                ext = _extract_balanced_parens(raw, m.end() - 1)
                if ext:
                    replacement = f'snprintf({dst}, {cap}, "%s", {src})'
                    replace_line[idx] = raw[: m.start()] + replacement + raw[ext[1] + 1 :]
                    handled_lines.add(idx)
                    changed = True

        elif kind == "strcat" and idx not in handled_lines:
            dst, src, is_stack = meta["dst"], meta["src"], meta["is_stack"]
            cap = f"sizeof({dst})" if is_stack else f"sizeof({dst}) /* 请替换为实际目标容量 */"
            m = re.search(r"\bstrcat\s*\(", raw)
            if m:
                ext = _extract_balanced_parens(raw, m.end() - 1)
                if ext:
                    replacement = f"strncat({dst}, {src}, {cap} - strlen({dst}) - 1)"
                    replace_line[idx] = raw[: m.start()] + replacement + raw[ext[1] + 1 :]
                    handled_lines.add(idx)
                    changed = True

        elif kind == "sprintf" and idx not in handled_lines:
            fn = meta["func"]
            dst = meta["dst"]
            is_stack = meta["is_stack"]
            cap = f"sizeof({dst})" if is_stack else f"sizeof({dst}) /* 请替换为实际目标容量 */"
            safe_fn = "vsnprintf" if fn == "vsprintf" else "snprintf"
            m = re.search(rf"\b{fn}\s*\(", raw)
            if m:
                ext = _extract_balanced_parens(raw, m.end() - 1)
                if ext:
                    args = _split_c_args(ext[0])
                    if len(args) >= 2:
                        rest = ", ".join(args[1:])
                        replacement = f"{safe_fn}({dst}, {cap}, {rest})"
                        replace_line[idx] = raw[: m.start()] + replacement + raw[ext[1] + 1 :]
                        handled_lines.add(idx)
                        changed = True

        elif kind == "scanf_s" and idx not in handled_lines:
            new_ln = raw.replace("%s", "%63s")
            if new_ln != raw:
                replace_line[idx] = new_ln
                handled_lines.add(idx)
                changed = True

        elif kind == "memcpy_guard":
            dst = meta["dst"]
            len_expr = meta["len_expr"]
            len_var = meta["len_var"]
            is_stack = meta["is_stack"]
            is_signed = meta["signed"]
            conds: list[str] = []
            if is_signed:
                conds.append(f"({len_var}) < 0")
            if is_stack:
                conds.append(f"(size_t)({len_expr}) > sizeof({dst})")
            else:
                conds.append(f"{dst} == NULL")
                conds.append(f"(size_t)({len_expr}) > dst_size /* 请校验目标缓冲区容量 */")
            insert_before[idx].append(f"{ind}if ({' || '.join(conds)}) {{ {err_ret} }}")
            changed = True

        elif kind == "placement_new":
            arr_idx = meta["arr_line"] - 1
            src_type = meta["src_type"]
            target_type = meta["target_type"]
            if 0 <= arr_idx < len(lines) and arr_idx not in handled_lines:
                new_decl = lines[arr_idx].replace(f"sizeof({src_type})", f"sizeof({target_type})")
                if new_decl != lines[arr_idx]:
                    replace_line[arr_idx] = new_decl
                    handled_lines.add(arr_idx)
                    changed = True

        elif kind == "insert_return_after_if":
            insert_after[idx].append(f"{ind}    {err_ret}")
            changed = True

        elif kind == "high_offset_guard" and "high_offset_guard" not in handled_kinds:
            target_idx = meta["first_line"] - 1
            min_size = meta["min_size"]
            size_var = "os->psize" if meta.get("has_os") else "buf_size"
            t_ind = _line_indent(lines[target_idx]) if 0 <= target_idx < len(lines) else ind
            insert_before[target_idx].append(f"{t_ind}if ({size_var} < {min_size}) {{ {err_ret} }}")
            handled_kinds.add("high_offset_guard")
            changed = True

        elif kind == "alloc_overflow_guard":
            vars_list = meta.get("vars", [])
            if len(vars_list) >= 2:
                a, b = vars_list[0], vars_list[1]
                insert_before[idx].append(
                    f"{ind}if (({a}) <= 0 || ({b}) <= 0 || (size_t)({a}) > SIZE_MAX / (size_t)({b})) {{ {err_ret} }}"
                )
            else:
                v = vars_list[0] if vars_list else "n"
                insert_before[idx].append(
                    f"{ind}if (({v}) <= 0 || (size_t)({v}) > SIZE_MAX / 2) {{ {err_ret} }}"
                )
            changed = True

        elif kind == "external_alloc_guard" and f"ext_alloc:{meta['cnt_arg']}" not in handled_kinds:
            cnt = meta["cnt_arg"]
            insert_before[idx].append(
                f"{ind}if (({cnt}) <= 0 || ({cnt}) > 65536) {{ {err_ret} }}"
            )
            handled_kinds.add(f"ext_alloc:{cnt}")
            changed = True

        elif kind == "null_check":
            ptr = meta["ptr"]
            insert_after[idx].append(f"{ind}if ({ptr} == NULL) {{ {err_ret} }}")
            changed = True

        elif kind == "underflow_guard":
            sv, mv = meta["var"], meta["min_val"]
            insert_before[idx].append(f"{ind}if (({sv}) < {mv}) {{ {err_ret} }}")
            changed = True

        elif kind == "reserve_dynamic_len" and idx not in handled_lines:
            cap_arg = meta["cap_arg"]
            lp = meta["len_param"]
            insert_before[idx].append(f"{ind}if ({lp} < 0 || {lp} > {cap_arg}) {{ {err_ret} }}")
            replace_line[idx] = raw.replace(cap_arg, lp, 1)
            handled_lines.add(idx)
            changed = True

        elif kind == "double_free":
            expr = meta["expr"]
            first_idx = meta["first_line"] - 1
            second_idx = meta["second_line"] - 1
            ffunc = meta["func"]
            if expr.startswith("&") or ffunc.endswith("_free"):
                # Redundant custom wrapper free: comment out duplicate second free
                if second_idx not in handled_lines:
                    s_ind = _line_indent(lines[second_idx])
                    replace_line[second_idx] = f"{s_ind}/* 已移除重复释放: {lines[second_idx].strip()} */"
                    handled_lines.add(second_idx)
                    changed = True
            else:
                if 0 <= first_idx < len(lines):
                    f_ind = _line_indent(lines[first_idx])
                    insert_after[first_idx].append(f"{f_ind}{expr} = NULL;")
                if second_idx not in handled_lines:
                    s_ind = _line_indent(lines[second_idx])
                    replace_line[second_idx] = f"{s_ind}if ({expr} != NULL) {{ {lines[second_idx].strip()} {expr} = NULL; }}"
                    handled_lines.add(second_idx)
                changed = True

        elif kind == "use_after_free":
            expr = meta["expr"]
            free_idx = meta["free_line"] - 1
            use_idx = meta["use_line"] - 1
            if 0 <= free_idx < len(lines):
                f_ind = _line_indent(lines[free_idx])
                insert_after[free_idx].append(f"{f_ind}{expr} = NULL;")
            if 0 <= use_idx < len(lines) and use_idx not in handled_lines:
                u_ind = _line_indent(lines[use_idx])
                replace_line[use_idx] = f"{u_ind}if ({expr} != NULL) {{ {lines[use_idx].strip()} }}"
                handled_lines.add(use_idx)
            changed = True

        elif kind == "format_string" and idx not in handled_lines:
            fn = meta["func"]
            fmt_idx = meta["fmt_idx"]
            m = re.search(rf"\b{fn}\s*\(", raw)
            if m:
                ext = _extract_balanced_parens(raw, m.end() - 1)
                if ext:
                    args = _split_c_args(ext[0])
                    if len(args) > fmt_idx:
                        new_args = args[:fmt_idx] + ['"%s"'] + args[fmt_idx:]
                        replace_line[idx] = raw[: m.start()] + f"{fn}({', '.join(new_args)})" + raw[ext[1] + 1 :]
                        handled_lines.add(idx)
                        changed = True

        elif kind == "command_injection":
            cmd_arg = meta["cmd_arg"]
            insert_before[idx].append(
                f"{ind}/* 安全加固: 禁止将未净化输入传入 Shell；请校验白名单或改用 execve 参数数组 */"
            )
            insert_before[idx].append(
                f'{ind}if ({cmd_arg} == NULL || strpbrk({cmd_arg}, ";|&`$()<>\\n\\r") != NULL) {{ {err_ret} }}'
            )
            changed = True

        elif kind == "umask_race":
            # Remove/comment umask(0) & umask(mask), replace `0777 ^ mask` with `0777`
            replace_line[idx] = f"{ind}/* 已移除并发不安全的全局 umask(0) 调用 */"
            handled_lines.add(idx)
            for k in range(idx + 1, min(len(lines), idx + 5)):
                if re.search(r"\bumask\s*\(", lines[k]):
                    replace_line[k] = f"{_line_indent(lines[k])}/* 已移除配套 umask 恢复调用 */"
                    handled_lines.add(k)
                if "0777 ^" in lines[k]:
                    replace_line[k] = re.sub(r"0777\s*\^\s*\w+", "0777", lines[k])
                    handled_lines.add(k)
            changed = True

        elif kind == "loop_off_by_one" and idx not in handled_lines:
            lvar, bound = meta["var"], meta["bound"]
            new_ln = re.sub(rf"(\b{re.escape(lvar)}\s*)<=(\s*{re.escape(bound)})", r"\1<\2", raw, count=1)
            if new_ln != raw:
                replace_line[idx] = new_ln
                handled_lines.add(idx)
                changed = True

        elif kind == "guard_off_by_one" and idx not in handled_lines:
            idx_expr, max_const = meta["idx_expr"], meta["max_const"]
            new_ln = re.sub(
                rf"({re.escape(idx_expr)}\s*)>(\s*{re.escape(max_const)}\b)",
                r"\1>=\2",
                raw,
                count=1,
            )
            if new_ln != raw:
                replace_line[idx] = new_ln
                handled_lines.add(idx)
                changed = True

        elif kind == "div_zero_guard":
            denom = meta["denom"]
            insert_before[idx].append(f"{ind}if ({denom} == 0) {{ {err_ret} }}")
            changed = True

        elif kind == "zero_step_loop_guard":
            step_var = meta["step_var"]
            insert_after[idx].append(f"{ind}if ({step_var} <= 0) {{ break; }}")
            changed = True

        elif kind == "check_outparam_call" and idx not in handled_lines:
            uvar, uline = meta["uvar"], meta["uline"]
            u_idx = uline - 1
            if 0 <= u_idx < len(lines) and u_idx not in handled_lines:
                replace_line[u_idx] = re.sub(rf"\b{re.escape(uvar)}\s*;", f"{uvar} = 0;", lines[u_idx], count=1)
                handled_lines.add(u_idx)
            stmt = raw.strip().rstrip(";")
            replace_line[idx] = f"{ind}if ({stmt} != 0) {{ {err_ret} }}"
            handled_lines.add(idx)
            changed = True

        elif kind == "check_call_ret" and idx not in handled_lines:
            stmt = raw.strip().rstrip(";")
            replace_line[idx] = f"{ind}if ({stmt} < 0) {{ {err_ret} }}"
            handled_lines.add(idx)
            changed = True

        elif kind == "path_traversal_guard":
            pvar = meta["pvar"]
            insert_before[idx].append(
                f'{ind}if ({pvar} == NULL || strstr({pvar}, "..") != NULL) {{ {err_ret} }}'
            )
            changed = True

        elif kind == "array_index_guard":
            arr, idx_expr = meta["arr"], meta["idx_expr"]
            insert_before[idx].append(
                f"{ind}if (({idx_expr}) < 0 || (size_t)({idx_expr}) >= sizeof({arr}) / sizeof({arr}[0])) {{ {err_ret} }}"
            )
            changed = True

        elif kind == "reentry_flag" and idx not in handled_lines:
            vec_name = meta["vec_name"]
            flag_name = f"mHas{vec_name[1:]}" if vec_name.startswith("m") and len(vec_name) > 1 else f"has_{vec_name}"
            new_ln = re.sub(rf"!\s*{re.escape(vec_name)}\s*\.\s*empty\s*\(\s*\)", flag_name, raw, count=1)
            if new_ln != raw:
                replace_line[idx] = new_ln
                handled_lines.add(idx)
                # Set flag before final success return
                for k in range(len(lines) - 1, idx, -1):
                    if re.search(r"\breturn\s+(?:OK|0|true|TRUE)\s*;", lines[k]):
                        insert_before[k].append(f"{_line_indent(lines[k])}{flag_name} = true;")
                        break
                changed = True

    if not changed:
        if risk_level != "未见明显风险" and top_suspicious:
            top_nums = ", ".join(f"L{t['line_no']}" for t in top_suspicious[:3] if "line_no" in t)
            header_note = (
                f"/* [VulDetect 审计建议] 模型判定存在潜在风险（重点关注行: {top_nums}），\n"
                f" * 静态规则未匹配到可自动改写的标准危险原语，请结合调用上下文复核边界条件与指针生命周期。 */\n"
            )
            return header_note + code
        return code

    out_lines: list[str] = []
    for idx, orig in enumerate(lines):
        if idx in insert_before:
            out_lines.extend(insert_before[idx])
        out_lines.append(replace_line.get(idx, orig))
        if idx in insert_after:
            out_lines.extend(insert_after[idx])
    trailing_nl = "\n" if code.endswith("\n") else ""
    return "\n".join(out_lines) + trailing_nl


# ---------------------------------------------------------------------------
# Markdown renderer & schema normalizer
# ---------------------------------------------------------------------------

def render_explanation_markdown(result: dict[str, Any]) -> str:
    """Render a structured explanation result dict into a clean Chinese Markdown report."""
    risk_level = result.get("risk_level", "未见明显风险")
    verdict_summary = result.get("verdict_summary", "")
    mode_used = result.get("mode_used", "fallback")
    model = result.get("model", FALLBACK_MODEL_NAME)
    llm_error = result.get("llm_error")
    cwe_candidates = result.get("cwe_candidates") or []
    root_cause = result.get("root_cause", "")
    risk_triggers = result.get("risk_triggers") or []
    fix_suggestions = result.get("fix_suggestions") or []
    fixed_code = result.get("fixed_code", "")
    attention_notes = result.get("attention_notes", "")

    mode_label = f"LLM 增强解释（`{model}`）" if mode_used == "llm" else f"离线静态规则与注意力融合引擎（`{model}`）"
    lines: list[str] = [
        f"### 风险评估结论：【{risk_level}】",
        "",
        f"> **综合结论**：{verdict_summary}",
        f"> **解释引擎**：{mode_label}",
    ]
    if llm_error:
        lines.append(f"> **回退说明**：远端 LLM 调用未成功（`{llm_error}`），已自动无缝切换至内置规则引擎。")

    lines.append("")
    lines.append("#### 1. 候选 CWE 漏洞类型")
    if cwe_candidates:
        for item in cwe_candidates:
            cid = item.get("cwe_id", "")
            cname = item.get("name", format_cwe_name(cid))
            conf = float(item.get("confidence", 0.0))
            ev_lines = item.get("evidence_lines") or []
            ev_str = "、".join(f"L{ln}" for ln in ev_lines) if ev_lines else "函数整体"
            lines.append(f"- **{cid}（{cname}）** — 置信度 `{conf:.2f}`，证据行：{ev_str}")
    else:
        lines.append("- 未识别到明确的 CWE 漏洞模式。")

    lines.append("")
    lines.append("#### 2. 根因分析")
    lines.append(root_cause or "暂无进一步根因说明。")

    lines.append("")
    lines.append("#### 3. 关键风险触发点")
    if risk_triggers:
        lines.append("| 行号 | 关键代码 | 风险说明 | 模型注意力 |")
        lines.append("|---:|---|---|---:|")
        for tr in risk_triggers:
            ln_no = tr.get("line_no", "-")
            code_snip = str(tr.get("code", "")).replace("|", "\\|").replace("`", "'")
            reason = str(tr.get("reason", "")).replace("|", "\\|")
            attn = float(tr.get("attention_score", 0.0))
            lines.append(f"| L{ln_no} | `{code_snip}` | {reason} | `{attn:.4f}` |")
    else:
        lines.append("未检出需要重点拦截的高危触发行。")

    if attention_notes:
        lines.append("")
        lines.append("#### 4. 注意力归因与静态规则一致性")
        lines.append(attention_notes)

    lines.append("")
    lines.append("#### 5. 修复建议")
    if fix_suggestions:
        for idx, sug in enumerate(fix_suggestions, 1):
            lines.append(f"{idx}. {sug}")
    else:
        lines.append("1. 当前实现未见明显漏洞，建议保持现有防御性边界检查。")

    if fixed_code:
        lines.append("")
        lines.append("#### 6. 修复后参考代码")
        lines.append("```c")
        lines.append(fixed_code.rstrip("\n"))
        lines.append("```")

    return "\n".join(lines) + "\n"


def _extract_attention_maps(detection: dict[str, Any] | None) -> tuple[dict[int, float], list[dict[str, Any]], float]:
    """Return ``(line_no->score, top_suspicious_lines, max_score)`` from a detection dict."""
    if not isinstance(detection, dict):
        return {}, [], 0.0
    line_map: dict[int, float] = {}
    for item in detection.get("line_scores") or []:
        try:
            ln = int(item["line_no"])
            sc = float(item.get("score", 0.0))
            line_map[ln] = sc
        except (KeyError, TypeError, ValueError):
            continue
    top_lines: list[dict[str, Any]] = []
    for item in detection.get("top_suspicious_lines") or []:
        try:
            ln = int(item["line_no"])
            sc = float(item.get("score", 0.0))
            line_map.setdefault(ln, sc)
            top_lines.append({
                "rank": int(item.get("rank", len(top_lines) + 1)),
                "line_no": ln,
                "code": str(item.get("code", "")),
                "score": sc,
            })
        except (KeyError, TypeError, ValueError):
            continue
    max_sc = max(line_map.values(), default=0.0)
    return line_map, top_lines, max_sc


# ---------------------------------------------------------------------------
# Robust LLM JSON extraction & schema repair
# ---------------------------------------------------------------------------

class _LLMParseError(RuntimeError):
    """Raised when LLM output cannot be parsed into a JSON object."""


def _repair_json_strings(text: str) -> str:
    """Escape raw unescaped newlines/tabs inside JSON string literals and strip trailing commas."""
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    repaired = "".join(out)
    # Remove trailing commas before closing } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    return repaired


def _parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Parse an LLM response into a dict, stripping code fences and repairing minor JSON issues."""
    text = (raw_text or "").strip()
    if not text:
        raise _LLMParseError("LLM 返回内容为空")

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidate = fence_match.group(1).strip() if fence_match else text

    # Extract outermost balanced {...} if surrounded by prose
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    for attempt in (candidate, _repair_json_strings(candidate)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise _LLMParseError("LLM 返回内容不是有效的 JSON 对象")


def _merge_llm_with_fallback(
    parsed: dict[str, Any],
    fallback: dict[str, Any],
    model_name: str,
    line_attn: dict[int, float],
    code: str,
) -> dict[str, Any]:
    """Normalize LLM JSON fields to the strict contract schema, filling gaps from fallback."""
    code_lines = code.splitlines()

    def _str_or(key: str) -> str:
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        return str(fallback.get(key, ""))

    risk_level = parsed.get("risk_level")
    if risk_level not in VALID_RISK_LEVELS:
        risk_level = fallback["risk_level"]

    # Normalize cwe_candidates
    cwe_out: list[dict[str, Any]] = []
    raw_cwes = parsed.get("cwe_candidates")
    if isinstance(raw_cwes, list):
        for item in raw_cwes:
            if not isinstance(item, dict):
                continue
            cid = normalize_cwe_id(item.get("cwe_id"))
            if not cid:
                continue
            cname = str(item.get("name") or "").strip() or format_cwe_name(cid)
            try:
                conf = max(0.0, min(1.0, float(item.get("confidence", 0.7))))
            except (TypeError, ValueError):
                conf = 0.7
            ev = item.get("evidence_lines")
            ev_ints: list[int] = []
            if isinstance(ev, list):
                for x in ev:
                    try:
                        xi = int(x)
                        if xi >= 1:
                            ev_ints.append(xi)
                    except (TypeError, ValueError):
                        continue
            cwe_out.append({
                "cwe_id": cid,
                "name": cname,
                "confidence": round(conf, 4),
                "evidence_lines": sorted(set(ev_ints)),
            })
    if not cwe_out and risk_level != "未见明显风险":
        cwe_out = list(fallback["cwe_candidates"])

    # Normalize risk_triggers
    triggers_out: list[dict[str, Any]] = []
    raw_triggers = parsed.get("risk_triggers")
    if isinstance(raw_triggers, list):
        for item in raw_triggers:
            if not isinstance(item, dict):
                continue
            try:
                ln_no = int(item.get("line_no", 0))
            except (TypeError, ValueError):
                ln_no = 0
            if ln_no < 1:
                continue
            snip = str(item.get("code") or "").strip()
            if not snip and 1 <= ln_no <= len(code_lines):
                snip = code_lines[ln_no - 1].strip()
            reason = str(item.get("reason") or "").strip()
            if not reason:
                continue
            try:
                attn = float(item.get("attention_score", line_attn.get(ln_no, 0.0)))
            except (TypeError, ValueError):
                attn = float(line_attn.get(ln_no, 0.0))
            triggers_out.append({
                "line_no": ln_no,
                "code": snip,
                "reason": reason,
                "attention_score": round(max(0.0, attn), 6),
            })
    if not triggers_out and risk_level != "未见明显风险":
        triggers_out = list(fallback["risk_triggers"])

    # Normalize fix_suggestions
    sugs_raw = parsed.get("fix_suggestions")
    fix_suggestions: list[str] = []
    if isinstance(sugs_raw, list):
        fix_suggestions = [str(s).strip() for s in sugs_raw if isinstance(s, str) and s.strip()]
    elif isinstance(sugs_raw, str) and sugs_raw.strip():
        fix_suggestions = [sugs_raw.strip()]
    if not fix_suggestions:
        fix_suggestions = list(fallback["fix_suggestions"])

    fixed_code = _str_or("fixed_code")
    # Strip markdown fences if the LLM wrapped fixed_code in ```c ... ```
    fc_fence = re.match(r"^```(?:c|cpp|c\+\+)?\s*\n(.*?)```\s*$", fixed_code, re.DOTALL | re.IGNORECASE)
    if fc_fence:
        fixed_code = fc_fence.group(1)

    result: dict[str, Any] = {
        "mode_used": "llm",
        "model": model_name,
        "llm_error": None,
        "verdict_summary": _str_or("verdict_summary"),
        "risk_level": risk_level,
        "cwe_candidates": cwe_out,
        "root_cause": _str_or("root_cause"),
        "risk_triggers": triggers_out,
        "fix_suggestions": fix_suggestions,
        "fixed_code": fixed_code,
        "attention_notes": _str_or("attention_notes"),
    }
    md = parsed.get("markdown")
    if isinstance(md, str) and md.strip():
        result["markdown"] = md.strip()
    else:
        result["markdown"] = render_explanation_markdown(result)
    return result


# ---------------------------------------------------------------------------
# Prompt builder (attention-guided + static hints)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """你是一位精通 C/C++ 系统安全与代码审计的高级安全专家，正在辅助“基于深度学习（UniXcoder）与预训练大语言模型的代码漏洞检测系统”生成精准、可落地的中文安全审计报告。

请严格按照以下 JSON Schema 输出唯一一个合法的 JSON 对象（不要输出额外寒暄或解释文字，所有说明均使用简体中文）：
{
  "verdict_summary": "一句话中文结论",
  "risk_level": "高危|中危|低危|未见明显风险",
  "cwe_candidates": [
    {"cwe_id": "CWE-787", "name": "缓冲区越界写", "confidence": 0.85, "evidence_lines": [12, 15]}
  ],
  "root_cause": "中文多段根因分析（必须结合模型漏洞概率 prob_vul、注意力 Top 行与具体代码逻辑；如判断为模型误报或安全代码也须客观说明）",
  "risk_triggers": [
    {"line_no": 12, "code": "原始代码行", "reason": "具体风险原因", "attention_score": 0.12}
  ],
  "fix_suggestions": ["具体可执行的修复步骤1", "修复步骤2"],
  "fixed_code": "完整的修复后 C/C++ 函数代码（若未见明显风险则返回原代码）",
  "attention_notes": "说明深度学习模型注意力 Top-5 行与静态规则/真实漏洞位置的一致性或偏差"
}

要求：
1. risk_level 必须严格取值为 "高危"、"中危"、"低危"、"未见明显风险" 之一。
2. 若代码本身安全且 prob_vul 较低，不要强行编造漏洞，应返回 "未见明显风险" 及空的 cwe_candidates / risk_triggers。
3. fixed_code 必须是可直接参考编译的完整 C/C++ 函数，切实修复所指出的危险行。
"""


def _build_user_prompt(
    code: str,
    detection: dict[str, Any] | None,
    static_result: dict[str, Any],
) -> str:
    """Build attention-guided prompt injecting detection outputs and static-rule hints."""
    det = detection or {}
    prob = det.get("prob_vul")
    thr = det.get("threshold", 0.5)
    verdict = det.get("verdict") or det.get("label_text") or (
        ("vulnerable" if float(prob) >= float(thr) else "benign") if prob is not None else "unknown"
    )
    backbone = det.get("backbone", "microsoft/unixcoder-base")
    strategy = det.get("strategy", "head_tail")
    truncated = det.get("truncated", False)
    inference_source = det.get("inference_source")

    parts: list[str] = ["## 一、深度学习漏洞检测器输出"]
    if prob is not None:
        parts.append(
            f"- 漏洞概率 `prob_vul`: {float(prob):.4f}（判定阈值 `threshold`: {float(thr):.2f}，判定结果: `{verdict}`）"
        )
        src_suffix = f"，推理来源: `{inference_source}`" if inference_source else ""
        parts.append(
            f"- 检测骨干模型: `{backbone}`，长代码策略: `{strategy}`，是否截断: `{truncated}`{src_suffix}"
        )
    else:
        parts.append("- 暂无深度学习检测概率（仅基于源码分析）。")

    _, top_lines, _ = _extract_attention_maps(detection)
    parts.append("\n## 二、模型注意力 Top-5 可疑代码行")
    if top_lines:
        for t in top_lines[:5]:
            parts.append(f"- Rank {t['rank']} | L{t['line_no']} (score={t['score']:.4f}): `{t['code'].strip()}`")
    else:
        parts.append("- 无行级注意力数据。")

    parts.append("\n## 三、内置静态规则初筛提示（供参考校验）")
    if static_result.get("cwe_candidates"):
        cwe_summary = "、".join(
            f"{c['cwe_id']}({c['name']}, conf={c['confidence']:.2f}, lines={c['evidence_lines']})"
            for c in static_result["cwe_candidates"]
        )
        parts.append(f"- 静态规则候选 CWE: {cwe_summary}")
    if static_result.get("risk_triggers"):
        for tr in static_result["risk_triggers"][:5]:
            parts.append(f"- L{tr['line_no']}: {tr['reason']}")
    else:
        parts.append("- 静态规则未检出明显高危原语。")

    numbered_code = "\n".join(f"{i:3d}: {ln}" for i, ln in enumerate(code.splitlines(), 1))
    parts.append("\n## 四、待审计 C/C++ 函数源码（含行号）")
    parts.append(f"```c\n{numbered_code}\n```")
    parts.append("\n请输出严格的 JSON 审计结果：")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Connection test helper (also consumed by backend POST /api/llm/test)
# ---------------------------------------------------------------------------

def test_llm_connection(
    llm_config: LLMConfig,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Ping an OpenAI-compatible chat completions endpoint with a minimal request.

    Never echoes or leaks ``api_key``.
    """
    if not llm_config or not (llm_config.api_key or "").strip():
        return {
            "ok": False,
            "model": llm_config.model if llm_config else DEFAULT_MODEL,
            "latency_ms": 0.0,
            "error": "未配置 API Key",
        }
    api_key = llm_config.api_key.strip()
    url = _chat_completions_url(llm_config.base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": llm_config.model or DEFAULT_MODEL,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 4,
        "temperature": 0,
    }
    t0 = time.perf_counter()
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=min(float(llm_config.timeout or 15.0), 20.0))
    try:
        resp = client.post(url, headers=headers, json=payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code >= 400:
            snippet = _redact_secret(resp.text[:240], api_key)
            return {
                "ok": False,
                "model": llm_config.model,
                "latency_ms": latency_ms,
                "error": f"HTTP {resp.status_code}: {snippet}",
            }
        data = resp.json()
        reported_model = data.get("model") if isinstance(data, dict) else None
        return {
            "ok": True,
            "model": reported_model or llm_config.model,
            "latency_ms": latency_ms,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "model": llm_config.model,
            "latency_ms": latency_ms,
            "error": _redact_secret(f"{type(exc).__name__}: {exc}", api_key),
        }
    finally:
        if owns_client:
            client.close()


# Prevent pytest from collecting this helper when imported into test modules.
test_llm_connection.__test__ = False  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Main dual-mode explainer class
# ---------------------------------------------------------------------------

class VulnExplainer:
    """Dual-mode vulnerability explainer (OpenAI-compatible LLM + zero-key static fallback)."""

    def __init__(
        self,
        env_config: LLMConfig | None = None,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.env_config: LLMConfig = env_config if env_config is not None else load_llm_config_from_env()
        self._http_client = http_client
        self._transport = transport

    def _resolve_config(self, llm_config: LLMConfig | dict[str, Any] | None) -> LLMConfig:
        base = self.env_config or LLMConfig()
        if llm_config is None:
            return base
        if isinstance(llm_config, dict):
            api_key = (str(llm_config.get("api_key") or "").strip()) or (base.api_key or "").strip() or None
            base_url = (str(llm_config.get("base_url") or "").strip()) or base.base_url or DEFAULT_BASE_URL
            model = (str(llm_config.get("model") or "").strip()) or base.model or DEFAULT_MODEL
            raw_to = llm_config.get("timeout", base.timeout)
            try:
                timeout = float(raw_to) if raw_to else base.timeout
            except (TypeError, ValueError):
                timeout = base.timeout
            return LLMConfig(api_key=api_key, base_url=base_url.rstrip("/"), model=model, timeout=timeout)

        # LLMConfig instance override
        req_key = (llm_config.api_key or "").strip() or None
        api_key = req_key or ((base.api_key or "").strip() or None)
        req_url = (llm_config.base_url or "").strip()
        if req_url and (req_url != DEFAULT_BASE_URL or req_key or base.base_url == DEFAULT_BASE_URL):
            base_url = req_url
        else:
            base_url = base.base_url or DEFAULT_BASE_URL
        req_model = (llm_config.model or "").strip()
        if req_model and (req_model != DEFAULT_MODEL or req_key or base.model == DEFAULT_MODEL):
            model = req_model
        else:
            model = base.model or DEFAULT_MODEL
        timeout = float(llm_config.timeout) if llm_config.timeout and llm_config.timeout > 0 else base.timeout
        return LLMConfig(api_key=api_key, base_url=base_url.rstrip("/"), model=model, timeout=timeout)

    def _make_client(self, timeout: float) -> tuple[httpx.Client, bool]:
        if self._http_client is not None:
            return self._http_client, False
        if self._transport is not None:
            return httpx.Client(transport=self._transport, timeout=timeout), True
        return httpx.Client(timeout=timeout), True

    # ------------------------------------------------------------------
    # (B) Zero-key static analysis + attention fusion fallback engine
    # ------------------------------------------------------------------
    def analyze_static(self, code: str, detection: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run zero-key static rule analysis fused with neural line attention."""
        hits, ctx = _detect_static_hazards(code)
        line_attn, top_lines, max_attn = _extract_attention_maps(detection)

        has_det = isinstance(detection, dict) and detection.get("prob_vul") is not None
        prob_vul: float | None = float(detection["prob_vul"]) if has_det else None
        threshold: float = float((detection or {}).get("threshold", 0.5))
        max_rule_sev = max((h.severity for h in hits), default=0.0)

        # 1. Calibrate risk_level using both prob_vul and static severity
        if prob_vul is not None:
            if prob_vul >= 0.80 or (prob_vul >= threshold and max_rule_sev >= 0.85):
                risk_level = "高危"
            elif prob_vul >= threshold or max_rule_sev >= 0.85:
                risk_level = "中危"
            elif (prob_vul >= max(0.35, threshold - 0.15) and max_rule_sev >= 0.65) or (
                max_rule_sev >= 0.72 and prob_vul >= 0.15
            ):
                risk_level = "低危"
            else:
                risk_level = "未见明显风险"
        else:
            if max_rule_sev >= 0.85:
                risk_level = "高危"
            elif max_rule_sev >= 0.70:
                risk_level = "中危"
            elif max_rule_sev >= 0.50:
                risk_level = "低危"
            else:
                risk_level = "未见明显风险"

        # When overall assessment is benign, suppress low-confidence noise
        active_hits = hits if risk_level != "未见明显风险" else []

        # 2. Fuse rule severity and normalized line attention to rank risk_triggers
        #    score = 0.65 * rule_severity + 0.35 * rel_attention
        scored_triggers: list[tuple[float, dict[str, Any]]] = []
        seen_trigger_lines: set[int] = set()
        for h in active_hits:
            attn_raw = float(line_attn.get(h.line_no, 0.0))
            rel_attn = (attn_raw / max_attn) if max_attn > 1e-12 else 0.0
            fused = 0.65 * h.severity + 0.35 * rel_attn
            scored_triggers.append((
                fused,
                {
                    "line_no": h.line_no,
                    "code": h.code,
                    "reason": h.reason_zh,
                    "attention_score": round(attn_raw, 6),
                },
            ))
            seen_trigger_lines.add(h.line_no)

        # If detector flags vulnerable but static rules produced < 2 triggers, supplement from top attention lines
        if risk_level != "未见明显风险" and prob_vul is not None and prob_vul >= threshold and len(scored_triggers) < 2:
            for t in top_lines[:3]:
                ln_no = t["line_no"]
                if ln_no in seen_trigger_lines or ln_no == 1:
                    continue
                attn_raw = float(t["score"])
                rel_attn = (attn_raw / max_attn) if max_attn > 1e-12 else 0.0
                scored_triggers.append((
                    0.35 * rel_attn,
                    {
                        "line_no": ln_no,
                        "code": t["code"].strip(),
                        "reason": f"模型行级注意力显著聚焦（排名第 {t['rank']}），建议重点核查该语句涉及的边界条件、指针状态或跨过程约束。",
                        "attention_score": round(attn_raw, 6),
                    },
                ))
                seen_trigger_lines.add(ln_no)
                if len(scored_triggers) >= 3:
                    break

        scored_triggers.sort(key=lambda pair: (-pair[0], pair[1]["line_no"]))
        risk_triggers = [tr for _, tr in scored_triggers[:8]]

        # 3. Aggregate CWE candidates with confidence calibrated by rule severity + attention + prob_vul
        cwe_buckets: dict[str, dict[str, Any]] = {}
        for h in active_hits:
            attn_raw = float(line_attn.get(h.line_no, 0.0))
            rel_attn = (attn_raw / max_attn) if max_attn > 1e-12 else 0.0
            base_conf = 0.60 * h.severity + 0.25 * (prob_vul if prob_vul is not None else h.severity) + 0.15 * rel_attn
            base_conf = max(0.35, min(0.98, base_conf))
            for idx_cwe, cid in enumerate((h.cwe_id, *h.secondary_cwes[:1])):
                norm_cid = normalize_cwe_id(cid)
                if not norm_cid:
                    continue
                weight = 1.0 if idx_cwe == 0 else 0.72
                c_conf = round(min(0.98, base_conf * weight), 4)
                bucket = cwe_buckets.setdefault(norm_cid, {"conf": 0.0, "lines": set()})
                if c_conf > bucket["conf"]:
                    bucket["conf"] = c_conf
                bucket["lines"].add(h.line_no)

        cwe_candidates = [
            {
                "cwe_id": cid,
                "name": format_cwe_name(cid),
                "confidence": round(info["conf"], 4),
                "evidence_lines": sorted(info["lines"]),
            }
            for cid, info in sorted(cwe_buckets.items(), key=lambda kv: (-kv[1]["conf"], kv[0]))[:4]
        ]

        # If model flagged vulnerable with zero static hits, provide a conservative CWE-20 / CWE-119 hint
        if not cwe_candidates and risk_level != "未见明显风险":
            top_ev = [t["line_no"] for t in top_lines[:3]]
            inferred_cwe = "CWE-190" if re.search(r"\b(?:uint32_t|int32_t|uint64_t)\b.*[-*+]", code) else (
                "CWE-416" if re.search(r"\b(?:free|g_free|delete)\b", code) else "CWE-20"
            )
            cwe_candidates.append({
                "cwe_id": inferred_cwe,
                "name": format_cwe_name(inferred_cwe),
                "confidence": round(min(0.68, max(0.40, (prob_vul or 0.5) * 0.65)), 4),
                "evidence_lines": top_ev,
            })

        # 4. Synthesize verdict_summary, root_cause, attention_notes, fix_suggestions, fixed_code
        top_cwe = cwe_candidates[0] if cwe_candidates else None
        if risk_level == "未见明显风险":
            if prob_vul is not None:
                verdict_summary = (
                    f"未见明显漏洞风险（模型预测漏洞概率 {prob_vul:.2%}，低于阈值 {threshold:.2f}，且静态规则未检出高危危险原语）。"
                )
            else:
                verdict_summary = "未见明显漏洞风险，静态规则未在当前函数中检出常见高危安全缺陷。"
        elif active_hits and prob_vul is not None and prob_vul < threshold:
            verdict_summary = (
                f"静态规则检出明确的 {top_cwe['cwe_id']}（{top_cwe['name']}）高危模式（模型概率仅 {prob_vul:.2%}，提示存在深度学习漏报风险，建议立即复核修复）。"
            )
        elif active_hits:
            prob_str = f"模型漏洞概率 {prob_vul:.2%}，" if prob_vul is not None else ""
            verdict_summary = (
                f"存在【{risk_level}】安全漏洞风险（{prob_str}静态规则检出 {top_cwe['cwe_id']} {top_cwe['name']}），建议按修复方案加固。"
            )
        else:
            verdict_summary = (
                f"模型给出较高漏洞风险预警（概率 {prob_vul:.2%} >= {threshold:.2f}），但静态规则未检出典型不安全 API，需结合跨函数上下文排查逻辑缺陷或潜在误报。"
            )

        # Multi-paragraph root_cause
        rc_paras: list[str] = []
        if risk_level == "未见明显风险":
            rc_paras.append(
                "经深度学习检测结果与离线静态安全规则综合评估，当前 C/C++ 函数未发现未受控的缓冲区读写、内存双重释放/释放后使用、整数溢出、命令注入或格式化字符串等典型高危缺陷。"
            )
            if top_lines:
                top_desc = "、".join(f"第 {t['line_no']} 行（{t['score']:.4f}）" for t in top_lines[:3])
                rc_paras.append(
                    f"模型注意力相对关注 {top_desc}，相关语句处于正常控制流与边界约束范围内，整体风险可控。"
                )
        else:
            if prob_vul is not None:
                verdict_cn = "存在漏洞" if prob_vul >= threshold else "低于告警阈值（潜在漏报）"
                inf_src = (detection or {}).get("inference_source")
                if inf_src == "heuristic_preview":
                    src_label = "静态启发式预览引擎（未连接远程 Colab GPU 会话）"
                elif inf_src == "colab_gpu":
                    src_label = "远程 Colab GPU UniXcoder 检测模型"
                elif inf_src == "demo_cache":
                    src_label = "UniXcoder 检测模型（内置真实预计算推理缓存）"
                else:
                    src_label = "UniXcoder 检测模型"
                rc_paras.append(
                    f"【综合研判】{src_label}给出的漏洞概率为 {prob_vul:.4f}（当前判定阈值 {threshold:.2f}，模型判定：{verdict_cn}），"
                    f"结合内置 C/C++ 静态语义规则共定位到 {len(active_hits)} 处直接风险原语，综合定级为【{risk_level}】。"
                )
            if active_hits:
                details = "；".join(f"第 {h.line_no} 行：{h.reason_zh}" for h in active_hits[:4])
                rc_paras.append(f"【漏洞成因】{details}")
                if top_cwe:
                    cwe_entry = get_cwe(top_cwe["cwe_id"])
                    if cwe_entry:
                        rc_paras.append(
                            f"【安全影响（{cwe_entry.cwe_id} {cwe_entry.name_zh}）】{cwe_entry.description_zh}{cwe_entry.impact_zh}"
                        )
            else:
                rc_paras.append(
                    "【语义提示】静态规则未匹配到显式危险函数（如 strcpy/gets/double-free 等），说明模型的高风险打分可能源于细粒度控制流、跨函数前置不变量不可见（如调用方已保证范围或宏封装保护），或合法模算术与溢出特征同构。建议人工结合调用上下文复核注意力 Top 行。"
                )
        root_cause = "\n\n".join(rc_paras)

        # Attention consistency notes
        top_line_nums = {t["line_no"] for t in top_lines[:5]}
        hit_line_nums = {h.line_no for h in active_hits}
        if not top_lines:
            attention_notes = "本次调用未提供深度学习模型行级注意力分布，分析结论完全基于静态规则与 CWE 知识库得出。"
        elif risk_level == "未见明显风险":
            top_str = "、".join(f"L{t['line_no']}({t['score']:.4f})" for t in top_lines[:5])
            attention_notes = f"模型注意力 Top-5 行为 {top_str}；因漏洞概率较低且无静态危险规则命中，这些高权重行仅反映模型对核心业务语句的常规关注。"
        else:
            overlap = sorted(top_line_nums & hit_line_nums)
            near = sorted(
                ln for ln in hit_line_nums
                if ln not in top_line_nums and any(abs(ln - tn) <= 2 for tn in top_line_nums)
            )
            top_str = "、".join(f"L{t['line_no']}({t['score']:.4f})" for t in top_lines[:5])
            if overlap:
                ov_str = "、".join(f"L{x}" for x in overlap)
                attention_notes = (
                    f"模型注意力 Top-5 行（{top_str}）与静态规则触发行高度一致，直接重合于 {ov_str}，交叉印证了该处为关键漏洞根因点。"
                )
            elif near:
                near_str = "、".join(f"L{x}" for x in near)
                attention_notes = (
                    f"模型注意力 Top-5 行（{top_str}）紧密分布在静态规则命中行 {near_str} 的上下文邻域（±2 行内），体现了模型对相关数据流上下文的有效捕获。"
                )
            elif hit_line_nums:
                hit_str = "、".join(f"L{x}" for x in sorted(hit_line_nums)[:5])
                attention_notes = (
                    f"模型注意力主要集中在 {top_str}，而静态规则精确定位于 {hit_str}；两者互补结合有效弥补了单模型细粒度行定位偏移或长代码稀释问题。"
                )
            else:
                attention_notes = (
                    f"模型注意力集中在 {top_str}，但静态规则未命中已知危险模式；请优先沿着这些高注意力行核查隐式契约或确认是否存在误报。"
                )

        # Fix suggestions
        fix_suggestions: list[str] = []
        seen_sugs: set[str] = set()
        for h in active_hits:
            if h.fix_hint_zh not in seen_sugs:
                fix_suggestions.append(h.fix_hint_zh)
                seen_sugs.add(h.fix_hint_zh)
        if top_cwe:
            entry = get_cwe(top_cwe["cwe_id"])
            if entry:
                for pat in entry.fix_patterns_zh:
                    if pat not in seen_sugs and len(fix_suggestions) < 5:
                        fix_suggestions.append(pat)
                        seen_sugs.add(pat)
        if not fix_suggestions:
            if risk_level == "未见明显风险":
                fix_suggestions = ["当前代码未检出高风险漏洞模式，建议保持现有边界校验与防御性编程实践。"]
            else:
                fix_suggestions = [
                    "结合调用方契约核查高注意力代码行的输入范围、缓冲区容量及指针生命周期。",
                    "可在函数入口补充显式边界断言或参数校验，既消除潜在风险亦提升代码可读性与静态分析精度。",
                ]

        # Fixed code synthesis
        fixed_code = _synthesize_fixed_code(code, active_hits, ctx, risk_level, top_lines)

        result: dict[str, Any] = {
            "mode_used": "fallback",
            "model": FALLBACK_MODEL_NAME,
            "llm_error": None,
            "verdict_summary": verdict_summary,
            "risk_level": risk_level,
            "cwe_candidates": cwe_candidates,
            "root_cause": root_cause,
            "risk_triggers": risk_triggers,
            "fix_suggestions": fix_suggestions,
            "fixed_code": fixed_code,
            "attention_notes": attention_notes,
        }
        result["markdown"] = render_explanation_markdown(result)
        return result

    # ------------------------------------------------------------------
    # (A) Primary OpenAI-compatible LLM calls (non-stream & SSE stream)
    # ------------------------------------------------------------------
    def _call_llm_sync(
        self,
        code: str,
        detection: dict[str, Any] | None,
        cfg: LLMConfig,
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        api_key = (cfg.api_key or "").strip()
        url = _chat_completions_url(cfg.base_url)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": cfg.model or DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(code, detection, fallback)},
            ],
            "temperature": 0.2,
            "stream": False,
        }
        client, owns_client = self._make_client(cfg.timeout)
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                body_snippet = _redact_secret(resp.text[:240], api_key)
                raise RuntimeError(f"HTTP {resp.status_code}: {body_snippet}")
            data = resp.json()
            choices = data.get("choices") if isinstance(data, dict) else None
            if not isinstance(choices, list) or not choices:
                raise _LLMParseError("LLM 响应缺少 choices 字段")
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            parsed = _parse_llm_json(content)
            line_attn, _, _ = _extract_attention_maps(detection)
            model_used = str(data.get("model") or cfg.model or DEFAULT_MODEL)
            return _merge_llm_with_fallback(parsed, fallback, model_used, line_attn, code)
        finally:
            if owns_client:
                client.close()

    def explain(
        self,
        code: str,
        detection: dict[str, Any] | None = None,
        mode: str = "auto",
        llm_config: LLMConfig | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured vulnerability explanation in ``auto``, ``llm``, or ``fallback`` mode."""
        norm_mode = (mode or "auto").strip().lower()
        if norm_mode not in VALID_MODES:
            raise ValueError(f"Unsupported explain mode: {mode!r} (expected one of {VALID_MODES})")

        fallback = self.analyze_static(code, detection)
        if norm_mode == "fallback":
            return fallback

        cfg = self._resolve_config(llm_config)
        api_key = (cfg.api_key or "").strip()
        if not api_key:
            if norm_mode == "llm":
                fallback["llm_error"] = "未配置 OPENAI_API_KEY，已自动回退至内置规则解释引擎"
                fallback["markdown"] = render_explanation_markdown(fallback)
            return fallback

        try:
            return self._call_llm_sync(code, detection, cfg, fallback)
        except Exception as exc:  # noqa: BLE001
            err_msg = _redact_secret(f"{type(exc).__name__}: {exc}", api_key)
            logger.warning("LLM explain failed (%s); falling back to static engine", type(exc).__name__)
            fallback["llm_error"] = err_msg
            fallback["markdown"] = render_explanation_markdown(fallback)
            return fallback

    def _emit_fallback_stream(
        self,
        fallback: dict[str, Any],
        chunk_size: int = 48,
    ) -> Iterator[dict[str, Any]]:
        """Yield meta -> delta chunks of markdown -> single result event for fallback mode."""
        yield {
            "event": "meta",
            "data": {"mode_used": fallback["mode_used"], "model": fallback["model"]},
        }
        md = fallback.get("markdown") or ""
        for pos in range(0, len(md), chunk_size):
            yield {"event": "delta", "data": {"text": md[pos : pos + chunk_size]}}
        yield {"event": "result", "data": fallback}

    def stream_explain(
        self,
        code: str,
        detection: dict[str, Any] | None = None,
        mode: str = "auto",
        llm_config: LLMConfig | dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Synchronous event generator yielding ``meta``, ``delta``, ``error``, and final ``result``.

        Guarantees that the stream always ends with exactly one ``result`` event
        conforming to the contract schema (falling back seamlessly on any LLM error).
        """
        norm_mode = (mode or "auto").strip().lower()
        if norm_mode not in VALID_MODES:
            raise ValueError(f"Unsupported explain mode: {mode!r} (expected one of {VALID_MODES})")

        fallback = self.analyze_static(code, detection)
        if norm_mode == "fallback":
            yield from self._emit_fallback_stream(fallback)
            return

        cfg = self._resolve_config(llm_config)
        api_key = (cfg.api_key or "").strip()
        if not api_key:
            if norm_mode == "llm":
                err_msg = "未配置 OPENAI_API_KEY，已自动回退至内置规则解释引擎"
                fallback["llm_error"] = err_msg
                fallback["markdown"] = render_explanation_markdown(fallback)
                yield {"event": "error", "data": {"message": err_msg}}
            yield from self._emit_fallback_stream(fallback)
            return

        url = _chat_completions_url(cfg.base_url)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        payload = {
            "model": cfg.model or DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(code, detection, fallback)},
            ],
            "temperature": 0.2,
            "stream": True,
        }

        client, owns_client = self._make_client(cfg.timeout)
        accumulated: list[str] = []
        reported_model = cfg.model or DEFAULT_MODEL
        try:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    err_body = _redact_secret(resp.read().decode("utf-8", errors="ignore")[:240], api_key)
                    raise RuntimeError(f"HTTP {resp.status_code}: {err_body}")

                yield {
                    "event": "meta",
                    "data": {"mode_used": "llm", "model": reported_model},
                }

                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        if data_str == "[DONE]":
                            break
                        continue
                    try:
                        chunk_obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk_obj, dict):
                        if chunk_obj.get("model"):
                            reported_model = str(chunk_obj["model"])
                        choices = chunk_obj.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            text_piece = delta.get("content")
                            if isinstance(text_piece, str) and text_piece:
                                accumulated.append(text_piece)
                                yield {"event": "delta", "data": {"text": text_piece}}

            full_text = "".join(accumulated)
            parsed = _parse_llm_json(full_text)
            line_attn, _, _ = _extract_attention_maps(detection)
            final_res = _merge_llm_with_fallback(parsed, fallback, reported_model, line_attn, code)
            yield {"event": "result", "data": final_res}
            return
        except Exception as exc:  # noqa: BLE001
            err_msg = _redact_secret(f"{type(exc).__name__}: {exc}", api_key)
            logger.warning("LLM stream failed (%s); falling back to static engine", type(exc).__name__)
            fallback["llm_error"] = err_msg
            fallback["markdown"] = render_explanation_markdown(fallback)
            yield {"event": "error", "data": {"message": err_msg}}
            yield from self._emit_fallback_stream(fallback)
            return
        finally:
            if owns_client:
                client.close()

    def test_connection(self, llm_config: LLMConfig | dict[str, Any] | None = None) -> dict[str, Any]:
        """Test connectivity to the configured OpenAI-compatible endpoint."""
        cfg = self._resolve_config(llm_config)
        client, owns_client = self._make_client(min(cfg.timeout, 20.0))
        try:
            return test_llm_connection(cfg, http_client=client)
        finally:
            if owns_client:
                client.close()


__all__ = [
    "CWE_DATABASE",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT",
    "FALLBACK_MODEL_NAME",
    "LLMConfig",
    "VulnExplainer",
    "load_llm_config_from_env",
    "render_explanation_markdown",
    "test_llm_connection",
]
