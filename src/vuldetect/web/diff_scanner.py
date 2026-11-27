"""Pure-Python C/C++ function extractor, unified diff parser, and file/diff vulnerability scanner.

Designed to be lightweight at import time (stdlib only, no top-level ``torch`` import)
and work seamlessly with ``VulnerabilityDetector`` or any compatible fake detector
implementing ``.predict(code, threshold=..., top_k=...)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any


# Control-flow and non-function keywords that may precede ``(...) {``
_CONTROL_KEYWORDS: frozenset[str] = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "switch",
        "do",
        "catch",
        "try",
        "return",
        "sizeof",
        "alignof",
        "_Alignof",
        "__alignof",
        "__alignof__",
        "decltype",
        "typeof",
        "__typeof",
        "__typeof__",
        "static_assert",
        "_Static_assert",
        "asm",
        "__asm",
        "__asm__",
        "synchronized",
        "co_await",
        "co_return",
        "co_yield",
        "requires",
        "consteval",
    }
)

_ATTRIBUTE_PAREN_KEYWORDS: frozenset[str] = frozenset(
    {
        "__attribute__",
        "__attribute",
        "__declspec",
        "alignas",
        "_Alignas",
        "noexcept",
        "throw",
        "__asm__",
        "__asm",
        "asm",
    }
)

_ACCESS_SPECIFIERS: frozenset[str] = frozenset(
    {"public", "private", "protected", "signals", "slots", "Q_SIGNALS", "Q_SLOTS"}
)

_NON_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".rst",
        ".txt",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".lock",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".pdf",
        ".html",
        ".css",
        ".js",
        ".ts",
        ".py",
        ".sh",
        ".cmake",
    }
)

_RAW_STRING_PREFIXES: frozenset[str] = frozenset({"R", "LR", "uR", "UR", "u8R"})
_STRING_PREFIXES: frozenset[str] = frozenset({"L", "u", "U", "u8"})

_HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(?:[ \t]*(.*))?$"
)
_PREPROC_DIRECTIVE_RE = re.compile(r"^#\s*([A-Za-z_][A-Za-z0-9_]*)?")


@dataclass
class FunctionSpan:
    """1-based, inclusive line span of a C/C++ function definition within a source file."""

    name: str
    start_line: int
    end_line: int
    code: str
    signature: str


@dataclass
class Hunk:
    """Single ``@@ -old_start,old_count +new_start,new_count @@`` unified diff hunk."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str = ""
    lines: list[str] = field(default_factory=list)


@dataclass
class FilePatch:
    """Parsed unified diff patch for a single file."""

    old_path: str
    new_path: str
    hunks: list[Hunk]
    before_source: str | None
    after_source: str | None


@dataclass(slots=True)
class _Token:
    kind: str  # IDENT, NUMBER, STRING, CHAR, PUNCT, PP_IF, PP_ELSE, PP_ENDIF
    text: str
    start: int
    end: int
    line: int
    end_line: int


@dataclass
class _Scope:
    kind: str  # global, namespace, extern, class
    name: str = ""


def _tokenize_cpp(source: str) -> list[_Token]:
    """Lex C/C++ source while skipping comments, literals, and preprocessor macros."""
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    at_line_start = True

    while i < n:
        ch = source[i]

        # Newlines
        if ch == "\n":
            line += 1
            at_line_start = True
            i += 1
            continue
        if ch == "\r":
            i += 1
            continue

        # Horizontal whitespace
        if ch in (" ", "\t", "\f", "\v"):
            i += 1
            continue

        # Backslash line continuation outside strings/comments
        if ch == "\\" and i + 1 < n and source[i + 1] in ("\n", "\r"):
            i += 1
            if i < n and source[i] == "\r":
                i += 1
            if i < n and source[i] == "\n":
                line += 1
                i += 1
            continue

        # Single-line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n:
                if source[i] == "\\" and i + 1 < n and source[i + 1] in ("\n", "\r"):
                    i += 1
                    if i < n and source[i] == "\r":
                        i += 1
                    if i < n and source[i] == "\n":
                        line += 1
                        i += 1
                    continue
                if source[i] == "\n":
                    break
                i += 1
            continue

        # Multi-line comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    i += 2
                    break
                if source[i] == "\n":
                    line += 1
                i += 1
            continue

        # Preprocessor directive at logical start of line
        if ch == "#" and at_line_start:
            pp_start = i
            pp_line = line
            while i < n:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "/":
                    # Single-line comment at end of preprocessor line ends directive
                    while i < n and source[i] != "\n":
                        i += 1
                    break
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    i += 2
                    while i < n:
                        if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                            i += 2
                            break
                        if source[i] == "\n":
                            line += 1
                        i += 1
                    continue
                if source[i] == "\\" and i + 1 < n and source[i + 1] in ("\n", "\r"):
                    i += 1
                    if i < n and source[i] == "\r":
                        i += 1
                    if i < n and source[i] == "\n":
                        line += 1
                        i += 1
                    continue
                if source[i] == "\n":
                    break
                i += 1

            directive_text = source[pp_start:i]
            m = _PREPROC_DIRECTIVE_RE.match(directive_text)
            kw = (m.group(1) or "") if m else ""
            if kw in ("if", "ifdef", "ifndef"):
                tokens.append(_Token("PP_IF", directive_text, pp_start, i, pp_line, line))
            elif kw in ("else", "elif", "elifdef", "elifndef"):
                tokens.append(_Token("PP_ELSE", directive_text, pp_start, i, pp_line, line))
            elif kw == "endif":
                tokens.append(_Token("PP_ENDIF", directive_text, pp_start, i, pp_line, line))
            at_line_start = True
            continue

        at_line_start = False

        # Identifiers & prefixed string/char/raw-string literals
        if ch.isalpha() or ch == "_" or ch == "$":
            start = i
            start_line = line
            while i < n and (source[i].isalnum() or source[i] in ("_", "$")):
                i += 1
            ident = source[start:i]

            # C++11 raw string literal: R"delim(...)delim"
            if ident in _RAW_STRING_PREFIXES and i < n and source[i] == '"':
                raw_end, new_line = _consume_raw_string(source, i, line)
                if raw_end is not None:
                    i = raw_end
                    line = new_line
                    tokens.append(_Token("STRING", source[start:i], start, i, start_line, line))
                    continue

            # Prefixed normal string/char literal: L"...", u8"...", L'a'
            if ident in _STRING_PREFIXES and i < n and source[i] in ('"', "'"):
                quote = source[i]
                i, line = _consume_quoted(source, i, line, quote)
                kind = "STRING" if quote == '"' else "CHAR"
                tokens.append(_Token(kind, source[start:i], start, i, start_line, line))
                continue

            tokens.append(_Token("IDENT", ident, start, i, start_line, line))
            continue

        # Numbers (including C++14 digit separators like 1'000'000 or 0xFF'AA)
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start = i
            start_line = line
            i += 1
            while i < n:
                c = source[i]
                if c.isalnum() or c in ("_", "."):
                    i += 1
                elif c == "'" and i + 1 < n and (source[i + 1].isalnum() or source[i + 1] == "_"):
                    i += 2
                elif c in ("+", "-") and source[i - 1] in ("e", "E", "p", "P"):
                    i += 1
                else:
                    break
            tokens.append(_Token("NUMBER", source[start:i], start, i, start_line, line))
            continue

        # Standard string or char literal
        if ch in ('"', "'"):
            start = i
            start_line = line
            i, line = _consume_quoted(source, i, line, ch)
            kind = "STRING" if ch == '"' else "CHAR"
            tokens.append(_Token(kind, source[start:i], start, i, start_line, line))
            continue

        # Multi-character punctuation / operators
        start = i
        start_line = line
        if i + 2 < n and source[i : i + 3] in ("...", "<<=", ">>=", "<=>", "->*"):
            tok_text = source[i : i + 3]
            i += 3
        elif i + 1 < n and source[i : i + 2] in (
            "::",
            "->",
            "==",
            "!=",
            "<=",
            ">=",
            "&&",
            "||",
            "++",
            "--",
            "<<",
            ">>",
            "+=",
            "-=",
            "*=",
            "/=",
            "%=",
            "&=",
            "|=",
            "^=",
            ".*",
        ):
            tok_text = source[i : i + 2]
            i += 2
        else:
            tok_text = ch
            i += 1
        tokens.append(_Token("PUNCT", tok_text, start, i, start_line, line))

    return tokens


def _consume_quoted(source: str, start_quote_idx: int, line: int, quote: str) -> tuple[int, int]:
    """Consume ``"..."`` or ``'...'`` starting at ``start_quote_idx``."""
    n = len(source)
    i = start_quote_idx + 1
    while i < n:
        c = source[i]
        if c == "\\":
            if i + 1 < n:
                if source[i + 1] == "\r" and i + 2 < n and source[i + 2] == "\n":
                    line += 1
                    i += 3
                    continue
                if source[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            i += 1
            break
        if c == quote:
            return i + 1, line
        if c == "\n":
            # Unterminated single-line literal: stop at newline so stray quote doesn't eat file
            line += 1
            return i + 1, line
        i += 1
    return i, line


def _consume_raw_string(source: str, quote_idx: int, line: int) -> tuple[int | None, int]:
    """Consume C++11 ``R"delim(...)delim"`` starting at ``quote_idx`` (the opening ``"``)."""
    n = len(source)
    i = quote_idx + 1
    delim_start = i
    while i < n and (i - delim_start) <= 16:
        c = source[i]
        if c == "(":
            delim = source[delim_start:i]
            closing = ")" + delim + '"'
            end_pos = source.find(closing, i + 1)
            if end_pos == -1:
                new_line = line + source.count("\n", quote_idx, n)
                return n, new_line
            end_idx = end_pos + len(closing)
            new_line = line + source.count("\n", quote_idx, end_idx)
            return end_idx, new_line
        if c in (")", "\\", " ", "\t", "\r", "\n"):
            return None, line
        i += 1
    return None, line


def _strip_attributes(tokens: list[_Token]) -> list[_Token]:
    """Remove ``__attribute__((...))``, ``__declspec(...)``, ``alignas(...)``, ``[[...]]``."""
    out: list[_Token] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        # C++11 [[ ... ]] attribute
        if (
            tok.kind == "PUNCT"
            and tok.text == "["
            and i + 1 < n
            and tokens[i + 1].kind == "PUNCT"
            and tokens[i + 1].text == "["
        ):
            depth = 0
            while i < n:
                if tokens[i].kind == "PUNCT" and tokens[i].text == "[":
                    depth += 1
                elif tokens[i].kind == "PUNCT" and tokens[i].text == "]":
                    depth -= 1
                    if depth <= 0:
                        i += 1
                        break
                i += 1
            continue

        # Keyword-paren attributes (__attribute__((...)), __declspec(...), alignas(...))
        if (
            tok.kind == "IDENT"
            and tok.text in ("__attribute__", "__attribute", "__declspec", "alignas", "_Alignas")
            and i + 1 < n
            and tokens[i + 1].kind == "PUNCT"
            and tokens[i + 1].text == "("
        ):
            i += 1
            depth = 0
            while i < n:
                if tokens[i].kind == "PUNCT" and tokens[i].text == "(":
                    depth += 1
                elif tokens[i].kind == "PUNCT" and tokens[i].text == ")":
                    depth -= 1
                    if depth <= 0:
                        i += 1
                        break
                i += 1
            continue

        out.append(tok)
        i += 1
    return out


def _top_level_paren_groups(tokens: list[_Token]) -> list[tuple[int, int]]:
    """Return ``(open_idx, close_idx)`` pairs of balanced top-level ``(...)`` in ``tokens``."""
    groups: list[tuple[int, int]] = []
    depth = 0
    open_idx = -1
    for idx, tok in enumerate(tokens):
        if tok.kind != "PUNCT":
            continue
        if tok.text == "(":
            if depth == 0:
                open_idx = idx
            depth += 1
        elif tok.text == ")" and depth > 0:
            depth -= 1
            if depth == 0 and open_idx >= 0:
                groups.append((open_idx, idx))
                open_idx = -1
    return groups


def _has_top_level_assign(tokens: list[_Token]) -> bool:
    """Return True if ``tokens`` contain a non-``operator=`` assignment ``=`` outside ``()[]`` and ``template<...>``."""
    p_depth = 0
    b_depth = 0
    tpl_depth = 0
    expect_tpl_angle = False
    for idx, tok in enumerate(tokens):
        if tok.kind == "IDENT" and tok.text == "template" and p_depth == 0 and b_depth == 0 and tpl_depth == 0:
            expect_tpl_angle = True
            continue
        if tok.kind == "PUNCT":
            if expect_tpl_angle and tok.text == "<":
                tpl_depth = 1
                expect_tpl_angle = False
                continue
            if tpl_depth > 0 and p_depth == 0 and b_depth == 0:
                if tok.text == "<":
                    tpl_depth += 1
                    continue
                if tok.text == ">":
                    tpl_depth = max(0, tpl_depth - 1)
                    continue
                if tok.text == ">>":
                    tpl_depth = max(0, tpl_depth - 2)
                    continue
            if tok.text == "(":
                p_depth += 1
            elif tok.text == ")" and p_depth > 0:
                p_depth -= 1
            elif tok.text == "[":
                b_depth += 1
            elif tok.text == "]" and b_depth > 0:
                b_depth -= 1
            elif tok.text == "=" and p_depth == 0 and b_depth == 0 and tpl_depth == 0:
                prev = tokens[idx - 1] if idx > 0 else None
                if prev is not None and prev.kind == "IDENT" and prev.text == "operator":
                    continue
                return True
        else:
            expect_tpl_angle = False
    return False


def _extract_qualified_name(tokens_before_paren: list[_Token]) -> str | None:
    """Extract C/C++ function/method/destructor/operator name ending ``tokens_before_paren``."""
    if not tokens_before_paren:
        return None

    n = len(tokens_before_paren)
    end = n - 1

    # Handle operator overloads: e.g. ``Foo::operator==``, ``operator+``, ``operator new[]``
    op_idx = -1
    for k in range(max(0, n - 5), n):
        if tokens_before_paren[k].kind == "IDENT" and tokens_before_paren[k].text == "operator":
            op_idx = k
            break

    if op_idx >= 0:
        op_suffix_tokens = tokens_before_paren[op_idx + 1 :]
        suffix_parts: list[str] = []
        for t in op_suffix_tokens:
            if t.kind == "IDENT":
                suffix_parts.append(" " + t.text)
            else:
                suffix_parts.append(t.text)
        op_name = "operator" + "".join(suffix_parts)
        prefix = _extract_scope_prefix(tokens_before_paren[:op_idx])
        return f"{prefix}{op_name}" if prefix else op_name

    # Handle function-pointer return declarator: ``void (*signal(int sig, ...))(int)``
    if tokens_before_paren[end].kind == "PUNCT" and tokens_before_paren[end].text == ")":
        # Unwrap outer group to inspect inner declarator
        depth = 0
        open_pos = -1
        for k in range(end, -1, -1):
            t = tokens_before_paren[k]
            if t.kind == "PUNCT" and t.text == ")":
                depth += 1
            elif t.kind == "PUNCT" and t.text == "(":
                depth -= 1
                if depth == 0:
                    open_pos = k
                    break
        if open_pos >= 0:
            inner = tokens_before_paren[open_pos + 1 : end]
            inner_groups = _top_level_paren_groups(inner)
            if inner_groups:
                first_open, _ = inner_groups[0]
                return _extract_qualified_name(inner[:first_open])
        return None

    if tokens_before_paren[end].kind != "IDENT":
        return None

    base_ident = tokens_before_paren[end].text
    if base_ident in _CONTROL_KEYWORDS:
        return None

    idx = end - 1
    # Destructor tilde ``~Foo``
    if idx >= 0 and tokens_before_paren[idx].kind == "PUNCT" and tokens_before_paren[idx].text == "~":
        base_ident = "~" + base_ident
        idx -= 1

    prefix = _extract_scope_prefix(tokens_before_paren[: idx + 1])
    return f"{prefix}{base_ident}" if prefix else base_ident


def _extract_scope_prefix(tokens: list[_Token]) -> str:
    """Extract trailing ``A::B<T>::`` qualification prefix from ``tokens``."""
    parts: list[str] = []
    i = len(tokens) - 1
    while i >= 0 and tokens[i].kind == "PUNCT" and tokens[i].text == "::":
        i -= 1
        # Optional template args ``<...>`` on class scope e.g. ``Vec<T>::``
        tpl_str = ""
        if i >= 0 and tokens[i].kind == "PUNCT" and tokens[i].text in (">", ">>"):
            depth = 0
            tpl_end = i
            while i >= 0:
                t = tokens[i]
                if t.kind == "PUNCT":
                    if t.text == ">":
                        depth += 1
                    elif t.text == ">>":
                        depth += 2
                    elif t.text == "<":
                        depth -= 1
                        if depth <= 0:
                            break
                i -= 1
            if i >= 0:
                tpl_str = "".join(x.text for x in tokens[i : tpl_end + 1])
                i -= 1
        if i >= 0 and tokens[i].kind == "IDENT":
            parts.append(tokens[i].text + tpl_str + "::")
            i -= 1
        else:
            break
    parts.reverse()
    return "".join(parts)


def _trim_preceding_semicolonless_macros(tokens: list[_Token]) -> list[_Token]:
    """Drop standalone macro invocations without trailing ``;`` preceding a real function."""
    cleaned = list(tokens)
    while True:
        groups = _top_level_paren_groups(cleaned)
        if len(groups) < 2:
            return cleaned
        open0, close0 = groups[0]
        open1, _ = groups[1]

        # Keep ``operator()(...)`` intact
        if open0 >= 1 and cleaned[open0 - 1].kind == "IDENT" and cleaned[open0 - 1].text == "operator":
            return cleaned
        if (
            open0 >= 2
            and cleaned[open0 - 1].kind == "PUNCT"
            and cleaned[open0 - 1].text == "::"
        ):
            return cleaned

        first_head = cleaned[open0 - 1] if open0 >= 1 else None
        if first_head is not None and first_head.kind == "IDENT" and first_head.text in (
            "sizeof",
            "decltype",
            "typeof",
            "__typeof__",
            "__typeof",
            "alignof",
            "_Alignof",
        ):
            return cleaned

        # Check tokens between first ``)`` and second ``(``
        between = cleaned[close0 + 1 : open1]
        if not between:
            # e.g. function pointer return ``void (*fn(int))(int)``
            return cleaned

        # If second paren belongs to trailing noexcept(...) / throw(...) / requires(...), keep!
        last_between = between[-1]
        if last_between.kind == "IDENT" and last_between.text in (
            "noexcept",
            "throw",
            "requires",
            "__attribute__",
            "__attribute",
            "__asm__",
            "__asm",
            "asm",
        ):
            return cleaned

        # Check if ``between`` starts with ``:`` (ctor initializer list) or ``->`` (trailing return)
        if any(t.kind == "PUNCT" and t.text in (":", "->") for t in between):
            return cleaned

        # If there are >= 2 tokens before second ``(`` (e.g. ``static int real_fn``) or they are on a new line,
        # the first ``MACRO(...)`` had no semicolon and is separate from the real function!
        if len(between) >= 2 or between[0].line > cleaned[close0].end_line:
            cleaned = cleaned[close0 + 1 :]
            continue
        return cleaned


def _classify_open_brace(
    raw_stmt: list[_Token],
    current_scope: _Scope,
) -> tuple[str, str, int]:
    """Classify ``{`` preceded by ``raw_stmt``.

    Returns ``(kind, name, start_line)`` where ``kind`` is one of:
    - ``"function"``: valid C/C++ function/method definition
    - ``"namespace"``: ``namespace ... {``
    - ``"extern"``: ``extern "C" {``
    - ``"class"``: ``class / struct / union ... {`` type definition
    - ``"skip"``: enum, initializer, control block, etc.
    """
    if not raw_stmt:
        return ("skip", "", 0)

    stmt = _strip_attributes(raw_stmt)
    if not stmt:
        return ("skip", "", 0)

    # 1. ``namespace foo {`` / ``inline namespace foo {`` / ``namespace a::b {`` / ``namespace {``
    if stmt[0].kind == "IDENT" and (
        stmt[0].text == "namespace"
        or (
            stmt[0].text == "inline"
            and len(stmt) >= 2
            and stmt[1].kind == "IDENT"
            and stmt[1].text == "namespace"
        )
    ):
        ns_start = 1 if stmt[0].text == "namespace" else 2
        ns_parts = [t.text for t in stmt[ns_start:] if t.kind == "IDENT" or t.text == "::"]
        return ("namespace", "".join(ns_parts), stmt[0].line)

    # 2. ``extern "C" {`` / ``extern "C++" {`` (linkage block, NOT ``extern "C" void f() {``)
    if (
        len(stmt) == 2
        and stmt[0].kind == "IDENT"
        and stmt[0].text == "extern"
        and stmt[1].kind == "STRING"
    ):
        return ("extern", "", stmt[0].line)

    # 3. Any top-level ``=`` (not ``operator=``) is a variable/array/struct initializer
    if _has_top_level_assign(stmt):
        return ("skip", "", stmt[0].line)

    # Check if there is a top-level ``(...)`` group before any single ``:`` or ``->``
    header_limit = len(stmt)
    p_depth = 0
    b_depth = 0
    for idx, tok in enumerate(stmt):
        if tok.kind == "PUNCT":
            if tok.text == "(":
                p_depth += 1
            elif tok.text == ")" and p_depth > 0:
                p_depth -= 1
            elif tok.text == "[":
                b_depth += 1
            elif tok.text == "]" and b_depth > 0:
                b_depth -= 1
            elif p_depth == 0 and b_depth == 0 and tok.text in (":", "->"):
                header_limit = idx
                break

    pre_colon = stmt[:header_limit]
    groups = _top_level_paren_groups(pre_colon)

    # 4. No ``(...)`` before ``:`` / ``{`` -> enum / class / struct / union / uniform-init
    if not groups:
        has_enum = any(t.kind == "IDENT" and t.text == "enum" for t in pre_colon)
        if has_enum:
            return ("skip", "", stmt[0].line)

        class_kw_idx = -1
        for idx, t in enumerate(pre_colon):
            if t.kind == "IDENT" and t.text in ("class", "struct", "union"):
                class_kw_idx = idx
                break
        if class_kw_idx >= 0:
            cls_name = ""
            for t in pre_colon[class_kw_idx + 1 :]:
                if t.kind == "IDENT" and t.text != "final":
                    cls_name = t.text
                elif t.kind == "PUNCT" and t.text in ("<", ":"):
                    break
            return ("class", cls_name, stmt[0].line)

        return ("skip", "", stmt[0].line)

    # 5. Trim any preceding semicolon-less macro statements
    trimmed = _trim_preceding_semicolonless_macros(stmt)
    header_limit = len(trimmed)
    p_depth = 0
    b_depth = 0
    for idx, tok in enumerate(trimmed):
        if tok.kind == "PUNCT":
            if tok.text == "(":
                p_depth += 1
            elif tok.text == ")" and p_depth > 0:
                p_depth -= 1
            elif tok.text == "[":
                b_depth += 1
            elif tok.text == "]" and b_depth > 0:
                b_depth -= 1
            elif p_depth == 0 and b_depth == 0 and tok.text in (":", "->"):
                header_limit = idx
                break

    pre_colon = trimmed[:header_limit]
    groups = _top_level_paren_groups(pre_colon)
    if not groups:
        return ("skip", "", trimmed[0].line)

    # Choose parameter paren group:
    # - ``operator()(params)`` -> second group is ``(params)``, name comes from ``operator()``
    # - ``void (*fn(params))(ret_params)`` -> outer ``(ret_params)`` wraps ``(*fn(params))``
    # - trailing ``noexcept(expr)`` / ``throw(...)`` -> earlier group is ``(params)``
    param_group_idx = len(groups) - 1
    while param_group_idx > 0:
        open_k, _ = groups[param_group_idx]
        prev_tok = pre_colon[open_k - 1] if open_k > 0 else None
        if prev_tok is not None and prev_tok.kind == "IDENT" and prev_tok.text in _ATTRIBUTE_PAREN_KEYWORDS:
            param_group_idx -= 1
        else:
            break

    open_p, close_p = groups[param_group_idx]

    # Special case: ``operator()(int x)``
    if (
        param_group_idx >= 1
        and groups[param_group_idx - 1][1] == open_p - 1
    ):
        prev_open, prev_close = groups[param_group_idx - 1]
        if (
            prev_close == prev_open + 1
            and prev_open >= 1
            and pre_colon[prev_open - 1].kind == "IDENT"
            and pre_colon[prev_open - 1].text == "operator"
        ):
            prefix = _extract_scope_prefix(pre_colon[: prev_open - 1])
            fn_name = f"{prefix}operator()"
            return ("function", _qualify_with_scope(fn_name, current_scope), trimmed[0].line)

    # Check if tokens after ``)`` (before ``:``/``->``) look invalid for a function header
    # Valid post-paren tokens: const, volatile, noexcept, override, final, throw, requires,
    # identifiers (macros like SCM_DEFINE's trailing doc/macros or K&R-free qualifiers), ``&``, ``&&``
    after_paren = pre_colon[close_p + 1 :]
    for t in after_paren:
        if t.kind == "PUNCT" and t.text in (",", ";", "="):
            return ("skip", "", trimmed[0].line)

    # Constructor member-initializer sanity check: if there was a ``:``, ``{`` must follow ``)`` or ``}``
    if header_limit < len(trimmed) and trimmed[header_limit].text == ":":
        if trimmed[-1].kind != "PUNCT" or trimmed[-1].text not in (")", "}"):
            return ("skip", "", trimmed[0].line)

    fn_name = _extract_qualified_name(pre_colon[:open_p])
    if not fn_name:
        return ("skip", "", trimmed[0].line)

    # Macro-style function definitions like ``SCM_DEFINE (scm_mkdir, "mkdir", ...)``
    if fn_name in ("SCM_DEFINE", "SCM_DEFINE1", "SCM_PROC", "DEFUN") and close_p > open_p + 1:
        first_arg = pre_colon[open_p + 1]
        if first_arg.kind == "IDENT":
            fn_name = first_arg.text

    return ("function", _qualify_with_scope(fn_name, current_scope), trimmed[0].line)


def _qualify_with_scope(fn_name: str, scope: _Scope) -> str:
    """Qualify class/namespace functions when enclosing scope is named."""
    if not scope.name:
        return fn_name
    if fn_name == scope.name or fn_name.startswith(scope.name + "::"):
        return fn_name
    if scope.kind in ("class", "namespace"):
        return f"{scope.name}::{fn_name}"
    return fn_name


def _is_ctor_member_brace_init(stmt: list[_Token]) -> bool:
    """Return True if ``{`` right after ``stmt`` is a ``member{...}`` inside a ctor init list."""
    if not stmt:
        return False
    last = stmt[-1]
    # A member/base brace initializer is preceded by member name or template closing ``>``
    if not (last.kind == "IDENT" or (last.kind == "PUNCT" and last.text in (">", ">>"))):
        return False
    p_depth = 0
    b_depth = 0
    seen_paren_group = False
    seen_colon_after_paren = False
    for tok in stmt:
        if tok.kind == "PUNCT":
            if tok.text == "(":
                p_depth += 1
            elif tok.text == ")" and p_depth > 0:
                p_depth -= 1
                if p_depth == 0:
                    seen_paren_group = True
            elif tok.text == "[":
                b_depth += 1
            elif tok.text == "]" and b_depth > 0:
                b_depth -= 1
            elif p_depth == 0 and b_depth == 0 and seen_paren_group and tok.text == ":":
                seen_colon_after_paren = True
    return seen_colon_after_paren


def _detect_kr_header(stmt: list[_Token]) -> list[_Token] | None:
    """Detect K&R C function header ``ret name(a, b) type a;`` before first ``;``."""
    cleaned = _strip_attributes(stmt)
    if _has_top_level_assign(cleaned):
        return None
    groups = _top_level_paren_groups(cleaned)
    if len(groups) != 1:
        return None
    open_p, close_p = groups[0]
    # Must have non-empty identifier-only parameter list AND declaration tokens after ``)``
    if close_p <= open_p + 1 or close_p >= len(cleaned) - 1:
        return None
    param_tokens = cleaned[open_p + 1 : close_p]
    for idx, pt in enumerate(param_tokens):
        if idx % 2 == 0:
            if pt.kind != "IDENT":
                return None
        else:
            if pt.kind != "PUNCT" or pt.text != ",":
                return None
    fn_name = _extract_qualified_name(cleaned[:open_p])
    if not fn_name:
        return None
    after = cleaned[close_p + 1 :]
    # After ``)`` must look like ``int a`` (at least 2 tokens, starts with IDENT)
    if len(after) < 2 or after[0].kind != "IDENT":
        return None
    return cleaned[: close_p + 1]


def _is_simple_kr_param_decl(stmt: list[_Token]) -> bool:
    """Return True if ``stmt`` can be a subsequent K&R parameter declaration like ``char *b``."""
    if not stmt or _has_top_level_assign(stmt):
        return False
    if _top_level_paren_groups(stmt):
        return False
    return stmt[0].kind == "IDENT"


def _consume_balanced_braces(tokens: list[_Token], open_brace_idx: int) -> int:
    """Given ``tokens[open_brace_idx].text == '{'``, return index of its matching ``'}'``.

    Handles ``#if / #else / #endif`` conditional branches inside function bodies so
    idioms like ``#ifdef X \\n if (a) { \\n #else \\n if (b) { \\n #endif`` stay balanced.
    """
    depth = 1
    pp_depth_stack: list[int] = []
    i = open_brace_idx + 1
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.kind == "PP_IF":
            pp_depth_stack.append(depth)
        elif tok.kind == "PP_ELSE":
            if pp_depth_stack:
                depth = pp_depth_stack[-1]
        elif tok.kind == "PP_ENDIF":
            if pp_depth_stack:
                pp_depth_stack.pop()
        elif tok.kind == "PUNCT":
            if tok.text == "{":
                depth += 1
            elif tok.text == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return n - 1


def _build_signature(source_lines: list[str], start_line: int, open_brace_tok: _Token) -> str:
    """Construct clean single-line signature text from ``start_line`` up to ``open_brace_tok``."""
    brace_line = open_brace_tok.line
    segment_lines = source_lines[start_line - 1 : brace_line]
    if not segment_lines:
        return ""
    raw = "\n".join(segment_lines)
    # Trim anything from the last ``{`` onward on the brace line
    brace_pos = raw.rfind("{")
    if brace_pos >= 0:
        raw = raw[:brace_pos]
    # Strip preprocessor lines inside multi-line headers (e.g. #define FUNC_NAME)
    kept = [ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")]
    collapsed = re.sub(r"\s+", " ", " ".join(kept)).strip()
    return collapsed


def extract_functions(source: str) -> list[FunctionSpan]:
    """Extract C/C++ function definitions from ``source`` with 1-based inclusive line spans."""
    if not source or not source.strip():
        return []

    source_lines = [ln.rstrip("\r") for ln in source.splitlines()]
    tokens = _tokenize_cpp(source)
    if not tokens:
        return []

    spans: list[FunctionSpan] = []
    scope_stack: list[_Scope] = [_Scope("global", "")]
    stmt_tokens: list[_Token] = []
    kr_candidate: list[_Token] | None = None

    paren_depth = 0
    bracket_depth = 0

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]

        # Preprocessor branch markers at container level do not belong in signatures
        if tok.kind in ("PP_IF", "PP_ELSE", "PP_ENDIF"):
            i += 1
            continue

        # Inside (...) or [...] (e.g. default lambda param or array bound), consume nested {...} as part of expr
        if paren_depth > 0 or bracket_depth > 0:
            if tok.kind == "PUNCT":
                if tok.text == "(":
                    paren_depth += 1
                elif tok.text == ")":
                    paren_depth = max(0, paren_depth - 1)
                elif tok.text == "[":
                    bracket_depth += 1
                elif tok.text == "]":
                    bracket_depth = max(0, bracket_depth - 1)
                elif tok.text == "{":
                    close_idx = _consume_balanced_braces(tokens, i)
                    stmt_tokens.extend(tokens[i : close_idx + 1])
                    i = close_idx + 1
                    continue
            stmt_tokens.append(tok)
            i += 1
            continue

        # At paren_depth == 0 and bracket_depth == 0 in current container scope:
        if tok.kind == "PUNCT":
            if tok.text == "(":
                paren_depth = 1
                stmt_tokens.append(tok)
                i += 1
                continue
            if tok.text == "[":
                bracket_depth = 1
                stmt_tokens.append(tok)
                i += 1
                continue

            # Access specifiers inside class/struct: ``public:``, ``private:``, ``protected:``
            if (
                tok.text == ":"
                and scope_stack[-1].kind == "class"
                and 1 <= len(stmt_tokens) <= 2
                and all(t.kind == "IDENT" and t.text in _ACCESS_SPECIFIERS for t in stmt_tokens)
            ):
                stmt_tokens.clear()
                kr_candidate = None
                i += 1
                continue

            # Statement terminator ``;``
            if tok.text == ";":
                if kr_candidate is None:
                    kr_hdr = _detect_kr_header(stmt_tokens)
                    if kr_hdr is not None:
                        kr_candidate = kr_hdr
                elif not _is_simple_kr_param_decl(stmt_tokens):
                    kr_candidate = None
                stmt_tokens.clear()
                i += 1
                continue

            # Closing brace ``}`` of current container scope (namespace / extern / class)
            if tok.text == "}":
                if len(scope_stack) > 1:
                    scope_stack.pop()
                stmt_tokens.clear()
                kr_candidate = None
                i += 1
                continue

            # Opening brace ``{`` at container scope
            if tok.text == "{":
                # C++11 brace initializer ``member{...}`` inside constructor member-init list
                if _is_ctor_member_brace_init(stmt_tokens):
                    close_idx = _consume_balanced_braces(tokens, i)
                    stmt_tokens.extend(tokens[i : close_idx + 1])
                    i = close_idx + 1
                    continue

                effective_stmt = stmt_tokens
                if not effective_stmt and kr_candidate is not None:
                    effective_stmt = kr_candidate
                kr_candidate = None

                kind, name, start_ln = _classify_open_brace(effective_stmt, scope_stack[-1])
                stmt_tokens.clear()

                if kind in ("namespace", "extern", "class"):
                    parent = scope_stack[-1]
                    if kind in ("namespace", "class") and name and parent.name and parent.kind in ("namespace", "class"):
                        full_scope = f"{parent.name}::{name}"
                    elif kind in ("namespace", "class") and name:
                        full_scope = name
                    else:
                        full_scope = parent.name if kind == "extern" else ""
                    scope_stack.append(_Scope(kind, full_scope))
                    i += 1
                    continue

                close_idx = _consume_balanced_braces(tokens, i)
                end_ln = min(len(source_lines), tokens[close_idx].end_line)

                if kind == "function" and name and start_ln >= 1:
                    start_ln = max(1, min(start_ln, end_ln))
                    fn_code = "\n".join(source_lines[start_ln - 1 : end_ln])
                    sig = _build_signature(source_lines, start_ln, tok)
                    spans.append(
                        FunctionSpan(
                            name=name,
                            start_line=start_ln,
                            end_line=end_ln,
                            code=fn_code,
                            signature=sig,
                        )
                    )

                i = close_idx + 1
                continue

        stmt_tokens.append(tok)
        i += 1

    return spans


def _clean_diff_path(raw_path: str) -> str:
    """Normalize ``a/foo/bar.c`` / ``b/foo/bar.c`` unified diff headers."""
    p = raw_path.strip()
    # Strip trailing timestamp after tab (from ``diff -u``)
    if "\t" in p:
        p = p.split("\t", 1)[0].strip()
    if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
        p = p[1:-1]
    if p == "/dev/null":
        return "/dev/null"
    if p.startswith("a/") or p.startswith("b/"):
        return p[2:]
    return p


def _net_brace_delta(lines: list[str]) -> int:
    toks = _tokenize_cpp("\n".join(lines))
    opens = sum(1 for t in toks if t.kind == "PUNCT" and t.text == "{")
    closes = sum(1 for t in toks if t.kind == "PUNCT" and t.text == "}")
    return opens - closes


def _reconstruct_positioned_sources_from_hunks(
    old_path: str,
    new_path: str,
    hunks: list[Hunk],
) -> tuple[str | None, str | None, set[int], set[int], set[int], set[int]]:
    """Build line-positioned sources and exact/touch line sets from hunks.

    Returns ``(before_source, after_source, deleted_old, added_new, touched_old, touched_new)``
    where ``deleted_old`` / ``added_new`` contain ONLY real ``-`` / ``+`` line numbers,
    while ``touched_old`` / ``touched_new`` include insertion/deletion anchors for overlap checks.
    """
    is_new = old_path == "/dev/null" or (hunks and all(h.old_count == 0 and h.old_start == 0 for h in hunks))
    is_del = new_path == "/dev/null" or (hunks and all(h.new_count == 0 and h.new_start == 0 for h in hunks))

    old_map: dict[int, str] = {}
    new_map: dict[int, str] = {}
    deleted_old: set[int] = set()
    added_new: set[int] = set()
    touched_old: set[int] = set()
    touched_new: set[int] = set()

    old_nets = [
        _net_brace_delta([r[1:] for r in h.lines if r.startswith((" ", "-"))])
        for h in hunks
    ]
    new_nets = [
        _net_brace_delta([r[1:] for r in h.lines if r.startswith((" ", "+"))])
        for h in hunks
    ]

    for h_idx, hunk in enumerate(hunks):
        o_ln = max(1, hunk.old_start)
        n_ln = max(1, hunk.new_start)
        for raw in hunk.lines:
            if not raw:
                old_map[o_ln] = ""
                new_map[n_ln] = ""
                o_ln += 1
                n_ln += 1
                continue
            prefix = raw[0]
            content = raw[1:]
            if prefix == " ":
                old_map[o_ln] = content
                new_map[n_ln] = content
                o_ln += 1
                n_ln += 1
            elif prefix == "-":
                old_map[o_ln] = content
                deleted_old.add(o_ln)
                touched_old.add(o_ln)
                if not is_del:
                    touched_new.add(max(1, n_ln - 1))
                    touched_new.add(max(1, n_ln))
                o_ln += 1
            elif prefix == "+":
                new_map[n_ln] = content
                added_new.add(n_ln)
                touched_new.add(n_ln)
                if not is_new:
                    touched_old.add(max(1, o_ln - 1))
                    touched_old.add(max(1, o_ln))
                n_ln += 1
        if not is_del and hunk.new_count > 0 and not any(r.startswith("+") for r in hunk.lines):
            touched_new.add(max(1, hunk.new_start))

        # Close truncated top-of-function hunk if no later hunk closes its open brace(s)
        if not is_new and old_nets[h_idx] > 0 and not any(d < 0 for d in old_nets[h_idx + 1 :]):
            next_old_start = hunks[h_idx + 1].old_start if (h_idx + 1) < len(hunks) else (o_ln + old_nets[h_idx] + 1)
            if o_ln < next_old_start:
                old_map[o_ln] = "}" * old_nets[h_idx]
        if not is_del and new_nets[h_idx] > 0 and not any(d < 0 for d in new_nets[h_idx + 1 :]):
            next_new_start = hunks[h_idx + 1].new_start if (h_idx + 1) < len(hunks) else (n_ln + new_nets[h_idx] + 1)
            if n_ln < next_new_start:
                new_map[n_ln] = "}" * new_nets[h_idx]

    before_source: str | None = None
    after_source: str | None = None

    if not is_new and old_map:
        max_old = max(old_map)
        before_lines = [old_map.get(idx, "") for idx in range(1, max_old + 1)]
        before_source = "\n".join(before_lines)

    if not is_del and new_map:
        max_new = max(new_map)
        after_lines = [new_map.get(idx, "") for idx in range(1, max_new + 1)]
        after_source = "\n".join(after_lines)

    return before_source, after_source, deleted_old, added_new, touched_old, touched_new


def parse_unified_diff(diff_text: str) -> list[FilePatch]:
    """Parse ``git diff`` or standard ``diff -u`` text into ``FilePatch`` objects."""
    if not diff_text or not diff_text.strip():
        return []

    raw_lines = [ln.rstrip("\r") for ln in diff_text.splitlines()]
    patches: list[FilePatch] = []

    cur_old: str | None = None
    cur_new: str | None = None
    cur_hunks: list[Hunk] = []
    cur_hunk: Hunk | None = None

    def _flush_file() -> None:
        nonlocal cur_old, cur_new, cur_hunks, cur_hunk
        if cur_hunk is not None:
            cur_hunks.append(cur_hunk)
            cur_hunk = None
        if cur_old is not None or cur_new is not None:
            old_p = cur_old or "/dev/null"
            new_p = cur_new or "/dev/null"
            before_src, after_src, _, _, _, _ = _reconstruct_positioned_sources_from_hunks(
                old_p, new_p, cur_hunks
            )
            patches.append(
                FilePatch(
                    old_path=old_p,
                    new_path=new_p,
                    hunks=list(cur_hunks),
                    before_source=before_src,
                    after_source=after_src,
                )
            )
        cur_old = None
        cur_new = None
        cur_hunks = []

    i = 0
    n = len(raw_lines)
    while i < n:
        ln = raw_lines[i]

        if ln.startswith("diff --git "):
            _flush_file()
            parts = ln.split()
            if len(parts) >= 4:
                cur_old = _clean_diff_path(parts[2])
                cur_new = _clean_diff_path(parts[3])
            i += 1
            continue

        if cur_hunk is None or not ln.startswith(("---", "+++")):
            pass

        # File header ``--- ...`` followed by ``+++ ...`` (works with or without ``diff --git``)
        if ln.startswith("--- ") and i + 1 < n and raw_lines[i + 1].startswith("+++ "):
            # If we already accumulated hunks for an earlier plain ``diff -u`` file, flush it first
            if cur_hunks or cur_hunk is not None:
                _flush_file()
            cur_old = _clean_diff_path(ln[4:])
            cur_new = _clean_diff_path(raw_lines[i + 1][4:])
            i += 2
            continue

        if ln.startswith("new file mode "):
            cur_old = "/dev/null"
            i += 1
            continue

        if ln.startswith("deleted file mode "):
            cur_new = "/dev/null"
            i += 1
            continue

        if ln.startswith("rename from "):
            cur_old = _clean_diff_path(ln[len("rename from ") :])
            i += 1
            continue

        if ln.startswith("rename to "):
            cur_new = _clean_diff_path(ln[len("rename to ") :])
            i += 1
            continue

        m = _HUNK_HEADER_RE.match(ln)
        if m:
            if cur_hunk is not None:
                cur_hunks.append(cur_hunk)
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            header = (m.group(5) or "").strip()
            cur_hunk = Hunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=header,
                lines=[],
            )
            i += 1
            continue

        if cur_hunk is not None:
            if ln.startswith("\\ No newline at end of file"):
                i += 1
                continue
            if ln == "":
                # Blank context line inside hunk (some formatters strip single leading space)
                cur_hunk.lines.append(" ")
                i += 1
                continue
            if ln[0] in (" ", "+", "-"):
                cur_hunk.lines.append(ln)
                i += 1
                continue

        i += 1

    _flush_file()
    return patches


def _apply_hunks_to_disk_lines(
    disk_lines: list[str],
    hunks: list[Hunk],
) -> tuple[str, str] | None:
    """Reconstruct complete ``(before_source, after_source)`` if ``disk_lines`` matches either side."""
    # Case 1: disk_lines is ``after`` (e.g. ``git diff`` against working tree)
    if _matches_hunk_side(disk_lines, hunks, side="after"):
        before_lines = list(disk_lines)
        # Apply reverse from bottom hunk to top hunk so offsets stay exact
        for hunk in sorted(hunks, key=lambda h: h.new_start, reverse=True):
            idx = max(0, hunk.new_start - 1)
            old_chunk = [r[1:] for r in hunk.lines if r.startswith((" ", "-"))]
            new_len = sum(1 for r in hunk.lines if r.startswith((" ", "+")))
            before_lines[idx : idx + new_len] = old_chunk
        return "\n".join(before_lines), "\n".join(disk_lines)

    # Case 2: disk_lines is ``before`` (e.g. unapplied patch file against repo_root)
    if _matches_hunk_side(disk_lines, hunks, side="before"):
        after_lines = list(disk_lines)
        for hunk in sorted(hunks, key=lambda h: h.old_start, reverse=True):
            idx = max(0, hunk.old_start - 1)
            new_chunk = [r[1:] for r in hunk.lines if r.startswith((" ", "+"))]
            old_len = sum(1 for r in hunk.lines if r.startswith((" ", "-")))
            after_lines[idx : idx + old_len] = new_chunk
        return "\n".join(disk_lines), "\n".join(after_lines)

    return None


def _matches_hunk_side(disk_lines: list[str], hunks: list[Hunk], side: str) -> bool:
    if not hunks:
        return False
    for hunk in hunks:
        if side == "after":
            start = hunk.new_start - 1
            expected = [r[1:] for r in hunk.lines if r.startswith((" ", "+"))]
        else:
            start = hunk.old_start - 1
            expected = [r[1:] for r in hunk.lines if r.startswith((" ", "-"))]
        if not expected:
            continue
        if start < 0 or start + len(expected) > len(disk_lines):
            return False
        if disk_lines[start : start + len(expected)] != expected:
            return False
    return True


def _extract_name_from_hunk_header(header: str) -> str | None:
    """Extract function name from ``git diff`` hunk header context (after ``@@ ... @@``)."""
    if not header:
        return None
    probe = header.strip()
    if not probe.endswith("{"):
        probe = probe + " {}"
    spans = extract_functions(probe)
    if spans:
        return spans[0].name
    # Fallback regex for partial signature like ``static int foo(int a,``
    m = re.search(r"([~A-Za-z_][A-Za-z0-9_:~]*)\s*\(", header)
    if m and m.group(1) not in _CONTROL_KEYWORDS:
        return m.group(1)
    return None


def _compact_positioned_code(code: str) -> str:
    """Collapse long synthetic blank gaps (>2 empty lines from elided hunks) cleanly."""
    lines = code.splitlines()
    out: list[str] = []
    blank_run = 0
    for ln in lines:
        if ln == "":
            blank_run += 1
            if blank_run <= 2:
                out.append(ln)
        else:
            blank_run = 0
            out.append(ln)
    return "\n".join(out)


def _reconstruct_partial_hunk_function(header: str, body_lines: list[str]) -> str:
    """Wrap partial mid-function hunk lines with ``header`` and balanced braces."""
    sig = header.strip().rstrip("{") if header.strip() else "void partial_hunk_fn(void)"
    if "(" not in sig:
        sig = f"{sig}()"
    raw = "\n".join(body_lines)
    # Balance braces inside partial snippet so downstream parsers/analyzers see coherent C
    toks = _tokenize_cpp(raw)
    open_cnt = sum(1 for t in toks if t.kind == "PUNCT" and t.text == "{")
    close_cnt = sum(1 for t in toks if t.kind == "PUNCT" and t.text == "}")
    prefix_braces = "    {\n" * max(0, close_cnt - open_cnt)
    suffix_braces = "\n    }" * max(0, open_cnt - close_cnt)
    return f"{sig}\n{{\n{prefix_braces}{raw}{suffix_braces}\n}}"


def _prepare_span_code_and_changed_lines(
    span: FunctionSpan,
    exact_changed_file_lines: set[int],
    used_disk: bool,
) -> tuple[str, list[int]]:
    """Return ``(code, 1_based_changed_lines_in_code)`` accounting for blank-gap compaction."""
    lines = span.code.splitlines()
    if used_disk:
        rel = [
            ln - span.start_line + 1
            for ln in sorted(exact_changed_file_lines)
            if span.start_line <= ln <= span.end_line
        ]
        return span.code, rel

    out_lines: list[str] = []
    rel_changed: list[int] = []
    blank_run = 0
    for idx, ln_text in enumerate(lines):
        file_ln = span.start_line + idx
        if ln_text == "":
            blank_run += 1
            if blank_run > 2 and file_ln not in exact_changed_file_lines:
                continue
        else:
            blank_run = 0
        out_lines.append(ln_text)
        if file_ln in exact_changed_file_lines:
            rel_changed.append(len(out_lines))
    return "\n".join(out_lines), rel_changed


def _pair_overloads(
    b_list: list[FunctionSpan],
    a_list: list[FunctionSpan],
) -> tuple[list[tuple[FunctionSpan, FunctionSpan]], list[FunctionSpan], list[FunctionSpan]]:
    """Pair same-named C/C++ overloads between ``before`` and ``after`` by signature then order."""
    paired: list[tuple[FunctionSpan, FunctionSpan]] = []
    used_b: set[int] = set()
    used_a: set[int] = set()

    # Pass 1: exact normalized signature match in declaration order
    for b_idx, b_sp in enumerate(b_list):
        for a_idx, a_sp in enumerate(a_list):
            if a_idx in used_a:
                continue
            if b_sp.signature == a_sp.signature:
                paired.append((b_sp, a_sp))
                used_b.add(b_idx)
                used_a.add(a_idx)
                break

    # Pass 2: pair remaining overloads (e.g. signature + body modified simultaneously) in order
    rem_b = [sp for idx, sp in enumerate(b_list) if idx not in used_b]
    rem_a = [sp for idx, sp in enumerate(a_list) if idx not in used_a]
    common_n = min(len(rem_b), len(rem_a))
    for k in range(common_n):
        paired.append((rem_b[k], rem_a[k]))

    removed_only = rem_b[common_n:]
    added_only = rem_a[common_n:]
    return paired, added_only, removed_only


def _hunk_has_executable_code(hunk: Hunk) -> bool:
    """Return True if a headerless partial hunk contains executable C/C++ statements."""
    changed_text = "\n".join(r[1:] for r in hunk.lines if r and r[0] in ("+", "-"))
    changed_toks = [
        t for t in _tokenize_cpp(changed_text) if t.kind not in ("PP_IF", "PP_ELSE", "PP_ENDIF")
    ]
    if not changed_toks:
        return False

    body_text = "\n".join(r[1:] for r in hunk.lines if r and r[0] in (" ", "+", "-"))
    body_toks = [
        t for t in _tokenize_cpp(body_text) if t.kind not in ("PP_IF", "PP_ELSE", "PP_ENDIF")
    ]
    if not body_toks:
        return False

    # Skip pure struct/enum/union/typedef definitions without function calls
    if (
        body_toks[0].kind == "IDENT"
        and body_toks[0].text in ("struct", "class", "union", "enum", "typedef")
        and not any(t.kind == "PUNCT" and t.text == "(" for t in body_toks)
    ):
        return False

    stmt_keywords = {"return", "if", "else", "for", "while", "do", "switch", "case", "goto", "break", "continue"}
    stmt_punct = {"(", "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--", "->", "["}
    return any(
        (t.kind == "IDENT" and t.text in stmt_keywords) or (t.kind == "PUNCT" and t.text in stmt_punct)
        for t in body_toks
    )


def changed_functions(diff_text: str, repo_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Identify modified, added, and removed C/C++ functions across a unified diff.

    Returns a list of dicts with keys:
        ``{file, name, before_code, after_code, changed_lines_before, changed_lines_after, status}``
    plus ``before_start_line`` and ``after_start_line`` for file-level line mapping.
    """
    patches = parse_unified_diff(diff_text)
    if not patches:
        return []

    root_path = Path(repo_root).resolve() if repo_root is not None else None
    results: list[dict[str, Any]] = []

    for patch in patches:
        display_file = patch.new_path if patch.new_path != "/dev/null" else patch.old_path
        ext = Path(display_file).suffix.lower()
        if ext in _NON_CODE_EXTENSIONS:
            continue

        is_new_file = patch.old_path == "/dev/null"
        is_del_file = patch.new_path == "/dev/null"

        _, _, deleted_old, added_new, touched_old, touched_new = _reconstruct_positioned_sources_from_hunks(
            patch.old_path, patch.new_path, patch.hunks
        )

        before_src = patch.before_source
        after_src = patch.after_source
        used_disk = False

        if root_path is not None and not is_new_file and not is_del_file:
            for rel_cand in (patch.new_path, patch.old_path):
                if rel_cand == "/dev/null":
                    continue
                cand_path = (root_path / rel_cand).resolve()
                try:
                    cand_path.relative_to(root_path)
                except ValueError:
                    continue
                if cand_path.is_file():
                    disk_text = cand_path.read_text(encoding="utf-8", errors="replace")
                    disk_lines = [ln.rstrip("\r") for ln in disk_text.splitlines()]
                    reconstructed = _apply_hunks_to_disk_lines(disk_lines, patch.hunks)
                    if reconstructed is not None:
                        before_src, after_src = reconstructed
                        used_disk = True
                        break

        before_spans = extract_functions(before_src) if before_src else []
        after_spans = extract_functions(after_src) if after_src else []

        if is_new_file:
            for sp in after_spans:
                a_code, rel_after = _prepare_span_code_and_changed_lines(sp, added_new, used_disk)
                n_out = len(a_code.splitlines())
                results.append(
                    {
                        "file": display_file,
                        "name": sp.name,
                        "before_code": None,
                        "after_code": a_code,
                        "changed_lines_before": [],
                        "changed_lines_after": rel_after or list(range(1, n_out + 1)),
                        "status": "added",
                        "before_start_line": None,
                        "after_start_line": sp.start_line,
                    }
                )
            continue

        if is_del_file:
            for sp in before_spans:
                b_code, rel_before = _prepare_span_code_and_changed_lines(sp, deleted_old, used_disk)
                n_out = len(b_code.splitlines())
                results.append(
                    {
                        "file": display_file,
                        "name": sp.name,
                        "before_code": b_code,
                        "after_code": None,
                        "changed_lines_before": rel_before or list(range(1, n_out + 1)),
                        "changed_lines_after": [],
                        "status": "removed",
                        "before_start_line": sp.start_line,
                        "after_start_line": None,
                    }
                )
            continue

        # Modified file: group all extracted spans by name (preserving overloads!)
        before_by_name: dict[str, list[FunctionSpan]] = {}
        all_names_in_order: list[str] = []
        for sp in before_spans:
            before_by_name.setdefault(sp.name, []).append(sp)
            if sp.name not in all_names_in_order:
                all_names_in_order.append(sp.name)

        after_by_name: dict[str, list[FunctionSpan]] = {}
        for sp in after_spans:
            after_by_name.setdefault(sp.name, []).append(sp)
            if sp.name not in all_names_in_order:
                all_names_in_order.append(sp.name)

        covered_old_lines: set[int] = set()
        for sp in before_spans:
            covered_old_lines.update(range(sp.start_line, sp.end_line + 1))

        covered_new_lines: set[int] = set()
        for sp in after_spans:
            covered_new_lines.update(range(sp.start_line, sp.end_line + 1))

        file_entries: list[tuple[int, dict[str, Any]]] = []

        for fn_name in all_names_in_order:
            b_list = before_by_name.get(fn_name, [])
            a_list = after_by_name.get(fn_name, [])
            paired, added_only, removed_only = _pair_overloads(b_list, a_list)

            for b_sp, a_sp in paired:
                is_touched = any(
                    b_sp.start_line <= ln <= b_sp.end_line for ln in touched_old
                ) or any(
                    a_sp.start_line <= ln <= a_sp.end_line for ln in touched_new
                )
                if not is_touched:
                    continue

                b_code, rel_b = _prepare_span_code_and_changed_lines(b_sp, deleted_old, used_disk)
                a_code, rel_a = _prepare_span_code_and_changed_lines(a_sp, added_new, used_disk)
                if b_code == a_code and not rel_b and not rel_a:
                    continue

                file_entries.append(
                    (
                        a_sp.start_line,
                        {
                            "file": display_file,
                            "name": fn_name,
                            "before_code": b_code,
                            "after_code": a_code,
                            "changed_lines_before": rel_b,
                            "changed_lines_after": rel_a,
                            "status": "modified",
                            "before_start_line": b_sp.start_line,
                            "after_start_line": a_sp.start_line,
                        },
                    )
                )

            for a_sp in added_only:
                if not any(a_sp.start_line <= ln <= a_sp.end_line for ln in touched_new):
                    continue
                a_code, rel_a = _prepare_span_code_and_changed_lines(a_sp, added_new, used_disk)
                file_entries.append(
                    (
                        a_sp.start_line,
                        {
                            "file": display_file,
                            "name": fn_name,
                            "before_code": None,
                            "after_code": a_code,
                            "changed_lines_before": [],
                            "changed_lines_after": rel_a,
                            "status": "added",
                            "before_start_line": None,
                            "after_start_line": a_sp.start_line,
                        },
                    )
                )

            for b_sp in removed_only:
                if not any(b_sp.start_line <= ln <= b_sp.end_line for ln in touched_old):
                    continue
                b_code, rel_b = _prepare_span_code_and_changed_lines(b_sp, deleted_old, used_disk)
                file_entries.append(
                    (
                        b_sp.start_line,
                        {
                            "file": display_file,
                            "name": fn_name,
                            "before_code": b_code,
                            "after_code": None,
                            "changed_lines_before": rel_b,
                            "changed_lines_after": [],
                            "status": "removed",
                            "before_start_line": b_sp.start_line,
                            "after_start_line": None,
                        },
                    )
                )

        # Fallback for partial mid-function hunks (e.g. ``git diff -U3`` or ``diff -u`` without repo_root)
        if not used_disk:
            partial_groups: dict[str, list[Hunk]] = {}
            for hunk in patch.hunks:
                h_old_end = hunk.old_start + max(1, hunk.old_count) - 1
                h_new_end = hunk.new_start + max(1, hunk.new_count) - 1
                already_covered = any(
                    ln in covered_old_lines for ln in range(hunk.old_start, h_old_end + 1)
                ) or any(ln in covered_new_lines for ln in range(hunk.new_start, h_new_end + 1))
                if already_covered:
                    continue

                hdr_name = _extract_name_from_hunk_header(hunk.header)
                if hdr_name is None:
                    if not _hunk_has_executable_code(hunk):
                        continue
                    hdr_name = f"hunk_L{hunk.new_start or hunk.old_start}"
                partial_groups.setdefault(hdr_name, []).append(hunk)

            for hdr_name, h_list in partial_groups.items():
                b_body: list[str] = []
                a_body: list[str] = []
                rel_b_lines: list[int] = []
                rel_a_lines: list[int] = []
                for h in h_list:
                    for raw in h.lines:
                        if not raw:
                            continue
                        tag, txt = raw[0], raw[1:]
                        if tag == " ":
                            b_body.append(txt)
                            a_body.append(txt)
                        elif tag == "-":
                            b_body.append(txt)
                            rel_b_lines.append(len(b_body) + 2)
                        elif tag == "+":
                            a_body.append(txt)
                            rel_a_lines.append(len(a_body) + 2)
                hdr_sig = h_list[0].header or f"void {hdr_name}(void)"
                b_reconstructed = _reconstruct_partial_hunk_function(hdr_sig, b_body) if b_body else None
                a_reconstructed = _reconstruct_partial_hunk_function(hdr_sig, a_body) if a_body else None
                status = (
                    "modified"
                    if (b_reconstructed and a_reconstructed)
                    else ("added" if a_reconstructed else "removed")
                )
                sort_ln = h_list[0].new_start or h_list[0].old_start
                file_entries.append(
                    (
                        sort_ln,
                        {
                            "file": display_file,
                            "name": hdr_name,
                            "before_code": b_reconstructed,
                            "after_code": a_reconstructed,
                            "changed_lines_before": rel_b_lines,
                            "changed_lines_after": rel_a_lines,
                            "status": status,
                            "before_start_line": h_list[0].old_start,
                            "after_start_line": h_list[0].new_start,
                        },
                    )
                )

        file_entries.sort(key=lambda pair: pair[0])
        results.extend(entry for _, entry in file_entries)

    return results


def _attach_file_line_numbers(pred: dict[str, Any], start_line: int | None) -> dict[str, Any]:
    """Copy ``pred`` and annotate ``line_scores`` and ``top_suspicious_lines`` with ``file_line_no``."""
    offset = (start_line - 1) if (start_line is not None and start_line >= 1) else 0
    line_scores = [
        {**item, "file_line_no": int(item["line_no"]) + offset}
        for item in pred.get("line_scores", [])
    ]
    top_suspicious = [
        {**item, "file_line_no": int(item["line_no"]) + offset}
        for item in pred.get("top_suspicious_lines", [])
    ]
    verdict = pred.get("verdict") or pred.get("label_text") or (
        "vulnerable" if pred.get("label", 0) == 1 else "benign"
    )
    return {
        **pred,
        "verdict": verdict,
        "line_scores": line_scores,
        "top_suspicious_lines": top_suspicious,
    }


def scan_source(
    detector: Any,
    source: str,
    threshold: float = 0.5,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Extract all C/C++ functions from ``source`` and run vulnerability detection on each.

    Every entry in ``line_scores`` and ``top_suspicious_lines`` includes ``file_line_no``
    (1-based line number in ``source``).
    """
    spans = extract_functions(source)
    results: list[dict[str, Any]] = []
    for sp in spans:
        raw_pred = detector.predict(sp.code, threshold=threshold, top_k=top_k)
        mapped = _attach_file_line_numbers(raw_pred, sp.start_line)
        results.append(
            {
                "name": sp.name,
                "signature": sp.signature,
                "start_line": sp.start_line,
                "end_line": sp.end_line,
                "code": sp.code,
                **mapped,
            }
        )
    return results


def scan_diff(
    detector: Any,
    diff_text: str,
    threshold: float = 0.5,
    top_k: int = 5,
    repo_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run before/after vulnerability detection on every function changed in ``diff_text``."""
    changes = changed_functions(diff_text, repo_root=repo_root)
    results: list[dict[str, Any]] = []

    for item in changes:
        before_code = item["before_code"]
        after_code = item["after_code"]

        before_pred: dict[str, Any] | None = None
        after_pred: dict[str, Any] | None = None

        if before_code is not None:
            raw_b = detector.predict(before_code, threshold=threshold, top_k=top_k)
            before_pred = _attach_file_line_numbers(raw_b, item.get("before_start_line"))

        if after_code is not None:
            raw_a = detector.predict(after_code, threshold=threshold, top_k=top_k)
            after_pred = _attach_file_line_numbers(raw_a, item.get("after_start_line"))

        if before_pred is not None and after_pred is not None:
            delta = round(float(after_pred["prob_vul"]) - float(before_pred["prob_vul"]), 6)
            verdict_change = f"{before_pred['verdict']}→{after_pred['verdict']}"
        elif after_pred is not None:
            delta = round(float(after_pred["prob_vul"]), 6)
            verdict_change = f"added:{after_pred['verdict']}"
        elif before_pred is not None:
            delta = round(-float(before_pred["prob_vul"]), 6)
            verdict_change = f"removed:{before_pred['verdict']}"
        else:
            delta = 0.0
            verdict_change = "unchanged"

        results.append(
            {
                "file": item["file"],
                "name": item["name"],
                "status": item["status"],
                "before": before_pred,
                "after": after_pred,
                "prob_before": before_pred["prob_vul"] if before_pred is not None else None,
                "prob_after": after_pred["prob_vul"] if after_pred is not None else None,
                "delta": delta,
                "verdict_change": verdict_change,
                "changed_lines_before": item["changed_lines_before"],
                "changed_lines_after": item["changed_lines_after"],
                "before_code": before_code,
                "after_code": after_code,
            }
        )

    return results
