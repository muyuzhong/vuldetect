"""Command-line interface for VulDetect C/C++ vulnerability scanner.

Uses the zero-local-model Colab 3-tier backend (``--backend colab``, default):
  1. 20-case precomputed UniXcoder cache (``demo_cache``)
  2. Live remote Google Colab GPU inference (``colab_gpu`` when ``--colab-session`` / ``VULDETECT_COLAB_SESSION`` is set)
  3. Lightweight static heuristic preview (``heuristic_preview``)

Local PyTorch checkpoint loading is strictly opt-in via ``--backend local`` (or ``VULDETECT_BACKEND=local``).

Supports both execution styles:
  - ``uv run python -m vuldetect.cli ...`` (with ``src`` on ``sys.path``)
  - ``uv run python src/vuldetect/cli.py ...``
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence, TextIO
import unicodedata

# Bootstrap ``<repo_root>/src`` onto sys.path for direct ``python src/vuldetect/cli.py`` invocation
_THIS_FILE = Path(__file__).resolve()
_SRC_DIR = _THIS_FILE.parents[1]
_REPO_ROOT = _THIS_FILE.parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vuldetect.web.diff_scanner import parse_unified_diff, scan_diff, scan_source  # noqa: E402


class _Styler:
    """Lightweight ANSI terminal styler respecting NO_COLOR and non-TTY streams."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def red(self, text: str) -> str:
        return self._wrap("1;31", text)

    def green(self, text: str) -> str:
        return self._wrap("1;32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("1;33", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def verdict(self, label_text: str) -> str:
        if label_text == "vulnerable":
            return self.red("VULNERABLE")
        return self.green("BENIGN")

    def prob(self, prob_vul: float, threshold: float = 0.5) -> str:
        txt = f"{prob_vul:.4f}"
        if prob_vul >= threshold:
            return self.red(txt)
        if prob_vul >= max(0.25, threshold * 0.6):
            return self.yellow(txt)
        return self.green(txt)


def _should_use_color(stream: TextIO, no_color_flag: bool = False) -> bool:
    if no_color_flag:
        return False
    if "NO_COLOR" in os.environ and os.environ.get("NO_COLOR") != "0":
        return False
    if stream is sys.stdout and os.environ.get("TERM") == "dumb":
        return False
    if os.environ.get("FORCE_COLOR") in ("1", "true", "TRUE", "yes"):
        return True
    isatty = getattr(stream, "isatty", None)
    return bool(callable(isatty) and isatty())


def _char_display_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def _visible_len(text: str) -> int:
    """Terminal column width of ``text`` after stripping ANSI escape codes (CJK-aware)."""
    idx = 0
    vis = 0
    n = len(text)
    while idx < n:
        if text[idx] == "\x1b" and idx + 1 < n and text[idx + 1] == "[":
            end = text.find("m", idx + 2)
            if end != -1:
                idx = end + 1
                continue
        vis += _char_display_width(text[idx])
        idx += 1
    return vis


def _truncate_display(text: str, max_cols: int) -> str:
    """Truncate ``text`` so its CJK-aware display column width does not exceed ``max_cols``."""
    if _visible_len(text) <= max_cols:
        return text
    out: list[str] = []
    cols = 0
    budget = max(0, max_cols - 3)
    for ch in text:
        w = _char_display_width(ch)
        if cols + w > budget:
            break
        out.append(ch)
        cols += w
    return "".join(out) + ("..." if max_cols >= 3 else "")


def _pad(text: str, width: int, align: str = "left") -> str:
    pad_n = max(0, width - _visible_len(text))
    if align == "right":
        return (" " * pad_n) + text
    return text + (" " * pad_n)


def _render_table(
    headers: list[str],
    rows: list[list[str]],
    styler: _Styler,
    alignments: list[str] | None = None,
) -> str:
    aligns = alignments or ["left"] * len(headers)
    widths = [_visible_len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], _visible_len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    hdr_line = "| " + " | ".join(
        styler.bold(_pad(h, widths[idx], aligns[idx])) for idx, h in enumerate(headers)
    ) + " |"

    lines = [sep, hdr_line, sep]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_pad(cell, widths[idx], aligns[idx]) for idx, cell in enumerate(row))
            + " |"
        )
    lines.append(sep)
    return "\n".join(lines)


def _load_real_detector(
    checkpoint: str,
    device: str,
    top_k: int,
    *,
    backend: str = "colab",
    colab_session: str | None = None,
    colab_config: str | None = None,
    demo_cases_path: str | Path | None = None,
) -> Any:
    """Instantiate the configured detector backend.

    Default ``backend="colab"`` uses ``ColabRemoteDetector`` (instant, zero local PyTorch).
    ``backend="local"`` explicitly opts into loading local PyTorch weights.
    """
    norm_backend = (backend or "colab").strip().lower()
    if norm_backend == "colab":
        from vuldetect.web.colab_bridge import create_colab_detector

        return create_colab_detector(
            session_name=colab_session,
            config_path=colab_config,
            checkpoint_dir=checkpoint,
            demo_cases_path=demo_cases_path,
            top_k_lines=top_k,
        )
    if norm_backend != "local":
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'colab' or 'local')")

    if device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        if hasattr(hf_logging, "disable_progress_bar"):
            hf_logging.disable_progress_bar()
    except Exception:  # noqa: BLE001
        pass

    from vuldetect.inference import load_detector

    return load_detector(checkpoint_dir=checkpoint, device=device, top_k_lines=top_k)


def _effective_backend(args: argparse.Namespace, detector: Any) -> str:
    runtime_status = getattr(detector, "runtime_status", None)
    if callable(runtime_status):
        try:
            st = runtime_status()
            if isinstance(st, dict) and st.get("backend"):
                return str(st["backend"])
        except Exception:  # noqa: BLE001
            pass
    return str(getattr(args, "backend", "colab") or "colab")


def _source_from_pred(pred: dict[str, Any] | None, backend: str) -> str:
    if isinstance(pred, dict) and pred.get("inference_source"):
        return str(pred["inference_source"])
    return "local" if backend == "local" else "injected"


def _collect_sources(preds: Sequence[dict[str, Any] | None], backend: str) -> list[str]:
    seen: list[str] = []
    for p in preds:
        if p is None:
            continue
        src = _source_from_pred(p, backend)
        if src not in seen:
            seen.append(src)
    return seen


def _format_backend_line(
    backend: str,
    source: str,
    styler: _Styler,
    *,
    colab_session: str | None = None,
    colab_gpu_name: str | None = None,
) -> str:
    parts = [f"{styler.bold('Backend:')} {backend}", f"{styler.bold('Source:')} {styler.cyan(source)}"]
    if colab_session:
        parts.append(f"Session: {colab_session}")
    if colab_gpu_name:
        parts.append(f"GPU: {colab_gpu_name}")
    return " | ".join(parts)


def _default_demo_cases_path() -> Path:
    cand = _REPO_ROOT / "results" / "cases" / "web_demo_cases.json"
    if cand.exists():
        return cand
    return Path("results/cases/web_demo_cases.json")


def _add_common_arguments(
    target: argparse.ArgumentParser,
    *,
    is_subparser: bool,
) -> None:
    """Attach shared CLI options with independent Action objects so pre- and post-subcommand flags both work."""
    sup = argparse.SUPPRESS
    raw_env_backend = (os.environ.get("VULDETECT_BACKEND") or "colab").strip().lower()
    default_backend = raw_env_backend if raw_env_backend in ("colab", "local") else "colab"
    default_colab_session = (os.environ.get("VULDETECT_COLAB_SESSION") or "").strip() or None
    default_colab_config = (os.environ.get("VULDETECT_COLAB_CONFIG") or "").strip() or None

    target.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=sup if is_subparser else 0.5,
        help="Classification probability threshold (default: 0.5)",
    )
    target.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=sup if is_subparser else 5,
        help="Number of top suspicious lines to report (default: 5)",
    )
    target.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=sup if is_subparser else False,
        help="Emit machine-readable JSON output",
    )
    target.add_argument(
        "--fail-on-vuln",
        action="store_true",
        default=sup if is_subparser else False,
        help="Exit with status code 1 if any vulnerable function/snippet is detected",
    )
    target.add_argument(
        "--backend",
        choices=("colab", "local"),
        default=sup if is_subparser else default_backend,
        help="Inference backend: 'colab' (default, zero local PyTorch) or 'local' (env: VULDETECT_BACKEND)",
    )
    target.add_argument(
        "--colab-session",
        default=sup if is_subparser else default_colab_session,
        help="Google Colab session name for remote GPU inference (env: VULDETECT_COLAB_SESSION)",
    )
    target.add_argument(
        "--colab-config",
        default=sup if is_subparser else default_colab_config,
        help="Path to colab CLI config JSON (env: VULDETECT_COLAB_CONFIG)",
    )
    target.add_argument(
        "--device",
        default=sup if is_subparser else "cpu",
        help="Torch inference device when --backend local (default: cpu)",
    )
    target.add_argument(
        "--checkpoint",
        default=sup if is_subparser else "checkpoints/best_detector",
        help="Detector checkpoint directory (default: checkpoints/best_detector)",
    )
    target.add_argument(
        "--no-color",
        action="store_true",
        default=sup if is_subparser else False,
        help="Disable ANSI color sequences",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vuldetect",
        description="VulDetect: Deep Learning C/C++ Vulnerability Scanner & Line-Level Attribution CLI",
    )
    _add_common_arguments(parser, is_subparser=False)

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. scan
    p_scan = subparsers.add_parser(
        "scan",
        help="Extract and scan all C/C++ functions in one or more source files",
    )
    _add_common_arguments(p_scan, is_subparser=True)
    p_scan.add_argument("files", nargs="+", help="Path(s) to C/C++ source files (or '-' for stdin)")

    # 2. snippet
    p_snip = subparsers.add_parser(
        "snippet",
        help="Detect vulnerability on a single C/C++ function snippet (--code or stdin)",
    )
    _add_common_arguments(p_snip, is_subparser=True)
    p_snip.add_argument("-c", "--code", default=None, help="Inline C/C++ function source code")
    p_snip.add_argument("-f", "--file", default=None, help="Optional file containing a single snippet")

    # 3. diff
    p_diff = subparsers.add_parser(
        "diff",
        help="Scan modified/added/removed C/C++ functions in a unified diff patch",
    )
    _add_common_arguments(p_diff, is_subparser=True)
    p_diff.add_argument(
        "patch",
        nargs="?",
        default="-",
        help="Path to unified diff patch file, or '-' to read from stdin (default: '-')",
    )
    p_diff.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root to reconstruct full pre/post functions from disk",
    )

    # 4. demo
    p_demo = subparsers.add_parser(
        "demo",
        help="List or run curated benchmark & CVE patch cases from web_demo_cases.json",
    )
    _add_common_arguments(p_demo, is_subparser=True)
    p_demo.add_argument("case_id", nargs="?", default=None, help="Case ID (or 1-based index) to run")
    p_demo.add_argument("--list", action="store_true", help="List available demo cases")
    p_demo.add_argument("--category", default=None, help="Filter demo cases by category")
    p_demo.add_argument(
        "--cases-file",
        default=None,
        help="Custom path to web_demo_cases.json",
    )

    return parser


def _cmd_scan(
    args: argparse.Namespace,
    detector: Any,
    styler: _Styler,
    out: TextIO,
    err: TextIO,
) -> int:
    backend = _effective_backend(args, detector)
    file_reports: list[dict[str, Any]] = []
    any_vulnerable = False

    for file_arg in args.files:
        if file_arg == "-":
            source = sys.stdin.read()
            filename = "<stdin>"
        else:
            p = Path(file_arg)
            if not p.is_file():
                msg = f"Error: file not found: {file_arg}"
                if args.json_output:
                    out.write(json.dumps({"error": msg, "file": file_arg}, ensure_ascii=False) + "\n")
                else:
                    err.write(msg + "\n")
                return 2
            source = p.read_text(encoding="utf-8", errors="replace")
            filename = p.name

        fn_results = scan_source(detector, source, threshold=args.threshold, top_k=args.top_k)
        num_vuln = sum(1 for r in fn_results if int(r["label"]) == 1)
        max_prob = max((float(r["prob_vul"]) for r in fn_results), default=0.0)
        if num_vuln > 0:
            any_vulnerable = True
        sources = _collect_sources(fn_results, backend)
        inf_source = ",".join(sources) if sources else ("local" if backend == "local" else backend)

        file_reports.append(
            {
                "file": file_arg,
                "filename": filename,
                "backend": backend,
                "inference_source": inf_source,
                "inference_sources": sources,
                "num_functions": len(fn_results),
                "threshold": args.threshold,
                "functions": fn_results,
                "summary": {
                    "num_functions": len(fn_results),
                    "num_vulnerable": num_vuln,
                    "max_prob": round(max_prob, 6),
                    "threshold": args.threshold,
                },
            }
        )

    if args.json_output:
        all_sources: list[str] = []
        for rep in file_reports:
            for src in rep["inference_sources"]:
                if src not in all_sources:
                    all_sources.append(src)
        payload: dict[str, Any] = (
            file_reports[0]
            if len(file_reports) == 1
            else {
                "backend": backend,
                "inference_source": ",".join(all_sources) if all_sources else ("local" if backend == "local" else backend),
                "inference_sources": all_sources,
                "files": file_reports,
                "summary": {
                    "num_files": len(file_reports),
                    "num_functions": sum(r["num_functions"] for r in file_reports),
                    "num_vulnerable": sum(r["summary"]["num_vulnerable"] for r in file_reports),
                    "max_prob": max((r["summary"]["max_prob"] for r in file_reports), default=0.0),
                    "threshold": args.threshold,
                },
            }
        )
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        for rep in file_reports:
            out.write(
                f"{styler.bold('File:')} {styler.cyan(rep['file'])} "
                f"({rep['num_functions']} functions, threshold={args.threshold:.2f}, "
                f"backend={rep['backend']}, source={rep['inference_source']})\n"
            )
            if not rep["functions"]:
                out.write("  No C/C++ function definitions extracted.\n")
                continue

            rows = [
                [
                    fn["name"],
                    f"L{fn['start_line']}-L{fn['end_line']}",
                    styler.prob(float(fn["prob_vul"]), args.threshold),
                    styler.verdict(fn["verdict"]),
                ]
                for fn in rep["functions"]
            ]
            out.write(
                _render_table(
                    ["Function", "Lines", "Prob(Vul)", "Verdict"],
                    rows,
                    styler,
                    ["left", "right", "right", "left"],
                )
                + "\n"
            )

            for fn in rep["functions"]:
                top_lines = fn.get("top_suspicious_lines", [])
                if not top_lines:
                    continue
                if fn["label"] == 1 or len(rep["functions"]) == 1:
                    out.write(
                        f"  {styler.bold(fn['name'])} Top-{len(top_lines)} suspicious lines "
                        f"(prob={fn['prob_vul']:.4f}):\n"
                    )
                    for tl in top_lines:
                        f_ln = tl.get("file_line_no", tl["line_no"])
                        snippet_txt = tl["code"].strip()
                        if len(snippet_txt) > 84:
                            snippet_txt = snippet_txt[:81] + "..."
                        out.write(
                            f"    #{tl['rank']} L{f_ln:<4d} [attn={tl['score']:.4f}] {snippet_txt}\n"
                        )

            s = rep["summary"]
            out.write(
                f"Summary: {s['num_vulnerable']}/{s['num_functions']} vulnerable "
                f"(max_prob={s['max_prob']:.4f})\n"
            )
            notice = next((fn.get("preview_notice") for fn in rep["functions"] if fn.get("preview_notice")), None)
            if notice:
                out.write(f"{styler.dim('Note: ' + str(notice))}\n")

    return 1 if (args.fail_on_vuln and any_vulnerable) else 0


def _cmd_snippet(
    args: argparse.Namespace,
    detector: Any,
    styler: _Styler,
    out: TextIO,
    err: TextIO,
) -> int:
    if args.code is not None:
        code = args.code
    elif args.file is not None:
        p = Path(args.file)
        if not p.is_file():
            err.write(f"Error: file not found: {args.file}\n")
            return 2
        code = p.read_text(encoding="utf-8", errors="replace")
    else:
        if hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
            err.write("Error: provide --code '...' or pipe C/C++ code via stdin.\n")
            return 2
        code = sys.stdin.read()

    if not code or not code.strip():
        err.write("Error: snippet code is empty.\n")
        return 2

    backend = _effective_backend(args, detector)
    pred = detector.predict(code, threshold=args.threshold, top_k=args.top_k)
    verdict = pred.get("label_text") or ("vulnerable" if pred["label"] == 1 else "benign")
    source = _source_from_pred(pred, backend)
    result = {**pred, "verdict": verdict, "backend": backend, "inference_source": source}

    if args.json_output:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        out.write(
            _format_backend_line(
                backend,
                source,
                styler,
                colab_session=result.get("colab_session"),
                colab_gpu_name=result.get("colab_gpu_name"),
            )
            + "\n"
        )
        summary_rows = [
            [
                str(result["num_lines"]),
                str(result.get("full_token_len", "-")),
                "yes" if result.get("truncated") else "no",
                styler.prob(float(result["prob_vul"]), args.threshold),
                f"{args.threshold:.2f}",
                styler.verdict(verdict),
            ]
        ]
        out.write(
            _render_table(
                ["Lines", "Tokens", "Truncated", "Prob(Vul)", "Threshold", "Verdict"],
                summary_rows,
                styler,
                ["right", "right", "left", "right", "right", "left"],
            )
            + "\n"
        )
        top_lines = result.get("top_suspicious_lines", [])
        if top_lines:
            out.write(f"{styler.bold('Top Suspicious Lines:')}\n")
            for tl in top_lines:
                out.write(
                    f"  #{tl['rank']} L{tl['line_no']:<4d} [attn={tl['score']:.4f}] {tl['code'].strip()}\n"
                )
        if result.get("preview_notice"):
            out.write(f"{styler.dim('Note: ' + str(result['preview_notice']))}\n")

    return 1 if (args.fail_on_vuln and int(result["label"]) == 1) else 0


def _cmd_diff(
    args: argparse.Namespace,
    detector: Any,
    styler: _Styler,
    out: TextIO,
    err: TextIO,
) -> int:
    if args.patch == "-":
        diff_text = sys.stdin.read()
    else:
        p = Path(args.patch)
        if not p.is_file():
            err.write(f"Error: patch file not found: {args.patch}\n")
            return 2
        diff_text = p.read_text(encoding="utf-8", errors="replace")

    patches = parse_unified_diff(diff_text)
    files = [
        (fp.new_path if fp.new_path != "/dev/null" else fp.old_path)
        for fp in patches
    ]
    fn_results = scan_diff(
        detector,
        diff_text,
        threshold=args.threshold,
        top_k=args.top_k,
        repo_root=args.repo_root,
    )

    num_vuln_after = sum(
        1 for r in fn_results if r["after"] is not None and int(r["after"]["label"]) == 1
    )
    num_vuln_before = sum(
        1 for r in fn_results if r["before"] is not None and int(r["before"]["label"]) == 1
    )
    num_fixed = sum(
        1
        for r in fn_results
        if r["before"] is not None
        and r["after"] is not None
        and int(r["before"]["label"]) == 1
        and int(r["after"]["label"]) == 0
    )
    num_introduced = sum(
        1
        for r in fn_results
        if r["after"] is not None
        and int(r["after"]["label"]) == 1
        and (r["before"] is None or int(r["before"]["label"]) == 0)
    )
    max_prob_after = max(
        (float(r["after"]["prob_vul"]) for r in fn_results if r["after"] is not None),
        default=0.0,
    )

    backend = _effective_backend(args, detector)
    diff_preds = [
        p
        for r in fn_results
        for p in (r.get("before"), r.get("after"))
        if p is not None
    ]
    diff_sources = _collect_sources(diff_preds, backend)
    diff_source_str = ",".join(diff_sources) if diff_sources else ("local" if backend == "local" else backend)

    summary = {
        "num_files": len(files),
        "num_functions": len(fn_results),
        "num_vulnerable_before": num_vuln_before,
        "num_vulnerable_after": num_vuln_after,
        "num_fixed": num_fixed,
        "num_introduced": num_introduced,
        "max_prob_after": round(max_prob_after, 6),
        "threshold": args.threshold,
    }

    if args.json_output:
        payload = {
            "backend": backend,
            "inference_source": diff_source_str,
            "inference_sources": diff_sources,
            "files": files,
            "num_functions": len(fn_results),
            "functions": fn_results,
            "summary": summary,
        }
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        if not fn_results:
            out.write("No changed C/C++ functions found in diff.\n")
        else:
            out.write(
                f"{styler.bold('Diff Scan')} (threshold={args.threshold:.2f}, "
                f"backend={backend}, source={diff_source_str})\n"
            )
            rows: list[list[str]] = []
            for r in fn_results:
                b_txt = (
                    styler.prob(float(r["before"]["prob_vul"]), args.threshold)
                    if r["before"] is not None
                    else styler.dim("-")
                )
                a_txt = (
                    styler.prob(float(r["after"]["prob_vul"]), args.threshold)
                    if r["after"] is not None
                    else styler.dim("-")
                )
                delta_v = float(r["delta"])
                delta_str = f"{delta_v:+.4f}"
                if delta_v > 0.05:
                    delta_col = styler.red(delta_str)
                elif delta_v < -0.05:
                    delta_col = styler.green(delta_str)
                else:
                    delta_col = delta_str

                after_verdict = (
                    styler.verdict(r["after"]["verdict"])
                    if r["after"] is not None
                    else styler.dim("REMOVED")
                )
                rows.append(
                    [
                        r["file"],
                        r["name"],
                        r["status"],
                        b_txt,
                        a_txt,
                        delta_col,
                        after_verdict,
                    ]
                )
            out.write(
                _render_table(
                    ["File", "Function", "Status", "Before", "After", "Delta", "Post Verdict"],
                    rows,
                    styler,
                    ["left", "left", "left", "right", "right", "right", "left"],
                )
                + "\n"
            )
            for r in fn_results:
                if r["after"] is not None and int(r["after"]["label"]) == 1:
                    top_lines = r["after"].get("top_suspicious_lines", [])[: args.top_k]
                    if top_lines:
                        out.write(
                            f"  {styler.bold(r['file'] + ':' + r['name'])} post-patch suspicious lines:\n"
                        )
                        for tl in top_lines:
                            f_ln = tl.get("file_line_no", tl["line_no"])
                            out.write(
                                f"    #{tl['rank']} L{f_ln:<4d} [attn={tl['score']:.4f}] {tl['code'].strip()}\n"
                            )
            out.write(
                f"Diff Summary: {len(fn_results)} changed functions across {len(files)} file(s) | "
                f"post-patch vulnerable={num_vuln_after}, fixed={num_fixed}, introduced={num_introduced}\n"
            )
            notice = next((p.get("preview_notice") for p in diff_preds if p.get("preview_notice")), None)
            if notice:
                out.write(f"{styler.dim('Note: ' + str(notice))}\n")

    return 1 if (args.fail_on_vuln and num_vuln_after > 0) else 0


def _cmd_demo(
    args: argparse.Namespace,
    detector_factory: Any,
    styler: _Styler,
    out: TextIO,
    err: TextIO,
) -> int:
    cases_path = Path(args.cases_file) if args.cases_file else _default_demo_cases_path()
    if not cases_path.is_file():
        err.write(f"Error: demo cases file not found at {cases_path}\n")
        return 2

    data = json.loads(cases_path.read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = data.get("cases", [])

    # List mode (no PyTorch load required!)
    if args.list or args.case_id is None:
        filtered = [
            c for c in all_cases if (args.category is None or c.get("category") == args.category)
        ]
        if args.json_output:
            summary_items = [
                {
                    "case_id": c["case_id"],
                    "title": c["title"],
                    "category": c["category"],
                    "project": c.get("project"),
                    "cve_id": c.get("cve_id"),
                    "cwe_id": c.get("cwe_id"),
                    "pair_group": c.get("pair_group"),
                    "ground_truth": c["ground_truth"],
                    "prob_vul": c["prob_vul"],
                    "num_lines": c["num_lines"],
                }
                for c in filtered
            ]
            out.write(
                json.dumps(
                    {
                        "num_cases": len(summary_items),
                        "categories_summary": data.get("categories_summary", {}),
                        "cases": summary_items,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
        else:
            rows = [
                [
                    c["case_id"],
                    c["category"],
                    "VULN" if c["ground_truth"] == 1 else "SAFE",
                    styler.prob(float(c["prob_vul"]), args.threshold),
                    c.get("cwe_id") or c.get("cve_id") or "-",
                    _truncate_display(c["title"], 48),
                ]
                for c in filtered
            ]
            out.write(
                _render_table(
                    ["Case ID", "Category", "GT", "Stored Prob", "CWE/CVE", "Title"],
                    rows,
                    styler,
                    ["left", "left", "left", "right", "left", "left"],
                )
                + "\n"
            )
            out.write(f"Total demo cases: {len(filtered)}\n")
        return 0

    # Single case execution mode
    target: dict[str, Any] | None = None
    for c in all_cases:
        if c["case_id"] == args.case_id:
            target = c
            break
    if target is None and args.case_id.isdigit():
        idx = int(args.case_id) - 1
        if 0 <= idx < len(all_cases):
            target = all_cases[idx]

    if target is None:
        err.write(f"Error: unknown demo case '{args.case_id}'. Use `vuldetect demo --list`.\n")
        return 2

    detector = detector_factory()
    backend = _effective_backend(args, detector)
    pred = detector.predict(target["code"], threshold=args.threshold, top_k=args.top_k)
    verdict = pred.get("label_text") or ("vulnerable" if pred["label"] == 1 else "benign")
    source = _source_from_pred(pred, backend)
    pred_with_verdict = {**pred, "verdict": verdict, "inference_source": source}

    if args.json_output:
        payload = {
            "case_id": target["case_id"],
            "title": target["title"],
            "category": target["category"],
            "project": target.get("project"),
            "cwe_id": target.get("cwe_id"),
            "cve_id": target.get("cve_id"),
            "pair_group": target.get("pair_group"),
            "ground_truth": target["ground_truth"],
            "stored_prob_vul": target["prob_vul"],
            "verdict": verdict,
            "backend": backend,
            "inference_source": source,
            "prediction": pred_with_verdict,
            "explanation_zh": target.get("explanation_zh"),
        }
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    else:
        gt_str = "vulnerable" if target["ground_truth"] == 1 else "benign"
        out.write(f"{styler.bold('Demo Case:')} {styler.cyan(target['case_id'])} — {target['title']}\n")
        out.write(
            f"Category: {target['category']} | Project: {target.get('project') or '-'} | "
            f"CWE: {target.get('cwe_id') or '-'} | Ground Truth: {gt_str}\n"
        )
        out.write(
            _format_backend_line(
                backend,
                source,
                styler,
                colab_session=pred.get("colab_session"),
                colab_gpu_name=pred.get("colab_gpu_name"),
            )
            + "\n"
        )
        rows = [
            [
                target["case_id"],
                f"1-{pred['num_lines']}",
                f"{target['prob_vul']:.4f}",
                styler.prob(float(pred["prob_vul"]), args.threshold),
                styler.verdict(verdict),
            ]
        ]
        out.write(
            _render_table(
                ["Case", "Lines", "Stored Prob", "Live Prob", "Verdict"],
                rows,
                styler,
                ["left", "right", "right", "right", "left"],
            )
            + "\n"
        )
        for tl in pred.get("top_suspicious_lines", []):
            out.write(
                f"  #{tl['rank']} L{tl['line_no']:<4d} [attn={tl['score']:.4f}] {tl['code'].strip()}\n"
            )
        if target.get("explanation_zh"):
            out.write(f"{styler.bold('Explanation:')} {target['explanation_zh']}\n")

    return 1 if (args.fail_on_vuln and int(pred["label"]) == 1) else 0


def main(
    argv: Sequence[str] | None = None,
    *,
    detector: Any = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entrypoint returning POSIX exit code (0=ok, 1=vuln with --fail-on-vuln, 2=usage/io error)."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    styler = _Styler(enabled=_should_use_color(out, no_color_flag=bool(args.no_color)))

    def _get_detector() -> Any:
        if detector is not None:
            return detector
        cases_override = getattr(args, "cases_file", None)
        return _load_real_detector(
            args.checkpoint,
            args.device,
            args.top_k,
            backend=args.backend,
            colab_session=args.colab_session,
            colab_config=args.colab_config,
            demo_cases_path=cases_override,
        )

    if args.command == "demo":
        return _cmd_demo(args, _get_detector, styler, out, err)
    if args.command == "scan":
        return _cmd_scan(args, _get_detector(), styler, out, err)
    if args.command == "snippet":
        return _cmd_snippet(args, _get_detector(), styler, out, err)
    if args.command == "diff":
        return _cmd_diff(args, _get_detector(), styler, out, err)

    err.write(f"Unknown command: {args.command}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
