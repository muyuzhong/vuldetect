"""In-process and subprocess tests for ``vuldetect.cli`` (Colab-default, zero local PyTorch)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from vuldetect import cli


REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_cli_scan_table_color_no_color_json_and_exit_codes(
    fake_detector,
    fixtures_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_c = fixtures_dir / "sample_multi_vuln.c"

    # 1. TTY with color enabled
    monkeypatch.delenv("NO_COLOR", raising=False)
    tty_out = _FakeTTYBuffer()
    rc = cli.main(["scan", str(sample_c)], detector=fake_detector, stdout=tty_out)
    assert rc == 0
    colored_text = tty_out.getvalue()
    assert "\x1b[" in colored_text
    assert "vuln_copy_header" in colored_text
    assert "safe_sum_clamped" in colored_text

    # 2. NO_COLOR suppresses all ANSI sequences even on TTY
    monkeypatch.setenv("NO_COLOR", "1")
    plain_tty = _FakeTTYBuffer()
    rc = cli.main(["scan", str(sample_c)], detector=fake_detector, stdout=plain_tty)
    assert rc == 0
    assert "\x1b[" not in plain_tty.getvalue()

    # 3. --json + --fail-on-vuln returns exit code 1 when vulnerable function found
    json_out = io.StringIO()
    rc_fail = cli.main(
        ["scan", str(sample_c), "--json", "--fail-on-vuln"],
        detector=fake_detector,
        stdout=json_out,
    )
    assert rc_fail == 1
    payload = json.loads(json_out.getvalue())
    assert payload["num_functions"] == 3
    assert payload["summary"]["num_vulnerable"] >= 1
    assert all("file_line_no" in fn["top_suspicious_lines"][0] for fn in payload["functions"])

    # 4. High threshold -> 0 vulnerable -> --fail-on-vuln exits 0
    high_thr_out = io.StringIO()
    rc_pass = cli.main(
        ["scan", str(sample_c), "--threshold", "0.99", "--fail-on-vuln"],
        detector=fake_detector,
        stdout=high_thr_out,
    )
    assert rc_pass == 0


def test_cli_snippet_code_arg_and_stdin(
    fake_detector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_vuln = io.StringIO()
    rc_vuln = cli.main(
        [
            "snippet",
            "--code",
            "void bad(char *s) { char b[8]; strcpy(b, s); }",
            "--json",
            "--fail-on-vuln",
        ],
        detector=fake_detector,
        stdout=out_vuln,
    )
    assert rc_vuln == 1
    res_vuln = json.loads(out_vuln.getvalue())
    assert res_vuln["verdict"] == "vulnerable"
    assert res_vuln["label"] == 1

    # Stdin benign snippet
    monkeypatch.setattr(sys, "stdin", io.StringIO("int add(int a, int b) { return a + b; }\n"))
    out_safe = io.StringIO()
    rc_safe = cli.main(
        ["snippet", "--fail-on-vuln"],
        detector=fake_detector,
        stdout=out_safe,
    )
    assert rc_safe == 0
    assert "BENIGN" in out_safe.getvalue()


def test_cli_diff_file_and_stdin(
    fake_detector,
    fixtures_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_path = fixtures_dir / "sample_patch.diff"

    # Diff file has added vulnerable function vuln_log_tag -> --fail-on-vuln returns 1
    out_json = io.StringIO()
    rc = cli.main(
        ["diff", str(patch_path), "--json", "--fail-on-vuln"],
        detector=fake_detector,
        stdout=out_json,
    )
    assert rc == 1
    diff_payload = json.loads(out_json.getvalue())
    assert "src/net_packet.c" in diff_payload["files"]
    assert diff_payload["summary"]["num_fixed"] >= 1
    assert diff_payload["summary"]["num_introduced"] >= 1

    # Fix-only patch via stdin '-' -> 0 vulnerable after patch -> --fail-on-vuln returns 0
    fix_only_patch = """diff --git a/a.c b/a.c
--- a/a.c
+++ b/a.c
@@ -1,5 +1,5 @@
 void greet(const char *msg) {
     char buf[32];
-    strcpy(buf, msg);
+    snprintf(buf, sizeof(buf), "%s", msg);
 }
"""
    monkeypatch.setattr(sys, "stdin", io.StringIO(fix_only_patch))
    out_table = io.StringIO()
    rc_clean = cli.main(["diff", "-", "--fail-on-vuln"], detector=fake_detector, stdout=out_table)
    assert rc_clean == 0
    assert "greet" in out_table.getvalue()


def test_cli_demo_list_and_single_case_with_default_colab_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default ``--backend colab`` serves demo cases from 20-case UniXcoder cache with zero torch."""
    monkeypatch.delenv("VULDETECT_BACKEND", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_SESSION", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_CONFIG", raising=False)

    list_out = io.StringIO()
    rc_list = cli.main(["demo", "--list", "--json"], stdout=list_out)
    assert rc_list == 0
    list_data = json.loads(list_out.getvalue())
    assert list_data["num_cases"] == 20

    case_out = io.StringIO()
    rc_case = cli.main(
        ["demo", "devign_tp_ffmpeg_mxf_index", "--json", "--fail-on-vuln"],
        stdout=case_out,
    )
    assert rc_case == 1
    case_data = json.loads(case_out.getvalue())
    assert case_data["case_id"] == "devign_tp_ffmpeg_mxf_index"
    assert case_data["backend"] == "colab"
    assert case_data["inference_source"] == "demo_cache"
    assert case_data["prediction"]["inference_source"] == "demo_cache"
    assert case_data["prediction"]["prob_vul"] == pytest.approx(case_data["stored_prob_vul"], abs=1e-4)
    assert case_data["verdict"] == "vulnerable"

    # Human-readable demo output displays backend & source metadata cleanly
    table_out = io.StringIO()
    rc_table = cli.main(["--no-color", "demo", "devign_tn_qemu_ppc_fadd"], stdout=table_out)
    assert rc_table == 0
    table_text = table_out.getvalue()
    assert "Backend: colab" in table_text
    assert "Source: demo_cache" in table_text
    assert "BENIGN" in table_text

    if os.environ.get("VULDETECT_RUN_LOCAL_MODEL") != "1":
        assert "torch" not in sys.modules


def test_cli_default_colab_heuristic_preview_on_snippet_scan_and_diff(
    fixtures_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Arbitrary code outside demo cache falls back to Layer C heuristic preview without loading torch."""
    monkeypatch.delenv("VULDETECT_BACKEND", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_SESSION", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_CONFIG", raising=False)

    # 1. Vulnerable snippet -> heuristic_preview
    out_vuln = io.StringIO()
    rc_vuln = cli.main(
        [
            "snippet",
            "--code",
            "void bad_copy(const char *s) {\n    char buf[16];\n    strcpy(buf, s);\n}\n",
            "--json",
            "--fail-on-vuln",
        ],
        stdout=out_vuln,
    )
    assert rc_vuln == 1
    vuln_data = json.loads(out_vuln.getvalue())
    assert vuln_data["backend"] == "colab"
    assert vuln_data["inference_source"] == "heuristic_preview"
    assert vuln_data["verdict"] == "vulnerable"
    assert vuln_data["preview_notice"]

    # 2. Safe snippet human-readable table includes Backend/Source & preview notice
    out_safe_txt = io.StringIO()
    rc_safe = cli.main(
        ["--no-color", "snippet", "--code", "int safe_mul(int a, int b) { return a * b; }", "--fail-on-vuln"],
        stdout=out_safe_txt,
    )
    assert rc_safe == 0
    safe_txt = out_safe_txt.getvalue()
    assert "Backend: colab" in safe_txt
    assert "Source: heuristic_preview" in safe_txt
    assert "BENIGN" in safe_txt

    # 3. File scan via default colab backend
    out_scan = io.StringIO()
    rc_scan = cli.main(
        ["scan", str(fixtures_dir / "sample_multi_vuln.c"), "--json"],
        stdout=out_scan,
    )
    assert rc_scan == 0
    scan_data = json.loads(out_scan.getvalue())
    assert scan_data["backend"] == "colab"
    assert scan_data["inference_source"] == "heuristic_preview"
    assert scan_data["num_functions"] == 3
    assert scan_data["summary"]["num_vulnerable"] >= 1

    # 4. Diff scan via default colab backend
    out_diff = io.StringIO()
    rc_diff = cli.main(
        ["diff", str(fixtures_dir / "sample_patch.diff"), "--json"],
        stdout=out_diff,
    )
    assert rc_diff == 0
    diff_data = json.loads(out_diff.getvalue())
    assert diff_data["backend"] == "colab"
    assert diff_data["inference_source"] == "heuristic_preview"
    assert diff_data["summary"]["num_fixed"] >= 1

    if os.environ.get("VULDETECT_RUN_LOCAL_MODEL") != "1":
        assert "torch" not in sys.modules


def test_cli_colab_flags_forwarding_and_explicit_local_opt_in_mocked(
    fake_detector,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --backend/--colab-session/--colab-config parsing and mocked --backend local dispatch."""
    captured_colab: dict[str, object] = {}

    def _fake_create_colab_detector(**kwargs):
        captured_colab.update(kwargs)
        return fake_detector

    import vuldetect.web.colab_bridge as colab_bridge

    monkeypatch.setattr(colab_bridge, "create_colab_detector", _fake_create_colab_detector)
    monkeypatch.delenv("VULDETECT_BACKEND", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_SESSION", raising=False)
    monkeypatch.delenv("VULDETECT_COLAB_CONFIG", raising=False)

    # Pre-subcommand flags must not be overwritten by subparser defaults
    out_colab = io.StringIO()
    rc = cli.main(
        [
            "--backend",
            "colab",
            "--colab-session",
            "gpu-demo-session",
            "--colab-config",
            "/tmp/colab-test.json",
            "--top-k",
            "3",
            "snippet",
            "--code",
            "int ok(int x) { return x; }",
            "--json",
        ],
        stdout=out_colab,
    )
    assert rc == 0
    assert captured_colab["session_name"] == "gpu-demo-session"
    assert captured_colab["config_path"] == "/tmp/colab-test.json"
    assert captured_colab["top_k_lines"] == 3

    # Explicit --backend local dispatches to vuldetect.inference.load_detector (mocked, zero torch)
    captured_local: dict[str, object] = {}
    fake_inf_mod = types.ModuleType("vuldetect.inference")

    def _mock_load_detector(checkpoint_dir, device, top_k_lines):
        captured_local["checkpoint_dir"] = checkpoint_dir
        captured_local["device"] = device
        captured_local["top_k_lines"] = top_k_lines
        return fake_detector

    fake_inf_mod.load_detector = _mock_load_detector  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vuldetect.inference", fake_inf_mod)

    out_local = io.StringIO()
    rc_local = cli.main(
        [
            "snippet",
            "--backend",
            "local",
            "--device",
            "cpu",
            "--checkpoint",
            "checkpoints/custom",
            "--code",
            "int ok(int x) { return x; }",
            "--json",
        ],
        stdout=out_local,
    )
    assert rc_local == 0
    assert captured_local == {
        "checkpoint_dir": "checkpoints/custom",
        "device": "cpu",
        "top_k_lines": 5,
    }
    local_data = json.loads(out_local.getvalue())
    assert local_data["backend"] == "local"
    assert local_data["inference_source"] == "local"


def test_cli_subprocess_entrypoints_module_and_script_path() -> None:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NO_COLOR": "1",
        "VULDETECT_BACKEND": "colab",
        "VULDETECT_COLAB_SESSION": "",
    }

    # 1. Direct script path ``python src/vuldetect/cli.py demo --list`` (tests sys.path bootstrap)
    proc_script = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src" / "vuldetect" / "cli.py"), "demo", "--list"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Total demo cases: 20" in proc_script.stdout
    assert "\x1b[" not in proc_script.stdout

    # 2. Module invocation ``python -m vuldetect.cli demo <CASE_ID> --json`` (demo_cache, zero torch)
    env_mod = {**env, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc_demo = subprocess.run(
        [
            sys.executable,
            "-m",
            "vuldetect.cli",
            "demo",
            "devign_tp_ffmpeg_mxf_index",
            "--json",
        ],
        cwd=REPO_ROOT,
        env=env_mod,
        capture_output=True,
        text=True,
        check=True,
    )
    demo_data = json.loads(proc_demo.stdout)
    assert demo_data["backend"] == "colab"
    assert demo_data["inference_source"] == "demo_cache"
    assert demo_data["verdict"] == "vulnerable"

    # 3. Module invocation ``python -m vuldetect.cli snippet ...`` (heuristic_preview, zero torch)
    proc_mod = subprocess.run(
        [
            sys.executable,
            "-m",
            "vuldetect.cli",
            "snippet",
            "--code",
            "int safe_add(int a, int b) { return a + b; }",
            "--json",
        ],
        cwd=REPO_ROOT,
        env=env_mod,
        capture_output=True,
        text=True,
        check=True,
    )
    mod_data = json.loads(proc_mod.stdout)
    assert 0.0 <= mod_data["prob_vul"] <= 1.0
    assert mod_data["backend"] == "colab"
    assert mod_data["inference_source"] == "heuristic_preview"
    assert mod_data["verdict"] == "benign"

    # 4. Strict zero-torch verification in a clean Python process
    check_zero_torch = (
        "import io, sys; "
        "from vuldetect import cli; "
        "buf = io.StringIO(); "
        "rc = cli.main(['snippet', '--code', 'int f(int x) { return x; }', '--json'], stdout=buf); "
        "assert rc == 0; "
        "assert 'torch' not in sys.modules, 'torch must NOT be imported by default colab CLI!'"
    )
    subprocess.run(
        [sys.executable, "-c", check_zero_torch],
        cwd=REPO_ROOT,
        env=env_mod,
        capture_output=True,
        text=True,
        check=True,
    )


def test_cli_global_flags_before_subcommand_and_cjk_table_alignment(fake_detector) -> None:
    """Regression test (#4): flags placed BEFORE subcommand must not be overwritten by subparser defaults."""
    out_pre = io.StringIO()
    rc = cli.main(
        [
            "--threshold",
            "0.30",
            "--top-k",
            "2",
            "--json",
            "--fail-on-vuln",
            "snippet",
            "--code",
            "void f(char *p) { free(p); free(p); }",
        ],
        detector=fake_detector,
        stdout=out_pre,
    )
    assert rc == 1
    parsed = json.loads(out_pre.getvalue())
    assert parsed["threshold"] == 0.30
    assert len(parsed["top_suspicious_lines"]) <= 2

    # Verify demo --list table has uniform East-Asian-width column borders on every table line
    demo_table_out = io.StringIO()
    rc_demo = cli.main(["--no-color", "demo", "--list"], stdout=demo_table_out)
    assert rc_demo == 0
    table_lines = [
        ln for ln in demo_table_out.getvalue().splitlines() if ln.startswith(("+--", "| "))
    ]
    assert len(table_lines) >= 23
    widths = {cli._visible_len(ln) for ln in table_lines}
    assert len(widths) == 1
