"""Unit tests for ``vuldetect.web.diff_scanner`` (extractor, unified diff parser, scanners)."""

from __future__ import annotations

from pathlib import Path
import sys

from vuldetect.web.diff_scanner import (
    FilePatch,
    FunctionSpan,
    changed_functions,
    extract_functions,
    parse_unified_diff,
    scan_diff,
    scan_source,
)


def test_no_top_level_torch_import_on_fresh_import() -> None:
    """diff_scanner must be pure-Python stdlib without importing torch at module top."""
    code = (
        "import sys; "
        "import vuldetect.web.diff_scanner as ds; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly by diff_scanner!'"
    )
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_extract_functions_skips_comments_strings_macros_and_non_functions(
    fixtures_dir: Path,
) -> None:
    source = (fixtures_dir / "sample_multi_vuln.c").read_text(encoding="utf-8")
    spans = extract_functions(source)
    names = [sp.name for sp in spans]
    assert names == ["vuln_copy_header", "safe_sum_clamped", "legacy_kr_copy"]

    source_lines = source.splitlines()
    for sp in spans:
        assert isinstance(sp, FunctionSpan)
        assert 1 <= sp.start_line <= sp.end_line <= len(source_lines)
        expected_code = "\n".join(source_lines[sp.start_line - 1 : sp.end_line])
        assert sp.code == expected_code
        assert sp.name.split("::")[-1] in sp.signature


def test_extract_functions_cpp_methods_templates_namespaces_extern_c(
    fixtures_dir: Path,
) -> None:
    source = (fixtures_dir / "sample_cpp_complex.cpp").read_text(encoding="utf-8")
    spans = extract_functions(source)
    names = [sp.name for sp in spans]
    assert names == [
        "c_bridge_version",
        "sec::audit::read_bounded",
        "sec::audit::FrameBuffer::FrameBuffer",
        "sec::audit::FrameBuffer::capacity",
        "sec::audit::FrameBuffer::operator==",
        "sec::audit::FrameBuffer::~FrameBuffer",
        "sec::audit::FrameBuffer::write_unchecked",
    ]


def test_extract_functions_rejects_control_flow_and_initializers() -> None:
    snippet = """
    #define BAD_BRACE {
    struct Config { int a; int b; };
    enum Mode { MODE_A = 1, MODE_B = 2 };
    static int table[] = { 10, 20, 30 };
    if (cond) { do_work(); }
    while (running) { tick(); }
    for (int i = 0; i < 10; i++) { step(i); }
    switch (x) { case 0: break; }

    DECLARE_COMPONENT(net_core)

    ogm_dshow_header(AVFormatContext *s, int idx)
    {
        if (!s) {
            return 0;
        }
        return idx + 1;
    }
    """
    spans = extract_functions(snippet)
    assert [s.name for s in spans] == ["ogm_dshow_header"]
    assert "DECLARE_COMPONENT" not in spans[0].signature
    assert "DECLARE_COMPONENT" not in spans[0].code


def test_extract_functions_handles_ifdef_branch_braces_and_guile_macro() -> None:
    snippet = '''
    SCM_DEFINE (scm_mkdir, "mkdir", 1, 1, 0,
                (SCM path, SCM mode),
                "Create directory @var{path}.")
    #define FUNC_NAME s_scm_mkdir
    {
    #ifdef FAST_PATH
        if (path) {
    #else
        while (path) {
    #endif
            do_mkdir(path, mode);
        }
        return SCM_UNSPECIFIED;
    }
    #undef FUNC_NAME
    '''
    spans = extract_functions(snippet)
    assert len(spans) == 1
    assert spans[0].name == "scm_mkdir"
    assert spans[0].code.rstrip().endswith("}")


def test_parse_unified_diff_and_changed_functions_multi_file(fixtures_dir: Path) -> None:
    diff_text = (fixtures_dir / "sample_patch.diff").read_text(encoding="utf-8")
    patches = parse_unified_diff(diff_text)
    assert len(patches) == 4
    assert all(isinstance(p, FilePatch) for p in patches)

    # First patch: modified file
    assert patches[0].old_path == "src/net_packet.c"
    assert patches[0].new_path == "src/net_packet.c"
    assert patches[0].before_source is not None
    assert patches[0].after_source is not None

    # Second patch: new file
    assert patches[1].old_path == "/dev/null"
    assert patches[1].new_path == "src/added_logger.c"
    assert patches[1].before_source is None
    assert patches[1].after_source is not None

    # Third patch: deleted file
    assert patches[2].old_path == "src/legacy_sink.c"
    assert patches[2].new_path == "/dev/null"
    assert patches[2].before_source is not None
    assert patches[2].after_source is None

    # changed_functions skips CHANGELOG.md and untouched sibling unchanged_helper()
    changes = changed_functions(diff_text)
    by_name = {c["name"]: c for c in changes}
    assert set(by_name.keys()) == {"handle_username", "vuln_log_tag", "legacy_unsafe_gets"}

    mod = by_name["handle_username"]
    assert mod["status"] == "modified"
    assert mod["file"] == "src/net_packet.c"
    assert mod["before_code"] is not None and "strcpy(" in mod["before_code"]
    assert mod["after_code"] is not None and "snprintf(" in mod["after_code"]
    assert len(mod["changed_lines_before"]) >= 1
    assert len(mod["changed_lines_after"]) >= 1

    added = by_name["vuln_log_tag"]
    assert added["status"] == "added"
    assert added["before_code"] is None
    assert added["after_code"] is not None and "strcpy(" in added["after_code"]

    removed = by_name["legacy_unsafe_gets"]
    assert removed["status"] == "removed"
    assert removed["before_code"] is not None and "gets(" in removed["before_code"]
    assert removed["after_code"] is None


def test_changed_functions_reconstructs_partial_hunk_and_repo_root(tmp_path: Path) -> None:
    # 1. Partial mid-function git diff -U3 hunk WITHOUT repo_root (uses @@ header context)
    partial_diff = """diff --git a/libavformat/mxfdec.c b/libavformat/mxfdec.c
index 1111111..2222222 100644
--- a/libavformat/mxfdec.c
+++ b/libavformat/mxfdec.c
@@ -42,5 +42,7 @@ static int mxf_read_index_entry_array(AVIOContext *pb, MXFIndexTableSegment *segment)
     for (i = 0; i < segment->nb_index_entries; i++) {
-        if (avio_feof(pb))
+        if (avio_feof(pb)) {
+            return AVERROR_INVALIDDATA;
+        }
         segment->temporal_offset_entries[i] = avio_r8(pb);
"""
    partial_changes = changed_functions(partial_diff)
    assert len(partial_changes) == 1
    assert partial_changes[0]["name"] == "mxf_read_index_entry_array"
    assert partial_changes[0]["status"] == "modified"
    assert partial_changes[0]["before_code"] is not None
    assert partial_changes[0]["after_code"] is not None
    assert "AVERROR_INVALIDDATA" in partial_changes[0]["after_code"]

    # 2. Full reconstruction using repo_root when hunks lack function braces
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    full_after_file = src_dir / "parser.c"
    after_lines = [
        "int parse_frame(const char *src, char *out, size_t cap)",
        "{",
        "    int status = 0;",
        "    int tag = 1;",
        "    int version = 2;",
        "    int flags = 0;",
        "    if (!src || !out) return -1;",
        "    snprintf(out, cap, \"%s\", src);",
        "    status = (int)tag + version + flags;",
        "    return status;",
        "}",
    ]
    full_after_file.write_text("\n".join(after_lines) + "\n", encoding="utf-8")

    mid_only_diff = """diff --git a/src/parser.c b/src/parser.c
--- a/src/parser.c
+++ b/src/parser.c
@@ -6,4 +6,5 @@
     int flags = 0;
-    strcpy(out, src);
+    if (!src || !out) return -1;
+    snprintf(out, cap, "%s", src);
     status = (int)tag + version + flags;
"""
    disk_changes = changed_functions(mid_only_diff, repo_root=tmp_path)
    assert len(disk_changes) == 1
    item = disk_changes[0]
    assert item["name"] == "parse_frame"
    assert item["status"] == "modified"
    assert item["before_code"].startswith("int parse_frame(")
    assert "strcpy(out, src);" in item["before_code"]
    assert "snprintf(out, cap," in item["after_code"]

    # 3. Multi-hunk diff where hunk 1 has truncated top-of-function '{' and hunk 2 is a second function
    multi_hunk_diff = """diff --git a/src/multi.c b/src/multi.c
--- a/src/multi.c
+++ b/src/multi.c
@@ -10,5 +10,6 @@
 int first_long_fn(char *dst, const char *src)
 {
-    strcpy(dst, src);
+    if (!src) return -1;
+    snprintf(dst, 64, "%s", src);
     int a = 1;
     int b = 2;
@@ -90,6 +91,6 @@
 int second_complete_fn(int x)
 {
-    return x - 1;
+    return x + 1;
 }
"""
    mh_changes = changed_functions(multi_hunk_diff)
    assert [c["name"] for c in mh_changes] == ["first_long_fn", "second_complete_fn"]
    assert all(c["status"] == "modified" for c in mh_changes)


def test_scan_source_and_scan_diff_map_file_line_numbers(
    fake_detector,
    fixtures_dir: Path,
) -> None:
    source = (fixtures_dir / "sample_multi_vuln.c").read_text(encoding="utf-8")
    source_lines = source.splitlines()

    fn_results = scan_source(fake_detector, source, threshold=0.5, top_k=3)
    assert len(fn_results) == 3

    by_name = {r["name"]: r for r in fn_results}
    vuln_fn = by_name["vuln_copy_header"]
    safe_fn = by_name["safe_sum_clamped"]

    assert vuln_fn["label"] == 1
    assert vuln_fn["verdict"] == "vulnerable"
    assert safe_fn["label"] == 0
    assert safe_fn["verdict"] == "benign"

    # Verify every file_line_no points to the exact corresponding line in source_lines
    for fn in fn_results:
        for ls in fn["line_scores"]:
            assert ls["file_line_no"] == fn["start_line"] + ls["line_no"] - 1
            assert source_lines[ls["file_line_no"] - 1] == ls["code"]
        for tl in fn["top_suspicious_lines"]:
            assert tl["file_line_no"] == fn["start_line"] + tl["line_no"] - 1
            assert source_lines[tl["file_line_no"] - 1] == tl["code"]

    # Verify scan_diff before/after delta sign on sample_patch.diff
    diff_text = (fixtures_dir / "sample_patch.diff").read_text(encoding="utf-8")
    diff_results = scan_diff(fake_detector, diff_text, threshold=0.5, top_k=3)
    diff_by_name = {r["name"]: r for r in diff_results}

    patched = diff_by_name["handle_username"]
    assert patched["status"] == "modified"
    assert patched["before"] is not None and patched["after"] is not None
    assert patched["before"]["prob_vul"] > patched["after"]["prob_vul"]
    assert patched["delta"] == round(
        patched["after"]["prob_vul"] - patched["before"]["prob_vul"], 6
    )
    assert patched["delta"] < 0.0

    added = diff_by_name["vuln_log_tag"]
    assert added["before"] is None
    assert added["after"] is not None
    assert added["after"]["label"] == 1
    assert added["delta"] > 0.0


def test_changed_functions_handles_cpp_overloads_in_same_file() -> None:
    """Regression test (#1): modifying a later C++ overload must not be dropped when overload 1 is untouched."""
    overload_diff = """diff --git a/src/overloads.cpp b/src/overloads.cpp
--- a/src/overloads.cpp
+++ b/src/overloads.cpp
@@ -1,12 +1,13 @@
 int foo(int a)
 {
     return a + 1;
 }
 
 int foo(const char *s)
 {
     char buf[16];
-    strcpy(buf, s);
+    if (!s) return -1;
+    snprintf(buf, sizeof(buf), "%s", s);
     return (int)buf[0];
 }
"""
    changes = changed_functions(overload_diff)
    assert len(changes) == 1
    assert changes[0]["name"] == "foo"
    assert changes[0]["status"] == "modified"
    assert "const char *s" in changes[0]["before_code"]
    assert "strcpy(buf, s);" in changes[0]["before_code"]
    assert "snprintf(buf, sizeof(buf)," in changes[0]["after_code"]


def test_changed_functions_keeps_headerless_partial_hunks_in_subsequent_files() -> None:
    """Regression test (#2): plain diff -u mid-function hunk without @@ header in file #2 must not be dropped."""
    two_file_diff = """--- a/first.c
+++ b/first.c
@@ -1,5 +1,5 @@
 int first_fn(int x) {
-    return x - 1;
+    return x + 1;
 }
--- a/second.c
+++ b/second.c
@@ -40,4 +40,5 @@
     int len = get_size(pkt);
-    memcpy(dst, src, len);
+    if (len > 0 && len <= 64)
+        memcpy(dst, src, len);
     return len;
"""
    changes = changed_functions(two_file_diff)
    assert len(changes) == 2
    assert changes[0]["file"] == "first.c"
    assert changes[0]["name"] == "first_fn"
    assert changes[1]["file"] == "second.c"
    assert changes[1]["status"] == "modified"
    assert "memcpy(dst, src, len);" in changes[1]["before_code"]
    assert "if (len > 0 && len <= 64)" in changes[1]["after_code"]


def test_changed_functions_separates_delete_only_and_add_only_line_lists() -> None:
    """Regression test (#3): pure deletion in fn1 and pure addition in fn2 must not leak touch anchors."""
    pure_del_and_add_diff = """diff --git a/src/two_funcs.c b/src/two_funcs.c
--- a/src/two_funcs.c
+++ b/src/two_funcs.c
@@ -1,6 +1,5 @@
 void fn1_pure_delete(char *p)
 {
-    gets(p);
     p[0] = '\\0';
 }
@@ -15,4 +14,5 @@
 int fn2_pure_add(int x)
 {
+    if (x < 0) return 0;
     return x * 2;
 }
"""
    changes = changed_functions(pure_del_and_add_diff)
    by_name = {c["name"]: c for c in changes}
    assert set(by_name.keys()) == {"fn1_pure_delete", "fn2_pure_add"}

    fn1 = by_name["fn1_pure_delete"]
    assert fn1["status"] == "modified"
    assert fn1["changed_lines_before"] == [3]
    assert fn1["changed_lines_after"] == []

    fn2 = by_name["fn2_pure_add"]
    assert fn2["status"] == "modified"
    assert fn2["changed_lines_before"] == []
    assert fn2["changed_lines_after"] == [3]

