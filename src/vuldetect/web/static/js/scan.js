// View 2: whole-file scan (SSE streamed per function) and unified-diff scan.

import { api } from "./api.js";
import { state, on, emit } from "./store.js";
import { loadCode, runDetect } from "./detect.js";
import {
  $, h, fmtProb, fmtDelta, fmtThr, fmtScore, verdictOf, verdictText, vbadge, pcell, toast, setBusy,
  renderCodeBlock, analysisMaps, sourcePill, previewBanner,
} from "./ui.js";

const SAMPLE_FILE = `#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NAME_MAX_LEN 32

struct user {
    char name[NAME_MAX_LEN];
    int  age;
};

/* copy a user supplied name into a fixed buffer */
static void set_name(struct user *u, const char *src)
{
    strcpy(u->name, src);
}

static int read_records(FILE *fp, int *out, int max)
{
    int n = 0, count;
    if (fscanf(fp, "%d", &count) != 1)
        return -1;
    while (n < count) {
        if (fscanf(fp, "%d", &out[n]) != 1)
            break;
        n++;
    }
    return n;
}

static int clamp_age(int age)
{
    if (age < 0)
        return 0;
    if (age > 150)
        return 150;
    return age;
}

char *dup_message(const char *msg, size_t len)
{
    char *buf = malloc(len + 1);
    if (buf == NULL)
        return NULL;
    memcpy(buf, msg, len);
    buf[len] = '\\0';
    return buf;
}
`;

const SAMPLE_DIFF = `diff --git a/src/parser.c b/src/parser.c
--- a/src/parser.c
+++ b/src/parser.c
@@ -10,12 +10,15 @@ struct packet {
 int parse_packet(struct packet *pkt, const unsigned char *data, size_t len)
 {
     unsigned int payload_len;
-    if (len < 4)
+    if (data == NULL || len < 4)
         return -1;
     payload_len = (data[2] << 8) | data[3];
-    memcpy(pkt->payload, data + 4, payload_len);
+    if (payload_len > sizeof(pkt->payload) || payload_len > len - 4)
+        return -1;
+    memcpy(pkt->payload, data + 4, payload_len);
     pkt->length = payload_len;
     return 0;
 }
`;

let kind = "file";
let fileRun = null; // {filename, source, sourceLines, functions[], summary, history_id, total, inference_source, preview_notice, colab_error}
let diffRun = null; // {diff, result}
const open = new Set();
let controller = null;

export function initScan() {
  document.querySelectorAll('input[name="scan-kind"]').forEach((r) =>
    r.addEventListener("change", () => r.checked && setKind(r.value)),
  );
  $("#scan-run").addEventListener("click", () => runScan());
  $("#scan-sample").addEventListener("click", () => {
    $("#scan-text").value = kind === "file" ? SAMPLE_FILE : SAMPLE_DIFF;
    $("#scan-filename").value = kind === "file" ? "user_records.c" : "fix_parser.diff";
  });
  $("#scan-file").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (f) await loadFile(f);
    e.target.value = "";
  });
  $("#scan-text").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runScan();
    }
  });

  const drop = $("#scan-drop");
  ["dragenter", "dragover"].forEach((t) =>
    drop.addEventListener(t, (e) => {
      e.preventDefault();
      drop.classList.add("is-over");
    }),
  );
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("is-over")));
  drop.addEventListener("drop", async (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files?.[0];
    if (f) await loadFile(f);
  });

  on("threshold", () => render());
}

function setKind(k) {
  const ta = $("#scan-text");
  if (k === "diff" && ta.value === SAMPLE_FILE) {
    ta.value = SAMPLE_DIFF;
    $("#scan-filename").value = "fix_parser.diff";
  } else if (k === "file" && ta.value === SAMPLE_DIFF) {
    ta.value = SAMPLE_FILE;
    $("#scan-filename").value = "user_records.c";
  }
  kind = k;
  ta.placeholder =
    k === "file"
      ? "粘贴 .c / .cpp 源文件内容，或把文件拖到这里"
      : "粘贴 unified diff（git diff / diff -u 输出），或把 .diff / .patch 文件拖到这里";
  $("#scan-filename").hidden = k !== "file";
  document.querySelector(`input[name="scan-kind"][value="${k}"]`).checked = true;
  render();
}

async function loadFile(f) {
  if (f.size > 2 * 1024 * 1024) {
    toast("文件超过 2MB 上限", "err");
    return;
  }
  const text = await f.text();
  const isDiff = /\.(diff|patch)$/i.test(f.name) || /^(diff --git|--- a\/|Index: )/m.test(text.slice(0, 2000));
  setKind(isDiff ? "diff" : "file");
  $("#scan-text").value = text;
  if (!isDiff) $("#scan-filename").value = f.name;
  toast(`已载入 ${f.name}`, "ok", 2000);
}

export async function runScan() {
  const text = $("#scan-text").value;
  if (!text.trim()) {
    toast(kind === "file" ? "请先粘贴或上传源文件" : "请先粘贴 unified diff", "info");
    return;
  }
  const btn = $("#scan-run");
  if (btn.disabled) return;
  controller?.abort();
  controller = new AbortController();
  setBusy(btn, true);
  open.clear();
  try {
    if (kind === "file") await scanFile(text, controller.signal);
    else await scanDiff(text, controller.signal);
    emit("history:changed");
  } catch (err) {
    if (err.name !== "AbortError") toast(`扫描失败：${err.message}`, "err", 6000);
  } finally {
    setBusy(btn, false);
    progress(null);
  }
}

function progress(frac) {
  const p = $("#scan-progress");
  if (frac === null) {
    p.hidden = true;
    p.classList.remove("is-indeterminate");
    return;
  }
  p.hidden = false;
  p.classList.toggle("is-indeterminate", frac < 0);
  $("#scan-progress-bar").style.width = frac < 0 ? "" : `${Math.round(frac * 100)}%`;
}

async function scanFile(source, signal) {
  const filename = $("#scan-filename").value.trim() || "input.c";
  fileRun = {
    filename,
    source,
    sourceLines: source.split("\n"),
    functions: [],
    summary: null,
    history_id: null,
    total: null,
    streaming: true,
    inference_source: null,
    preview_notice: null,
    colab_error: null,
  };
  diffRun = null;
  progress(-1);
  render();
  try {
    for await (const ev of api.scanFileStream({ filename, content: source, threshold: state.threshold, top_k: 5 }, { signal })) {
      if (ev.event === "start") {
        fileRun.total = ev.data.num_functions;
        progress(0);
        render();
      } else if (ev.event === "function") {
        fileRun.functions.push({ ...ev.data, _new: true });
        if (ev.data.inference_source && !fileRun.inference_source) fileRun.inference_source = ev.data.inference_source;
        if (ev.data.preview_notice && !fileRun.preview_notice) fileRun.preview_notice = ev.data.preview_notice;
        progress(fileRun.total ? fileRun.functions.length / fileRun.total : -1);
        render();
      } else if (ev.event === "error") {
        toast(ev.data?.message || "部分函数推理失败", "err");
      } else if (ev.event === "done") {
        fileRun.summary = ev.data.summary;
        fileRun.history_id = ev.data.history_id;
        fileRun.elapsed_ms = ev.data.elapsed_ms;
        if (ev.data.inference_source) fileRun.inference_source = ev.data.inference_source;
        if (ev.data.preview_notice) fileRun.preview_notice = ev.data.preview_notice;
        if (ev.data.colab_error) fileRun.colab_error = ev.data.colab_error;
      }
    }
  } catch (err) {
    if (err.name === "AbortError" || fileRun.functions.length) throw err;
    // streaming unavailable: fall back to the one-shot endpoint
    const res = await api.scanFile({ filename, content: source, threshold: state.threshold, top_k: 5 }, { signal });
    Object.assign(fileRun, {
      functions: res.functions,
      summary: res.summary,
      history_id: res.history_id,
      total: res.num_functions,
      elapsed_ms: res.elapsed_ms,
      inference_source: res.inference_source,
      preview_notice: res.preview_notice,
      colab_error: res.colab_error,
    });
  }
  fileRun.streaming = false;
  render();
}

async function scanDiff(diff, signal) {
  fileRun = null;
  diffRun = { diff, result: null };
  progress(-1);
  render();
  diffRun.result = await api.scanDiff({ diff, threshold: state.threshold, top_k: 5 }, { signal });
  render();
}

/* ---------- replay from history ---------- */
export function applyFileResult(source, result, history_id) {
  setKind("file");
  $("#scan-text").value = source;
  $("#scan-filename").value = result.filename || "input.c";
  fileRun = {
    filename: result.filename,
    source,
    sourceLines: source.split("\n"),
    functions: result.functions || [],
    summary: result.summary,
    history_id,
    total: result.num_functions,
    elapsed_ms: result.elapsed_ms,
    streaming: false,
    inference_source: result.inference_source || result.summary?.inference_source,
    preview_notice: result.preview_notice || result.summary?.preview_notice,
    colab_error: result.colab_error || result.summary?.colab_error,
  };
  diffRun = null;
  open.clear();
  render();
}

export function applyDiffResult(diff, result) {
  setKind("diff");
  $("#scan-text").value = diff;
  fileRun = null;
  diffRun = { diff, result };
  open.clear();
  render();
}

/* ---------- rendering ---------- */
function render() {
  const wrap = $("#scan-table-wrap");
  const sum = $("#scan-summary");
  const srcHost = $("#scan-source");
  if (kind === "file" && fileRun) {
    const banner = previewBanner(fileRun);
    wrap.replaceChildren(...(banner ? [banner] : []), renderFileTable());
    sum.textContent = fileSummaryText();
    const pill = sourcePill(fileRun.inference_source ? fileRun : fileRun.functions[0], {
      compact: true,
      fallbackBackend: state.health?.backend,
    });
    srcHost.replaceChildren(...(pill ? [pill] : []));
  } else if (kind === "diff" && diffRun) {
    const res = diffRun.result;
    const banner = res ? previewBanner(res) : null;
    wrap.replaceChildren(
      ...(banner ? [banner] : []),
      res ? renderDiffTable() : h("p.loading-line", "正在解析补丁并逐函数推理…"),
    );
    sum.textContent = res ? diffSummaryText() : "扫描中…";
    const pill = res
      ? sourcePill(res, { compact: true, fallbackBackend: state.health?.backend })
      : null;
    srcHost.replaceChildren(...(pill ? [pill] : []));
  } else {
    wrap.replaceChildren(
      h(
        "div.empty-block",
        h("p.empty-title", "等待输入"),
        h(
          "p.empty-desc",
          kind === "file"
            ? "源文件模式会自动抽取每个函数，结果按函数逐条流式返回。点“示例”可载入一段演示代码。"
            : "Diff 模式会还原每个被修改函数的修改前后版本，分别推理并给出概率变化。",
        ),
      ),
    );
    sum.textContent = "尚未扫描";
    srcHost.replaceChildren();
  }
}

function fileSummaryText() {
  const fns = fileRun.functions;
  const t = state.threshold;
  const nv = fns.filter((f) => verdictOf(f.prob_vul, t) === "vulnerable").length;
  const max = fns.reduce((m, f) => Math.max(m, +f.prob_vul), 0);
  const total = fileRun.total ?? "?";
  const head = fileRun.streaming ? `扫描中 ${fns.length}/${total}` : `${fns.length} 个函数`;
  return `${head} · ${nv} 个超过阈值 ${fmtThr(t)} · 最高 ${fmtProb(max)}${fileRun.elapsed_ms ? ` · ${Math.round(fileRun.elapsed_ms)} ms` : ""}${fileRun.history_id ? ` · 记录 #${fileRun.history_id}` : ""}`;
}

function diffSummaryText() {
  const r = diffRun.result;
  const fns = r.functions || [];
  const t = state.threshold;
  const after = fns.filter((f) => f.after && verdictOf(f.after.prob_vul, t) === "vulnerable").length;
  return `${(r.files || []).length} 个文件 · ${fns.length} 个变更函数 · 修改后 ${after} 个超过阈值 ${fmtThr(t)}${r.history_id ? ` · 记录 #${r.history_id}` : ""}`;
}

const caret = () => {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.innerHTML = '<path d="M9 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>';
  return s;
};

function toggle(key) {
  if (open.has(key)) open.delete(key);
  else open.add(key);
  render();
}

function renderFileTable() {
  const t = state.threshold;
  const fns = fileRun.functions;
  if (!fns.length) {
    return h("p.loading-line", fileRun.streaming ? "正在抽取函数并逐个推理…" : "未在文件中找到可检测的函数");
  }
  const rows = [];
  fns.forEach((f, i) => {
    const key = `f${f.index ?? i}`;
    const v = verdictOf(f.prob_vul, t);
    const isOpen = open.has(key);
    const tr = h(
      `tr.row${isOpen ? ".is-open" : ""}${f._new ? ".is-new" : ""}`,
      { tabindex: 0, "aria-expanded": String(isOpen), onclick: () => toggle(key), onkeydown: (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), toggle(key)) },
      h("td.caret", caret()),
      h("td.fn", f.name, h("small", f.signature ? f.signature.slice(0, 90) : "")),
      h("td.num", `L${f.start_line}–${f.end_line}`),
      h("td", pcell(f.prob_vul, t)),
      h("td", vbadge(v)),
    );
    f._new = false;
    rows.push(tr);
    if (isOpen) rows.push(h("tr.detail", h("td", { colspan: 5 }, fileDetail(f))));
  });
  return h(
    "table.dtable",
    h("thead", h("tr", h("th", ""), h("th", "函数"), h("th.num", "行范围"), h("th", "漏洞概率"), h("th", "判定"))),
    h("tbody", rows),
  );
}

function fileDetail(f) {
  const start = +f.start_line || 1;
  const end = +f.end_line || start;
  const code = f.code || fileRun.sourceLines.slice(start - 1, end).join("\n");
  const { scores, rawScores, top } = analysisMaps(f, { useFileLines: true });
  return h(
    "div.detail-inner",
    h(
      "div.detail-actions",
      h(
        "button.btn.btn-sm",
        {
          type: "button",
          onclick: (e) => {
            e.stopPropagation();
            loadCode(code, { title: `${fileRun.filename} · ${f.name}`, filename: `${f.name}()` });
            location.hash = "#detect";
            runDetect({ source: "upload" });
          },
        },
        "在单函数检测中打开",
      ),
      sourcePill(f, { compact: true, fallbackBackend: state.health?.backend }),
      h("span.panel-meta", `Top-5 可疑行：${(f.top_suspicious_lines || []).map((x) => `L${x.file_line_no ?? x.line_no}`).join("、") || "—"}`),
    ),
    renderCodeBlock(code, { startLine: start, scores, rawScores, top, maxHeight: "360px" }),
  );
}

const STATUS = { modified: "修改", added: "新增", removed: "删除" };

function renderDiffTable() {
  const t = state.threshold;
  const fns = diffRun.result.functions || [];
  if (!fns.length) return h("div.empty-block", h("p.empty-title", "补丁中没有涉及函数体的改动"), h("p.empty-desc", "仅修改了注释、宏或全局声明时不会产生函数级结果。"));
  const rows = [];
  fns.forEach((f, i) => {
    const key = `d${i}`;
    const isOpen = open.has(key);
    const vb = f.before ? verdictOf(f.before.prob_vul, t) : null;
    const va = f.after ? verdictOf(f.after.prob_vul, t) : null;
    const d = f.delta;
    rows.push(
      h(
        `tr.row${isOpen ? ".is-open" : ""}`,
        { tabindex: 0, "aria-expanded": String(isOpen), onclick: () => toggle(key), onkeydown: (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), toggle(key)) },
        h("td.caret", caret()),
        h("td.fn", f.name, h("small", f.file || "")),
        h("td", h("span.status-tag", STATUS[f.status] || f.status || "")),
        h("td", f.before ? pcell(f.before.prob_vul, t) : h("span.panel-meta", "—")),
        h("td", f.after ? pcell(f.after.prob_vul, t) : h("span.panel-meta", "—")),
        h(`td.num${d < 0 ? ".delta-down" : d > 0 ? ".delta-up" : ""}`, d == null ? "—" : fmtDelta(d)),
        h("td", h("span.kind-tag", `${vb ? verdictText(vb) : "—"} → ${va ? verdictText(va) : "—"}`)),
      ),
    );
    if (isOpen) rows.push(h("tr.detail", h("td", { colspan: 7 }, diffDetail(f))));
  });
  return h(
    "table.dtable.dtable-diff",
    h("thead", h("tr", h("th", ""), h("th", "函数"), h("th", "状态"), h("th", "修改前"), h("th", "修改后"), h("th.num", "Δ"), h("th", "判定变化"))),
    h("tbody", rows),
  );
}

function diffDetail(f) {
  const side = (label, pred, code, changed) => {
    if (!pred && !code) return h("div", h("h4", label), h("p.panel-meta", "该版本不存在此函数"));
    const marks = new Map((changed || []).map((n) => [n, label === "修改前" ? "del" : "add"]));
    const { scores, rawScores, top } = analysisMaps(pred);
    return h(
      "div",
      h("h4", `${label} · prob ${pred ? fmtProb(pred.prob_vul) : "—"}`),
      code
        ? renderCodeBlock(code, { scores, rawScores, top, marks, showMarks: Boolean(marks.size), maxHeight: "320px" })
        : h(
            "ol.top-list",
            (pred?.top_suspicious_lines || []).map((x) =>
              h("li.top-item", h("span.rk", x.rank), h("span.ln", `L${x.line_no}`), h("code", (x.code || "").trim()), h("span.sc", fmtScore(x.score))),
            ),
          ),
    );
  };

  const btns = [];
  if (f.before_code && f.after_code) {
    btns.push(
      h(
        "button.btn.btn-sm",
        {
          type: "button",
          onclick: (e) => {
            e.stopPropagation();
            emit("compare:load", { before: f.before_code, after: f.after_code, title: `${f.file} · ${f.name}`, run: true });
            location.hash = "#compare";
          },
        },
        "在补丁对比中打开",
      ),
    );
  }
  const singleCode = f.after_code || f.before_code;
  if (singleCode) {
    btns.push(
      h(
        "button.btn.btn-sm",
        {
          type: "button",
          onclick: (e) => {
            e.stopPropagation();
            loadCode(singleCode, { title: `${f.file || "diff"} · ${f.name}`, filename: `${f.name}()` });
            location.hash = "#detect";
            runDetect({ source: "upload" });
          },
        },
        "在单函数检测中打开",
      ),
    );
  }
  const srcObj = f.after || f.before;
  if (srcObj) btns.push(sourcePill(srcObj, { compact: true, fallbackBackend: state.health?.backend }));

  return h(
    "div.detail-inner",
    btns.length ? h("div.detail-actions", btns) : null,
    h("div.detail-cols", side("修改前", f.before, f.before_code, f.changed_lines_before), side("修改后", f.after, f.after_code, f.changed_lines_after)),
  );
}
