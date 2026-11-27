// View 1: single-function detection with heatmap, gauge and live threshold.

import { api } from "./api.js";
import { CodeEditor } from "./editor.js";
import { state, on, emit, setThreshold, presetFor } from "./store.js";
import {
  $, $$, h, fmtProb, fmtThr, fmtScore, verdictOf, verdictText, toast, setBusy, clamp, normLabel,
  inferenceSourceMeta, sourcePill, previewBanner,
} from "./ui.js";

let editor;
let current = null; // {code, result, history_id, title, caseInfo}
let lastVerdict = null;

export const detect = {
  get editor() {
    return editor;
  },
  get current() {
    return current;
  },
  isCurrentFresh() {
    return !!current && editor.value === current.code;
  },
};

export function initDetect() {
  editor = new CodeEditor($("#detect-editor"), {
    placeholder:
      "// 粘贴一个 C/C++ 函数，例如：\n// static int parse(char *dst, const char *src, size_t n) { ... }\n//\n// Ctrl+Enter 检测；或在右上角“案例库”中选择真实漏洞样本",
    onRun: () => runDetect(),
    onInput: () => updateEditorMeta(),
  });
  $("#detect-editor").addEventListener("stale", (e) => {
    $("#stale-flag").hidden = !e.detail;
  });
  $("#heat-toggle").addEventListener("change", (e) => editor.setHeatVisible(e.target.checked));
  $("#detect-run").addEventListener("click", () => runDetect());
  $("#detect-clear").addEventListener("click", () => {
    editor.value = "";
    $("#detect-title").value = "";
    current = null;
    showEmpty();
    updateEditorMeta();
    emit("detect:cleared");
    editor.focus();
  });

  const slider = $("#thr-slider");
  slider.addEventListener("input", () => setThreshold(slider.value));
  $$('input[name="thr-preset"]').forEach((r) =>
    r.addEventListener("change", () => {
      if (r.checked) setThreshold(r.value);
    }),
  );
  on("threshold", () => syncThreshold());
  syncThreshold();
  updateEditorMeta();
}

function updateEditorMeta() {
  const n = editor.value ? editor.lineCount : 0;
  $("#editor-meta").textContent = `${n} 行 · ${editor.value.length} 字符`;
}

function syncThreshold() {
  const t = state.threshold;
  const slider = $("#thr-slider");
  if (Math.abs(+slider.value - t) > 0.001) slider.value = t;
  slider.style.setProperty("--fill", `${((t - 0.1) / 0.8) * 100}%`);
  $("#thr-value").textContent = fmtThr(t);
  const p = presetFor(t);
  $$('input[name="thr-preset"]').forEach((r) => (r.checked = Boolean(p && Math.abs(+r.value - t) < 0.001)));
  $("#side-thr-value").textContent = fmtThr(t);
  $("#side-thr-preset").textContent = p ? p.label : "自定义";
  if (current) renderVerdict(true);
}

function showEmpty() {
  $("#result-empty").hidden = false;
  $("#result-body").hidden = true;
  $("#result-source").replaceChildren();
  const noticeBox = $("#result-notice");
  noticeBox.hidden = true;
  noticeBox.replaceChildren();
  const actionsBox = $("#result-actions");
  actionsBox.hidden = true;
  actionsBox.replaceChildren();
  $("#case-note")?.remove();
  lastVerdict = null;
}

export async function runDetect({ source = "editor" } = {}) {
  const code = editor.value;
  if (!code.trim()) {
    toast("请先输入或载入一个 C/C++ 函数", "info");
    editor.focus();
    return;
  }
  const btn = $("#detect-run");
  if (btn.disabled) return;
  setBusy(btn, true);
  $("#result-panel").setAttribute("aria-busy", "true");
  try {
    const title = $("#detect-title").value.trim() || current?.caseInfo?.title || undefined;
    const res = await api.detect({
      code,
      threshold: state.threshold,
      top_k: 5,
      title,
      source: current?.caseInfo && current.code === code ? "demo" : source,
      save: true,
    });
    applyResult(res, code, { history_id: res.history_id, title, caseInfo: current?.code === code ? current.caseInfo : null });
    emit("history:changed");
  } catch (err) {
    toast(`检测失败：${err.message}`, "err", 6000);
  } finally {
    setBusy(btn, false);
    $("#result-panel").removeAttribute("aria-busy");
  }
}

/** Show a detection result (fresh or replayed from history) without re-running inference. */
export function applyResult(result, code, { history_id = null, title = null, caseInfo = null, explanation = null } = {}) {
  if (editor.value !== code) editor.value = code;
  if (title !== null && title !== undefined) $("#detect-title").value = title;
  current = { code, result, history_id: history_id ?? result.history_id ?? null, title, caseInfo };
  editor.setAnalysis(result);
  updateEditorMeta();
  $("#result-empty").hidden = true;
  $("#result-body").hidden = false;
  lastVerdict = null;
  renderVerdict(false);
  renderSourceInfo(result);
  renderTop(result);
  renderKV(result);
  emit("detect:result", { ...current, explanation });
}

export function loadCode(code, { title = "", caseInfo = null, filename = "function.c" } = {}) {
  editor.value = code;
  $("#detect-title").value = title;
  $("#editor-caption").textContent = filename;
  current = caseInfo ? { code, result: null, history_id: null, title, caseInfo } : null;
  showEmpty();
  updateEditorMeta();
  emit("detect:cleared");
}

function renderSourceInfo(result) {
  const pill = sourcePill(result, { fallbackBackend: state.health?.backend });
  const srcBox = $("#result-source");
  srcBox.replaceChildren(...(pill ? [pill] : []));

  const banner = previewBanner(result);
  const noticeBox = $("#result-notice");
  if (banner) {
    noticeBox.hidden = false;
    noticeBox.replaceChildren(banner);
  } else {
    noticeBox.hidden = true;
    noticeBox.replaceChildren();
  }
}

function gaugePoint(p, r) {
  const a = Math.PI * (1 - clamp(p, 0, 1));
  return [120 + r * Math.cos(a), 120 - r * Math.sin(a)];
}

function renderVerdict(animate) {
  if (!current?.result) return;
  const p = +current.result.prob_vul;
  const t = state.threshold;
  const v = verdictOf(p, t);
  current.result.threshold = t;
  current.result.label = v === "vulnerable" ? 1 : 0;
  current.result.label_text = v;
  current.result.verdict = v;
  const gauge = $("#gauge");
  gauge.dataset.v = v;
  $("#gauge-fill").style.strokeDasharray = `${clamp(p, 0, 1) * 100} 100`;
  $("#gauge-num").textContent = fmtProb(p);
  const [x1, y1] = gaugePoint(t, 84);
  const [x2, y2] = gaugePoint(t, 116);
  const thr = $("#gauge-thr");
  thr.setAttribute("x1", x1.toFixed(1));
  thr.setAttribute("y1", y1.toFixed(1));
  thr.setAttribute("x2", x2.toFixed(1));
  thr.setAttribute("y2", y2.toFixed(1));
  gauge.setAttribute("aria-label", `漏洞概率 ${fmtProb(p)}，阈值 ${fmtThr(t)}，判定 ${verdictText(v)}`);

  const box = $("#verdict");
  box.dataset.v = v;
  $("#verdict-label").textContent = v === "vulnerable" ? "疑似存在漏洞" : "未见明显漏洞";
  const margin = p - t;
  $("#verdict-sub").textContent = `${margin >= 0 ? "高于" : "低于"}阈值 ${fmtThr(t)} · 差值 ${margin >= 0 ? "+" : "−"}${Math.abs(margin).toFixed(3)}`;
  if (animate && lastVerdict && lastVerdict !== v) {
    box.classList.remove("is-flip");
    void box.offsetWidth;
    box.classList.add("is-flip");
  }
  lastVerdict = v;

  // probability marker on the slider track (slider range 0.10–0.90)
  const mark = $("#thr-prob-mark");
  const frac = clamp((p - 0.1) / 0.8, 0, 1);
  mark.style.left = `calc(3px + (100% - 6px) * ${frac})`;
  mark.title = `当前样本 prob_vul = ${fmtProb(p)}`;
  emit("detect:verdict", { verdict: v, prob: p, threshold: t });
}

function renderTop(result) {
  const list = $("#top-list");
  const items = result.top_suspicious_lines || [];
  if (!items.length) {
    list.replaceChildren(h("li.empty-desc", "未检出明显高权重可疑行"));
    return;
  }
  list.replaceChildren(
    ...items.map((t) =>
      h(
        "li",
        h(
          "button.top-item",
          { type: "button", title: `跳转到第 ${t.line_no} 行`, onclick: () => editor.scrollToLine(+t.line_no, true) },
          h("span.rk", t.rank),
          h("span.ln", `L${t.line_no}`),
          h("code", (t.code || "").trim() || " "),
          h("span.sc", fmtScore(t.score)),
        ),
      ),
    ),
  );
}

function renderKV(result) {
  const kv = $("#result-kv");
  const srcMeta = inferenceSourceMeta(result, state.health?.backend);
  const rows = [
    ["推理来源", srcMeta ? srcMeta.short : "—"],
    ["推理耗时", result.elapsed_ms !== undefined ? `${Math.round(result.elapsed_ms)} ms` : "—"],
    ["代码行数", result.num_lines ?? "—"],
    ["Token 长度", result.full_token_len !== undefined ? `${result.full_token_len}${result.truncated ? "（Head+Tail 截取）" : ""}` : "—"],
    ["推理策略", result.strategy || "—"],
    ["历史编号", current.history_id ? `#${current.history_id}` : "未保存"],
  ];
  if (result.colab_gpu_name) {
    rows.splice(1, 0, ["远端 GPU", result.colab_gpu_name]);
  }
  const ci = current.caseInfo;
  if (ci) {
    const gt = normLabel(ci.ground_truth);
    rows.push(["案例真值", gt ? verdictText(gt) : "—"]);
    if (ci.cwe_id && ci.cwe_id !== "None") rows.push(["CWE", ci.cwe_id]);
    if (ci.cve_id && ci.cve_id !== "None") rows.push(["CVE", ci.cve_id]);
  }
  kv.replaceChildren(...rows.flatMap(([k, v]) => [h("dt", k), h("dd.tnum", { title: String(v) }, String(v))]));

  const actionsBox = $("#result-actions");
  if (current.history_id) {
    actionsBox.hidden = false;
    actionsBox.replaceChildren(
      h(
        "a.btn.btn-sm",
        {
          href: api.reportUrl(current.history_id),
          download: `vuldetect_report_${current.history_id}.md`,
        },
        "导出 Markdown 审计报告",
      ),
    );
  } else {
    actionsBox.hidden = true;
    actionsBox.replaceChildren();
  }

  $("#case-note")?.remove();
  if (ci && ci.explanation_zh) {
    kv.after(
      h(
        "div.case-note#case-note",
        h("h3.block-title", "专家标注"),
        h("p", ci.explanation_zh),
      ),
    );
  }
}
