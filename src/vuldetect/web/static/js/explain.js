// View 5: AI explanation panel (streams /api/explain/stream, typewriter markdown, structured result).

import { api } from "./api.js";
import { detect } from "./detect.js";
import { getLLMConfig } from "./settings.js";
import { state, on, emit } from "./store.js";
import { renderMarkdown } from "./markdown.js";
import { $, h, toast, setBusy, copyText, diffLines, highlightLines, escapeHtml } from "./ui.js";

let controller = null;
let lastResult = null;
let lastCode = "";

const RISK = { 高危: "high", 中危: "mid", 低危: "low", 未见明显风险: "none" };

export function initExplain() {
  $("#explain-run").addEventListener("click", () => runExplain());
  on("detect:result", (d) => {
    if (d.explanation) showResult(d.explanation, d.code);
    else reset();
  });
  on("detect:cleared", () => reset());
}

function body() {
  return $("#explain-body");
}

function reset() {
  controller?.abort();
  controller = null;
  lastResult = null;
  $("#explain-mode").hidden = true;
  $("#explain-model").textContent = "";
  body().replaceChildren(
    h(
      "p.explain-placeholder",
      "检测完成后，可由大模型（需在设置中配置 API Key）或离线内置规则引擎生成中文根因分析、CWE 归类与修复代码。",
    ),
  );
}

function setMode(mode, model) {
  const b = $("#explain-mode");
  b.hidden = false;
  b.dataset.mode = mode === "llm" ? "llm" : "fallback";
  b.textContent = mode === "llm" ? "LLM" : "内置规则引擎";
  $("#explain-model").textContent = model || "";
}

function syncDetectionThreshold(det, thr) {
  if (!det) return undefined;
  const pv = +det.prob_vul;
  const isVul = pv >= +thr;
  const v = isVul ? "vulnerable" : "benign";
  return {
    ...det,
    threshold: +thr,
    label: isVul ? 1 : 0,
    label_text: v,
    verdict: v,
  };
}

export async function runExplain() {
  const code = detect.editor.value;
  if (!code.trim()) {
    toast("请先在编辑器中输入代码并完成检测", "info");
    return;
  }
  const btn = $("#explain-run");
  controller?.abort();
  controller = new AbortController();
  const signal = controller.signal;

  const fresh = detect.isCurrentFresh() && detect.current?.result;
  const currentThr = state.threshold;
  const mode = document.querySelector('input[name="explain-mode"]:checked')?.value || "auto";
  const llm = getLLMConfig();
  if (mode === "llm" && !llm?.api_key && !state.health?.llm_env_configured) {
    toast("尚未配置大模型 API Key，本次将回退到内置规则引擎", "info", 5000);
  }
  const req = {
    code,
    mode,
    threshold: currentThr,
    top_k: 5,
    ...(fresh
      ? {
          detection: syncDetectionThreshold(detect.current.result, currentThr),
          history_id: detect.current.history_id ?? undefined,
        }
      : {}),
    ...(llm ? { llm } : {}),
  };

  lastCode = code;
  lastResult = null;
  setBusy(btn, true);
  const errors = [];
  const stream = h("div.stream-box.md.is-typing");
  const status = h("p.explain-placeholder", mode === "fallback" ? "内置规则引擎分析中…" : "正在连接解释引擎…");
  body().replaceChildren(status, stream);

  // typewriter state (safe against background-tab rAF throttling and reduced-motion)
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let target = "";
  let shown = 0;
  let finished = false;
  let raw = false;
  let done;
  const typed = new Promise((r) => (done = r));
  const schedule = (fn) => (document.hidden ? setTimeout(fn, 16) : requestAnimationFrame(fn));
  const pump = () => {
    if (signal.aborted) return done();
    const backlog = target.length - shown;
    if (backlog > 0) {
      if (reducedMotion || document.hidden) {
        shown = target.length;
      } else if (finished) {
        shown = Math.min(target.length, shown + Math.max(96, Math.ceil(target.length / 12)));
      } else {
        shown = Math.min(target.length, shown + Math.min(56, Math.max(4, Math.ceil(backlog / 12))));
      }
      const txt = target.slice(0, shown);
      if (raw) stream.innerHTML = `<pre class="raw-stream"><code>${escapeHtml(txt)}</code></pre>`;
      else stream.innerHTML = renderMarkdown(txt) || "<p></p>";
    }
    if (finished && shown >= target.length) return done();
    schedule(pump);
  };
  schedule(pump);

  try {
    for await (const ev of api.explainStream(req, { signal })) {
      if (ev.event === "meta") {
        setMode(ev.data?.mode_used, ev.data?.model);
        status.textContent = ev.data?.mode_used === "llm" ? "大模型正在生成分析…" : "内置规则引擎正在生成分析…";
      } else if (ev.event === "delta") {
        const t = typeof ev.data === "string" ? ev.data : ev.data?.text || "";
        if (!target && /^\s*(\{|```json)/.test(t)) raw = true;
        target += t;
      } else if (ev.event === "error") {
        errors.push(ev.data?.message || String(ev.data));
      } else if (ev.event === "result") {
        lastResult = ev.data;
      }
    }
    if (!lastResult) throw new Error(errors[0] || "解释流意外结束，未收到结果");
    setMode(lastResult.mode_used, lastResult.model);
    if (!target || raw) {
      raw = false;
      target = lastResult.markdown || "";
      shown = 0;
    }
    finished = true;
    status.textContent = "";
    await typed;
    if (signal.aborted) return;
    showResult(lastResult, code, errors);
    if (lastResult.stored) emit("history:changed");
  } catch (err) {
    finished = true;
    if (err.name === "AbortError") return;
    body().replaceChildren(h("div.explain-error", `解释生成失败：${err.message}`));
  } finally {
    setBusy(btn, false);
    if (controller?.signal === signal) controller = null;
  }
}

/** Render the structured explanation (also used for history replay). */
export function showResult(r, code, errors = []) {
  if (!r) return;
  lastResult = r;
  lastCode = code ?? lastCode;
  setMode(r.mode_used, r.model);

  const nodes = [];
  if (r.llm_error) nodes.push(h("div.explain-note", `大模型调用失败，已自动切换到内置规则引擎：${r.llm_error}`));
  for (const e of errors) if (!r.llm_error || !String(r.llm_error).includes(e)) nodes.push(h("div.explain-note", e));

  const tabs = h(
    "div.segmented.segmented-sm",
    { role: "radiogroup", "aria-label": "解释视图" },
    h("label", h("input", { type: "radio", name: "ex-view", value: "struct", checked: true }), h("span", "结构化分析")),
    h("label", h("input", { type: "radio", name: "ex-view", value: "md" }), h("span", "Markdown 报告")),
  );
  const structured = renderStructured(r);
  const md = h("div.md", { html: renderMarkdown(r.markdown || ""), hidden: true });
  tabs.addEventListener("change", (e) => {
    const v = e.target.value;
    structured.hidden = v !== "struct";
    md.hidden = v !== "md";
  });
  const copyMd = h("button.btn.btn-sm", { type: "button", onclick: () => copyText(r.markdown || "").then(() => toast("报告 Markdown 已复制", "ok")) }, "复制 Markdown");
  nodes.push(h("div.ex-toolbar", tabs, h("span.spacer"), copyMd), structured, md);
  body().replaceChildren(...nodes);
}

function lineButton(n) {
  return h(
    "button",
    { type: "button", title: `跳转到第 ${n} 行`, onclick: () => jump(n) },
    `L${n}`,
  );
}

function jump(n) {
  if (state.view !== "detect") location.hash = "#detect";
  detect.editor.scrollToLine(+n, true);
}

function renderStructured(r) {
  const level = r.risk_level || "—";
  const grid = h("div.ex-grid");
  grid.append(
    h(
      "div.ex-summary",
      h("span.risk-level", { "data-l": RISK[level] || "none" }, level),
      h("p.ex-summary-text", r.verdict_summary || ""),
    ),
  );

  const cwes = r.cwe_candidates || [];
  grid.append(
    h(
      "section.ex-sec",
      h("h3", "CWE 归类"),
      cwes.length
        ? h(
            "div.cwe-chips",
            cwes.map((c) =>
              h(
                "span.cwe-chip",
                { title: c.name || "" },
                h("b", c.cwe_id),
                c.name || "",
                c.confidence != null ? h("span.conf", `${Math.round(c.confidence * 100)}%`) : null,
                (c.evidence_lines || []).slice(0, 4).map(lineButton),
              ),
            ),
          )
        : h("p.empty-desc", "未匹配到明确的 CWE 类别"),
    ),
  );

  const triggers = r.risk_triggers || [];
  grid.append(
    h(
      "section.ex-sec",
      h("h3", "风险触发点"),
      triggers.length
        ? h(
            "div.trigger-list",
            triggers.map((t) =>
              h(
                "button.trigger",
                { type: "button", onclick: () => t.line_no && jump(t.line_no), title: "在编辑器中定位" },
                h("span.tl", t.line_no ? `L${t.line_no}` : "—"),
                h("code", (t.code || "").trim()),
                h("span.ta", t.attention_score != null ? `注意 ${(+t.attention_score).toFixed(3)}` : ""),
                h("span.tr", t.reason || ""),
              ),
            ),
          )
        : h("p.empty-desc", "未发现明确的触发语句"),
    ),
  );

  if (r.root_cause) grid.append(h("section.ex-sec.ex-sec-full", h("h3", "根因分析"), h("div.md", { html: renderMarkdown(r.root_cause) })));

  const fixes = r.fix_suggestions || [];
  if (fixes.length) {
    grid.append(
      h(
        "section.ex-sec",
        h("h3", "修复建议"),
        h(
          "ol.fix-list",
          fixes.map((f) => h("li", h("span", { html: renderMarkdown(f).replace(/^<p>|<\/p>$/g, "") }))),
        ),
      ),
    );
  }
  if (r.attention_notes) grid.append(h("section.ex-sec", h("h3", "注意力一致性"), h("div.md", { html: renderMarkdown(r.attention_notes) })));

  if (r.fixed_code) grid.append(renderFixed(r));
  return grid;
}

function renderFixed(r) {
  const fixed = r.fixed_code;
  const orig = lastCode || "";
  const view = h("div.fixed-view");
  const tabs = h(
    "div.segmented.segmented-sm",
    { role: "radiogroup", "aria-label": "修复代码视图" },
    h("label", h("input", { type: "radio", name: "fx-view", value: "code", checked: true }), h("span", "修复后代码")),
    h("label", h("input", { type: "radio", name: "fx-view", value: "diff" }), h("span", "与原代码差异")),
  );
  const show = (v) => view.replaceChildren(v === "diff" ? renderUnified(orig, fixed) : codeOnly(fixed));
  tabs.addEventListener("change", (e) => show(e.target.value));
  show("code");
  return h(
    "section.ex-sec.ex-sec-full",
    h(
      "div.sub-tabs",
      h("h3", "修复代码"),
      tabs,
      h("span.spacer"),
      h("button.btn.btn-sm", { type: "button", onclick: () => copyText(fixed).then(() => toast("修复代码已复制", "ok")) }, "复制"),
      orig
        ? h(
            "button.btn.btn-sm",
            {
              type: "button",
              title: "把原代码与修复代码送入补丁对比，量化概率下降",
              onclick: () => {
                emit("compare:load", { before: orig, after: fixed, title: "AI 修复验证", run: true });
                location.hash = "#compare";
              },
            },
            "在补丁对比中验证",
          )
        : null,
    ),
    view,
  );
}

function codeOnly(code) {
  const lines = highlightLines(code);
  const html = lines.map((l, i) => `<div class="cb-line"><span class="cb-ln">${i + 1}</span><span class="cb-tx">${l || " "}</span></div>`);
  return h("div.code-block", h("div.cb-inner", { html: html.join("") }));
}

export function renderUnified(a, b) {
  const A = a.replace(/\r\n?/g, "\n").split("\n");
  const B = b.replace(/\r\n?/g, "\n").split("\n");
  const HA = highlightLines(A.join("\n"));
  const HB = highlightLines(B.join("\n"));
  const ops = diffLines(A, B);
  let add = 0;
  let del = 0;
  const html = ops.map((o) => {
    if (o.op === "eq") return `<div class="cb-line"><span class="cb-ln">${o.b + 1}</span><span class="cb-mk"> </span><span class="cb-tx">${HB[o.b] || " "}</span></div>`;
    if (o.op === "del") {
      del++;
      return `<div class="cb-line is-del"><span class="cb-ln">${o.a + 1}</span><span class="cb-mk">−</span><span class="cb-tx">${HA[o.a] || " "}</span></div>`;
    }
    add++;
    return `<div class="cb-line is-add"><span class="cb-ln">${o.b + 1}</span><span class="cb-mk">+</span><span class="cb-tx">${HB[o.b] || " "}</span></div>`;
  });
  return h(
    "div",
    h("p.panel-meta.diff-count", `删除 ${del} 行 · 新增 ${add} 行`),
    h("div.code-block", h("div.cb-inner", { html: html.join("") })),
  );
}
