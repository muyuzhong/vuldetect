// View 6: SQLite detection history center (search, filter, paginate, inspect, replay, delete, .md report).

import { api } from "./api.js";
import { state, on } from "./store.js";
import { applyResult as applyDetectResult } from "./detect.js";
import { applyResult as applyCompareResult } from "./compare.js";
import { applyFileResult, applyDiffResult } from "./scan.js";
import { renderUnified } from "./explain.js";
import { renderMarkdown } from "./markdown.js";
import {
  $, h, fmtProb, fmtThr, fmtScore, fmtDelta, fmtTime, verdictOf, verdictText, vbadge, pcell,
  debounce, parseMaybeJSON, confirmDialog, toast, renderCodeBlock, analysisMaps, sourcePill,
} from "./ui.js";

const LIMIT = 20;
const KIND_LABELS = {
  detect: "单函数",
  file: "文件扫描",
  diff: "Diff 扫描",
  compare: "补丁对比",
};

let offset = 0;
let total = 0;
let items = [];
let selectedId = null;
let selectedRow = null;
let dirty = true;
let loading = false;

export function initHistory() {
  $("#hist-filter").addEventListener("submit", (e) => {
    e.preventDefault();
    offset = 0;
    loadHistory();
  });
  $("#hist-q").addEventListener(
    "input",
    debounce(() => {
      offset = 0;
      loadHistory();
    }, 220),
  );
  $("#hist-verdict").addEventListener("change", () => {
    offset = 0;
    loadHistory();
  });
  $("#hist-kind").addEventListener("change", () => {
    offset = 0;
    loadHistory();
  });
  $("#hist-clear").addEventListener("click", async () => {
    if (!total && !items.length) {
      toast("当前暂无历史记录", "info");
      return;
    }
    const ok = await confirmDialog("确定清空全部检测历史记录吗？此操作不可撤销。", "清空全部");
    if (!ok) return;
    try {
      const res = await api.historyClear();
      selectedId = null;
      selectedRow = null;
      offset = 0;
      toast(`已清空 ${res.count ?? ""} 条历史记录`.trim(), "ok");
      await loadHistory();
    } catch (err) {
      toast(`清空失败：${err.message}`, "err");
    }
  });

  on("history:changed", () => {
    dirty = true;
    if (state.view === "history") loadHistory();
  });
  on("view", (v) => {
    if (v === "history" && dirty) loadHistory();
  });
  on("threshold", () => {
    if (items.length) renderList();
    if (selectedRow) renderDetail(selectedRow);
  });
}

export async function refreshHistory() {
  await loadHistory();
}

async function loadHistory() {
  if (loading) return;
  loading = true;
  const q = $("#hist-q").value.trim();
  const verdict = $("#hist-verdict").value;
  const kind = $("#hist-kind").value;
  try {
    const res = await api.history({ q, verdict, kind, limit: LIMIT, offset });
    dirty = false;
    total = res.total || 0;
    items = res.items || [];
    $("#hist-total").textContent = `共 ${total} 条记录`;
    renderList();
    renderPager();

    if (!items.length) {
      selectedId = null;
      selectedRow = null;
      renderEmptyDetail();
    } else if (selectedId && items.some((x) => x.id === selectedId)) {
      await selectHistory(selectedId, { silent: true });
    } else {
      await selectHistory(items[0].id, { silent: true });
    }
  } catch (err) {
    $("#hist-list").replaceChildren(h("p.err-line", `加载历史记录失败：${err.message}`));
  } finally {
    loading = false;
  }
}

function renderList() {
  const wrap = $("#hist-list");
  if (!items.length) {
    wrap.replaceChildren(
      h(
        "div.empty-block",
        h("p.empty-title", "暂无匹配的历史记录"),
        h("p.empty-desc", "执行单函数检测、文件扫描、Diff 扫描或补丁对比后，结果会自动保存在本地 SQLite 数据库中。"),
      ),
    );
    return;
  }

  const rows = items.map((it) => {
    const thr = it.threshold ?? state.threshold;
    const v = it.prob_vul != null ? verdictOf(it.prob_vul, state.threshold) : it.verdict || "neutral";
    const isSel = it.id === selectedId;
    return h(
      `tr.row${isSel ? ".is-selected" : ""}`,
      {
        tabindex: 0,
        onclick: () => selectHistory(it.id),
        onkeydown: (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            selectHistory(it.id);
          }
        },
      },
      h("td.num", `#${it.id}`),
      h(
        "td.t-title",
        h(
          "span",
          it.title || "未命名记录",
          it.has_explanation ? h("span.ex-dot", { title: "已生成 AI 漏洞解释" }) : null,
        ),
        it.snippet ? h("small", it.snippet) : null,
      ),
      h("td", h("span.kind-tag", KIND_LABELS[it.kind] || it.kind || "—")),
      h("td", it.prob_vul != null ? pcell(it.prob_vul, thr) : h("span.panel-meta", "—")),
      h("td", vbadge(v)),
      h("td.when", fmtTime(it.created_at)),
    );
  });

  wrap.replaceChildren(
    h(
      "table.dtable",
      h(
        "thead",
        h(
          "tr",
          h("th.num", "编号"),
          h("th", "标题 / 代码摘要"),
          h("th", "类型"),
          h("th", "漏洞概率"),
          h("th", "判定"),
          h("th", "检测时间"),
        ),
      ),
      h("tbody", rows),
    ),
  );
}

function renderPager() {
  const pager = $("#hist-pager");
  if (!total) {
    pager.replaceChildren(h("span", "0 条记录"), h("div.pager-btns"));
    return;
  }
  const start = offset + 1;
  const end = Math.min(offset + items.length, total);
  const prev = h(
    "button.btn.btn-sm",
    {
      type: "button",
      disabled: offset <= 0,
      onclick: () => {
        offset = Math.max(0, offset - LIMIT);
        loadHistory();
      },
    },
    "上一页",
  );
  const next = h(
    "button.btn.btn-sm",
    {
      type: "button",
      disabled: offset + LIMIT >= total,
      onclick: () => {
        offset += LIMIT;
        loadHistory();
      },
    },
    "下一页",
  );
  pager.replaceChildren(h("span.tnum", `第 ${start}–${end} 条 / 共 ${total} 条`), h("div.pager-btns", prev, next));
}

function renderEmptyDetail() {
  $("#hist-detail").replaceChildren(
    h(
      "div.empty-block",
      h("p.empty-title", "选择一条记录"),
      h("p.empty-desc", "查看当时的代码、判定和 AI 解释，或一键回放到对应视图并导出 Markdown 审计报告。"),
    ),
  );
}

export async function selectHistory(id, { silent = false } = {}) {
  selectedId = id;
  renderList();
  try {
    const row = await api.historyItem(id);
    row.result = parseMaybeJSON(row.result);
    row.explanation = parseMaybeJSON(row.explanation);
    selectedRow = row;
    renderDetail(row);
  } catch (err) {
    if (!silent) toast(`读取记录详情失败：${err.message}`, "err");
  }
}

function extractResultSource(row) {
  const res = row.result || {};
  if (res.inference_source) return res;
  if (res.after?.inference_source) return res.after;
  if (res.before?.inference_source) return res.before;
  const fnSrc = (res.functions || []).find((f) => f.inference_source || f.after?.inference_source);
  if (fnSrc) return fnSrc.inference_source ? fnSrc : fnSrc.after;
  return null;
}

function renderDetail(row) {
  const box = $("#hist-detail");
  const res = row.result || {};
  const expl = row.explanation;
  const thr = state.threshold;
  const v = row.prob_vul != null ? verdictOf(row.prob_vul, thr) : row.verdict || "neutral";
  const srcObj = extractResultSource(row);

  const head = h(
    "div.hd-head",
    h("h2.hd-title", `#${row.id} · ${row.title || "未命名记录"}`),
    h(
      "div.hd-meta",
      vbadge(v),
      row.prob_vul != null ? h("span.mono.tnum", `prob_vul ${fmtProb(row.prob_vul)}`) : null,
      row.threshold != null ? h("span.tnum", `记录阈值 ${fmtThr(row.threshold)}`) : null,
      h("span", KIND_LABELS[row.kind] || row.kind || "—"),
      row.num_lines != null ? h("span.tnum", `${row.num_lines} 行`) : null,
      h("span.tnum", fmtTime(row.created_at)),
      srcObj ? sourcePill(srcObj, { compact: true, fallbackBackend: state.health?.backend }) : null,
    ),
    h(
      "div.hd-actions",
      h("button.btn.btn-sm.btn-primary", { type: "button", onclick: () => replayRow(row) }, "回放到工作台"),
      h(
        "a.btn.btn-sm",
        {
          href: api.reportUrl(row.id),
          download: `vuldetect_report_${row.id}.md`,
        },
        "导出 Markdown 报告",
      ),
      h("button.btn.btn-sm.btn-danger-ghost", { type: "button", onclick: () => deleteRow(row) }, "删除"),
    ),
  );

  const bodyNodes = [];

  if (row.kind === "detect") {
    const topLines = res.top_suspicious_lines || [];
    if (topLines.length) {
      bodyNodes.push(
        h(
          "section",
          h("h3", "Top-5 注意力可疑行"),
          h(
            "ol.top-list",
            topLines.map((t) =>
              h(
                "li.top-item",
                h("span.rk", t.rank),
                h("span.ln", `L${t.line_no}`),
                h("code", (t.code || "").trim() || " "),
                h("span.sc", fmtScore(t.score)),
              ),
            ),
          ),
        ),
      );
    }
    const { scores, rawScores, top } = analysisMaps(res);
    bodyNodes.push(
      h("section", h("h3", "被测函数源码"), renderCodeBlock(row.code || "", { scores, rawScores, top, maxHeight: "280px" })),
    );
  } else if (row.kind === "compare") {
    const b = res.before || {};
    const a = res.after || {};
    bodyNodes.push(
      h(
        "section",
        h("h3", "修复前后概率对比"),
        h(
          "p.panel-meta.tnum",
          `修复前 ${fmtProb(b.prob_vul)} → 修复后 ${fmtProb(a.prob_vul)} · 变化 Δ ${fmtDelta(res.delta)}`,
        ),
        row.code && row.code_after ? renderUnified(row.code, row.code_after) : renderCodeBlock(row.code || "", { maxHeight: "260px" }),
      ),
    );
  } else if (row.kind === "file") {
    const fns = res.functions || [];
    bodyNodes.push(
      h(
        "section",
        h("h3", `文件函数扫描概览（${fns.length} 个函数）`),
        fns.length
          ? h(
              "ol.top-list",
              fns.slice(0, 10).map((f, idx) =>
                h(
                  "li.top-item",
                  h("span.rk", idx + 1),
                  h("span.ln", `L${f.start_line}`),
                  h("code", f.name || "fn"),
                  h("span.sc", fmtProb(f.prob_vul)),
                ),
              ),
            )
          : h("p.panel-meta", "无函数明细"),
      ),
      h("section", h("h3", "源文件内容"), renderCodeBlock(row.code || "", { maxHeight: "240px" })),
    );
  } else if (row.kind === "diff") {
    const fns = res.functions || [];
    bodyNodes.push(
      h(
        "section",
        h("h3", `变更函数风险概览（${fns.length} 个函数）`),
        fns.length
          ? h(
              "ol.top-list",
              fns.slice(0, 10).map((f, idx) =>
                h(
                  "li.top-item",
                  h("span.rk", idx + 1),
                  h("span.ln", f.status || ""),
                  h("code", `${f.file || ""} · ${f.name || ""}`),
                  h("span.sc", fmtDelta(f.delta)),
                ),
              ),
            )
          : h("p.panel-meta", "无变更函数明细"),
      ),
      h("section", h("h3", "Unified Diff 补丁"), renderCodeBlock(row.code || "", { maxHeight: "240px" })),
    );
  }

  if (expl) {
    const cwes = (expl.cwe_candidates || []).map((c) => `${c.cwe_id}${c.name ? ` ${c.name}` : ""}`).join("、");
    bodyNodes.push(
      h(
        "section",
        h("h3", `AI 漏洞解释（${expl.mode_used === "llm" ? "大模型" : "内置规则引擎"} · ${expl.risk_level || "—"}）`),
        cwes ? h("p.panel-meta", { style: { marginBottom: "8px" } }, `CWE 归类：${cwes}`) : null,
        h("div.md", { html: renderMarkdown(expl.markdown || expl.root_cause || expl.verdict_summary || "") }),
      ),
    );
  } else {
    bodyNodes.push(
      h(
        "section",
        h("h3", "AI 漏洞解释"),
        h("p.panel-meta", "该记录尚未生成 AI 解释；可点击上方「回放到工作台」后生成解释并自动归档。"),
      ),
    );
  }

  box.replaceChildren(head, h("div.hd-body", bodyNodes));
}

function replayRow(row) {
  const res = row.result || {};
  if (row.kind === "detect") {
    location.hash = "#detect";
    applyDetectResult(res, row.code || "", {
      history_id: row.id,
      title: row.title || "",
      explanation: row.explanation || null,
    });
    toast(`已回放记录 #${row.id} 到单函数检测`, "ok", 2400);
  } else if (row.kind === "compare") {
    location.hash = "#compare";
    applyCompareResult(row.code || "", row.code_after || "", res);
    toast(`已回放记录 #${row.id} 到补丁对比`, "ok", 2400);
  } else if (row.kind === "file") {
    location.hash = "#scan";
    applyFileResult(row.code || "", res, row.id);
    toast(`已回放记录 #${row.id} 到文件扫描`, "ok", 2400);
  } else if (row.kind === "diff") {
    location.hash = "#scan";
    applyDiffResult(row.code || "", res);
    toast(`已回放记录 #${row.id} 到 Diff 扫描`, "ok", 2400);
  }
}

async function deleteRow(row) {
  const ok = await confirmDialog(`确定删除记录 #${row.id}「${row.title || "未命名"}」吗？`, "删除");
  if (!ok) return;
  try {
    await api.historyDelete(row.id);
    if (selectedId === row.id) {
      selectedId = null;
      selectedRow = null;
    }
    toast(`已删除记录 #${row.id}`, "ok", 2200);
    if (items.length <= 1 && offset > 0) offset = Math.max(0, offset - LIMIT);
    await loadHistory();
  } catch (err) {
    toast(`删除失败：${err.message}`, "err");
  }
}
