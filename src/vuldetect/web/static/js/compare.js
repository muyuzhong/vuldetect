// View 4: patch comparison (side-by-side diff + probability drop) for CVE pairs or custom input.

import { api } from "./api.js";
import { state, on, emit } from "./store.js";
import {
  $, h, fmtProb, fmtDelta, fmtThr, fmtScore, verdictOf, verdictText, toast, setBusy, clamp,
  diffLines, alignRows, highlightLines, analysisMaps, escapeHtml, sourcePill, previewBanner,
} from "./ui.js";

let pairs = [];
let pairsPromise = null;
let last = null; // {before, after, result, title}

export function initCompare() {
  $("#compare-run").addEventListener("click", () => runCompare());
  $("#pair-select").addEventListener("change", (e) => {
    if (e.target.value) loadPair(e.target.value, true);
  });
  $("#compare-edit-btn").addEventListener("click", () => showEdit(true));
  $("#diff-heat").addEventListener("change", (e) => $("#sbs").classList.toggle("sbs-off", !e.target.checked));
  ["#cmp-before", "#cmp-after"].forEach((sel) =>
    $(sel).addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runCompare();
      }
    }),
  );
  ["#cmp-before", "#cmp-after"].forEach((sel) => $(sel).addEventListener("input", updateMeta));
  on("threshold", () => last && renderResult());
  on("compare:load", (d) => {
    $("#pair-select").value = "";
    setCodes(d.before, d.after);
    last = null;
    showEdit(true);
    if (d.run) runCompare(d.title);
  });
  ensurePairs();
}

function ensurePairs() {
  if (pairsPromise) return pairsPromise;
  pairsPromise = (async () => {
    try {
      pairs = await api.pairs();
      const sel = $("#pair-select");
      sel.replaceChildren(h("option", { value: "" }, "自定义输入"));
      for (const p of pairs) {
        if (!p.before_case_id || !p.after_case_id) continue;
        const label = `${p.cve_id && p.cve_id !== "None" ? p.cve_id : p.pair_group} · ${p.project || ""}（${fmtProb(p.prob_before)} → ${fmtProb(p.prob_after)}）`;
        sel.append(h("option", { value: p.pair_group }, label));
      }
    } catch (err) {
      pairsPromise = null;
      toast(`真实 CVE 补丁对加载失败：${err.message}`, "err");
    }
  })();
  return pairsPromise;
}

export async function loadPair(group, run = true) {
  if (!pairs.length) await ensurePairs();
  const p = pairs.find((x) => x.pair_group === group);
  if (!p) return;
  $("#pair-select").value = group;
  try {
    const [b, a] = await Promise.all([api.caseById(p.before_case_id), api.caseById(p.after_case_id)]);
    setCodes(b.code, a.code);
    showEdit(true);
    if (run) await runCompare(`${p.cve_id && p.cve_id !== "None" ? p.cve_id + " " : ""}补丁对比`);
  } catch (err) {
    toast(`载入补丁对失败：${err.message}`, "err");
  }
}

function setCodes(before, after) {
  $("#cmp-before").value = before || "";
  $("#cmp-after").value = after || "";
  updateMeta();
}

function updateMeta() {
  const n = (s) => (s ? s.split("\n").length : 0);
  $("#cmp-before-meta").textContent = `${n($("#cmp-before").value)} 行`;
  $("#cmp-after-meta").textContent = `${n($("#cmp-after").value)} 行`;
}

function showEdit(edit) {
  $("#compare-edit").hidden = !edit;
  $("#diff-panel").hidden = edit || !last;
  $("#prob-drop").hidden = !last;
  if (!last) {
    const nb = $("#compare-notice");
    nb.hidden = true;
    nb.replaceChildren();
  }
}

export async function runCompare(title) {
  const before = $("#cmp-before").value;
  const after = $("#cmp-after").value;
  if (!before.trim() || !after.trim()) {
    toast("请同时提供修复前与修复后的代码，或从下拉框选择真实 CVE 补丁对", "info");
    return;
  }
  const btn = $("#compare-run");
  if (btn.disabled) return;
  setBusy(btn, true);
  try {
    const sel = $("#pair-select");
    const t =
      typeof title === "string"
        ? title
        : sel.value
          ? sel.options[sel.selectedIndex].text.split("（")[0].trim() + " 补丁对比"
          : undefined;
    const result = await api.compare({ code_before: before, code_after: after, threshold: state.threshold, top_k: 5, title: t, save: true });
    applyResult(before, after, result);
    emit("history:changed");
  } catch (err) {
    toast(`对比失败：${err.message}`, "err", 6000);
  } finally {
    setBusy(btn, false);
  }
}

export function applyResult(before, after, result) {
  setCodes(before, after);
  last = { before, after, result };
  renderResult();
  showEdit(false);
}

function renderResult() {
  const { before, after, result } = last;
  const t = state.threshold;
  const pb = +result.before.prob_vul;
  const pa = +result.after.prob_vul;
  const vb = verdictOf(pb, t);
  const va = verdictOf(pa, t);
  const d = pa - pb;

  $("#drop-before-num").textContent = fmtProb(pb);
  $("#drop-after-num").textContent = fmtProb(pa);
  const setV = (el, v) => {
    el.className = `vbadge v-${v}`;
    el.textContent = verdictText(v);
  };
  setV($("#drop-before-v"), vb);
  setV($("#drop-after-v"), va);
  const dn = $("#drop-delta");
  dn.textContent = fmtDelta(d);
  dn.className = `drop-delta-num tnum ${d < 0 ? "delta-down" : d > 0 ? "delta-up" : ""}`;
  const rel = pb > 0 ? Math.abs(d / pb) * 100 : 0;
  $("#drop-change").textContent =
    vb !== va
      ? `判定翻转：${verdictText(vb)} → ${verdictText(va)}`
      : `${d < 0 ? "风险下降" : d > 0 ? "风险上升" : "无变化"} ${rel.toFixed(1)}% · 判定保持${verdictText(va)}`;

  const pill = sourcePill(result.inference_source ? result : result.after || result.before, {
    compact: true,
    fallbackBackend: state.health?.backend,
  });
  $("#compare-source").replaceChildren(...(pill ? [pill] : []));

  const banner = previewBanner(
    result.preview_notice ? result : result.after?.preview_notice ? result.after : result.before,
  );
  const noticeBox = $("#compare-notice");
  if (banner) {
    noticeBox.hidden = false;
    noticeBox.replaceChildren(banner);
  } else {
    noticeBox.hidden = true;
    noticeBox.replaceChildren();
  }

  $("#drop-pt-before").style.left = `${clamp(pb, 0, 1) * 100}%`;
  $("#drop-pt-after").style.left = `${clamp(pa, 0, 1) * 100}%`;
  const lo = Math.min(pb, pa);
  const span = $("#drop-span");
  span.style.left = `${lo * 100}%`;
  span.style.width = `${Math.abs(d) * 100}%`;
  $("#drop-thr").style.left = `${t * 100}%`;
  $("#drop-thr").title = `阈值 ${fmtThr(t)}`;
  $("#drop-pt-before").title = `修复前 ${fmtProb(pb)}`;
  $("#drop-pt-after").title = `修复后 ${fmtProb(pa)}`;

  renderSideBySide(before, after, result, vb, va);
}

function renderSideBySide(before, after, result, vb, va) {
  const A = before.replace(/\r\n?/g, "\n").split("\n");
  const B = after.replace(/\r\n?/g, "\n").split("\n");
  const HA = highlightLines(A.join("\n"));
  const HB = highlightLines(B.join("\n"));
  const rows = alignRows(diffLines(A, B));
  const ma = analysisMaps(result.before);
  const mb = analysisMaps(result.after);
  let dels = 0;
  let adds = 0;

  const cell = (idx, H, maps, kind) => {
    if (idx === null) return `<div class="cb-line is-empty"><span class="cb-ln"></span><span class="cb-tx"> </span></div>`;
    const no = idx + 1;
    const s = maps.scores.get(no);
    const raw = maps.rawScores.get(no);
    const rank = maps.top.get(no);
    const cls = ["cb-line"];
    if (s !== undefined && s > 0) cls.push("is-heat");
    if (rank) cls.push("is-top");
    if (kind) cls.push(kind);
    const tips = [];
    if (rank) tips.push(`Top-${rank} 可疑行`);
    if (raw !== undefined && raw > 0) tips.push(`注意力 ${fmtScore(raw)}`);
    const tip = tips.length ? ` title="${escapeHtml(tips.join(" · "))}"` : "";
    return `<div class="${cls.join(" ")}"${s !== undefined && s > 0 ? ` style="--s:${s.toFixed(3)}"` : ""}${tip}><span class="cb-ln">${no}</span><span class="cb-tx">${H[idx] || " "}</span></div>`;
  };

  const left = [];
  const right = [];
  for (const r of rows) {
    const chg = r.kind === "chg";
    if (chg && r.left !== null) dels++;
    if (chg && r.right !== null) adds++;
    left.push(cell(r.left, HA, ma, chg ? "is-del" : ""));
    right.push(cell(r.right, HB, mb, chg ? "is-add" : ""));
  }
  const head = (label, pred, v) =>
    h(
      "div.sbs-head",
      h("b", label),
      h("span.tnum", `prob ${fmtProb(pred.prob_vul)}`),
      h(`span.vbadge.v-${v}`, verdictText(v)),
      h("span.spacer"),
      sourcePill(pred, { compact: true, fallbackBackend: state.health?.backend }),
    );
  const sbs = $("#sbs");
  sbs.classList.toggle("sbs-off", !$("#diff-heat").checked);
  sbs.replaceChildren(
    h("div.sbs-col", head("修复前", result.before, vb), h("div.sbs-body", h("div.cb-inner", { html: left.join("") }))),
    h("div.sbs-col", head("修复后", result.after, va), h("div.sbs-body", h("div.cb-inner", { html: right.join("") }))),
  );
  $("#diff-stats").textContent = `删除 ${dels} 行 · 新增 ${adds} 行${result.history_id ? ` · 记录 #${result.history_id}` : ""}`;
}
