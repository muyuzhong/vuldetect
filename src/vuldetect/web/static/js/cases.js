// View 3: case library drawer (20 curated cases grouped by category, with category filter tabs).

import { api } from "./api.js";
import { state, on } from "./store.js";
import { loadCode, runDetect } from "./detect.js";
import { lightDismissFallback } from "./settings.js";
import { $, h, fmtProb, verdictOf, verdictText, normLabel, toast } from "./ui.js";

const GROUPS = [
  { key: "Devign_TP", label: "Devign 真阳性", short: "Devign TP", desc: "真实漏洞，模型正确检出" },
  { key: "Devign_TP_LongCode_Rescued", label: "超长函数挽回", short: "超长挽回", desc: "Head+Tail 截取保住尾部漏洞" },
  { key: "CVE_Patch_Before", label: "真实 CVE 修复前", short: "CVE 修复前", desc: "补丁前的漏洞版本" },
  { key: "CVE_Patch_After", label: "真实 CVE 修复后", short: "CVE 修复后", desc: "官方补丁后的版本" },
  { key: "Juliet_CWE_TP", label: "Juliet 漏洞用例", short: "Juliet 漏洞", desc: "NIST 标准 CWE 测试集" },
  { key: "Juliet_CWE_TN", label: "Juliet 安全用例", short: "Juliet 安全", desc: "对应的修复对照" },
  { key: "Devign_FP", label: "Devign 误报", short: "误报 FP", desc: "安全代码被判为漏洞" },
  { key: "Devign_FN", label: "Devign 漏报", short: "漏报 FN", desc: "漏洞未被检出，模型局限" },
  { key: "Devign_TN", label: "Devign 真阴性", short: "真阴性 TN", desc: "安全代码正确放行" },
];

let cases = null;
let filter = "";
let activeCat = "";

export function initCases() {
  const dlg = $("#cases-drawer");
  dlg.setAttribute("closedby", "any");
  lightDismissFallback(dlg);
  dlg.querySelector("[data-close]").addEventListener("click", () => dlg.close());
  $("#open-cases").addEventListener("click", () => openCases());
  $("#cases-q").addEventListener("input", (e) => {
    filter = e.target.value.trim().toLowerCase();
    render();
  });
  on("threshold", () => cases && render());
}

export async function openCases() {
  const dlg = $("#cases-drawer");
  if (!dlg.open) dlg.showModal();
  $("#cases-q").focus();
  if (cases) return render();
  try {
    const res = await api.cases();
    cases = res.cases || [];
    renderCats();
    render();
  } catch (err) {
    $("#cases-body").replaceChildren(
      h("p.err-line", `案例加载失败：${err.message}`),
      h("button.btn.btn-sm", { type: "button", onclick: () => openCases() }, "重试"),
    );
  }
}

function renderCats() {
  const host = $("#cases-cats");
  if (!host || !cases) return;
  const counts = new Map();
  for (const c of cases) counts.set(c.category, (counts.get(c.category) || 0) + 1);
  const tabs = [{ key: "", short: "全部", count: cases.length }];
  for (const g of GROUPS) {
    const n = counts.get(g.key);
    if (n) tabs.push({ key: g.key, short: g.short || g.label, count: n });
  }
  host.replaceChildren(
    ...tabs.map((tab) =>
      h(
        "button.cat-tab",
        {
          type: "button",
          role: "tab",
          "aria-selected": String(activeCat === tab.key),
          onclick: () => {
            activeCat = tab.key;
            renderCats();
            render();
          },
        },
        tab.short,
        h("span.tnum", String(tab.count)),
      ),
    ),
  );
}

function matches(c) {
  if (activeCat && c.category !== activeCat) return false;
  if (!filter) return true;
  return [c.title, c.project, c.cve_id, c.cwe_id, c.case_id, c.category].some(
    (v) => v && String(v).toLowerCase().includes(filter),
  );
}

function render() {
  const t = state.threshold;
  const body = $("#cases-body");
  const known = new Set(GROUPS.map((g) => g.key));
  const extra = [...new Set(cases.map((c) => c.category).filter((k) => !known.has(k)))].map((k) => ({ key: k, label: k, desc: "" }));
  const groups = [...GROUPS, ...extra]
    .map((g) => ({ ...g, items: cases.filter((c) => c.category === g.key && matches(c)) }))
    .filter((g) => g.items.length);
  if (!groups.length) {
    body.replaceChildren(h("p.loading-line", "没有匹配的案例"));
    return;
  }
  body.replaceChildren(
    ...groups.map((g) =>
      h(
        "section.case-group",
        h("div.case-group-head", h("h3", g.label), h("span.tnum", `${g.items.length}`), h("span.grp-desc", g.desc)),
        g.items.map((c) => caseItem(c, t)),
      ),
    ),
  );
}

function caseItem(c, t) {
  const gt = normLabel(c.ground_truth);
  const pv = verdictOf(c.prob_vul, t);
  const ok = gt ? gt === pv : null;
  const meta = [c.project, c.cve_id, c.cwe_id].filter((x) => x && x !== "None");
  const isPair = c.pair_group && c.pair_group !== "None";
  return h(
    "article.case-item",
    h("div", h("p.case-title", c.title)),
    h(
      "div.case-actions",
      h("button.btn.btn-sm.btn-primary", { type: "button", onclick: () => loadCase(c) }, "载入并检测"),
      isPair
        ? h(
            "button.btn.btn-sm",
            {
              type: "button",
              onclick: async () => {
                $("#cases-drawer").close();
                location.hash = "#compare";
                const { loadPair } = await import("./compare.js");
                loadPair(c.pair_group, true);
              },
            },
            "补丁对比",
          )
        : null,
    ),
    h(
      "div.case-meta",
      meta.map((m) => h("span.mono", m)),
      c.num_lines ? h("span.tnum", `${c.num_lines} 行`) : null,
      h(
        "span.case-badges",
        h(`span.gt-badge.v-${gt || "neutral"}`, h("i", "真值"), gt ? verdictText(gt) : "—"),
        h(`span.gt-badge.v-${pv}`, h("i", "预测"), `${verdictText(pv)} ${fmtProb(c.prob_vul)}`),
        ok === null ? null : h(`span.match-tag.${ok ? "ok" : "miss"}`, ok ? "一致" : "不一致"),
      ),
    ),
  );
}

async function loadCase(c) {
  try {
    const full = await api.caseById(c.case_id);
    $("#cases-drawer").close();
    location.hash = "#detect";
    loadCode(full.code, { title: full.title, caseInfo: full, filename: `${full.project || "case"} · ${full.case_id}.c` });
    await runDetect({ source: "demo" });
  } catch (err) {
    toast(`载入案例失败：${err.message}`, "err");
  }
}
