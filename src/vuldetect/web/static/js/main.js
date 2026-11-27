// Application entrypoint: router, theme switcher, global shortcuts, runtime health & model cards.

import { api } from "./api.js";
import { state, emit } from "./store.js";
import { $, $$, h } from "./ui.js";
import { initDetect, runDetect } from "./detect.js";
import { initScan, runScan } from "./scan.js";
import { initCompare, runCompare } from "./compare.js";
import { initExplain } from "./explain.js";
import { initCases } from "./cases.js";
import { initHistory } from "./history.js";
import { initSettings, openSettings, llmStatusText } from "./settings.js";

const VIEWS = new Set(["detect", "scan", "compare", "history"]);
let pollTimer = null;

function initTheme() {
  $("#theme-toggle").addEventListener("click", () => {
    const cur =
      document.documentElement.dataset.theme ||
      (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("vuldetect.theme", next);
    } catch {
      /* ignore */
    }
  });
}

function syncRoute() {
  const raw = (location.hash || "#detect").slice(1).trim();
  const view = VIEWS.has(raw) ? raw : "detect";
  state.view = view;
  $$(".view[data-view]").forEach((sec) => {
    sec.hidden = sec.dataset.view !== view;
  });
  $$(".nav-item[data-view]").forEach((link) => {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  emit("view", view);
}

function initShortcuts() {
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented) return;
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      if (document.querySelector("dialog[open]")) return;
      e.preventDefault();
      if (state.view === "detect") runDetect();
      else if (state.view === "scan") runScan();
      else if (state.view === "compare") runCompare();
    }
  });
}

function shortBackbone(name) {
  if (!name) return "UniXcoder";
  if (name.toLowerCase().includes("unixcoder")) return "UniXcoder-base";
  return name.split("/").pop();
}

export function renderHealth() {
  const box = $("#health");
  if (!box) return;
  const hp = state.health;
  if (!hp) {
    box.replaceChildren(
      h("span.dot", { "data-state": "err" }),
      h("span.health-text", "无法连接检测后端，请确认服务已启动"),
    );
    return;
  }

  if (hp.model_loading) {
    box.replaceChildren(
      h("span.dot", { "data-state": "warn" }),
      h("span.health-text", "检测模型正在初始化…"),
    );
    return;
  }

  if (hp.load_error) {
    box.replaceChildren(
      h("span.dot", { "data-state": "err" }),
      h("span.health-text", `模型加载异常：${hp.load_error}`),
    );
    return;
  }

  const backend = hp.backend || (hp.inference_mode ? "colab" : "local");
  let dotState = "ok";
  let badgeTone = "ok";
  let runtimeLabel = "";

  if (backend === "colab") {
    if (hp.colab_connected) {
      dotState = "ok";
      badgeTone = "ok";
      const gpu = hp.colab_gpu_name ? ` · ${hp.colab_gpu_name}` : "";
      runtimeLabel = `Colab GPU 已连接 (${hp.colab_session || "active"}${gpu})`;
    } else {
      dotState = "info";
      badgeTone = "info";
      const cacheCount = hp.demo_cache_size ?? 20;
      runtimeLabel = `Colab 远端模式 · ${cacheCount}例真实缓存 + 静态预览`;
    }
  } else {
    dotState = hp.model_loaded ? "ok" : "warn";
    badgeTone = "local";
    runtimeLabel = `本地模型 (${hp.device || "cpu"})`;
  }

  const llm = llmStatusText();
  const strat = hp.strategy || "Head+Tail (256+256)";

  box.replaceChildren(
    h("span.dot", { "data-state": dotState }),
    h("span.runtime-badge", { "data-tone": badgeTone }, runtimeLabel),
    h(
      "span.health-text",
      h("span.health-sep", "·"),
      h("b", shortBackbone(hp.backbone)),
      ` (${strat})`,
      h("span.health-sep", "·"),
      llm.text,
    ),
  );
}

function renderModel() {
  const kv = $("#model-kv");
  if (!kv) return;
  const m = state.model || {};
  const hp = state.health || {};
  const backend = m.backend || hp.backend || (hp.inference_mode ? "colab" : "local");
  const connected = m.colab_connected ?? hp.colab_connected;
  const session = m.colab_session ?? hp.colab_session;

  let backendText = "Colab 远端桥接";
  if (backend === "colab") {
    backendText = connected ? `Colab GPU (${session || "已连接"})` : `Colab 缓存 (${hp.demo_cache_size ?? 20}例)`;
  } else {
    backendText = `本地 (${m.device || hp.device || "cpu"})`;
  }

  const f1 = m.test_metrics?.f1 != null ? (+m.test_metrics.f1).toFixed(4) : "—";
  const auc = m.test_metrics?.roc_auc != null ? (+m.test_metrics.roc_auc).toFixed(4) : "—";
  const backbone = m.backbone_name || hp.backbone || "microsoft/unixcoder-base";
  const strategy = m.strategy_label || m.strategy || hp.strategy || "Head+Tail (256+256)";

  const rows = [
    ["推理后端", backendText, backendText],
    ["骨干网络", shortBackbone(backbone), backbone],
    ["截断策略", strategy, strategy],
    ["测试 F1", f1, f1],
    ["测试 AUC", auc, auc],
  ];
  kv.replaceChildren(...rows.flatMap(([k, v, title]) => [h("dt", k), h("dd.tnum", { title: String(title) }, String(v))]));
}

export async function refreshRuntimeStatus() {
  clearTimeout(pollTimer);
  try {
    const [hp, mod] = await Promise.all([
      api.health(),
      state.model ? Promise.resolve(state.model) : api.model().catch(() => null),
    ]);
    state.health = hp;
    if (mod) state.model = mod;
    renderHealth();
    renderModel();
    emit("health", hp);
    if (hp.model_loading) {
      pollTimer = setTimeout(refreshRuntimeStatus, 2500);
    } else if (!state.model) {
      state.model = await api.model().catch(() => null);
      renderModel();
    }
    return hp;
  } catch {
    state.health = null;
    renderHealth();
    return null;
  }
}

function boot() {
  initTheme();
  initDetect();
  initScan();
  initCompare();
  initExplain();
  initCases();
  initHistory();
  initSettings(() => renderHealth());
  initShortcuts();

  const healthBox = $("#health");
  healthBox.setAttribute("tabindex", "0");
  healthBox.setAttribute("title", "点击查看推理后端与 Colab 远端状态");
  healthBox.addEventListener("click", () => openSettings());
  healthBox.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openSettings();
    }
  });

  window.addEventListener("hashchange", syncRoute);
  syncRoute();
  refreshRuntimeStatus();
}

boot();
