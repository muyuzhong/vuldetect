// Runtime status (Colab Remote GPU / Demo Cache / Local) + LLM settings modal.
// LLM API keys live in localStorage or session memory only; never persisted on backend.

import { api } from "./api.js";
import { state, on, emit } from "./store.js";
import { $, h, toast, copyText } from "./ui.js";

const KEY = "vuldetect.llm";
const MODE_KEY = "vuldetect.llm.store";
const DEFAULT_ATTACH_CMD = "VULDETECT_COLAB_SESSION=<name> uv run python scripts/run_web.py";
let memory = null; // session-only config
let openDialogFn = null;

function readLocal() {
  try {
    return JSON.parse(localStorage.getItem(KEY) || "null");
  } catch {
    return null;
  }
}

export function storeMode() {
  try {
    return localStorage.getItem(MODE_KEY) === "session" ? "session" : "local";
  } catch {
    return "session";
  }
}

export function getLLMConfig() {
  const cfg = storeMode() === "session" ? memory : readLocal();
  if (!cfg) return null;
  const out = {};
  for (const k of ["api_key", "base_url", "model"]) if (cfg[k] && String(cfg[k]).trim()) out[k] = String(cfg[k]).trim();
  return Object.keys(out).length ? out : null;
}

function save(cfg, mode) {
  try {
    localStorage.setItem(MODE_KEY, mode);
    if (mode === "local") {
      localStorage.setItem(KEY, JSON.stringify(cfg));
      memory = null;
    } else {
      localStorage.removeItem(KEY);
      memory = cfg;
    }
  } catch {
    memory = cfg;
  }
}

function fieldsCfg() {
  return {
    api_key: $("#llm-key").value.trim(),
    base_url: $("#llm-base").value.trim(),
    model: $("#llm-model").value.trim(),
  };
}

export function llmStatusText() {
  const c = getLLMConfig();
  if (c?.api_key) return { text: `大模型 · ${c.model || state.health?.llm_model || "默认模型"}（本地密钥）`, ok: true };
  if (state.health?.llm_env_configured) return { text: `大模型 · ${state.health.llm_model || "已配置"}（环境变量）`, ok: true };
  return { text: "解释引擎 · 内置规则", ok: false };
}

function renderColabRuntimeCard() {
  const kv = $("#colab-runtime-kv");
  const cmdEl = $("#colab-attach-cmd");
  if (!kv) return;
  const hp = state.health;

  if (!hp) {
    kv.replaceChildren(h("dt", "连接状态"), h("dd", "尚未连接后端服务"));
    if (cmdEl) cmdEl.textContent = DEFAULT_ATTACH_CMD;
    return;
  }

  const backend = hp.backend || (hp.inference_mode ? "colab" : "local");
  const mode = hp.inference_mode || (backend === "colab" ? "demo_cache_preview" : "local");
  const cacheSize = hp.demo_cache_size ?? 20;

  let backendDesc = "";
  let modeDesc = "";
  let sessionNode = null;

  if (backend === "colab") {
    backendDesc = "Colab 远端桥接模式（零本地 PyTorch 权重加载）";
    modeDesc =
      mode === "colab_gpu" || hp.colab_connected
        ? "Colab GPU 实时神经推理 + 真实案例缓存"
        : `${cacheSize} 例 UniXcoder 预计算缓存 + 静态启发式预览`;
    if (hp.colab_connected) {
      const gpuInfo = hp.colab_gpu_name ? ` · ${hp.colab_gpu_name}` : "";
      sessionNode = h("span.runtime-badge", { "data-tone": "ok" }, `已连接 (${hp.colab_session || "active"}${gpuInfo})`);
    } else if (hp.colab_session) {
      sessionNode = h(
        "span.runtime-badge",
        { "data-tone": "warn", title: hp.colab_error || "" },
        `会话未就绪 (${hp.colab_session})`,
      );
    } else {
      sessionNode = h("span.runtime-badge", { "data-tone": "info" }, "未挂载远端会话（按需连接）");
    }
  } else {
    backendDesc = `本地 PyTorch 模型（${hp.device || "cpu"}）`;
    modeDesc = hp.model_loaded ? "本地 UniXcoder 实时推理" : "正在初始化本地模型…";
    sessionNode = h("span.panel-meta", "当前为显式本地模式（VULDETECT_BACKEND=local）");
  }

  const rows = [
    ["当前推理后端", h("span", backendDesc)],
    ["运行模式", h("span", modeDesc)],
    ["Colab 会话状态", sessionNode],
    ["真实案例缓存", h("span.tnum", `${cacheSize} 例 UniXcoder 真实推理结果（Devign / CVE / Juliet）`)],
  ];
  if (hp.colab_error) {
    rows.push(["远端诊断提示", h("span.mono", { style: { fontSize: "11px" } }, hp.colab_error)]);
  }

  kv.replaceChildren(...rows.flatMap(([k, v]) => [h("dt", k), h("dd", v)]));

  if (cmdEl) {
    cmdEl.textContent = hp.colab_session
      ? `VULDETECT_COLAB_SESSION=${hp.colab_session} uv run python scripts/run_web.py`
      : DEFAULT_ATTACH_CMD;
  }
}

export function openSettings() {
  openDialogFn?.();
}

export function initSettings(onChange) {
  const dlg = $("#settings-modal");
  dlg.setAttribute("closedby", "any");
  const result = $("#llm-test-result");

  const open = () => {
    const c = (storeMode() === "session" ? memory : readLocal()) || {};
    $("#llm-key").value = c.api_key || "";
    $("#llm-base").value = c.base_url || "";
    $("#llm-model").value = c.model || "";
    $("#llm-key").type = "password";
    $("#llm-key-show").textContent = "显示";
    document.querySelector(`input[name="llm-store"][value="${storeMode()}"]`).checked = true;
    result.textContent = "";
    result.className = "test-result";
    const hp = state.health;
    const note = $("#env-note");
    if (hp?.llm_env_configured) {
      note.hidden = false;
      note.textContent = `服务端已通过环境变量配置大模型（${hp.llm_model || "默认模型"}）。此处留空即使用服务端配置；填写则仅对本浏览器的请求生效。`;
    } else {
      note.hidden = true;
    }
    $("#llm-base").placeholder = hp?.llm_base_url || "https://api.openai.com/v1";
    $("#llm-model").placeholder = hp?.llm_model || "gpt-4o-mini";
    renderColabRuntimeCard();
    if (!dlg.open) dlg.showModal();
  };
  openDialogFn = open;

  $("#open-settings").addEventListener("click", open);
  dlg.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => dlg.close()));

  $("#colab-copy-cmd").addEventListener("click", async () => {
    const cmd = $("#colab-attach-cmd").textContent || DEFAULT_ATTACH_CMD;
    await copyText(cmd);
    toast("Colab 远端挂载命令已复制", "ok", 2400);
  });

  $("#colab-refresh").addEventListener("click", async () => {
    const btn = $("#colab-refresh");
    btn.disabled = true;
    try {
      const hp = await api.health();
      state.health = hp;
      emit("health", hp);
      renderColabRuntimeCard();
      onChange?.();
      toast("推理后端状态已刷新", "ok", 2000);
    } catch (err) {
      toast(`状态刷新失败：${err.message}`, "err");
    } finally {
      btn.disabled = false;
    }
  });

  $("#llm-key-show").addEventListener("click", () => {
    const k = $("#llm-key");
    k.type = k.type === "password" ? "text" : "password";
    $("#llm-key-show").textContent = k.type === "password" ? "显示" : "隐藏";
  });

  $("#llm-save").addEventListener("click", () => {
    const mode = document.querySelector('input[name="llm-store"]:checked').value;
    save(fieldsCfg(), mode);
    dlg.close();
    toast(mode === "local" ? "已保存到本机浏览器" : "已保存到本次会话内存，刷新后清除", "ok");
    onChange?.();
  });

  $("#llm-clear").addEventListener("click", () => {
    try {
      localStorage.removeItem(KEY);
    } catch {
      /* ignore */
    }
    memory = null;
    $("#llm-key").value = "";
    $("#llm-base").value = "";
    $("#llm-model").value = "";
    result.textContent = "已清除本地保存的大模型配置";
    result.className = "test-result ok";
    onChange?.();
  });

  $("#llm-test").addEventListener("click", async () => {
    const btn = $("#llm-test");
    btn.disabled = true;
    result.className = "test-result";
    result.textContent = "正在测试连接…";
    try {
      const c = fieldsCfg();
      const body = {};
      for (const k of Object.keys(c)) if (c[k]) body[k] = c[k];
      const r = await api.llmTest(body);
      if (r.ok) {
        result.className = "test-result ok";
        result.textContent = `连接成功 · ${r.model || "—"} · ${r.latency_ms != null ? Math.round(r.latency_ms) + " ms" : ""}`;
      } else {
        result.className = "test-result err";
        result.textContent = `连接失败：${r.error || "未知错误"}`;
      }
    } catch (err) {
      result.className = "test-result err";
      result.textContent = `连接失败：${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  // light dismiss fallback where closedby is unsupported
  lightDismissFallback(dlg);
  on("health", () => {
    renderColabRuntimeCard();
    onChange?.();
  });
}

export function lightDismissFallback(dialog) {
  if ("closedBy" in HTMLDialogElement.prototype) return;
  const outside = (e) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  dialog.addEventListener("pointerdown", (e) => {
    pressedOutside = outside(e);
  });
  dialog.addEventListener("pointerup", (e) => {
    if (pressedOutside && outside(e)) dialog.close();
  });
}
