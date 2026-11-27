// Shared DOM helpers, formatting, C tokenizer, line diff and read-only code blocks.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/** Tiny hyperscript: h("div.cls#id", {attrs}, ...children) */
export function h(tag, attrs, ...children) {
  const m = tag.match(/^([a-z0-9-]+)?((?:[.#][\w-]+)*)$/i);
  const el = document.createElement((m && m[1]) || "div");
  if (m && m[2]) {
    for (const part of m[2].match(/[.#][\w-]+/g)) {
      if (part[0] === ".") el.classList.add(part.slice(1));
      else el.id = part.slice(1);
    }
  }
  if (attrs && (typeof attrs !== "object" || attrs instanceof Node || Array.isArray(attrs))) {
    children.unshift(attrs);
    attrs = null;
  }
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") {
      for (const [sk, sv] of Object.entries(v)) el.style.setProperty(sk, sv);
    } else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  appendChildren(el, children);
  return el;
}

function appendChildren(el, children) {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) appendChildren(el, c);
    else el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

export function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const fmtProb = (p) => (p === null || p === undefined || Number.isNaN(+p) ? "—" : (+p).toFixed(3));
export const fmtThr = (t) => (+t).toFixed(2);
export const fmtScore = (s) => {
  if (s === null || s === undefined || Number.isNaN(+s)) return "—";
  const v = +s;
  return v > 0 && v < 0.01 ? v.toFixed(4) : v.toFixed(3);
};
export const fmtDelta = (d) =>
  d === null || d === undefined || Number.isNaN(+d) ? "—" : `${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d).toFixed(3)}`;

export const verdictOf = (p, thr) => (+p >= +thr ? "vulnerable" : "benign");
export const verdictText = (v) => (v === "vulnerable" ? "漏洞" : v === "benign" ? "安全" : "—");

export function normLabel(v) {
  if (v === null || v === undefined || v === "") return null;
  if (v === 1 || v === "1" || v === true || v === "vulnerable") return "vulnerable";
  if (v === 0 || v === "0" || v === false || v === "benign") return "benign";
  return null;
}

export function vbadge(v, text) {
  return h(`span.vbadge.v-${v || "neutral"}`, text ?? verdictText(v));
}

/** Probability bar with the amber threshold tick (signature element). */
export function pcell(p, thr) {
  if (p === null || p === undefined || Number.isNaN(+p)) return h("span.panel-meta", "—");
  const v = verdictOf(p, thr);
  return h(
    "span.pcell",
    h(`span.pbar${v === "vulnerable" ? ".is-vul" : ""}`, { style: { "--p": clamp(+p || 0, 0, 1), "--thr": thr } }, h("i"), h("b")),
    h("span.pv", fmtProb(p)),
  );
}

/* ---------- inference_source semantic helpers ---------- */
const SOURCE_META = {
  demo_cache: {
    key: "demo_cache",
    label: "UniXcoder 预计算真实推理",
    short: "UniXcoder 预计算真实推理",
    tone: "cache",
  },
  colab_gpu: {
    key: "colab_gpu",
    label: "Colab GPU 实时推理",
    short: "Colab GPU 实时推理",
    tone: "gpu",
  },
  colab_cpu: {
    key: "colab_cpu",
    label: "Colab 远端实时推理 (CPU)",
    short: "Colab CPU 实时推理",
    tone: "gpu",
  },
  heuristic_preview: {
    key: "heuristic_preview",
    label: "静态启发式预览 (连接 Colab GPU 解锁实时神经推理)",
    short: "静态启发式预览",
    tone: "preview",
  },
  local: {
    key: "local",
    label: "本地 UniXcoder 推理",
    short: "本地 UniXcoder 推理",
    tone: "local",
  },
};

export function inferenceSourceMeta(source, fallbackBackend = null) {
  let raw = typeof source === "string" ? source : source?.inference_source;
  if (!raw && fallbackBackend === "local") raw = "local";
  if (!raw) return null;
  if (raw.startsWith("local")) return SOURCE_META.local;
  return SOURCE_META[raw] || { key: raw, label: raw, short: raw, tone: "local" };
}

export function sourcePill(resultOrSource, { compact = false, fallbackBackend = null } = {}) {
  const obj = resultOrSource && typeof resultOrSource === "object" ? resultOrSource : null;
  const meta = inferenceSourceMeta(resultOrSource, fallbackBackend);
  if (!meta) return null;
  const parts = [meta.label];
  if (obj?.colab_gpu_name) parts.push(`GPU：${obj.colab_gpu_name}`);
  if (obj?.colab_session) parts.push(`会话：${obj.colab_session}`);
  if (obj?.cache_case_id) parts.push(`案例：${obj.cache_case_id}`);
  if (obj?.preview_notice) parts.push(obj.preview_notice);
  return h(
    "span.src-pill",
    { "data-tone": meta.tone, "data-source": meta.key, title: parts.join(" · ") },
    h("i.src-dot", { "aria-hidden": "true" }),
    compact ? meta.short : meta.label,
  );
}

export function previewBanner(result) {
  if (!result) return null;
  const notice = result.preview_notice;
  const colabErr = result.colab_error;
  if (!notice && !colabErr) return null;
  const msg =
    notice ||
    "未连接远程 Colab GPU 会话，当前返回轻量级静态启发式预览；内置 20 个案例返回真实 UniXcoder 推理结果。";
  return h(
    "div.preview-banner",
    { role: "note" },
    h("span", msg),
    colabErr ? h("span.preview-err", `（远端连接提示：${colabErr}）`) : null,
  );
}

export function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso.length <= 19 && !iso.endsWith("Z") ? iso.replace(" ", "T") : iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

export function parseMaybeJSON(v) {
  if (v === null || v === undefined || typeof v === "object") return v ?? null;
  try {
    return JSON.parse(v);
  } catch {
    return null;
  }
}

/* ---------- toasts & confirm ---------- */
export function toast(msg, kind = "info", ms = 3600) {
  const box = $("#toasts");
  if (!box) return;
  const el = h(`div.toast.${kind}`, { role: kind === "err" ? "alert" : "status" }, msg);
  box.append(el);
  setTimeout(() => {
    el.classList.add("is-out");
    setTimeout(() => el.remove(), 220);
  }, ms);
}

export function confirmDialog(text, okText = "确认") {
  const dlg = $("#confirm-modal");
  $("#confirm-text").textContent = text;
  $("#confirm-ok").textContent = okText;
  dlg.returnValue = "";
  return new Promise((resolve) => {
    dlg.addEventListener(
      "close",
      () => {
        const ok = dlg.returnValue === "ok";
        dlg.returnValue = "";
        resolve(ok);
      },
      { once: true },
    );
    dlg.showModal();
    dlg.querySelector('button[value="cancel"]').focus();
  });
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = h("textarea", { style: { position: "fixed", opacity: "0" } });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
}

export function setBusy(btn, busy) {
  if (!btn) return;
  btn.classList.toggle("is-busy", busy);
  btn.disabled = busy;
  btn.setAttribute("aria-busy", busy ? "true" : "false");
}

/* ---------- C/C++ tokenizer ---------- */
const KW = new Set(
  "if else for while do switch case default break continue return goto sizeof typedef struct union enum static extern const volatile register inline restrict auto signed unsigned new delete class public private protected virtual template typename namespace using operator this throw try catch nullptr true false NULL friend explicit mutable constexpr override final noexcept static_cast dynamic_cast reinterpret_cast const_cast".split(
    " ",
  ),
);
const TY = new Set(
  "void char short int long float double bool size_t ssize_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t uintptr_t intptr_t off_t FILE wchar_t ptrdiff_t uint unsigned_char BYTE DWORD WORD gboolean gchar gint guint u8 u16 u32 u64 s8 s16 s32 s64 std string vector".split(
    " ",
  ),
);
const TOKEN_RE =
  /(\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\n]*)|("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)|(^[ \t]*#[ \t]*[a-z_]+)|\b(0[xX][0-9a-fA-F]+[uUlL]*|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[uUlLfF]*)\b|\b([A-Za-z_]\w*)\b/gm;

/** Tokenize source into per-line HTML strings (block comments may span lines). */
export function highlightLines(code) {
  const lines = [""];
  const push = (text, cls) => {
    const parts = text.split("\n");
    parts.forEach((part, i) => {
      if (i > 0) lines.push("");
      if (part) lines[lines.length - 1] += cls ? `<span class="${cls}">${escapeHtml(part)}</span>` : escapeHtml(part);
    });
  };
  let last = 0;
  TOKEN_RE.lastIndex = 0;
  let m;
  while ((m = TOKEN_RE.exec(code))) {
    if (m[0] === "") {
      TOKEN_RE.lastIndex++;
      continue;
    }
    if (m.index > last) push(code.slice(last, m.index));
    let cls = null;
    if (m[1]) cls = "t-co";
    else if (m[2]) cls = "t-st";
    else if (m[3]) cls = "t-pp";
    else if (m[4]) cls = "t-nu";
    else if (m[5]) cls = KW.has(m[5]) ? "t-kw" : TY.has(m[5]) || /_t$/.test(m[5]) ? "t-ty" : null;
    push(m[0], cls);
    last = TOKEN_RE.lastIndex;
  }
  if (last < code.length) push(code.slice(last));
  return lines;
}

/* ---------- line diff (LCS, Myers-free but bounded) ---------- */
/** Returns ops: [{op:"eq"|"del"|"add", a?:idx, b?:idx}] */
export function diffLines(aLines, bLines) {
  const norm = (s) => s.replace(/\s+/g, " ").trim();
  const A = aLines.map(norm);
  const B = bLines.map(norm);
  let pre = 0;
  while (pre < A.length && pre < B.length && A[pre] === B[pre]) pre++;
  let suf = 0;
  while (suf < A.length - pre && suf < B.length - pre && A[A.length - 1 - suf] === B[B.length - 1 - suf]) suf++;
  const a = A.slice(pre, A.length - suf);
  const b = B.slice(pre, B.length - suf);
  const n = a.length;
  const m = b.length;
  const ops = [];
  for (let i = 0; i < pre; i++) ops.push({ op: "eq", a: i, b: i });
  if (n * m > 4_000_000) {
    for (let i = 0; i < n; i++) ops.push({ op: "del", a: pre + i });
    for (let j = 0; j < m; j++) ops.push({ op: "add", b: pre + j });
  } else {
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) {
        ops.push({ op: "eq", a: pre + i, b: pre + j });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        ops.push({ op: "del", a: pre + i++ });
      } else {
        ops.push({ op: "add", b: pre + j++ });
      }
    }
    while (i < n) ops.push({ op: "del", a: pre + i++ });
    while (j < m) ops.push({ op: "add", b: pre + j++ });
  }
  for (let k = 0; k < suf; k++) ops.push({ op: "eq", a: A.length - suf + k, b: B.length - suf + k });
  return ops;
}

/** Align ops into side-by-side rows: [{left:idx|null, right:idx|null, kind}] */
export function alignRows(ops) {
  const rows = [];
  let k = 0;
  while (k < ops.length) {
    if (ops[k].op === "eq") {
      rows.push({ left: ops[k].a, right: ops[k].b, kind: "eq" });
      k++;
      continue;
    }
    const dels = [];
    const adds = [];
    while (k < ops.length && ops[k].op !== "eq") {
      if (ops[k].op === "del") dels.push(ops[k].a);
      else adds.push(ops[k].b);
      k++;
    }
    const n = Math.max(dels.length, adds.length);
    for (let i = 0; i < n; i++) {
      rows.push({ left: dels[i] ?? null, right: adds[i] ?? null, kind: "chg" });
    }
  }
  return rows;
}

/* ---------- read-only code block ---------- */
/**
 * renderCodeBlock(code, {startLine, scores: Map(line->score), top: Map(line->rank), marks: Map(line->"add"|"del")})
 */
export function renderCodeBlock(code, opts = {}) {
  const { startLine = 1, scores, rawScores, top, marks, maxHeight, showMarks = false } = opts;
  const lines = highlightLines(code ?? "");
  const html = [];
  lines.forEach((ln, i) => {
    const no = startLine + i;
    const s = scores?.get(no);
    const raw = rawScores?.get(no);
    const rank = top?.get(no);
    const mk = marks?.get(no);
    const cls = ["cb-line"];
    if (s !== undefined && s > 0) cls.push("is-heat");
    if (rank) cls.push("is-top");
    if (mk) cls.push(`is-${mk}`);
    const style = s !== undefined && s > 0 ? ` style="--s:${(+s).toFixed(3)}"` : "";
    const mkCell = showMarks ? `<span class="cb-mk">${mk === "add" ? "+" : mk === "del" ? "−" : " "}</span>` : "";
    const tipParts = [];
    if (rank) tipParts.push(`Top-${rank} 可疑行`);
    if (raw !== undefined && raw > 0) tipParts.push(`注意力 ${fmtScore(raw)}`);
    const tip = tipParts.length ? ` title="${escapeHtml(tipParts.join(" · "))}"` : "";
    html.push(
      `<div class="${cls.join(" ")}" data-line="${no}"${style}${tip}><span class="cb-ln">${no}</span>${mkCell}<span class="cb-tx">${ln || " "}</span></div>`,
    );
  });
  const el = h("div.code-block", h("div.cb-inner", { html: html.join("") }));
  if (maxHeight) el.style.maxHeight = maxHeight;
  return el;
}

/**
 * Build visually-normalized score (0..1 relative to max line score) + rawScore + rank maps
 * from a predict dict; offset maps function-relative lines to file lines.
 * Note: UniXcoder line_scores sum to 1.0 across all lines (so max is ~0.05-0.20); normalizing
 * relative to maxScore makes heatmap intensity clearly legible regardless of function length.
 */
export function analysisMaps(result, { useFileLines = false, offset = 0 } = {}) {
  const scores = new Map();
  const rawScores = new Map();
  const top = new Map();
  if (!result) return { scores, rawScores, top };
  const lineOf = (x) => (useFileLines && x.file_line_no ? +x.file_line_no : (+x.line_no || 0) + offset);
  const srcLines = result.line_scores?.length ? result.line_scores : result.top_suspicious_lines || [];
  let maxS = 0;
  let minS = Infinity;
  for (const ls of srcLines) {
    const ln = lineOf(ls);
    const sc = +ls.score || 0;
    rawScores.set(ln, sc);
    if (sc > maxS) maxS = sc;
    if (sc < minS) minS = sc;
  }
  const flat = rawScores.size > 1 && maxS - minS < 1e-6;
  for (const [ln, sc] of rawScores) {
    scores.set(ln, maxS > 0 && !flat ? clamp(sc / maxS, 0, 1) : 0);
  }
  for (const t of result.top_suspicious_lines || []) top.set(lineOf(t), t.rank);
  return { scores, rawScores, top };
}

export function downloadText(filename, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  const a = h("a", { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
