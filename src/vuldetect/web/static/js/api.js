// Thin client for the VulDetect REST + SSE API (see swarm contract).

export class ApiError extends Error {
  constructor(status, message, payload) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

function detailToText(detail) {
  if (!detail) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => (d && (d.msg || d.message)) || JSON.stringify(d)).join("；");
  }
  return detail.message || JSON.stringify(detail);
}

async function readError(res) {
  let payload = null;
  let msg = `HTTP ${res.status}`;
  try {
    payload = await res.json();
    msg = detailToText(payload.detail) || msg;
  } catch {
    /* non-JSON body */
  }
  if (res.status === 503 && !payload) msg = "检测模型尚未加载完成（503），请稍候再试";
  return new ApiError(res.status, msg, payload);
}

async function request(method, path, body, { signal } = {}) {
  const init = { method, headers: { Accept: "application/json" }, signal };
  if (body instanceof FormData) {
    init.body = body;
  } else if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError(0, "无法连接后端服务，请确认 run_web.py 正在运行");
  }
  if (!res.ok) throw await readError(res);
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res.text();
}

/**
 * POST JSON and iterate a text/event-stream response.
 * Yields {event, data} where data is parsed JSON when possible.
 */
export async function* sse(path, body, { signal } = {}) {
  let res;
  try {
    res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new ApiError(0, "无法连接后端服务，请确认 run_web.py 正在运行");
  }
  if (!res.ok) throw await readError(res);
  if (!res.body) throw new ApiError(0, "浏览器不支持流式响应");

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value.replace(/\r\n?/g, "\n");
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const ev = parseBlock(block);
        if (ev) yield ev;
      }
    }
    if (buf.trim()) {
      const ev = parseBlock(buf);
      if (ev) yield ev;
    }
  } finally {
    reader.releaseLock?.();
  }
}

function parseBlock(block) {
  let event = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const i = line.indexOf(":");
    const field = i === -1 ? line : line.slice(0, i);
    let val = i === -1 ? "" : line.slice(i + 1);
    if (val.startsWith(" ")) val = val.slice(1);
    if (field === "event") event = val;
    else if (field === "data") data.push(val);
  }
  if (!data.length && event === "message") return null;
  const raw = data.join("\n");
  let parsed = raw;
  try {
    parsed = JSON.parse(raw);
  } catch {
    /* plain text payload */
  }
  return { event, data: parsed };
}

const qs = (params) => {
  const u = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== undefined && v !== null && v !== "") u.set(k, v);
  }
  const s = u.toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: (opts) => request("GET", "/api/health", undefined, opts),
  model: () => request("GET", "/api/model"),
  detect: (body, opts) => request("POST", "/api/detect", body, opts),
  scanFile: (body, opts) => request("POST", "/api/scan/file", body, opts),
  scanFileStream: (body, opts) => sse("/api/scan/file/stream", body, opts),
  scanDiff: (body, opts) => request("POST", "/api/scan/diff", body, opts),
  compare: (body, opts) => request("POST", "/api/compare", body, opts),
  cases: (category) => request("GET", `/api/demo/cases${qs({ category })}`),
  caseById: (id) => request("GET", `/api/demo/cases/${encodeURIComponent(id)}`),
  pairs: () => request("GET", "/api/demo/pairs"),
  explain: (body, opts) => request("POST", "/api/explain", body, opts),
  explainStream: (body, opts) => sse("/api/explain/stream", body, opts),
  llmTest: (body) => request("POST", "/api/llm/test", body),
  history: (params) => request("GET", `/api/history${qs(params)}`),
  historyItem: (id) => request("GET", `/api/history/${id}`),
  historyDelete: (id) => request("DELETE", `/api/history/${id}`),
  historyClear: () => request("DELETE", "/api/history?confirm=true"),
  reportUrl: (id) => `/api/history/${id}/report.md`,
};
