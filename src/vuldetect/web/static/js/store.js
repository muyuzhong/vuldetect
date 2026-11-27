// Global app state + a tiny event bus shared by all views.

const THR_KEY = "vuldetect.threshold";

function loadThreshold() {
  try {
    const v = parseFloat(localStorage.getItem(THR_KEY));
    if (v >= 0.1 && v <= 0.9) return v;
  } catch {
    /* storage blocked */
  }
  return 0.5;
}

export const PRESETS = [
  { key: "high_recall", label: "高召回审计", threshold: 0.3 },
  { key: "balanced", label: "均衡", threshold: 0.5 },
  { key: "low_fp", label: "低误报门禁", threshold: 0.7 },
];

export const state = {
  threshold: loadThreshold(),
  health: null,
  model: null,
  view: "detect",
};

const bus = new EventTarget();

export function on(name, fn) {
  const handler = (e) => fn(e.detail);
  bus.addEventListener(name, handler);
  return () => bus.removeEventListener(name, handler);
}

export function emit(name, detail) {
  bus.dispatchEvent(new CustomEvent(name, { detail }));
}

export function setThreshold(v) {
  const t = Math.round(Math.min(0.9, Math.max(0.1, +v)) * 100) / 100;
  if (t === state.threshold) return;
  state.threshold = t;
  try {
    localStorage.setItem(THR_KEY, String(t));
  } catch {
    /* ignore */
  }
  emit("threshold", t);
}

export function presetFor(t) {
  return PRESETS.find((p) => Math.abs(p.threshold - t) < 0.001) || null;
}
