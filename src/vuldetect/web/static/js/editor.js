// Code editor: textarea over a syntax-highlighted <pre>, a heat layer behind it and a
// synced gutter (rank badge, line number, attention bar). The whole stack lives in one
// scroll container, so gutter and code never drift apart.

import { h, highlightLines, fmtScore } from "./ui.js";

const PLAIN_LIMIT = 4000; // lines; beyond this skip highlighting to stay responsive

export class CodeEditor {
  constructor(host, { placeholder = "", onInput, onRun } = {}) {
    this.host = host;
    this.onInput = onInput;
    this.onRun = onRun;
    this.scores = new Map();
    this.top = new Map();
    this.stale = false;
    this._escArmed = false;

    this.gutter = h("div.ce-gutter", { "aria-hidden": "true" });
    this.heat = h("div.ce-layer.ce-heat", { "aria-hidden": "true" });
    this.tokens = h("pre.ce-layer.ce-tokens", { "aria-hidden": "true" });
    this.input = h("textarea.ce-input", {
      spellcheck: false,
      autocapitalize: "off",
      autocomplete: "off",
      wrap: "off",
      placeholder,
      "aria-label": "C/C++ 函数源代码",
    });
    this.code = h("div.ce-code", this.heat, this.tokens, this.input);
    this.scroll = h("div.ce-scroll", h("div.ce-grid", this.gutter, this.code));
    host.replaceChildren(this.scroll);

    this.input.addEventListener("input", () => {
      this._render();
      if (this.scores.size && !this.stale) this.setStale(true);
      this.onInput?.(this.value);
    });
    this.input.addEventListener("keydown", (e) => this._onKey(e));
    this.gutter.addEventListener("click", (e) => {
      const row = e.target.closest(".ce-gl");
      if (row) this.scrollToLine(+row.dataset.line, true);
    });
    this._render();
  }

  get value() {
    return this.input.value;
  }

  set value(v) {
    this.input.value = v ?? "";
    this.clearAnalysis();
    this._render();
    this.scroll.scrollTop = 0;
    this.scroll.scrollLeft = 0;
  }

  get lineCount() {
    return this.input.value.split("\n").length;
  }

  setAnalysis(result) {
    this.scores = new Map();
    this.top = new Map();
    const srcLines = result?.line_scores?.length ? result.line_scores : result?.top_suspicious_lines || [];
    for (const ls of srcLines) this.scores.set(+ls.line_no, +ls.score || 0);
    for (const t of result?.top_suspicious_lines || []) this.top.set(+t.line_no, t.rank);
    this.setStale(false);
    this._render();
  }

  clearAnalysis() {
    this.scores = new Map();
    this.top = new Map();
    this.setStale(false);
    this._render();
  }

  setStale(v) {
    this.stale = v;
    this.host.classList.toggle("is-stale", v);
    this.host.dispatchEvent(new CustomEvent("stale", { detail: v }));
  }

  setHeatVisible(on) {
    this.host.classList.toggle("heat-off", !on);
  }

  scrollToLine(n, flash = true) {
    const lh = 20;
    const pad = 12;
    const top = pad + (n - 1) * lh;
    const view = this.scroll.clientHeight;
    this.scroll.scrollTo({ top: Math.max(0, top - view / 3), behavior: "smooth" });
    if (flash) {
      const row = this.heat.children[n - 1];
      if (row) {
        row.classList.remove("is-flash");
        void row.offsetWidth;
        row.classList.add("is-flash");
      }
    }
  }

  focus() {
    this.input.focus();
  }

  _onKey(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      this.onRun?.();
      return;
    }
    if (e.key === "Escape") {
      this._escArmed = true; // next Tab leaves the editor (no keyboard trap)
      return;
    }
    if (e.key === "Tab" && !e.ctrlKey && !e.altKey && !e.metaKey) {
      if (this._escArmed) {
        this._escArmed = false;
        return;
      }
      e.preventDefault();
      const ta = this.input;
      const { selectionStart: s, selectionEnd: en, value } = ta;
      if (e.shiftKey) {
        const lineStart = value.lastIndexOf("\n", s - 1) + 1;
        const m = value.slice(lineStart).match(/^ {1,4}|^\t/);
        if (m) {
          ta.setSelectionRange(lineStart, lineStart + m[0].length);
          document.execCommand("delete");
          ta.setSelectionRange(Math.max(lineStart, s - m[0].length), Math.max(lineStart, en - m[0].length));
        }
      } else if (!document.execCommand("insertText", false, "    ")) {
        ta.setRangeText("    ", s, en, "end");
        ta.dispatchEvent(new Event("input"));
      }
      return;
    }
    this._escArmed = false;
  }

  _render() {
    const text = this.input.value;
    const lines = text.split("\n");
    const n = lines.length;
    const plain = n > PLAIN_LIMIT;
    this.host.classList.toggle("ce-plain", plain);

    // tokens layer: same text so the textarea sizes to it; keep a trailing space for an empty last line
    if (plain) {
      this.tokens.textContent = text + " ";
    } else {
      const html = highlightLines(text);
      this.tokens.innerHTML = html.join("\n") + " ";
    }

    // Normalize line attention weights against maxScore so L1-normalized scores (~0.05-0.20)
    // render with full visual contrast while preserving exact raw weights in hover tooltips.
    let maxS = 0;
    let minS = Infinity;
    for (const sc of this.scores.values()) {
      if (sc > maxS) maxS = sc;
      if (sc < minS) minS = sc;
    }
    const flat = this.scores.size > 1 && maxS - minS < 1e-6;

    const g = [];
    const hl = [];
    for (let i = 1; i <= n; i++) {
      const rawS = this.scores.get(i);
      const visS = rawS !== undefined && maxS > 0 && !flat ? Math.min(1, rawS / maxS) : undefined;
      const rank = this.top.get(i);
      const st = visS !== undefined && visS > 0 ? ` style="--s:${visS.toFixed(3)}"` : "";
      g.push(
        `<div class="ce-gl${rank ? " is-top" : ""}" data-line="${i}"${st}${
          rawS !== undefined ? ` title="第 ${i} 行 · 注意力 ${fmtScore(rawS)}${rank ? ` · Top-${rank}` : ""}"` : ""
        }><span class="rk">${rank || ""}</span><span class="ln">${i}</span><span class="hb">${
          visS !== undefined ? "<i></i>" : ""
        }</span></div>`,
      );
      hl.push(`<div class="ce-hl-line${rank ? " is-top" : ""}"${st}></div>`);
    }
    this.gutter.innerHTML = g.join("");
    this.heat.innerHTML = hl.join("");
  }
}
