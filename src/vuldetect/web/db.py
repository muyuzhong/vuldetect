"""SQLite (stdlib ``sqlite3``) persistence for scan history.

One short-lived connection per operation keeps the store safe to use from FastAPI's threadpool
and from async handlers concurrently; a process-level lock serialises writes. Secrets (LLM API
keys) are never passed to this module.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT,
    source TEXT,
    code TEXT,
    code_after TEXT NULL,
    threshold REAL,
    prob_vul REAL,
    verdict TEXT,
    num_lines INTEGER,
    result_json TEXT,
    explanation_json TEXT NULL,
    explanation_mode TEXT NULL
);
CREATE INDEX IF NOT EXISTS idx_scans_created_at ON scans(created_at);
CREATE INDEX IF NOT EXISTS idx_scans_verdict ON scans(verdict);
"""

VALID_KINDS = ("detect", "file", "diff", "compare")
SNIPPET_LEN = 120


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def make_snippet(code: str | None, length: int = SNIPPET_LEN) -> str:
    """Return a compact one-line preview of ``code`` (first meaningful lines, whitespace collapsed)."""
    if not code:
        return ""
    parts: list[str] = []
    total = 0
    for line in code.splitlines():
        s = " ".join(line.split())
        if not s:
            continue
        parts.append(s)
        total += len(s) + 1
        if total >= length:
            break
    text = " ".join(parts)
    return text if len(text) <= length else text[: length - 1] + "…"


def _loads(text: str | None) -> Any:
    if text is None or text == "":
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _dumps(obj: Any) -> str | None:
    if obj is None:
        return None
    return json.dumps(obj, ensure_ascii=False, default=str)


class HistoryDB:
    """Thin repository over the ``scans`` table."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ internals
    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _close(self, conn: sqlite3.Connection) -> None:
        if conn is not self._memory_conn:
            conn.close()

    def _execute_write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(sql, params)
                conn.commit()
                return cur
            finally:
                self._close(conn)

    # ------------------------------------------------------------------ writes
    def add_scan(
        self,
        *,
        kind: str,
        title: str | None,
        source: str | None,
        code: str | None,
        result: Any,
        threshold: float | None = None,
        prob_vul: float | None = None,
        verdict: str | None = None,
        num_lines: int | None = None,
        code_after: str | None = None,
    ) -> int:
        if kind not in VALID_KINDS:
            raise ValueError(f"invalid kind: {kind}")
        cur = self._execute_write(
            "INSERT INTO scans (created_at, kind, title, source, code, code_after, threshold, prob_vul,"
            " verdict, num_lines, result_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _now_iso(),
                kind,
                title,
                source,
                code,
                code_after,
                None if threshold is None else float(threshold),
                None if prob_vul is None else float(prob_vul),
                verdict,
                None if num_lines is None else int(num_lines),
                _dumps(result),
            ),
        )
        return int(cur.lastrowid)

    def set_explanation(self, scan_id: int, explanation: dict[str, Any], mode: str | None) -> bool:
        cur = self._execute_write(
            "UPDATE scans SET explanation_json = ?, explanation_mode = ? WHERE id = ?",
            (_dumps(explanation), mode, int(scan_id)),
        )
        return cur.rowcount > 0

    def delete(self, scan_id: int) -> bool:
        cur = self._execute_write("DELETE FROM scans WHERE id = ?", (int(scan_id),))
        return cur.rowcount > 0

    def clear(self) -> int:
        cur = self._execute_write("DELETE FROM scans")
        return int(cur.rowcount)

    # ------------------------------------------------------------------ reads
    def get(self, scan_id: int) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM scans WHERE id = ?", (int(scan_id),)).fetchone()
        finally:
            self._close(conn)
        if row is None:
            return None
        d = dict(row)
        d["result"] = _loads(d.pop("result_json"))
        d["explanation"] = _loads(d.pop("explanation_json"))
        d["has_explanation"] = d["explanation"] is not None
        return d

    def list(
        self,
        *,
        q: str | None = None,
        verdict: str | None = None,
        kind: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        where: list[str] = []
        params: list[Any] = []
        if q:
            like = f"%{q}%"
            where.append("(title LIKE ? OR code LIKE ? OR code_after LIKE ?)")
            params += [like, like, like]
        if verdict:
            where.append("verdict = ?")
            params.append(verdict)
        if kind:
            where.append("kind = ?")
            params.append(kind)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        conn = self._connect()
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM scans{clause}", params).fetchone()[0]
            rows = conn.execute(
                "SELECT id, created_at, kind, title, source, verdict, prob_vul, threshold, num_lines,"
                " explanation_mode, (explanation_json IS NOT NULL) AS has_explanation,"
                f" substr(code, 1, 2000) AS code_head FROM scans{clause}"
                " ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, int(limit), int(offset)],
            ).fetchall()
        finally:
            self._close(conn)
        items = []
        for r in rows:
            d = dict(r)
            d["has_explanation"] = bool(d["has_explanation"])
            d["snippet"] = make_snippet(d.pop("code_head"))
            items.append(d)
        return {"total": int(total), "items": items}
