"""Pure-stdlib SQLite history store for ASR Hub transcription jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    filename TEXT NOT NULL DEFAULT '',
    file_sha256 TEXT NOT NULL DEFAULT '',
    file_size INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    provider TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'single',
    status TEXT NOT NULL DEFAULT 'queued',
    chunks_total INTEGER NOT NULL DEFAULT 0,
    chunks_done INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL DEFAULT '',
    refined_text TEXT NOT NULL DEFAULT '',
    llm_mode TEXT NOT NULL DEFAULT 'none',
    llm_model TEXT NOT NULL DEFAULT '',
    segments_json TEXT NOT NULL DEFAULT '[]',
    results_json TEXT NOT NULL DEFAULT '[]',
    diarize INTEGER NOT NULL DEFAULT 0,
    local_only INTEGER NOT NULL DEFAULT 0,
    speakers_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_jobs_file_sha256 ON jobs (file_sha256);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs (created_at DESC);
"""

_UPDATABLE_COLUMNS = frozenset(
    {
        "filename",
        "file_sha256",
        "file_size",
        "duration_seconds",
        "provider",
        "mode",
        "status",
        "chunks_total",
        "chunks_done",
        "error",
        "text",
        "raw_text",
        "refined_text",
        "llm_mode",
        "llm_model",
        "segments_json",
        "results_json",
        "diarize",
        "local_only",
        "speakers_json",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    try:
        segments = json.loads(data.get("segments_json") or "[]")
        if not isinstance(segments, list):
            segments = []
    except ValueError:
        segments = []
    try:
        results = json.loads(data.get("results_json") or "[]")
        if not isinstance(results, list):
            results = []
    except ValueError:
        results = []
    try:
        speakers = json.loads(data.get("speakers_json") or "[]")
        if not isinstance(speakers, list):
            speakers = []
    except ValueError:
        speakers = []
    data["segments"] = segments
    data["results"] = results
    data["speakers"] = speakers
    data["diarize"] = bool(data.get("diarize", 0))
    data["local_only"] = bool(data.get("local_only", 0))
    return data


class HistoryStore:
    """Thread-safe SQLite store for transcription jobs and history."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema()
            self._conn.commit()

    def _migrate_schema(self) -> None:
        """Add new columns to pre-existing SQLite databases without losing data."""
        existing_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        migrations = [
            ("diarize", "ALTER TABLE jobs ADD COLUMN diarize INTEGER NOT NULL DEFAULT 0"),
            ("local_only", "ALTER TABLE jobs ADD COLUMN local_only INTEGER NOT NULL DEFAULT 0"),
            ("speakers_json", "ALTER TABLE jobs ADD COLUMN speakers_json TEXT NOT NULL DEFAULT '[]'"),
        ]
        for col, stmt in migrations:
            if col not in existing_cols:
                self._conn.execute(stmt)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_job(
        self,
        *,
        job_id: str | None = None,
        filename: str = "",
        file_sha256: str = "",
        file_size: int = 0,
        duration_seconds: float = 0.0,
        provider: str = "",
        mode: str = "single",
        status: str = "queued",
        chunks_total: int = 0,
        chunks_done: int = 0,
        error: str = "",
        text: str = "",
        raw_text: str = "",
        refined_text: str = "",
        llm_mode: str = "none",
        llm_model: str = "",
        segments: list[dict[str, Any]] | None = None,
        results: list[dict[str, Any]] | None = None,
        speakers: list[dict[str, Any]] | None = None,
        segments_json: str | None = None,
        results_json: str | None = None,
        speakers_json: str | None = None,
        diarize: bool = False,
        local_only: bool = False,
    ) -> dict[str, Any]:
        jid = job_id or uuid.uuid4().hex
        now = _utc_now_iso()
        seg_json = (
            segments_json
            if segments_json is not None
            else json.dumps(segments or [], ensure_ascii=False)
        )
        res_json = (
            results_json
            if results_json is not None
            else json.dumps(results or [], ensure_ascii=False)
        )
        spk_json = (
            speakers_json
            if speakers_json is not None
            else json.dumps(speakers or [], ensure_ascii=False)
        )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, created_at, updated_at, filename, file_sha256, file_size,
                    duration_seconds, provider, mode, status, chunks_total, chunks_done,
                    error, text, raw_text, refined_text, llm_mode, llm_model,
                    segments_json, results_json, diarize, local_only, speakers_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    jid,
                    now,
                    now,
                    filename,
                    file_sha256,
                    int(file_size),
                    float(duration_seconds),
                    provider,
                    mode,
                    status,
                    int(chunks_total),
                    int(chunks_done),
                    error,
                    text,
                    raw_text,
                    refined_text,
                    llm_mode,
                    llm_model,
                    seg_json,
                    res_json,
                    1 if diarize else 0,
                    1 if local_only else 0,
                    spk_json,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
        assert row is not None
        return _row_to_dict(row)

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        normalized: dict[str, Any] = {}
        if "segments" in fields:
            normalized["segments_json"] = json.dumps(fields.pop("segments") or [], ensure_ascii=False)
        if "results" in fields:
            normalized["results_json"] = json.dumps(fields.pop("results") or [], ensure_ascii=False)
        if "speakers" in fields:
            normalized["speakers_json"] = json.dumps(fields.pop("speakers") or [], ensure_ascii=False)

        for k, v in fields.items():
            if k not in _UPDATABLE_COLUMNS:
                raise ValueError(f"Unsupported job field: {k}")
            if k in ("diarize", "local_only"):
                normalized[k] = 1 if bool(v) else 0
            else:
                normalized[k] = "" if v is None else v

        if not normalized:
            return self.get_job(job_id)

        normalized["updated_at"] = _utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in normalized)
        values = list(normalized.values()) + [job_id]

        with self._lock:
            cur = self._conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", values)
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_dict(row) if row is not None else None

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_dict(row) if row is not None else None

    def find_latest_by_sha256(
        self,
        sha256: str,
        provider: str | None = None,
        mode: str | None = "single",
        diarize: bool | None = None,
        local_only: bool | None = None,
    ) -> dict[str, Any] | None:
        if not sha256:
            return None
        clauses = ["file_sha256 = ?", "status = 'done'"]
        params: list[Any] = [sha256]
        if mode:
            clauses.append("mode = ?")
            params.append(mode)
        if diarize is not None:
            clauses.append("diarize = ?")
            params.append(1 if diarize else 0)
        if local_only is not None:
            clauses.append("local_only = ?")
            params.append(1 if local_only else 0)
        if provider and provider != "auto":
            clauses.append("provider = ?")
            params.append(provider)
        where = " AND ".join(clauses)
        with self._lock:
            row = self._conn.execute(
                f"SELECT * FROM jobs WHERE {where} ORDER BY created_at DESC LIMIT 1",
                params,
            ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_jobs(
        self,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        query = (q or "").strip()

        with self._lock:
            if query:
                like = f"%{query}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE filename LIKE ?
                       OR text LIKE ?
                       OR raw_text LIKE ?
                       OR refined_text LIKE ?
                       OR provider LIKE ?
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (like, like, like, like, like, limit, offset),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self._conn.commit()
            return cur.rowcount > 0
