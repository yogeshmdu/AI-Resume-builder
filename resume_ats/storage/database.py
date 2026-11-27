"""Lightweight SQLite storage for ATS reports and history."""

from __future__ import annotations

from contextlib import closing, contextmanager
import sqlite3
from pathlib import Path
from typing import Any, Iterator
from resume_ats.models import ATSScoreReport


class AnalysisStore:
    """Persists ATS analysis reports to SQLite for history and comparison."""

    def __init__(self, db_path: str | Path = "data/resume_ats.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    candidate_name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    job_title TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    grade TEXT NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )

    def save_report(self, report: ATSScoreReport) -> None:
        candidate = report.parsed_resume.contact.full_name or report.parsed_resume.filename
        with self._session() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    analysis_id, created_at, candidate_name, filename,
                    job_title, overall_score, grade, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.analysis_id,
                    report.created_at,
                    candidate,
                    report.parsed_resume.filename,
                    report.parsed_jd.title,
                    report.overall_score,
                    report.grade,
                    report.model_dump_json(),
                ),
            )

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT analysis_id, created_at, candidate_name, filename,
                       job_title, overall_score, grade
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_report(self, analysis_id: str) -> ATSScoreReport | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT report_json FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
            if not row:
                return None
            return ATSScoreReport.model_validate_json(row["report_json"])
