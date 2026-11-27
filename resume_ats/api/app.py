"""FastAPI application exposing REST endpoints and the interactive ATS UI."""

from __future__ import annotations

import base64
import binascii
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from resume_ats.api.ui import DASHBOARD_HTML
from resume_ats.config import get_settings
from resume_ats.exporters.resume_exporter import (
    export_resume_docx,
    export_resume_html,
    export_resume_pdf,
)
from resume_ats.llm.providers import create_llm_provider, list_available_providers
from resume_ats.llm.workflows import (
    analyze_semantic_fit,
    build_resume_from_profile,
    generate_cover_letter,
    generate_interview_prep,
    rewrite_bullet,
    tailor_resume,
)
from resume_ats.models import (
    ATSScoreReport,
    BulletRewriteResult,
    BuiltResumeResult,
    CandidateRankItem,
    CoverLetterResult,
    InterviewPrepResult,
    ParsedResume,
    ResumeBuilderInput,
    TailoredResumeResult,
)
from resume_ats.parsers.document_parser import extract_text_from_bytes
from resume_ats.parsers.jd_parser import parse_job_description
from resume_ats.parsers.resume_structurer import parse_resume_text
from resume_ats.scoring.ats_scorer import score_resume_against_jd
from resume_ats.storage.database import AnalysisStore


class ResumePayload(BaseModel):
    filename: str = "resume.txt"
    resume_text: str = ""
    resume_base64: str = ""
    jd_text: str = ""
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    include_llm_insight: bool = True


class BulletRewritePayload(BaseModel):
    bullet: str
    jd_text: str = ""
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None


class CoverLetterPayload(ResumePayload):
    tone: str = "executive"


class CandidateInput(BaseModel):
    filename: str = "resume.txt"
    resume_text: str = ""
    resume_base64: str = ""


class BatchRankPayload(BaseModel):
    candidates: list[CandidateInput] = Field(default_factory=list)
    jd_text: str


class ExportPayload(BaseModel):
    markdown: str
    format: Literal["pdf", "docx", "html", "md"] = "pdf"


class BuildResumePayload(ResumeBuilderInput):
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None


def _parse_resume_from_payload(filename: str, resume_text: str, resume_base64: str) -> ParsedResume:
    if resume_base64:
        b64_payload = resume_base64.split(",", 1)[1] if resume_base64.startswith("data:") and "," in resume_base64 else resume_base64
        try:
            raw_bytes = base64.b64decode(b64_payload, validate=True)
            extracted, fmt = extract_text_from_bytes(raw_bytes, filename=filename)
        except (binascii.Error, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid resume file payload: {exc}") from exc
    elif resume_text.strip():
        extracted = resume_text.strip()
        fmt = Path(filename).suffix.lstrip(".").lower() or "txt"
    else:
        raise HTTPException(status_code=400, detail="Provide either resume_text or resume_base64.")
    return parse_resume_text(extracted, filename=filename, file_format=fmt)


def create_app(db_path: str | None = None) -> FastAPI:
    """Application factory creating configured FastAPI app and SQLite store."""
    settings = get_settings()
    store = AnalysisStore(db_path or settings.database_path)

    api = FastAPI(
        title="ResumeForge ATS",
        version=settings.version,
        description="High-Tech Pure-Python Resume ATS & Multi-LLM Career Intelligence API",
    )

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> str:
        return DASHBOARD_HTML

    @api.get("/api/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": settings.version}

    @api.get("/api/v1/providers")
    async def providers() -> list[dict]:
        return list_available_providers(settings)

    @api.get("/api/v1/sample")
    async def sample_data() -> dict[str, str]:
        base = Path(__file__).resolve().parents[2] / "samples"
        resume_file = base / "sample_resume.md"
        jd_file = base / "sample_jd.txt"
        return {
            "resume_text": resume_file.read_text(encoding="utf-8") if resume_file.is_file() else "",
            "jd_text": jd_file.read_text(encoding="utf-8") if jd_file.is_file() else "",
        }

    @api.post("/api/v1/analyze", response_model=ATSScoreReport)
    async def analyze(payload: ResumePayload) -> ATSScoreReport:
        if not payload.jd_text.strip():
            raise HTTPException(status_code=400, detail="jd_text is required.")
        resume = _parse_resume_from_payload(payload.filename, payload.resume_text, payload.resume_base64)
        jd = parse_job_description(payload.jd_text)
        insight = None
        if payload.include_llm_insight:
            llm = create_llm_provider(payload.provider, payload.model, payload.api_key, settings)
            insight = await analyze_semantic_fit(resume, jd, llm)
        report = score_resume_against_jd(resume, jd, llm_insight=insight)
        store.save_report(report)
        return report

    @api.post("/api/v1/rank", response_model=list[CandidateRankItem])
    async def rank_candidates(payload: BatchRankPayload) -> list[CandidateRankItem]:
        if not payload.jd_text.strip():
            raise HTTPException(status_code=400, detail="jd_text is required.")
        if not payload.candidates:
            raise HTTPException(status_code=400, detail="At least one candidate is required.")
        jd = parse_job_description(payload.jd_text)
        reports: list[ATSScoreReport] = []
        for cand in payload.candidates:
            parsed = _parse_resume_from_payload(cand.filename, cand.resume_text, cand.resume_base64)
            reports.append(score_resume_against_jd(parsed, jd))

        reports.sort(key=lambda r: (-r.overall_score, -len(r.matched_skills), len(r.missing_required_skills)))
        ranked: list[CandidateRankItem] = []
        for idx, rep in enumerate(reports, start=1):
            ranked.append(
                CandidateRankItem(
                    rank=idx,
                    filename=rep.parsed_resume.filename,
                    candidate_name=rep.parsed_resume.contact.full_name or rep.parsed_resume.filename,
                    overall_score=rep.overall_score,
                    grade=rep.grade,
                    matched_skill_count=len(rep.matched_skills),
                    missing_required_count=len(rep.missing_required_skills),
                    experience_years=rep.parsed_resume.total_experience_years,
                    tfidf_similarity=rep.tfidf_cosine_similarity,
                    top_strength=f"Matched {', '.join(rep.matched_skills[:3])}" if rep.matched_skills else "Structured layout",
                    top_gap=f"Missing {', '.join(rep.missing_required_skills[:3])}" if rep.missing_required_skills else "No critical skill gaps",
                    report=rep,
                )
            )
        return ranked

    @api.post("/api/v1/tailor", response_model=TailoredResumeResult)
    async def tailor(payload: ResumePayload) -> TailoredResumeResult:
        if not payload.jd_text.strip():
            raise HTTPException(status_code=400, detail="jd_text is required.")
        resume = _parse_resume_from_payload(payload.filename, payload.resume_text, payload.resume_base64)
        jd = parse_job_description(payload.jd_text)
        llm = create_llm_provider(payload.provider, payload.model, payload.api_key, settings)
        return await tailor_resume(resume, jd, llm)

    @api.post("/api/v1/rewrite-bullet", response_model=BulletRewriteResult)
    async def rewrite_single_bullet(payload: BulletRewritePayload) -> BulletRewriteResult:
        if not payload.bullet.strip():
            raise HTTPException(status_code=400, detail="bullet is required.")
        llm = create_llm_provider(payload.provider, payload.model, payload.api_key, settings)
        return await rewrite_bullet(payload.bullet, payload.jd_text, llm)

    @api.post("/api/v1/cover-letter", response_model=CoverLetterResult)
    async def cover_letter(payload: CoverLetterPayload) -> CoverLetterResult:
        if not payload.jd_text.strip():
            raise HTTPException(status_code=400, detail="jd_text is required.")
        resume = _parse_resume_from_payload(payload.filename, payload.resume_text, payload.resume_base64)
        jd = parse_job_description(payload.jd_text)
        llm = create_llm_provider(payload.provider, payload.model, payload.api_key, settings)
        return await generate_cover_letter(resume, jd, payload.tone, llm)

    @api.post("/api/v1/interview-prep", response_model=InterviewPrepResult)
    async def interview_prep(payload: ResumePayload) -> InterviewPrepResult:
        if not payload.jd_text.strip():
            raise HTTPException(status_code=400, detail="jd_text is required.")
        resume = _parse_resume_from_payload(payload.filename, payload.resume_text, payload.resume_base64)
        jd = parse_job_description(payload.jd_text)
        report = score_resume_against_jd(resume, jd)
        llm = create_llm_provider(payload.provider, payload.model, payload.api_key, settings)
        return await generate_interview_prep(resume, jd, report, llm)

    @api.post("/api/v1/build-resume", response_model=BuiltResumeResult)
    async def build_resume(payload: BuildResumePayload) -> BuiltResumeResult:
        llm = create_llm_provider(payload.provider, payload.model, payload.api_key, settings)
        return await build_resume_from_profile(payload, llm)

    @api.post("/api/v1/export")
    async def export_resume(payload: ExportPayload) -> Response:
        if not payload.markdown.strip():
            raise HTTPException(status_code=400, detail="markdown is required.")
        fmt = payload.format
        if fmt == "pdf":
            data = export_resume_pdf(payload.markdown)
            return Response(
                content=data,
                media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="resume.pdf"'},
            )
        if fmt == "docx":
            data = export_resume_docx(payload.markdown)
            return Response(
                content=data,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": 'attachment; filename="resume.docx"'},
            )
        if fmt == "html":
            html_str = export_resume_html(payload.markdown)
            return Response(
                content=html_str.encode("utf-8"),
                media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="resume.html"'},
            )
        return Response(
            content=payload.markdown.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="resume.md"'},
        )

    @api.get("/api/v1/history")
    async def history(limit: int = Query(default=20, ge=1, le=200)) -> list[dict]:
        return store.list_recent(limit=limit)

    @api.get("/api/v1/history/{analysis_id}", response_model=ATSScoreReport)
    async def history_item(analysis_id: str) -> ATSScoreReport:
        found = store.get_report(analysis_id)
        if not found:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        return found

    return api


app = create_app()
