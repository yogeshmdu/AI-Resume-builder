"""Pydantic v2 data contracts for Resume ATS, NLP scoring, and LLM workflows."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


class ContactInfo(BaseModel):
    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""


class ExperienceEntry(BaseModel):
    title: str = ""
    company: str = ""
    date_range: str = ""
    duration_months: int = 0
    bullets: list[str] = Field(default_factory=list)


class EducationEntry(BaseModel):
    degree: str = ""
    institution: str = ""
    year: str = ""
    details: str = ""


class ProjectEntry(BaseModel):
    name: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    bullets: list[str] = Field(default_factory=list)


class FormattingDiagnostic(BaseModel):
    severity: Literal["info", "warning", "critical"] = "info"
    code: str
    message: str
    impact_points: float = 0.0


class ParsedResume(BaseModel):
    filename: str = "resume.txt"
    file_format: str = "txt"
    raw_text: str
    word_count: int = 0
    line_count: int = 0
    estimated_pages: float = 1.0
    contact: ContactInfo = Field(default_factory=ContactInfo)
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    normalized_skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    sections_found: list[str] = Field(default_factory=list)
    total_experience_years: float = 0.0
    all_bullets: list[str] = Field(default_factory=list)
    formatting_diagnostics: list[FormattingDiagnostic] = Field(default_factory=list)


class JobDescription(BaseModel):
    title: str = ""
    company: str = ""
    raw_text: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    all_keywords: list[str] = Field(default_factory=list)
    keyword_weights: dict[str, float] = Field(default_factory=dict)
    min_years_experience: float | None = None
    seniority_level: str = "mid"
    education_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


class DimensionScore(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float = 0.0
    rationale: str = ""


class BulletAudit(BaseModel):
    bullet: str
    has_action_verb: bool
    has_metric: bool
    word_count: int
    quality_score: float = Field(ge=0.0, le=100.0)
    issues: list[str] = Field(default_factory=list)


class SkillMatchDetail(BaseModel):
    skill: str
    category: Literal["required", "preferred", "domain"] = "required"
    status: Literal["exact", "semantic", "missing"]
    weight: float = 1.0
    evidence: str = ""


class LLMSemanticInsight(BaseModel):
    provider: str = "offline"
    model: str = "deterministic-nlp"
    semantic_fit_score: float = Field(default=0.0, ge=0.0, le=100.0)
    executive_verdict: str = ""
    strengths: list[str] = Field(default_factory=list)
    gaps_and_risks: list[str] = Field(default_factory=list)
    transferable_skills: list[str] = Field(default_factory=list)
    top_priority_actions: list[str] = Field(default_factory=list)


class ATSScoreReport(BaseModel):
    analysis_id: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    overall_score: float = Field(ge=0.0, le=100.0)
    grade: Literal["S", "A", "B", "C", "D"]
    pass_probability: str = ""
    dimensions: list[DimensionScore] = Field(default_factory=list)
    tfidf_cosine_similarity: float = 0.0
    bm25_relevance_score: float = 0.0
    matched_skills: list[str] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    skill_matrix: list[SkillMatchDetail] = Field(default_factory=list)
    bullet_audits: list[BulletAudit] = Field(default_factory=list)
    quantified_bullet_ratio: float = 0.0
    action_verb_ratio: float = 0.0
    cliche_warnings: list[str] = Field(default_factory=list)
    formatting_diagnostics: list[FormattingDiagnostic] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    llm_insight: LLMSemanticInsight | None = None
    parsed_resume: ParsedResume
    parsed_jd: JobDescription


class BulletRewriteResult(BaseModel):
    original: str
    rewritten: str
    improvements: list[str] = Field(default_factory=list)
    star_breakdown: dict[str, str] = Field(default_factory=dict)
    provider: str = "offline"


class TailoredResumeResult(BaseModel):
    provider: str = "offline"
    model: str = "deterministic-nlp"
    target_role: str = ""
    tailored_summary: str = ""
    optimized_skills: list[str] = Field(default_factory=list)
    rewritten_bullets: list[BulletRewriteResult] = Field(default_factory=list)
    tailored_markdown: str = ""
    before_ats_score: float = 0.0
    after_ats_score: float = 0.0
    score_delta: float = 0.0
    notes: list[str] = Field(default_factory=list)


class CoverLetterResult(BaseModel):
    provider: str = "offline"
    model: str = "deterministic-nlp"
    tone: str = "executive"
    subject_line: str = ""
    cover_letter_markdown: str = ""
    key_selling_points: list[str] = Field(default_factory=list)


class InterviewQuestionItem(BaseModel):
    category: Literal["technical", "behavioral", "gap_probe", "system_design"]
    question: str
    why_asked: str
    star_coaching_tip: str


class InterviewPrepResult(BaseModel):
    provider: str = "offline"
    model: str = "deterministic-nlp"
    focus_areas: list[str] = Field(default_factory=list)
    questions: list[InterviewQuestionItem] = Field(default_factory=list)


class CandidateRankItem(BaseModel):
    rank: int
    filename: str
    candidate_name: str
    overall_score: float
    grade: str
    matched_skill_count: int
    missing_required_count: int
    experience_years: float
    tfidf_similarity: float
    top_strength: str
    top_gap: str
    report: ATSScoreReport


class ResumeBuilderInput(BaseModel):
    full_name: str
    email: str = ""
    phone: str = ""
    location: str = ""
    linkedin: str = ""
    github: str = ""
    target_role: str
    years_experience: float = 0.0
    skills: list[str] = Field(default_factory=list)
    experiences: list[dict[str, Any]] = Field(default_factory=list)
    projects: list[dict[str, Any]] = Field(default_factory=list)
    education: list[dict[str, Any]] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    target_jd_text: str = ""
    enhance_with_llm: bool = True


class BuiltResumeResult(BaseModel):
    provider: str = "offline"
    model: str = "deterministic-nlp"
    markdown: str
    ats_score: float | None = None
    recommendations: list[str] = Field(default_factory=list)
