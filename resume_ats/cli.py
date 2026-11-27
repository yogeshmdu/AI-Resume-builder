"""Click CLI for ResumeForge ATS — analyze, rank, tailor, export, and serve."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import click
import uvicorn

from resume_ats.config import get_settings
from resume_ats.exporters.resume_exporter import export_resume_docx, export_resume_html, export_resume_pdf
from resume_ats.llm.providers import create_llm_provider
from resume_ats.llm.workflows import (
    analyze_semantic_fit,
    generate_cover_letter,
    generate_interview_prep,
    tailor_resume,
)
from resume_ats.parsers.document_parser import extract_text_from_file
from resume_ats.parsers.jd_parser import parse_job_description
from resume_ats.parsers.resume_structurer import parse_resume_text
from resume_ats.scoring.ats_scorer import score_resume_against_jd


def _load_resume(path: str):
    raw, fmt = extract_text_from_file(path)
    return parse_resume_text(raw, filename=Path(path).name, file_format=fmt)


def _load_jd(path: str):
    p = Path(path)
    if p.is_file():
        if p.suffix.lower() in {".pdf", ".docx"}:
            text, _ = extract_text_from_file(p)
        else:
            text = p.read_text(encoding="utf-8")
    else:
        text = path
    return parse_job_description(text)


@click.group()
def cli() -> None:
    """ResumeForge ATS — High-Tech Pure-Python Resume ATS & Multi-LLM CLI."""


@cli.command()
@click.argument("resume_path", type=click.Path(exists=True))
@click.argument("jd_path")
@click.option("--provider", default="auto", help="auto|gemini|openai|anthropic|ollama|offline")
@click.option("--model", default="", help="Optional model override")
@click.option("--json-out", is_flag=True, help="Print full JSON report")
def analyze(resume_path: str, jd_path: str, provider: str, model: str, json_out: bool) -> None:
    """Score a resume (.pdf/.docx/.md/.txt) against a Job Description."""
    resume = _load_resume(resume_path)
    jd = _load_jd(jd_path)
    llm = create_llm_provider(provider_override=provider, model_override=model, settings=get_settings())
    insight = asyncio.run(analyze_semantic_fit(resume, jd, llm))
    report = score_resume_against_jd(resume, jd, llm_insight=insight)

    if json_out:
        click.echo(report.model_dump_json(indent=2))
        return

    click.echo(f"\n=== ATS SCORE: {report.overall_score}/100 (Grade {report.grade}) ===")
    click.echo(f"Pass Probability: {report.pass_probability}")
    click.echo(f"TF-IDF Cosine: {report.tfidf_cosine_similarity} | BM25: {report.bm25_relevance_score}/100")
    click.echo("\nDimensions:")
    for d in report.dimensions:
        click.echo(f"  - {d.name}: {d.score}/100 ({d.rationale})")
    click.echo(f"\nMatched Skills ({len(report.matched_skills)}): {', '.join(report.matched_skills)}")
    click.echo(f"Missing Required ({len(report.missing_required_skills)}): {', '.join(report.missing_required_skills)}")
    if report.llm_insight:
        click.echo(f"\n[{report.llm_insight.provider}] Verdict: {report.llm_insight.executive_verdict}")
    click.echo("\nTop Recommendations:")
    for idx, rec in enumerate(report.recommendations, start=1):
        click.echo(f"  {idx}. {rec}")


@cli.command()
@click.argument("jd_path")
@click.argument("resume_paths", nargs=-1, required=True, type=click.Path(exists=True))
def rank(jd_path: str, resume_paths: tuple[str, ...]) -> None:
    """Rank multiple resumes against one Job Description."""
    jd = _load_jd(jd_path)
    scored = []
    for rp in resume_paths:
        res = _load_resume(rp)
        scored.append(score_resume_against_jd(res, jd))
    scored.sort(key=lambda r: -r.overall_score)
    click.echo(f"\n=== Candidate Leaderboard ({jd.title}) ===")
    for idx, rep in enumerate(scored, start=1):
        name = rep.parsed_resume.contact.full_name or rep.parsed_resume.filename
        click.echo(
            f"#{idx}  {rep.overall_score:5.1f} [{rep.grade}]  {name} ({rep.parsed_resume.filename}) "
            f"| Matched: {len(rep.matched_skills)} | Missing Req: {len(rep.missing_required_skills)}"
        )


@cli.command()
@click.argument("resume_path", type=click.Path(exists=True))
@click.argument("jd_path")
@click.option("--provider", default="auto")
@click.option("--model", default="", help="Optional model override")
@click.option("--out", default="tailored_resume.md", help="Output path (.md, .pdf, .docx, or .html)")
def tailor(resume_path: str, jd_path: str, provider: str, model: str, out: str) -> None:
    """Tailor a resume to a JD and export to Markdown, PDF, DOCX, or HTML."""
    resume = _load_resume(resume_path)
    jd = _load_jd(jd_path)
    llm = create_llm_provider(provider_override=provider, model_override=model, settings=get_settings())
    result = asyncio.run(tailor_resume(resume, jd, llm))

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    if ext == ".pdf":
        out_path.write_bytes(export_resume_pdf(result.tailored_markdown))
    elif ext == ".docx":
        out_path.write_bytes(export_resume_docx(result.tailored_markdown))
    elif ext == ".html":
        out_path.write_text(export_resume_html(result.tailored_markdown), encoding="utf-8")
    else:
        out_path.write_text(result.tailored_markdown, encoding="utf-8")

    click.echo(
        f"Tailored resume saved to {out_path} "
        f"(Score: {result.before_ats_score} -> {result.after_ats_score}, delta {result.score_delta:+.2f})"
    )


@cli.command("career-kit")
@click.argument("resume_path", type=click.Path(exists=True))
@click.argument("jd_path")
@click.option("--provider", default="auto")
@click.option("--model", default="", help="Optional model override")
def career_kit(resume_path: str, jd_path: str, provider: str, model: str) -> None:
    """Generate a tailored cover letter and targeted interview prep JSON."""
    resume = _load_resume(resume_path)
    jd = _load_jd(jd_path)
    report = score_resume_against_jd(resume, jd)
    llm = create_llm_provider(provider_override=provider, model_override=model, settings=get_settings())
    cl = asyncio.run(generate_cover_letter(resume, jd, "executive", llm))
    ip = asyncio.run(generate_interview_prep(resume, jd, report, llm))
    click.echo(json.dumps({"cover_letter": cl.model_dump(), "interview_prep": ip.model_dump()}, indent=2))


@cli.command()
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=8000, type=int)
@click.option("--reload", is_flag=True)
def serve(host: str, port: int, reload: bool) -> None:
    """Launch the FastAPI ATS web dashboard and REST API."""
    uvicorn.run("resume_ats.api.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    cli()
