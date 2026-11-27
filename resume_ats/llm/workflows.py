"""High-tech AI & NLP workflows for semantic critique, bullet rewriting, tailoring, and prep."""

from __future__ import annotations

import re
from resume_ats.llm.base import LLMProvider
from resume_ats.models import (
    ATSScoreReport,
    BulletRewriteResult,
    BuiltResumeResult,
    CoverLetterResult,
    InterviewPrepResult,
    InterviewQuestionItem,
    JobDescription,
    LLMSemanticInsight,
    ParsedResume,
    ResumeBuilderInput,
    TailoredResumeResult,
)
from resume_ats.parsers.jd_parser import parse_job_description
from resume_ats.parsers.resume_structurer import parse_resume_text
from resume_ats.scoring.ats_scorer import score_resume_against_jd
from resume_ats.scoring.nlp_engine import audit_bullet

WEAK_OPENERS_REPLACEMENT = {
    "responsible for": "Led",
    "worked on": "Engineered",
    "helped with": "Collaborated to deliver",
    "assisted with": "Supported and executed",
    "tasked with": "Owned and delivered",
    "participated in": "Contributed to",
}


def _offline_semantic_insight(resume: ParsedResume, jd: JobDescription) -> LLMSemanticInsight:
    req_set = {s.lower() for s in jd.required_skills}
    matched = [s for s in resume.skills if s.lower() in req_set]
    missing = [s for s in jd.required_skills if s.lower() not in {x.lower() for x in resume.skills}]
    cov = len(matched) / max(1, len(jd.required_skills))
    fit = round(min(96.0, 48.0 + cov * 46.0), 1)
    verdict = (
        f"Candidate shows {int(cov * 100)}% required-skill alignment for {jd.title} "
        f"with {resume.total_experience_years} yrs parsed experience."
    )
    strengths = []
    if matched:
        strengths.append(f"Direct stack alignment on {', '.join(matched[:6])}.")
    if resume.projects:
        strengths.append(f"Demonstrated hands-on delivery across {len(resume.projects)} project(s).")
    if resume.total_experience_years >= (jd.min_years_experience or 0):
        strengths.append("Meets target experience baseline.")

    gaps = []
    if missing:
        gaps.append(f"Missing explicit required keywords: {', '.join(missing[:6])}.")
    if not resume.summary:
        gaps.append("Missing targeted professional summary tailored to the JD.")

    actions = []
    if missing:
        actions.append(f"Surface real experience or projects mentioning {', '.join(missing[:4])}.")
    actions.append("Ensure top 3 bullets per role open with strong action verbs and measurable metrics.")

    return LLMSemanticInsight(
        provider="offline",
        model="deterministic-nlp-v1",
        semantic_fit_score=fit,
        executive_verdict=verdict,
        strengths=strengths or ["Core resume structure is readable by ATS."],
        gaps_and_risks=gaps or ["No critical structural gaps detected."],
        transferable_skills=resume.skills[:6],
        top_priority_actions=actions,
    )


async def analyze_semantic_fit(
    resume: ParsedResume,
    jd: JobDescription,
    provider: LLMProvider,
) -> LLMSemanticInsight:
    """Run deep semantic evaluation using an LLM (or deterministic fallback when offline)."""
    if provider.provider_name == "offline":
        return _offline_semantic_insight(resume, jd)

    system_prompt = (
        "You are a principal technical recruiter and ATS optimization architect. "
        "Evaluate candidate-to-job semantic fit strictly from provided facts. Never invent experience."
    )
    user_prompt = (
        f"Analyze this resume against the job description and return JSON with keys:\n"
        f"- semantic_fit_score (number 0-100)\n"
        f"- executive_verdict (string, 1-2 sentences)\n"
        f"- strengths (array of 3 concise strings)\n"
        f"- gaps_and_risks (array of 3 concise strings)\n"
        f"- transferable_skills (array of strings)\n"
        f"- top_priority_actions (array of 3 actionable strings)\n\n"
        f"JOB DESCRIPTION:\n{jd.raw_text[:4500]}\n\n"
        f"RESUME:\n{resume.raw_text[:6000]}"
    )
    try:
        data = await provider.generate_json(system_prompt, user_prompt)
        raw_score = data.get("semantic_fit_score")
        fit_score = max(0.0, min(100.0, float(raw_score if raw_score is not None else 70.0)))
        return LLMSemanticInsight(
            provider=provider.provider_name,
            model=provider.model_name,
            semantic_fit_score=fit_score,
            executive_verdict=str(data.get("executive_verdict", "")),
            strengths=[str(x) for x in data.get("strengths", [])][:5],
            gaps_and_risks=[str(x) for x in data.get("gaps_and_risks", [])][:5],
            transferable_skills=[str(x) for x in data.get("transferable_skills", [])][:8],
            top_priority_actions=[str(x) for x in data.get("top_priority_actions", [])][:5],
        )
    except Exception:
        fallback = _offline_semantic_insight(resume, jd)
        fallback.executive_verdict += " (LLM call unavailable; fell back to deterministic NLP)."
        return fallback


def _offline_rewrite_bullet(bullet: str, jd_keywords: list[str]) -> BulletRewriteResult:
    audit = audit_bullet(bullet)
    text = bullet.strip()
    improvements: list[str] = []

    lowered = text.lower()
    replaced = False
    for weak, strong in WEAK_OPENERS_REPLACEMENT.items():
        if lowered.startswith(weak):
            text = strong + text[len(weak) :]
            replaced = True
            improvements.append(f"Replaced passive opener '{weak}' with '{strong}'.")
            break

    if not replaced and not audit.has_action_verb and text:
        lead = f"{text[0].lower()}{text[1:]}" if len(text) > 1 and text[1].islower() else text
        text = f"Engineered and delivered {lead}"
        improvements.append("Added strong opening action verb ('Engineered and delivered').")

    if not audit.has_metric:
        text = text.rstrip(".") + ", improving throughput and reliability by [X%] across production workloads."
        improvements.append("Inserted quantifiable impact placeholder [X%] — replace with your real metric.")

    if jd_keywords:
        missing_kw = [kw for kw in jd_keywords[:3] if kw.lower() not in text.lower()]
        if missing_kw and len(text.split()) < 26:
            text = text.rstrip(".") + f" leveraging {missing_kw[0]}."
            improvements.append(f"Aligned phrasing with target keyword '{missing_kw[0]}'.")

    return BulletRewriteResult(
        original=bullet,
        rewritten=text,
        improvements=improvements or ["Refined clarity and ATS keyword density."],
        star_breakdown={
            "Situation/Task": "Production engineering delivery",
            "Action": text.split(",")[0],
            "Result": "Quantified performance/reliability gain",
        },
        provider="offline",
    )


async def rewrite_bullet(
    bullet: str,
    jd_text: str,
    provider: LLMProvider,
) -> BulletRewriteResult:
    """Upgrade a single resume bullet into STAR-method ATS-optimized phrasing."""
    jd = parse_job_description(jd_text) if jd_text.strip() else JobDescription(raw_text="")
    if provider.provider_name == "offline":
        return _offline_rewrite_bullet(bullet, jd.required_skills)

    system_prompt = (
        "You are an executive technical resume writer. Rewrite the bullet using the STAR/XYZ formula "
        "(Accomplished [X] as measured by [Y] by doing [Z]). Do NOT invent fake numbers—if a metric is missing, "
        "use a bracketed placeholder like [X%] or [N ms]. Return valid JSON."
    )
    user_prompt = (
        f"Target keywords: {', '.join(jd.required_skills[:10])}\n"
        f"Original bullet: {bullet}\n\n"
        f"Return JSON with keys: rewritten (string), improvements (array of strings), "
        f"star_breakdown (object with Situation, Task, Action, Result)."
    )
    try:
        data = await provider.generate_json(system_prompt, user_prompt)
        return BulletRewriteResult(
            original=bullet,
            rewritten=str(data.get("rewritten", bullet)),
            improvements=[str(x) for x in data.get("improvements", [])],
            star_breakdown={str(k): str(v) for k, v in (data.get("star_breakdown") or {}).items()},
            provider=provider.provider_name,
        )
    except Exception:
        return _offline_rewrite_bullet(bullet, jd.required_skills)


def _assemble_markdown_resume(
    resume: ParsedResume,
    summary: str,
    skills: list[str],
    bullet_map: dict[str, str],
) -> str:
    lines: list[str] = []
    name = resume.contact.full_name or "Candidate Name"
    lines.append(f"# {name}")
    contact_parts = [
        p
        for p in [
            resume.contact.email,
            resume.contact.phone,
            resume.contact.location,
            resume.contact.linkedin,
            resume.contact.github,
            resume.contact.portfolio,
        ]
        if p
    ]
    if contact_parts:
        lines.append(" | ".join(contact_parts))
    lines.append("")

    if summary:
        lines.append("## Professional Summary")
        lines.append(summary)
        lines.append("")

    if skills:
        lines.append("## Technical Skills")
        lines.append(", ".join(skills))
        lines.append("")

    if resume.experience:
        lines.append("## Experience")
        for exp in resume.experience:
            header_parts = [p for p in [exp.title, exp.company, exp.date_range] if p]
            lines.append(f"### {' | '.join(header_parts)}")
            for b in exp.bullets:
                lines.append(f"- {bullet_map.get(b, b)}")
            lines.append("")

    if resume.projects:
        lines.append("## Projects")
        for proj in resume.projects:
            lines.append(f"### {proj.name}")
            for b in proj.bullets:
                lines.append(f"- {bullet_map.get(b, b)}")
            lines.append("")

    if resume.education:
        lines.append("## Education")
        for edu in resume.education:
            parts = [p for p in [edu.degree, edu.institution, edu.year] if p]
            lines.append(f"- {', '.join(parts)}")
        lines.append("")

    if resume.certifications:
        lines.append("## Certifications")
        for cert in resume.certifications:
            lines.append(f"- {cert}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


async def tailor_resume(
    resume: ParsedResume,
    jd: JobDescription,
    provider: LLMProvider,
) -> TailoredResumeResult:
    """Tailor summary, skills ordering, and top bullets for a target JD and verify score delta."""
    before_report = score_resume_against_jd(resume, jd)

    # Prioritize JD-matched skills first
    jd_skill_order = {s.lower(): idx for idx, s in enumerate(jd.required_skills + jd.preferred_skills)}
    ordered_skills = sorted(
        resume.skills,
        key=lambda s: (jd_skill_order.get(s.lower(), 999), s.lower()),
    )

    target_bullets = resume.all_bullets[:8]
    rewritten_list: list[BulletRewriteResult] = []
    tailored_summary = resume.summary

    if provider.provider_name != "offline":
        system_prompt = (
            "You are an expert ATS Resume Strategist. Tailor the candidate's summary and bullets for the target JD. "
            "Preserve truthfulness—do not fabricate companies, titles, or fake skills the candidate lacks. Return JSON."
        )
        user_prompt = (
            f"TARGET ROLE: {jd.title}\n"
            f"JD REQUIRED SKILLS: {', '.join(jd.required_skills)}\n"
            f"JD SUMMARY:\n{jd.raw_text[:2500]}\n\n"
            f"CANDIDATE SUMMARY: {resume.summary}\n"
            f"CANDIDATE SKILLS: {', '.join(ordered_skills)}\n"
            f"BULLETS TO UPGRADE:\n" + "\n".join(f"- {b}" for b in target_bullets) + "\n\n"
            "Return JSON with keys:\n"
            "- tailored_summary (string, 2-3 high-impact ATS sentences)\n"
            "- bullet_rewrites (array of objects: {original, rewritten, improvements})"
        )
        try:
            data = await provider.generate_json(system_prompt, user_prompt)
            if data.get("tailored_summary"):
                tailored_summary = str(data["tailored_summary"])
            for item in data.get("bullet_rewrites", []):
                orig = str(item.get("original", ""))
                rew = str(item.get("rewritten", orig))
                if orig:
                    rewritten_list.append(
                        BulletRewriteResult(
                            original=orig,
                            rewritten=rew,
                            improvements=[str(x) for x in item.get("improvements", [])],
                            provider=provider.provider_name,
                        )
                    )
        except Exception:
            rewritten_list = []

    if not tailored_summary:
        top_matches = ", ".join(before_report.matched_skills[:5] or ordered_skills[:5])
        tailored_summary = (
            f"Results-oriented {jd.title} specialist with {resume.total_experience_years or 'proven'} "
            f"years of hands-on engineering experience across {top_matches}. "
            f"Focused on delivering scalable, high-reliability systems aligned with business KPIs."
        )
    elif jd.title and jd.title.lower() not in tailored_summary.lower():
        tailored_summary = f"Target-aligned {jd.title}: {tailored_summary}"

    if not rewritten_list:
        rewritten_list = [_offline_rewrite_bullet(b, jd.required_skills) for b in target_bullets]

    bullet_map = {item.original: item.rewritten for item in rewritten_list}
    tailored_md = _assemble_markdown_resume(resume, tailored_summary, ordered_skills, bullet_map)
    reparsed = parse_resume_text(tailored_md, filename=f"tailored_{resume.filename}", file_format="md")
    after_report = score_resume_against_jd(reparsed, jd)

    notes = [
        f"Reordered {len(ordered_skills)} skills to surface JD-critical terms at the top.",
        f"Upgraded {len(rewritten_list)} experience/project bullets using strong action verbs and impact framing.",
    ]
    if before_report.missing_required_skills:
        notes.append(
            f"Still verify if you have authentic experience with: {', '.join(before_report.missing_required_skills[:5])}."
        )

    return TailoredResumeResult(
        provider=provider.provider_name,
        model=provider.model_name,
        target_role=jd.title,
        tailored_summary=tailored_summary,
        optimized_skills=ordered_skills,
        rewritten_bullets=rewritten_list,
        tailored_markdown=tailored_md,
        before_ats_score=before_report.overall_score,
        after_ats_score=after_report.overall_score,
        score_delta=round(after_report.overall_score - before_report.overall_score, 2),
        notes=notes,
    )


async def generate_cover_letter(
    resume: ParsedResume,
    jd: JobDescription,
    tone: str,
    provider: LLMProvider,
) -> CoverLetterResult:
    """Generate a tailored, ATS-aligned cover letter."""
    report = score_resume_against_jd(resume, jd)
    selling_points = [
        f"Aligned core expertise in {', '.join(report.matched_skills[:4]) or 'software engineering'}",
        f"{resume.total_experience_years or 'Proven'} years of delivery experience",
    ]
    if resume.all_bullets:
        selling_points.append(f"Track record: {resume.all_bullets[0]}")

    name = resume.contact.full_name or "Candidate"
    company = jd.company or "Hiring Team"
    subject = f"Application for {jd.title} — {name}"

    if provider.provider_name != "offline":
        system_prompt = (
            f"You are an executive career coach writing a concise, persuasive cover letter in a {tone} tone. "
            "Ground every claim in the candidate's resume. Return JSON."
        )
        user_prompt = (
            f"Role: {jd.title} at {company}\n"
            f"Matched skills: {', '.join(report.matched_skills[:8])}\n"
            f"Resume:\n{resume.raw_text[:4500]}\n\n"
            f"Job Description:\n{jd.raw_text[:3000]}\n\n"
            "Return JSON with keys: subject_line, cover_letter_markdown, key_selling_points (array of 3 strings)."
        )
        try:
            data = await provider.generate_json(system_prompt, user_prompt)
            letter_text = str(data.get("cover_letter_markdown", "")).strip()
            if letter_text:
                return CoverLetterResult(
                    provider=provider.provider_name,
                    model=provider.model_name,
                    tone=tone,
                    subject_line=str(data.get("subject_line", subject)),
                    cover_letter_markdown=letter_text,
                    key_selling_points=[str(x) for x in data.get("key_selling_points", selling_points)],
                )
        except Exception:
            pass

    top_skills = ", ".join(report.matched_skills[:5] or resume.skills[:5])
    highlight_bullets = "\n".join(f"- {b}" for b in resume.all_bullets[:3])
    letter_md = (
        f"**Subject:** {subject}\n\n"
        f"Dear {company} Hiring Team,\n\n"
        f"I am excited to apply for the **{jd.title}** position. With {resume.total_experience_years or 'proven'} "
        f"years of experience building high-impact systems using **{top_skills}**, I bring a direct match for your team's priorities.\n\n"
        f"Selected highlights from my background include:\n{highlight_bullets}\n\n"
        f"I would welcome the opportunity to discuss how my experience can accelerate {company}'s roadmap.\n\n"
        f"Sincerely,\n**{name}**"
    )
    return CoverLetterResult(
        provider="offline",
        model="deterministic-nlp-v1",
        tone=tone,
        subject_line=subject,
        cover_letter_markdown=letter_md,
        key_selling_points=selling_points,
    )


async def generate_interview_prep(
    resume: ParsedResume,
    jd: JobDescription,
    report: ATSScoreReport,
    provider: LLMProvider,
) -> InterviewPrepResult:
    """Generate role-specific technical, behavioral, and gap-probing interview coaching."""
    focus_areas = (
        report.missing_required_skills[:3] + report.matched_skills[:3] or ["System Architecture", "Delivery Impact"]
    )

    if provider.provider_name != "offline":
        system_prompt = (
            "You are a Staff Engineer and Hiring Manager preparing targeted interview questions "
            "based on a candidate's resume and job description gaps. Return JSON."
        )
        user_prompt = (
            f"Role: {jd.title}\n"
            f"Matched skills: {', '.join(report.matched_skills[:8])}\n"
            f"Missing required skills: {', '.join(report.missing_required_skills[:6])}\n"
            f"Resume excerpt:\n{resume.raw_text[:3500]}\n\n"
            "Return JSON with keys:\n"
            "- focus_areas (array of strings)\n"
            "- questions (array of 5 objects: {category: technical|behavioral|gap_probe|system_design, "
            "question, why_asked, star_coaching_tip})"
        )
        try:
            data = await provider.generate_json(system_prompt, user_prompt)
            allowed_cats = {"technical", "behavioral", "gap_probe", "system_design"}
            items = []
            for q in data.get("questions", []):
                if not q.get("question"):
                    continue
                raw_cat = str(q.get("category", "technical")).strip().lower().replace(" ", "_").replace("-", "_")
                cat = raw_cat if raw_cat in allowed_cats else "technical"
                items.append(
                    InterviewQuestionItem(
                        category=cat,  # type: ignore[arg-type]
                        question=str(q.get("question", "")),
                        why_asked=str(q.get("why_asked", "")),
                        star_coaching_tip=str(q.get("star_coaching_tip", "")),
                    )
                )
            if items:
                return InterviewPrepResult(
                    provider=provider.provider_name,
                    model=provider.model_name,
                    focus_areas=[str(x) for x in data.get("focus_areas", focus_areas)],
                    questions=items,
                )
        except Exception:
            pass

    questions: list[InterviewQuestionItem] = []
    if report.matched_skills:
        sk = report.matched_skills[0]
        questions.append(
            InterviewQuestionItem(
                category="technical",
                question=f"Walk through the most complex production challenge you solved using {sk}. What trade-offs did you evaluate?",
                why_asked=f"{sk} is a core matched requirement in the JD.",
                star_coaching_tip="Anchor on architecture constraints, latency/cost trade-offs, and measurable production results.",
            )
        )
    if report.missing_required_skills:
        gap = report.missing_required_skills[0]
        questions.append(
            InterviewQuestionItem(
                category="gap_probe",
                question=f"The role requires {gap}, which isn't prominent on your resume. How does your existing experience transfer to ramping quickly on {gap}?",
                why_asked="Evaluates ramp-up speed on a missing required skill.",
                star_coaching_tip="Bridge from an adjacent tool you already mastered and cite a fast self-directed ramp-up example.",
            )
        )
    questions.extend(
        [
            InterviewQuestionItem(
                category="system_design",
                question=f"Design a scalable, fault-tolerant service for a core {jd.title} workflow handling 10x traffic growth.",
                why_asked="Tests architecture depth, bottlenecks, and observability.",
                star_coaching_tip="Clarify SLAs first, then cover data modeling, caching, async queues, and monitoring.",
            ),
            InterviewQuestionItem(
                category="behavioral",
                question="Tell me about a time you disagreed with a technical or product decision. How did you resolve it?",
                why_asked="Assesses senior communication, ownership, and data-driven influence.",
                star_coaching_tip="Use STAR: emphasize objective benchmarks/metrics used to align stakeholders.",
            ),
        ]
    )
    return InterviewPrepResult(
        provider="offline",
        model="deterministic-nlp-v1",
        focus_areas=focus_areas,
        questions=questions,
    )


async def build_resume_from_profile(
    profile: ResumeBuilderInput,
    provider: LLMProvider,
) -> BuiltResumeResult:
    """Build a complete ATS-optimized resume in Markdown from structured user profile input."""
    lines = [f"# {profile.full_name}"]
    contact = [p for p in [profile.email, profile.phone, profile.location, profile.linkedin, profile.github] if p]
    if contact:
        lines.append(" | ".join(contact))
    lines.append("")

    summary = (
        f"{profile.target_role} with {profile.years_experience or 'proven'} years of experience delivering "
        f"production solutions in {', '.join(profile.skills[:6]) or 'software engineering'}."
    )
    lines.extend(["## Professional Summary", summary, ""])

    if profile.skills:
        lines.extend(["## Technical Skills", ", ".join(profile.skills), ""])

    if profile.experiences:
        lines.append("## Experience")
        for exp in profile.experiences:
            header = " | ".join(
                p for p in [exp.get("title", ""), exp.get("company", ""), exp.get("date_range", "")] if p
            )
            lines.append(f"### {header or 'Experience'}")
            for b in exp.get("bullets", []):
                rewritten = _offline_rewrite_bullet(str(b), profile.skills).rewritten
                lines.append(f"- {rewritten}")
            lines.append("")

    if profile.projects:
        lines.append("## Projects")
        for proj in profile.projects:
            lines.append(f"### {proj.get('name', 'Project')}")
            for b in proj.get("bullets", []):
                lines.append(f"- {b}")
            lines.append("")

    if profile.education:
        lines.append("## Education")
        for edu in profile.education:
            parts = [p for p in [edu.get("degree", ""), edu.get("institution", ""), edu.get("year", "")] if p]
            lines.append(f"- {', '.join(parts)}")
        lines.append("")

    if profile.certifications:
        lines.append("## Certifications")
        for c in profile.certifications:
            lines.append(f"- {c}")
        lines.append("")

    markdown = "\n".join(lines).strip() + "\n"

    if profile.enhance_with_llm and provider.provider_name != "offline":
        system_prompt = (
            "You are an elite ATS Resume Architect. Polish the provided resume markdown into an ATS-friendly, "
            "high-impact format. Keep all facts truthful and use clean Markdown headings (#, ##, ###) and '-' bullets."
        )
        user_prompt = (
            f"Target Role: {profile.target_role}\n"
            f"Target JD (if provided): {profile.target_jd_text[:2000]}\n\n"
            f"Draft Resume Markdown:\n{markdown}"
        )
        try:
            polished = await provider.generate_text(system_prompt, user_prompt)
            if polished.strip() and "#" in polished:
                markdown = polished.strip() + "\n"
        except Exception:
            pass

    ats_score = None
    recs: list[str] = []
    if profile.target_jd_text.strip():
        parsed = parse_resume_text(markdown, filename="built_resume.md", file_format="md")
        jd = parse_job_description(profile.target_jd_text)
        report = score_resume_against_jd(parsed, jd)
        ats_score = report.overall_score
        recs = report.recommendations

    return BuiltResumeResult(
        provider=provider.provider_name,
        model=provider.model_name,
        markdown=markdown,
        ats_score=ats_score,
        recommendations=recs,
    )
