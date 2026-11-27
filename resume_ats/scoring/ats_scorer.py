"""Calibrated multi-dimension ATS scoring engine."""

from __future__ import annotations

import re
import uuid
from resume_ats.models import (
    ATSScoreReport,
    DimensionScore,
    JobDescription,
    LLMSemanticInsight,
    ParsedResume,
    SkillMatchDetail,
)
from resume_ats.scoring.nlp_engine import (
    audit_bullet,
    compute_bm25_score,
    compute_tfidf_cosine,
    detect_cliches,
)


def _grade_from_score(score: float) -> tuple[str, str]:
    if score >= 90:
        return "S", "Very High (90%+ ATS Shortlist)"
    if score >= 80:
        return "A", "High (75–90% ATS Shortlist)"
    if score >= 68:
        return "B", "Moderate-High (55–75% ATS Shortlist)"
    if score >= 55:
        return "C", "Borderline (30–55% — Needs Tailoring)"
    return "D", "Low (<30% — Major Keyword/Structure Gaps)"


def _score_skills(resume: ParsedResume, jd: JobDescription) -> tuple[float, list[SkillMatchDetail], list[str], list[str], list[str]]:
    resume_skills_lower = {s.lower(): s for s in resume.skills}
    raw_lower = resume.raw_text.lower()

    matrix: list[SkillMatchDetail] = []
    matched: list[str] = []
    missing_req: list[str] = []
    missing_pref: list[str] = []

    weighted_earned = 0.0
    weighted_total = 0.0

    def check_skill(skill: str, category: str, weight: float) -> None:
        nonlocal weighted_earned, weighted_total
        weighted_total += weight
        low = skill.lower()
        escaped = re.escape(low)
        if len(low) <= 2 and "-" not in low:
            text_match = bool(re.search(rf"(?<![a-z0-9\-]){escaped}(?![a-z0-9\-])", raw_lower))
        else:
            text_match = bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", raw_lower))

        if low in resume_skills_lower:
            weighted_earned += weight
            matched.append(skill)
            matrix.append(
                SkillMatchDetail(
                    skill=skill,
                    category=category,  # type: ignore[arg-type]
                    status="exact",
                    weight=weight,
                    evidence=f"Found skill '{resume_skills_lower[low]}' in resume",
                )
            )
        elif text_match:
            weighted_earned += weight * 0.85
            matched.append(skill)
            matrix.append(
                SkillMatchDetail(
                    skill=skill,
                    category=category,  # type: ignore[arg-type]
                    status="semantic",
                    weight=weight,
                    evidence="Mentioned in resume text",
                )
            )
        else:
            if category == "required":
                missing_req.append(skill)
            elif category == "preferred":
                missing_pref.append(skill)
            matrix.append(
                SkillMatchDetail(
                    skill=skill,
                    category=category,  # type: ignore[arg-type]
                    status="missing",
                    weight=weight,
                    evidence="",
                )
            )

    for sk in jd.required_skills:
        check_skill(sk, "required", jd.keyword_weights.get(sk, 2.5))
    for sk in jd.preferred_skills:
        check_skill(sk, "preferred", jd.keyword_weights.get(sk, 1.2))

    # Also check high-weight non-taxonomy domain keywords
    seen_lower = {s.lower() for s in jd.required_skills + jd.preferred_skills}
    for kw, weight in jd.keyword_weights.items():
        if kw.lower() in seen_lower:
            continue
        check_skill(kw, "domain", weight * 0.7)

    if weighted_total == 0.0:
        return 75.0, matrix, matched, missing_req, missing_pref

    score = round(min(100.0, (weighted_earned / weighted_total) * 100.0), 2)
    return score, matrix, list(dict.fromkeys(matched)), missing_req, missing_pref


def _score_experience_fit(resume: ParsedResume, jd: JobDescription) -> tuple[float, str]:
    years = resume.total_experience_years
    req_years = jd.min_years_experience

    if req_years is None:
        if years >= 2.0:
            return 88.0, f"Detected {years} yrs experience; JD specifies no strict minimum."
        if len(resume.experience) > 0:
            return 78.0, f"Detected {len(resume.experience)} experience entries."
        return 55.0, "Limited experience entries detected."

    if years >= req_years:
        return 96.0, f"Meets/exceeds JD minimum ({years} yrs vs {req_years}+ yrs required)."
    ratio = years / max(1.0, req_years)
    if ratio >= 0.75:
        return 80.0, f"Close to experience bar ({years} yrs vs {req_years}+ yrs required)."
    if ratio >= 0.45:
        return 62.0, f"Below stated years ({years} yrs vs {req_years}+ yrs); highlight project impact."
    return 42.0, f"Significant experience gap ({years} yrs vs {req_years}+ yrs required)."


def _score_formatting(resume: ParsedResume) -> tuple[float, str]:
    penalty = sum(d.impact_points for d in resume.formatting_diagnostics)
    score = max(35.0, min(100.0, 100.0 - penalty))
    if not resume.formatting_diagnostics:
        return 100.0, "Clean ATS-friendly structure with zero formatting warnings."
    return round(score, 2), f"{len(resume.formatting_diagnostics)} formatting/parseability check(s) flagged."


def _score_sections(resume: ParsedResume) -> tuple[float, str]:
    expected = ["summary", "skills", "experience", "education"]
    present = sum(1 for sec in expected if sec in resume.sections_found)
    bonus = 10.0 if ("projects" in resume.sections_found or "certifications" in resume.sections_found) else 0.0
    score = min(100.0, (present / len(expected)) * 90.0 + bonus)
    missing = [s for s in expected if s not in resume.sections_found]
    note = "All core ATS sections present." if not missing else f"Missing sections: {', '.join(missing)}."
    return round(score, 2), note


def score_resume_against_jd(
    resume: ParsedResume,
    jd: JobDescription,
    llm_insight: LLMSemanticInsight | None = None,
) -> ATSScoreReport:
    """Compute a transparent, explainable 6-dimension ATS score report."""
    skill_score, matrix, matched, missing_req, missing_pref = _score_skills(resume, jd)

    tfidf = compute_tfidf_cosine(resume.raw_text, jd.raw_text)
    bm25 = compute_bm25_score(jd.raw_text, resume.raw_text)
    # Calibrate cosine similarity (typical strong resume/JD cosine is 0.25–0.55)
    tfidf_scaled = min(100.0, tfidf * 210.0)
    ir_score = 0.5 * tfidf_scaled + 0.5 * bm25
    if llm_insight and llm_insight.semantic_fit_score > 0:
        semantic_score = round(0.6 * ir_score + 0.4 * llm_insight.semantic_fit_score, 2)
        semantic_note = f"Blended TF-IDF ({tfidf:.2f}), BM25 ({bm25:.1f}), and LLM semantic fit ({llm_insight.semantic_fit_score:.1f})."
    else:
        semantic_score = round(ir_score, 2)
        semantic_note = f"TF-IDF cosine={tfidf:.2f}, BM25 relevance={bm25:.1f}/100."

    bullet_audits = [audit_bullet(b) for b in resume.all_bullets[:30]]
    if bullet_audits:
        quant_ratio = sum(1 for b in bullet_audits if b.has_metric) / len(bullet_audits)
        action_ratio = sum(1 for b in bullet_audits if b.has_action_verb) / len(bullet_audits)
        avg_bullet = sum(b.quality_score for b in bullet_audits) / len(bullet_audits)
        impact_score = round(min(100.0, 0.65 * avg_bullet + 20.0 * quant_ratio + 15.0 * action_ratio), 2)
        impact_note = f"{int(quant_ratio * 100)}% quantified bullets, {int(action_ratio * 100)}% strong action verbs."
    else:
        quant_ratio = 0.0
        action_ratio = 0.0
        impact_score = 40.0
        impact_note = "No structured achievement bullets detected."

    exp_score, exp_note = _score_experience_fit(resume, jd)
    fmt_score, fmt_note = _score_formatting(resume)
    sec_score, sec_note = _score_sections(resume)

    dimensions = [
        DimensionScore(
            name="Keyword & Skill Match",
            score=skill_score,
            weight=0.35,
            weighted_contribution=round(skill_score * 0.35, 2),
            rationale=f"Matched {len(matched)} skills; missing {len(missing_req)} required, {len(missing_pref)} preferred.",
        ),
        DimensionScore(
            name="Semantic & IR Relevance",
            score=semantic_score,
            weight=0.20,
            weighted_contribution=round(semantic_score * 0.20, 2),
            rationale=semantic_note,
        ),
        DimensionScore(
            name="Impact & Quantification",
            score=impact_score,
            weight=0.18,
            weighted_contribution=round(impact_score * 0.18, 2),
            rationale=impact_note,
        ),
        DimensionScore(
            name="Experience & Seniority Fit",
            score=exp_score,
            weight=0.12,
            weighted_contribution=round(exp_score * 0.12, 2),
            rationale=exp_note,
        ),
        DimensionScore(
            name="Formatting & Parseability",
            score=fmt_score,
            weight=0.08,
            weighted_contribution=round(fmt_score * 0.08, 2),
            rationale=fmt_note,
        ),
        DimensionScore(
            name="Section Completeness",
            score=sec_score,
            weight=0.07,
            weighted_contribution=round(sec_score * 0.07, 2),
            rationale=sec_note,
        ),
    ]

    cliches = detect_cliches(resume.raw_text)
    cliche_penalty = min(6.0, len(cliches) * 1.5)
    overall = round(max(0.0, min(100.0, sum(d.weighted_contribution for d in dimensions) - cliche_penalty)), 2)
    grade, pass_prob = _grade_from_score(overall)

    recommendations: list[str] = []
    if missing_req:
        recommendations.append(
            f"Add authentic evidence/projects for missing required skills: {', '.join(missing_req[:8])}."
        )
    if missing_pref:
        recommendations.append(
            f"Consider weaving in preferred JD keywords where accurate: {', '.join(missing_pref[:6])}."
        )
    if quant_ratio < 0.5:
        recommendations.append(
            "Quantify more experience bullets with concrete metrics (%, $, latency reduction, user scale)."
        )
    if action_ratio < 0.7:
        recommendations.append(
            "Begin bullets with strong action verbs (Architected, Engineered, Automated, Reduced) instead of passive phrasing."
        )
    if cliches:
        recommendations.append(f"Remove cliché/passive phrases: {', '.join(cliches[:5])}.")
    for diag in resume.formatting_diagnostics:
        if diag.severity in ("critical", "warning"):
            recommendations.append(diag.message)
    if llm_insight and llm_insight.top_priority_actions:
        for action in llm_insight.top_priority_actions:
            if action not in recommendations:
                recommendations.append(action)

    return ATSScoreReport(
        analysis_id=str(uuid.uuid4())[:12],
        overall_score=overall,
        grade=grade,  # type: ignore[arg-type]
        pass_probability=pass_prob,
        dimensions=dimensions,
        tfidf_cosine_similarity=tfidf,
        bm25_relevance_score=bm25,
        matched_skills=matched,
        missing_required_skills=missing_req,
        missing_preferred_skills=missing_pref,
        skill_matrix=matrix,
        bullet_audits=bullet_audits,
        quantified_bullet_ratio=round(quant_ratio, 2),
        action_verb_ratio=round(action_ratio, 2),
        cliche_warnings=cliches,
        formatting_diagnostics=resume.formatting_diagnostics,
        recommendations=recommendations[:10],
        llm_insight=llm_insight,
        parsed_resume=resume,
        parsed_jd=jd,
    )
