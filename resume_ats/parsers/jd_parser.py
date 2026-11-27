"""Job Description parser extracting required/preferred skills, seniority, and weights."""

from __future__ import annotations

import re
from resume_ats.models import JobDescription
from resume_ats.parsers.resume_structurer import extract_skills_from_text
from resume_ats.parsers.taxonomy import STOPWORDS


REQUIRED_CUES = ("required", "must have", "requirements", "qualifications", "minimum", "what you bring")
PREFERRED_CUES = ("preferred", "nice to have", "bonus", "plus", "desired", "good to have")
JD_NOISE_WORDS = {
    "qualifications", "requirements", "responsibilities", "preferred", "required",
    "bonus", "plus", "benefits", "salary", "compensation", "equal", "opportunity",
    "employer", "candidate", "candidates", "position", "seeking", "title", "company",
    "including", "strong", "excellent", "skills", "knowledge", "familiarity",
}
EDU_PATTERNS = (
    (r"\b(?:bachelor'?s|b\.s\.)\b", "Bachelor's / B.S."),
    (r"\b(?:master'?s|m\.s\.)\b", "Master's / M.S."),
    (r"\b(?:ph\.?d\.?|doctorate)\b", "Ph.D. / Doctorate"),
)


def _infer_seniority(text: str, min_years: float | None) -> str:
    lowered = text.lower()
    if any(k in lowered for k in ("staff ", "principal ", "director", "vp ", "head of")):
        return "staff+"
    if any(k in lowered for k in ("senior ", "sr.", "lead ", "tech lead")):
        return "senior"
    if any(k in lowered for k in ("junior", "jr.", "entry level", "intern", "graduate")):
        return "junior"
    if min_years is not None:
        if min_years >= 7:
            return "staff+"
        if min_years >= 4:
            return "senior"
        if min_years <= 1.5:
            return "junior"
    return "mid"


def _extract_title_and_company(lines: list[str]) -> tuple[str, str]:
    title = ""
    company = ""
    for line in lines[:6]:
        clean = line.strip("#* ").strip()
        if not clean:
            continue
        if not title:
            if " at " in clean.lower():
                parts = re.split(r"\s+at\s+", clean, maxsplit=1, flags=re.I)
                title, company = parts[0].strip(), parts[1].strip()
            elif " - " in clean:
                parts = clean.split(" - ", 1)
                title, company = parts[0].strip(), parts[1].strip()
            else:
                title = clean[:90]
        elif not company and clean.lower().startswith("company:"):
            company = clean.split(":", 1)[1].strip()
    return title, company


def _extract_domain_keywords(text: str, existing_skills: set[str]) -> dict[str, float]:
    """Compute weighted technical/domain keywords from JD frequency and section cues."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#.\-/]{1,30}", text)
    freq: dict[str, int] = {}
    for tok in tokens:
        low = tok.lower().strip(".,;:()")
        if len(low) < 2 or low in STOPWORDS or low.isdigit():
            continue
        freq[low] = freq.get(low, 0) + 1

    weights: dict[str, float] = {}
    for sk in existing_skills:
        weights[sk] = 2.0

    for word, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        if len(weights) >= 35:
            break
        if word in JD_NOISE_WORDS:
            continue
        if count >= 2 and word not in {k.lower() for k in weights}:
            weights[word] = min(1.8, 0.8 + 0.25 * count)

    return weights


def parse_job_description(raw_text: str) -> JobDescription:
    """Parse raw job description text into structured requirements and keyword weights."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    title, company = _extract_title_and_company(lines)

    required_lines: list[str] = []
    preferred_lines: list[str] = []
    responsibility_lines: list[str] = []

    mode = "general"
    for line in lines:
        head, sep, tail = line.partition(":")
        cue_text = head.lower().strip() if sep else line.lower().rstrip(":")
        if any(cue in cue_text for cue in PREFERRED_CUES) and len(cue_text.split()) <= 8:
            mode = "preferred"
            if tail.strip():
                preferred_lines.append(tail.strip())
            continue
        if any(cue in cue_text for cue in REQUIRED_CUES) and len(cue_text.split()) <= 8:
            mode = "required"
            if tail.strip():
                required_lines.append(tail.strip())
            continue
        if any(cue in cue_text for cue in ("responsibilities", "what you'll do", "what you will do")) and len(cue_text.split()) <= 8:
            mode = "responsibilities"
            if tail.strip():
                responsibility_lines.append(tail.strip().lstrip("-*• "))
            continue

        if mode == "preferred":
            preferred_lines.append(line)
        elif mode == "required":
            required_lines.append(line)
        elif mode == "responsibilities":
            responsibility_lines.append(line.lstrip("-*• "))

    _, all_skills = extract_skills_from_text(raw_text)
    _, req_skills = extract_skills_from_text("\n".join(required_lines)) if required_lines else ([], [])
    _, pref_skills = extract_skills_from_text("\n".join(preferred_lines)) if preferred_lines else ([], [])

    if not req_skills:
        pref_set = set(pref_skills)
        req_skills = [sk for sk in all_skills if sk not in pref_set]
    else:
        req_set = set(req_skills)
        for sk in all_skills:
            if sk not in req_set and sk not in pref_skills:
                pref_skills.append(sk)

    years_matches = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:-|to)?\s*\d*\s+years?", raw_text, re.I)]
    min_years = min(years_matches) if years_matches else None
    seniority = _infer_seniority(raw_text, min_years)

    edu_reqs = []
    for pattern, label in EDU_PATTERNS:
        if re.search(pattern, raw_text, re.I):
            edu_reqs.append(label)

    weights = _extract_domain_keywords(raw_text, set(all_skills))
    for sk in req_skills:
        weights[sk] = 2.5
    for sk in pref_skills:
        weights.setdefault(sk, 1.3)

    return JobDescription(
        title=title or "Target Role",
        company=company,
        raw_text=raw_text,
        required_skills=req_skills,
        preferred_skills=pref_skills,
        all_keywords=list(weights.keys()),
        keyword_weights=weights,
        min_years_experience=min_years,
        seniority_level=seniority,
        education_requirements=edu_reqs,
        responsibilities=responsibility_lines[:12],
    )
