"""Structured resume parser, skill normalizer, and ATS formatting linter."""

from __future__ import annotations

import re
from datetime import datetime
from resume_ats.models import (
    ContactInfo,
    EducationEntry,
    ExperienceEntry,
    FormattingDiagnostic,
    ParsedResume,
    ProjectEntry,
)
from resume_ats.parsers.taxonomy import ALIAS_TO_CANONICAL, SECTION_PATTERNS, SKILL_SYNONYMS

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3}\)?[\s\-.]?)\d{3}[\s\-.]?\d{4}")
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?", re.I)
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9\-_.]+/?", re.I)
URL_RE = re.compile(r"https?://[^\s)>]+", re.I)

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

DATE_RANGE_RE = re.compile(
    r"(?:(?P<m1>[A-Za-z]{3,9}|0?[1-9]|1[0-2])(?:\s+|/))?(?P<y1>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    r"(?:(?P<present>present|current|now)|(?:(?P<m2>[A-Za-z]{3,9}|0?[1-9]|1[0-2])(?:\s+|/))?(?P<y2>(?:19|20)\d{2}))",
    re.I,
)


def normalize_skill(token: str) -> str:
    """Normalize known skill aliases to canonical casing."""
    cleaned = token.strip().strip(".,;:()[]{}")
    if not cleaned:
        return ""
    return ALIAS_TO_CANONICAL.get(cleaned.lower(), cleaned)


def extract_skills_from_text(text: str) -> tuple[list[str], list[str]]:
    """Extract raw matched skills and canonicalized skill names from text."""
    lowered = text.lower()
    canonical_found: list[str] = []
    seen: set[str] = set()

    for canonical, aliases in SKILL_SYNONYMS.items():
        candidates = {canonical.lower()} | aliases
        for alias in sorted(candidates, key=len, reverse=True):
            # Boundary-aware check handling symbols like C++, C#, .NET, CI/CD
            escaped = re.escape(alias)
            if len(alias) <= 2 and "-" not in alias:
                pattern = rf"(?<![A-Za-z0-9\-]){escaped}(?![A-Za-z0-9\-])"
            else:
                pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
            if re.search(pattern, lowered):
                if canonical not in seen:
                    seen.add(canonical)
                    canonical_found.append(canonical)
                break

    return canonical_found, canonical_found


def _detect_section(line: str) -> str | None:
    stripped = line.strip().strip("#*_ ").rstrip(":").strip().lower()
    if not stripped or len(stripped) > 48 or len(stripped.split()) > 5:
        return None
    for section_name, keywords in SECTION_PATTERNS.items():
        if stripped in keywords:
            return section_name
    return None


def _split_sections(lines: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    header_lines: list[str] = []
    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for line in lines:
        detected = _detect_section(line)
        if detected:
            current_section = detected
            sections.setdefault(current_section, [])
            continue
        if current_section is None:
            header_lines.append(line)
        else:
            sections[current_section].append(line)
    return header_lines, sections


def _extract_contact(header_lines: list[str], full_text: str) -> ContactInfo:
    top_block = "\n".join(header_lines[:10]) if header_lines else full_text[:800]
    email = (EMAIL_RE.search(full_text).group(0) if EMAIL_RE.search(full_text) else "")
    phone = (PHONE_RE.search(top_block).group(0) if PHONE_RE.search(top_block) else "")
    linkedin = (LINKEDIN_RE.search(full_text).group(0) if LINKEDIN_RE.search(full_text) else "")
    github = (GITHUB_RE.search(full_text).group(0) if GITHUB_RE.search(full_text) else "")

    full_name = ""
    for line in header_lines[:5]:
        cleaned = line.strip().strip("#*_ ").strip()
        if "|" in cleaned and ("@" in cleaned or "http" in cleaned.lower()):
            cleaned = cleaned.split("|", 1)[0].strip("#*_ ")
        if not cleaned or "@" in cleaned or "http" in cleaned.lower():
            continue
        if len(cleaned.split()) <= 5 and re.match(r"^[A-Za-z][A-Za-z .'\-]+$", cleaned):
            full_name = cleaned
            break

    portfolio = ""
    for match in URL_RE.findall(top_block):
        if "linkedin.com" not in match.lower() and "github.com" not in match.lower():
            portfolio = match
            break

    return ContactInfo(
        full_name=full_name,
        email=email,
        phone=phone,
        linkedin=linkedin,
        github=github,
        portfolio=portfolio,
    )


def _parse_month(token: str | None, default: int) -> int:
    if not token:
        return default
    if token.isdigit():
        val = int(token)
        return val if 1 <= val <= 12 else default
    return MONTH_MAP.get(token.lower(), default)


def _compute_months(match: re.Match[str]) -> int:
    now = datetime.now()
    y1 = int(match.group("y1"))
    m1 = _parse_month(match.group("m1"), 1)
    if match.group("present"):
        y2, m2 = now.year, now.month
    else:
        y2 = int(match.group("y2"))
        m2 = _parse_month(match.group("m2"), 12)
    months = (y2 - y1) * 12 + (m2 - m1) + 1
    return max(0, min(months, 480))


def _is_bullet_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith(("- ", "* ", "• ", "▪ "))


def _clean_bullet(line: str) -> str:
    return re.sub(r"^\s*[-*•▪]+\s*", "", line).strip()


def _parse_experience(lines: list[str]) -> tuple[list[ExperienceEntry], float]:
    entries: list[ExperienceEntry] = []
    current: ExperienceEntry | None = None
    total_months = 0

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if _is_bullet_line(line):
            bullet = _clean_bullet(line)
            if current is None:
                current = ExperienceEntry(title="Experience")
                entries.append(current)
            current.bullets.append(bullet)
            continue

        date_match = DATE_RANGE_RE.search(line)
        if date_match or "|" in line or line.startswith("###") or line.startswith("**"):
            header = line.strip("#* ").strip()
            months = _compute_months(date_match) if date_match else 0
            date_str = date_match.group(0) if date_match else ""
            title_part = header.replace(date_str, "").strip(" |,-–—")

            # Attach standalone date/company metadata line to the current header when appropriate
            if current is not None and not current.date_range and not current.bullets and date_match:
                current.date_range = date_str
                current.duration_months = months
                total_months += months
                if title_part and not current.company:
                    current.company = title_part
                continue

            total_months += months
            company = ""
            title = title_part
            if "|" in title_part:
                parts = [p.strip() for p in title_part.split("|") if p.strip()]
                title = parts[0] if parts else title_part
                company = parts[1] if len(parts) > 1 else ""
            elif " at " in title_part.lower():
                parts = re.split(r"\s+at\s+", title_part, maxsplit=1, flags=re.I)
                title, company = parts[0].strip(), parts[1].strip()
            elif " - " in title_part:
                parts = title_part.split(" - ", 1)
                title, company = parts[0].strip(), parts[1].strip()

            current = ExperienceEntry(
                title=title or "Role",
                company=company,
                date_range=date_str,
                duration_months=months,
            )
            entries.append(current)
        elif current is not None and not current.company and len(line.split()) <= 8:
            current.company = line
        elif current is not None:
            current.bullets.append(line)

    # Also capture explicit "X+ years of experience" if date parsing yields 0
    return entries, round(total_months / 12.0, 1)


def _parse_education(lines: list[str]) -> list[EducationEntry]:
    entries: list[EducationEntry] = []
    for raw in lines:
        line = _clean_bullet(raw.strip("#* "))
        if not line:
            continue
        year_match = re.search(r"(?:19|20)\d{2}", line)
        year = year_match.group(0) if year_match else ""
        cleaned_line = re.sub(rf"(?:\s*[|,(\-–—]\s*)?{re.escape(year)}\)?$", "", line).strip(" |,-") if year else line
        parts = [p.strip() for p in re.split(r"\||,", cleaned_line or line, maxsplit=1)]
        entries.append(
            EducationEntry(
                degree=parts[0],
                institution=parts[1] if len(parts) > 1 else "",
                year=year,
            )
        )
    return entries


def _parse_projects(lines: list[str]) -> list[ProjectEntry]:
    projects: list[ProjectEntry] = []
    current: ProjectEntry | None = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if _is_bullet_line(line):
            if current is None:
                current = ProjectEntry(name="Project")
                projects.append(current)
            current.bullets.append(_clean_bullet(line))
        else:
            name = line.strip("#* ").strip()
            _, stack = extract_skills_from_text(name)
            current = ProjectEntry(name=name, tech_stack=stack)
            projects.append(current)
    return projects


def _run_formatting_diagnostics(
    raw_text: str,
    contact: ContactInfo,
    sections: dict[str, list[str]],
    all_bullets: list[str],
    word_count: int,
) -> list[FormattingDiagnostic]:
    diagnostics: list[FormattingDiagnostic] = []

    if not contact.email:
        diagnostics.append(
            FormattingDiagnostic(
                severity="critical",
                code="MISSING_EMAIL",
                message="No valid email address detected in resume header.",
                impact_points=8.0,
            )
        )
    if not contact.phone:
        diagnostics.append(
            FormattingDiagnostic(
                severity="warning",
                code="MISSING_PHONE",
                message="No phone number detected; most ATS profiles expect phone contact.",
                impact_points=3.0,
            )
        )
    if not contact.linkedin and not contact.github:
        diagnostics.append(
            FormattingDiagnostic(
                severity="info",
                code="MISSING_SOCIAL_LINKS",
                message="Consider adding LinkedIn or GitHub profile URLs for technical credibility.",
                impact_points=2.0,
            )
        )

    for required_sec in ("experience", "skills", "education"):
        if required_sec not in sections:
            diagnostics.append(
                FormattingDiagnostic(
                    severity="critical" if required_sec != "education" else "warning",
                    code=f"MISSING_{required_sec.upper()}",
                    message=f"Standard ATS section '{required_sec.title()}' was not clearly detected.",
                    impact_points=8.0 if required_sec != "education" else 4.0,
                )
            )

    if word_count < 180:
        diagnostics.append(
            FormattingDiagnostic(
                severity="warning",
                code="TOO_SHORT",
                message=f"Resume is very short ({word_count} words). Aim for 400–850 words for strong ATS indexing.",
                impact_points=7.0,
            )
        )
    elif word_count > 1350:
        diagnostics.append(
            FormattingDiagnostic(
                severity="warning",
                code="TOO_LONG",
                message=f"Resume is lengthy ({word_count} words). Tightening to 1–2 pages improves recruiter scan rate.",
                impact_points=4.0,
            )
        )

    if len(all_bullets) < 3:
        diagnostics.append(
            FormattingDiagnostic(
                severity="warning",
                code="LOW_BULLET_COUNT",
                message="Few structured bullet points detected. Use concise bullet points for achievements.",
                impact_points=6.0,
            )
        )

    # Detect multi-column pipe tables or excessive tabs that confuse legacy ATS parsers
    pipe_heavy_lines = sum(1 for ln in raw_text.splitlines() if ln.count("|") >= 3)
    if pipe_heavy_lines >= 3:
        diagnostics.append(
            FormattingDiagnostic(
                severity="warning",
                code="TABLE_LAYOUT_RISK",
                message="Detected multi-column/table pipe formatting which can scramble older ATS parsers.",
                impact_points=5.0,
            )
        )

    return diagnostics


def parse_resume_text(raw_text: str, filename: str = "resume.txt", file_format: str = "txt") -> ParsedResume:
    """Parse raw resume text into a structured ParsedResume model."""
    lines = [ln.rstrip() for ln in raw_text.splitlines()]
    header_lines, sections = _split_sections(lines)
    contact = _extract_contact(header_lines, raw_text)

    summary = " ".join(ln.strip() for ln in sections.get("summary", []) if ln.strip())

    skills_section_text = "\n".join(sections.get("skills", []))
    explicit_skills: list[str] = []
    if skills_section_text:
        for chunk in re.split(r"[,|•\n;]+", skills_section_text):
            cleaned = _clean_bullet(chunk)
            cleaned = re.sub(r"^[A-Za-z0-9 &/\-]+:\s*", "", cleaned).strip(" ()[]{}")
            if (len(cleaned) >= 2 or cleaned.lower() in {"c", "r"}) and len(cleaned) <= 40:
                norm = normalize_skill(cleaned)
                if norm and any(ch.isalnum() for ch in norm) and norm not in explicit_skills:
                    explicit_skills.append(norm)

    _, taxonomy_skills = extract_skills_from_text(raw_text)
    merged_skills: list[str] = []
    for sk in explicit_skills + taxonomy_skills:
        if sk and sk not in merged_skills:
            merged_skills.append(sk)

    experience, parsed_years = _parse_experience(sections.get("experience", []))
    if parsed_years == 0.0:
        yr_hint = re.search(r"(\d+(?:\.\d+)?)\+?\s+years?\s+(?:of\s+)?experience", raw_text, re.I)
        if yr_hint:
            parsed_years = float(yr_hint.group(1))

    education = _parse_education(sections.get("education", []))
    projects = _parse_projects(sections.get("projects", []))
    certifications = [
        _clean_bullet(ln.strip("#* "))
        for ln in sections.get("certifications", [])
        if ln.strip()
    ]

    all_bullets: list[str] = []
    for exp in experience:
        all_bullets.extend(exp.bullets)
    for proj in projects:
        all_bullets.extend(proj.bullets)
    if not all_bullets:
        all_bullets = [_clean_bullet(ln) for ln in lines if _is_bullet_line(ln)]

    words = re.findall(r"\S+", raw_text)
    word_count = len(words)
    estimated_pages = round(max(0.5, word_count / 475.0), 1)

    diagnostics = _run_formatting_diagnostics(
        raw_text=raw_text,
        contact=contact,
        sections=sections,
        all_bullets=all_bullets,
        word_count=word_count,
    )

    return ParsedResume(
        filename=filename,
        file_format=file_format,
        raw_text=raw_text,
        word_count=word_count,
        line_count=len(lines),
        estimated_pages=estimated_pages,
        contact=contact,
        summary=summary,
        skills=merged_skills,
        normalized_skills=taxonomy_skills,
        experience=experience,
        education=education,
        projects=projects,
        certifications=certifications,
        sections_found=list(sections.keys()),
        total_experience_years=parsed_years,
        all_bullets=all_bullets,
        formatting_diagnostics=diagnostics,
    )
