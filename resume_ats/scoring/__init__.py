"""Pure-Python NLP, IR similarity, and ATS scoring modules."""

from resume_ats.scoring.ats_scorer import score_resume_against_jd
from resume_ats.scoring.nlp_engine import (
    audit_bullet,
    compute_bm25_score,
    compute_tfidf_cosine,
    detect_cliches,
    tokenize_technical,
)

__all__ = [
    "score_resume_against_jd",
    "audit_bullet",
    "compute_bm25_score",
    "compute_tfidf_cosine",
    "detect_cliches",
    "tokenize_technical",
]
