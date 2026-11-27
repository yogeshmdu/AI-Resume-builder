"""Pure-Python technical NLP, TF-IDF cosine, BM25, and bullet quality analyzer."""

from __future__ import annotations

import math
import re
from collections import Counter
from resume_ats.models import BulletAudit
from resume_ats.parsers.taxonomy import STOPWORDS, STRONG_ACTION_VERBS, WEAK_PHRASES_AND_CLICHES

TECH_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-/]{0,30}")
METRIC_RE = re.compile(
    r"(?:\$?\d+(?:[.,]\d+)?\s*(?:%|\+|x|k|m|b|ms|s|sec|hrs|hours|days|users|requests|rps|qps)?\b|"
    r"\b(?:doubled|tripled|halved|zero)\b)",
    re.I,
)


def tokenize_technical(text: str, include_bigrams: bool = True) -> list[str]:
    """Tokenize text while preserving tech tokens (c++, node.js, ci/cd) and optional bigrams."""
    raw_tokens = TECH_TOKEN_RE.findall(text.lower())
    unigrams = [
        tok.strip(".,;:/-")
        for tok in raw_tokens
        if len(tok.strip(".,;:/-")) >= 2 and tok.strip(".,;:/-") not in STOPWORDS
    ]
    if not include_bigrams or len(unigrams) < 2:
        return unigrams
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def compute_tfidf_cosine(doc_a: str, doc_b: str) -> float:
    """Compute TF-IDF cosine similarity (0.0–1.0) between two documents using sublinear TF."""
    tokens_a = tokenize_technical(doc_a, include_bigrams=True)
    tokens_b = tokenize_technical(doc_b, include_bigrams=True)
    if not tokens_a or not tokens_b:
        return 0.0

    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    vocab = set(tf_a.keys()) | set(tf_b.keys())

    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf = math.log((2.0 + 1.0) / (df + 0.5)) + 1.0
        if term in tf_a:
            vec_a[term] = (1.0 + math.log(tf_a[term])) * idf
        if term in tf_b:
            vec_b[term] = (1.0 + math.log(tf_b[term])) * idf

    dot = sum(vec_a[t] * vec_b[t] for t in vec_a if t in vec_b)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(min(1.0, dot / (norm_a * norm_b)), 4)


def compute_bm25_score(query_text: str, document_text: str, k1: float = 1.5, b: float = 0.75) -> float:
    """Compute normalized BM25 relevance score (0–100) for a JD query against a resume document."""
    query_terms = list(dict.fromkeys(tokenize_technical(query_text, include_bigrams=False)))
    doc_tokens = tokenize_technical(document_text, include_bigrams=False)
    if not query_terms or not doc_tokens:
        return 0.0

    doc_tf = Counter(doc_tokens)
    doc_len = len(doc_tokens)
    avg_dl = max(220.0, float(doc_len))

    matched_score = 0.0
    max_possible = 0.0
    for term in query_terms:
        idf = 1.4
        max_possible += idf * (k1 + 1.0)
        tf = doc_tf.get(term, 0)
        if tf > 0:
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_dl))
            matched_score += idf * ((tf * (k1 + 1.0)) / denom)

    if max_possible <= 0.0:
        return 0.0
    # Calibrate so strong domain overlap (~45-65% unique JD tokens present) maps to 75-95
    raw_ratio = matched_score / max_possible
    calibrated = min(100.0, raw_ratio * 155.0)
    return round(calibrated, 2)


def audit_bullet(bullet: str) -> BulletAudit:
    """Evaluate a single resume bullet for action verb strength, metrics, and conciseness."""
    cleaned = bullet.strip()
    words = cleaned.split()
    word_count = len(words)
    first_word = re.sub(r"[^a-z\-]", "", words[0].lower()) if words else ""
    has_action = first_word in STRONG_ACTION_VERBS
    has_metric = bool(METRIC_RE.search(cleaned)) and bool(re.search(r"\d|doubled|tripled|halved", cleaned, re.I))

    issues: list[str] = []
    score = 45.0
    if has_action:
        score += 25.0
    else:
        issues.append("Start with a strong past-tense action verb (e.g., Architected, Reduced, Shipped).")

    if has_metric:
        score += 25.0
    else:
        issues.append("Add quantifiable impact (%, $, latency, throughput, or scale).")

    lowered = cleaned.lower()
    if any(lowered.startswith(w) for w in ("responsible for", "worked on", "helped with", "assisted with")):
        score -= 18.0
        issues.append("Avoid passive opener ('Responsible for' / 'Worked on').")

    if 10 <= word_count <= 32:
        score += 5.0
    elif word_count < 8:
        score -= 10.0
        issues.append("Too brief; add context on method and measurable outcome.")
    elif word_count > 42:
        score -= 8.0
        issues.append("Too long (>42 words); tighten for rapid recruiter scanning.")

    return BulletAudit(
        bullet=cleaned,
        has_action_verb=has_action,
        has_metric=has_metric,
        word_count=word_count,
        quality_score=round(max(0.0, min(100.0, score)), 1),
        issues=issues,
    )


def detect_cliches(raw_text: str) -> list[str]:
    """Identify weak phrases and resume clichés present in the resume."""
    lowered = raw_text.lower()
    found = [phrase for phrase in sorted(WEAK_PHRASES_AND_CLICHES) if phrase in lowered]
    return found
