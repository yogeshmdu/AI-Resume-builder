# ResumeForge ATS — Pure-Python Resume ATS & Multi-LLM Suite

A high-tech, **100% Python** Resume ATS (Applicant Tracking System), AI Resume Tailor, Batch Candidate Ranker, Career Kit Generator, and Resume Builder.

## Key Capabilities

- **Multi-Format Resume Parsing (`.pdf`, `.docx`, `.md`, `.txt`)**: Uses `pypdf`/`python-docx` when installed, with built-in pure-Python fallbacks (`zipfile` OOXML & PDF stream reader) so it works out of the box.
- **Technical Skill Taxonomy & Normalization**: Canonicalizes aliases (e.g., `k8s` → `Kubernetes`, `tf2` → `TensorFlow`, `genai` → `LLM`, `postgres` → `PostgreSQL`).
- **6-Dimension Explainable ATS Scoring Engine**:
  - **Keyword & Skill Match (35%)**: Weighted required vs. preferred vs. domain keyword coverage.
  - **Semantic & IR Relevance (20%)**: Pure-Python **TF-IDF Cosine Similarity** (unigrams + bigrams) + **BM25** + optional LLM semantic judge.
  - **Impact & Quantification (18%)**: Audits every bullet for strong action verbs, numeric metrics (`%`, `$`, latency, scale), length, and passive phrasing.
  - **Experience & Seniority Fit (12%)**: Parses date ranges into total years of experience and compares against JD requirements.
  - **Formatting & Parseability (8%)**: Flags missing contact info, table/pipe layout risks, length extremes, and weak clichés.
  - **Section Completeness (7%)**: Checks core ATS sections (`Summary`, `Skills`, `Experience`, `Education`, `Projects`).
- **Multi-Provider LLM Orchestration**:
  - **Google Gemini** (`gemini-2.5-flash`)
  - **OpenAI / OpenAI-Compatible** (`gpt-4o-mini`, Groq, OpenRouter, Together, vLLM)
  - **Anthropic Claude** (`claude-sonnet-4-20250514`)
  - **Ollama** (100% local private LLMs)
  - **Deterministic Offline NLP Engine** (works immediately with zero API keys!)
- **AI Workflows & ATS-Safe Exporters**:
  - Single-bullet STAR rewriter & full-resume tailoring with **Before → After ATS score delta**
  - Multi-resume **Batch Candidate Leaderboard**
  - **Resume Builder from Scratch**, **Cover Letter Generator**, and **Targeted Interview Prep**
  - Export to **ATS-safe PDF**, **DOCX**, **HTML**, and **Markdown**
  - **SQLite History Persistence** + **FastAPI Web Dashboard & OpenAPI `/docs`** + **Click CLI**

## Quick Start

### 1. Run the Web Dashboard & REST API
```bash
python -m resume_ats serve --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` for the interactive ATS Command Center, or `http://127.0.0.1:8000/docs` for Swagger OpenAPI docs.

### 2. Use the CLI
```bash
# Analyze a resume against a JD
python -m resume_ats analyze samples/sample_resume.md samples/sample_jd.txt

# Rank multiple resumes
python -m resume_ats rank samples/sample_jd.txt samples/sample_resume.md samples/sample_resume_junior.md

# Tailor a resume and export directly to PDF or DOCX
python -m resume_ats tailor samples/sample_resume.md samples/sample_jd.txt --out tailored_resume.pdf
```

### 3. Configure an LLM Provider (Optional)
Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `LLM_PROVIDER=ollama`. Without any key, `LLM_PROVIDER=auto` uses the built-in deterministic NLP engine.

### 4. Optional Enhanced Packages
```bash
python -m pip install -r requirements.txt
```

### 5. Run Tests
```bash
python -m unittest discover -s tests -v
```
