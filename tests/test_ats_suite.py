"""Comprehensive test suite for ResumeForge ATS (unittest + pytest compatible)."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from resume_ats.api.app import create_app
from resume_ats.cli import cli
from resume_ats.exporters.resume_exporter import (
    export_resume_docx,
    export_resume_html,
    export_resume_pdf,
)
from resume_ats.llm.base import LLMProvider, extract_json_object
from resume_ats.llm.providers import HeuristicOfflineProvider
from resume_ats.llm.workflows import (
    analyze_semantic_fit,
    build_resume_from_profile,
    generate_cover_letter,
    generate_interview_prep,
    rewrite_bullet,
    tailor_resume,
)
from resume_ats.models import ResumeBuilderInput
from resume_ats.parsers.document_parser import extract_text_from_bytes
from resume_ats.parsers.jd_parser import parse_job_description
from resume_ats.parsers.resume_structurer import parse_resume_text
from resume_ats.scoring.ats_scorer import score_resume_against_jd
from resume_ats.scoring.nlp_engine import audit_bullet, compute_bm25_score, compute_tfidf_cosine
from resume_ats.storage.database import AnalysisStore

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


class _MockCloudLLM(LLMProvider):
    provider_name = "mock-cloud"
    model_name = "mock-llm-v1"

    async def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.25) -> str:
        if "semantic_fit_score" in user_prompt:
            return json.dumps(
                {
                    "semantic_fit_score": 91.5,
                    "executive_verdict": "Strong senior Python & RAG alignment.",
                    "strengths": ["FastAPI microservices", "RAG cost optimization", "CI/CD automation"],
                    "gaps_and_risks": ["Mention OpenTelemetry explicitly"],
                    "transferable_skills": ["Observability", "Kubernetes"],
                    "top_priority_actions": ["Highlight OpenTelemetry instrumentation"],
                }
            )
        if "bullet_rewrites" in user_prompt:
            return json.dumps(
                {
                    "tailored_summary": "Senior Python & LLM Backend Engineer delivering low-latency RAG & FastAPI platforms.",
                    "bullet_rewrites": [
                        {
                            "original": "Responsible for maintaining legacy monitoring dashboards and helping with database migrations.",
                            "rewritten": "Modernized observability dashboards and zero-downtime PostgreSQL migrations, reducing incident MTTR by 35%.",
                            "improvements": ["Strong action verb", "Added measurable outcome"],
                        }
                    ],
                }
            )
        return "Polished resume text"


class TestResumeATS(unittest.TestCase):
    def setUp(self) -> None:
        self.senior_md = (SAMPLES_DIR / "sample_resume.md").read_text(encoding="utf-8")
        self.junior_md = (SAMPLES_DIR / "sample_resume_junior.md").read_text(encoding="utf-8")
        self.jd_text = (SAMPLES_DIR / "sample_jd.txt").read_text(encoding="utf-8")

    def test_parsers_and_skill_normalization(self) -> None:
        resume = parse_resume_text(self.senior_md, filename="sample_resume.md", file_format="md")
        self.assertEqual(resume.contact.full_name, "Alex Rivera")
        self.assertEqual(resume.contact.email, "alex.rivera@example.com")
        self.assertIn("Python", resume.skills)
        self.assertIn("FastAPI", resume.skills)
        self.assertIn("Kubernetes", resume.skills)
        self.assertGreaterEqual(resume.total_experience_years, 4.0)

        jd = parse_job_description(self.jd_text)
        self.assertIn("Python", jd.required_skills)
        self.assertIn("FastAPI", jd.required_skills)
        self.assertEqual(jd.min_years_experience, 4.0)
        self.assertEqual(jd.seniority_level, "senior")

    def test_scoring_ranks_senior_above_junior(self) -> None:
        jd = parse_job_description(self.jd_text)
        senior_res = parse_resume_text(self.senior_md, filename="senior.md", file_format="md")
        junior_res = parse_resume_text(self.junior_md, filename="junior.md", file_format="md")

        senior_report = score_resume_against_jd(senior_res, jd)
        junior_report = score_resume_against_jd(junior_res, jd)

        self.assertGreater(senior_report.overall_score, junior_report.overall_score)
        self.assertGreater(senior_report.overall_score, 75.0)
        self.assertIn(senior_report.grade, ["S", "A", "B", "C", "D"])
        self.assertGreater(len(junior_report.cliche_warnings), 0)

    def test_nlp_metrics_and_bullet_audit(self) -> None:
        sim = compute_tfidf_cosine("Python FastAPI RAG Docker", "Senior Python FastAPI RAG engineer with Docker")
        self.assertGreater(sim, 0.35)
        bm25 = compute_bm25_score("Python FastAPI PostgreSQL", "Built Python FastAPI APIs backed by PostgreSQL")
        self.assertGreater(bm25, 40.0)

        strong = audit_bullet("Reduced API p95 latency by 45% across 10k rps using Redis caching.")
        weak = audit_bullet("Responsible for helping with team tasks.")
        self.assertTrue(strong.has_action_verb)
        self.assertTrue(strong.has_metric)
        self.assertGreater(strong.quality_score, weak.quality_score)

    def test_exporters_and_roundtrip_parsing(self) -> None:
        pdf_bytes = export_resume_pdf(self.senior_md)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        pdf_text, pdf_fmt = extract_text_from_bytes(pdf_bytes, filename="exported.pdf")
        self.assertEqual(pdf_fmt, "pdf")
        self.assertIn("Alex Rivera", pdf_text)

        docx_bytes = export_resume_docx(self.senior_md)
        self.assertTrue(docx_bytes.startswith(b"PK"))
        docx_text, docx_fmt = extract_text_from_bytes(docx_bytes, filename="exported.docx")
        self.assertEqual(docx_fmt, "docx")
        self.assertIn("Alex Rivera", docx_text)

        html_out = export_resume_html(self.senior_md)
        self.assertIn("<h1>Alex Rivera</h1>", html_out)

    def test_offline_and_mock_llm_workflows(self) -> None:
        resume = parse_resume_text(self.junior_md, filename="junior.md", file_format="md")
        jd = parse_job_description(self.jd_text)
        offline = HeuristicOfflineProvider()

        tailored = asyncio.run(tailor_resume(resume, jd, offline))
        self.assertGreaterEqual(tailored.after_ats_score, tailored.before_ats_score)
        self.assertIn("## Experience", tailored.tailored_markdown)

        rewritten = asyncio.run(rewrite_bullet("Responsible for building APIs", self.jd_text, offline))
        self.assertNotIn("responsible for", rewritten.rewritten.lower())

        cl = asyncio.run(generate_cover_letter(resume, jd, "executive", offline))
        self.assertIn("NovaTech", cl.cover_letter_markdown)

        report = score_resume_against_jd(resume, jd)
        prep = asyncio.run(generate_interview_prep(resume, jd, report, offline))
        self.assertGreaterEqual(len(prep.questions), 3)

        built = asyncio.run(
            build_resume_from_profile(
                ResumeBuilderInput(
                    full_name="Samira Khan",
                    email="samira@example.com",
                    target_role="Senior Python Engineer",
                    years_experience=5,
                    skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
                    experiences=[{"title": "Engineer", "company": "Acme", "date_range": "2021 - Present", "bullets": ["Built APIs"]}],
                    target_jd_text=self.jd_text,
                ),
                offline,
            )
        )
        self.assertIsNotNone(built.ats_score)
        self.assertIn("# Samira Khan", built.markdown)

        mock_llm = _MockCloudLLM()
        insight = asyncio.run(analyze_semantic_fit(resume, jd, mock_llm))
        self.assertEqual(insight.provider, "mock-cloud")
        self.assertEqual(insight.semantic_fit_score, 91.5)

        parsed_json = extract_json_object('Here is the result:\n```json\n{"ok": true, "score": 88}\n```')
        self.assertEqual(parsed_json["score"], 88)

    def test_sqlite_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AnalysisStore(Path(tmpdir) / "test.db")
            resume = parse_resume_text(self.senior_md, filename="senior.md", file_format="md")
            jd = parse_job_description(self.jd_text)
            report = score_resume_against_jd(resume, jd)
            store.save_report(report)

            recent = store.list_recent()
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["analysis_id"], report.analysis_id)
            loaded = store.get_report(report.analysis_id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.overall_score, report.overall_score)  # type: ignore[union-attr]

    def test_fastapi_asgi_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(db_path=str(Path(tmpdir) / "api.db"))

            async def _call(method: str, path: str, body: dict | None = None):
                raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
                headers = [(b"content-type", b"application/json")] if body is not None else []
                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("utf-8"),
                    "query_string": b"",
                    "headers": headers,
                    "client": ("127.0.0.1", 12345),
                    "server": ("testserver", 80),
                }
                sent_messages = []
                delivered = False

                async def receive():
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": raw_body, "more_body": False}
                    return {"type": "http.disconnect"}

                async def send(message):
                    sent_messages.append(message)

                await app(scope, receive, send)
                status = next(m["status"] for m in sent_messages if m["type"] == "http.response.start")
                payload = b"".join(m.get("body", b"") for m in sent_messages if m["type"] == "http.response.body")
                return status, payload

            st, raw = asyncio.run(_call("GET", "/api/v1/health"))
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["status"], "ok")

            st, raw = asyncio.run(
                _call(
                    "POST",
                    "/api/v1/analyze",
                    {
                        "filename": "senior.md",
                        "resume_text": self.senior_md,
                        "jd_text": self.jd_text,
                        "provider": "offline",
                    },
                )
            )
            self.assertEqual(st, 200)
            analyzed = json.loads(raw)
            self.assertGreater(analyzed["overall_score"], 75.0)

            st, raw = asyncio.run(
                _call(
                    "POST",
                    "/api/v1/rank",
                    {
                        "jd_text": self.jd_text,
                        "candidates": [
                            {"filename": "junior.md", "resume_text": self.junior_md},
                            {"filename": "senior.md", "resume_text": self.senior_md},
                        ],
                    },
                )
            )
            self.assertEqual(st, 200)
            ranked = json.loads(raw)
            self.assertEqual(ranked[0]["filename"], "senior.md")
            self.assertEqual(ranked[1]["filename"], "junior.md")

            st, pdf_raw = asyncio.run(
                _call("POST", "/api/v1/export", {"markdown": self.senior_md, "format": "pdf"})
            )
            self.assertEqual(st, 200)
            self.assertTrue(pdf_raw.startswith(b"%PDF-1.4"))

    def test_cli_analyze_and_rank(self) -> None:
        runner = CliRunner()
        res1 = runner.invoke(
            cli,
            ["analyze", str(SAMPLES_DIR / "sample_resume.md"), str(SAMPLES_DIR / "sample_jd.txt"), "--provider", "offline"],
        )
        self.assertEqual(res1.exit_code, 0, msg=res1.output)
        self.assertIn("ATS SCORE:", res1.output)

        res2 = runner.invoke(
            cli,
            [
                "rank",
                str(SAMPLES_DIR / "sample_jd.txt"),
                str(SAMPLES_DIR / "sample_resume_junior.md"),
                str(SAMPLES_DIR / "sample_resume.md"),
            ],
        )
        self.assertEqual(res2.exit_code, 0, msg=res2.output)
        self.assertIn("Candidate Leaderboard", res2.output)

    def test_parser_jd_and_roundtrip_regressions(self) -> None:
        # 1. TF-IDF must not falsely trigger Terraform ('tf') and education year should not duplicate
        resume = parse_resume_text(self.senior_md, filename="senior.md", file_format="md")
        self.assertNotIn("Terraform", resume.skills)
        self.assertEqual(resume.education[0].institution, "University of California")
        self.assertEqual(resume.education[0].year, "2020")

        # 2. JD parser must not match 'bs'/'ms' inside 'observability'/'systems'
        jd = parse_job_description(self.jd_text)
        self.assertEqual(jd.education_requirements, [])
        self.assertNotIn("qualifications", jd.keyword_weights)

        # 3. Bold section headers, inline name|email, and standalone date line below role header
        custom_md = (
            "**Dana Patel** | dana@example.com | +1 415-555-0100\n"
            "**Experience**\n"
            "### Staff Engineer | Acme Corp\n"
            "01/2021 - Present\n"
            "- Built distributed APIs reducing p99 latency by 40%.\n"
        )
        custom = parse_resume_text(custom_md, filename="dana.md", file_format="md")
        self.assertEqual(custom.contact.full_name, "Dana Patel")
        self.assertEqual(len(custom.experience), 1)
        self.assertEqual(custom.experience[0].date_range, "01/2021 - Present")
        self.assertGreater(custom.total_experience_years, 3.0)

        # 4. PDF export -> extract_text_from_bytes preserves multi-line structure & ASCII punctuation
        pdf_bytes = export_resume_pdf(self.senior_md)
        pdf_text, _ = extract_text_from_bytes(pdf_bytes, filename="roundtrip.pdf")
        self.assertGreater(len(pdf_text.splitlines()), 10)
        reparsed_pdf = parse_resume_text(pdf_text, filename="roundtrip.pdf", file_format="pdf")
        self.assertIn("experience", reparsed_pdf.sections_found)
        self.assertGreaterEqual(len(reparsed_pdf.all_bullets), 4)

        # 5. Tailoring senior resume preserves single year in Education
        tailored = asyncio.run(tailor_resume(resume, jd, HeuristicOfflineProvider()))
        self.assertNotIn("2020, 2020", tailored.tailored_markdown)

    def test_api_error_handling_and_config_blank_env(self) -> None:
        from resume_ats.config import Settings

        with patch.dict("os.environ", {"APP_PORT": "", "LLM_TEMPERATURE": "", "LLM_TIMEOUT_SECONDS": ""}):
            cfg = Settings.from_env(env_file="nonexistent.env")
            self.assertEqual(cfg.app_port, 8000)
            self.assertEqual(cfg.llm_temperature, 0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(db_path=str(Path(tmpdir) / "api.db"))

            async def _call(method: str, path: str, body: dict | None = None):
                raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
                headers = [(b"content-type", b"application/json")] if body is not None else []
                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("utf-8"),
                    "query_string": b"",
                    "headers": headers,
                    "client": ("127.0.0.1", 12345),
                    "server": ("testserver", 80),
                }
                sent = []
                delivered = False

                async def receive():
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {"type": "http.request", "body": raw_body, "more_body": False}
                    return {"type": "http.disconnect"}

                async def send(msg):
                    sent.append(msg)

                await app(scope, receive, send)
                status = next(m["status"] for m in sent if m["type"] == "http.response.start")
                payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
                return status, payload

            st, _ = asyncio.run(
                _call(
                    "POST",
                    "/api/v1/analyze",
                    {"filename": "bad.docx", "resume_base64": "not-valid-base64!!!", "jd_text": self.jd_text},
                )
            )
            self.assertEqual(st, 400)

            st, _ = asyncio.run(_call("POST", "/api/v1/export", {"markdown": "   ", "format": "pdf"}))
            self.assertEqual(st, 400)

            st, _ = asyncio.run(
                _call(
                    "POST",
                    "/api/v1/analyze",
                    {"filename": "bad.docx", "resume_base64": base64.b64encode(b"not-a-zip").decode(), "jd_text": self.jd_text},
                )
            )
            self.assertEqual(st, 400)


if __name__ == "__main__":
    unittest.main()
