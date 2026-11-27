"""Configuration management with lightweight .env support."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from pydantic import BaseModel, Field


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class Settings(BaseModel):
    """Runtime settings for ResumeForge ATS."""

    app_name: str = "ResumeForge ATS"
    version: str = "1.0.0"
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)
    database_path: str = Field(default="data/resume_ats.db")

    llm_provider: str = Field(default="auto")
    llm_model: str = Field(default="")
    llm_temperature: float = Field(default=0.25)
    llm_timeout_seconds: float = Field(default=45.0)

    gemini_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    anthropic_api_key: str = Field(default="")
    ollama_base_url: str = Field(default="http://localhost:11434")

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> "Settings":
        """Create Settings from environment variables and optional .env file."""
        _load_dotenv(Path(env_file))
        return cls(
            app_host=os.getenv("APP_HOST") or "127.0.0.1",
            app_port=int(os.getenv("APP_PORT") or "8000"),
            database_path=os.getenv("DATABASE_PATH") or "data/resume_ats.db",
            llm_provider=(os.getenv("LLM_PROVIDER") or "auto").lower(),
            llm_model=os.getenv("LLM_MODEL") or "",
            llm_temperature=float(os.getenv("LLM_TEMPERATURE") or "0.25"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS") or "45"),
            gemini_api_key=os.getenv("GEMINI_API_KEY") or "",
            openai_api_key=os.getenv("OPENAI_API_KEY") or "",
            openai_base_url=(os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or "",
            ollama_base_url=(os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings.from_env()
