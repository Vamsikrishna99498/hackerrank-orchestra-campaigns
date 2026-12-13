"""Runtime settings, read from environment variables only (no .env file is loaded).

The API key is never stored here: `llm_api_key_env` names the environment variable that
holds it, so swapping provider means changing LLM_PROVIDER / LLM_MODEL / LLM_API_KEY_ENV.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    llm_provider: str = "google_genai"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key_env: str = "GOOGLE_API_KEY"
    llm_temperature: float = 0.0
    llm_requests_per_minute: int = 10
    llm_max_retries: int = 4

    dataset_dir: Path = Path("dataset")
    llm_cache_dir: Path = Path(".cache/llm")
    usage_log_path: Path = Path("outputs/usage.jsonl")

    def api_key(self) -> str | None:
        """Value of the key variable. Used only when building the client; never log it."""
        return os.environ.get(self.llm_api_key_env)


def load_settings(env_file: str | Path = ".env") -> Settings:
    """Load `env_file` into the process environment (real variables win), then read Settings.

    Loading into os.environ is what lets `api_key()` and LangChain's own variables
    (e.g. LANGSMITH_*) see values kept in .env. Values are never printed or logged.
    """
    load_dotenv(dotenv_path=Path(env_file), override=False)
    return Settings()
