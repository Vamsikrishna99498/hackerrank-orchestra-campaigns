"""Build an LLMClient from Settings. Provider-specific code lives only in LangChainBackend."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from orchestra.config import Settings, load_settings
from orchestra.llm.cache import DiskCache
from orchestra.llm.client import LLMClient
from orchestra.llm.types import BackendResult, Message, MissingApiKey, NonRetryableError
from orchestra.llm.usage import UsageLog

_FATAL_MARKERS = (
    "NOT_FOUND",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "INVALID_ARGUMENT",
    "API_KEY_INVALID",
    "API key not valid",
    "no longer available",
)


def is_fatal_provider_error(exc: Exception) -> bool:
    """True for errors a retry cannot fix. Rate limits (429) and outages stay retryable."""
    text = str(exc)
    return any(marker in text for marker in _FATAL_MARKERS)


class LangChainBackend:
    """Any chat model LangChain's init_chat_model supports (Gemini, OpenAI, Groq, ...)."""

    def __init__(self, settings: Settings):
        from langchain.chat_models import init_chat_model

        key = settings.api_key()
        if not key:
            raise MissingApiKey(f"environment variable {settings.llm_api_key_env} is not set")
        self.model_name = (
            settings.llm_model
            if settings.llm_provider == "google_genai"
            else f"{settings.llm_provider}/{settings.llm_model}"
        )
        self._model = init_chat_model(
            settings.llm_model,
            model_provider=settings.llm_provider,
            temperature=settings.llm_temperature,
            api_key=key,
        )

    def complete(
        self, messages: Sequence[Message], *, response_schema: type[BaseModel] | None = None
    ) -> BackendResult:
        try:
            return self._complete(messages, response_schema)
        except Exception as exc:
            if is_fatal_provider_error(exc):
                raise NonRetryableError(str(exc)) from exc
            raise

    def _complete(
        self, messages: Sequence[Message], response_schema: type[BaseModel] | None
    ) -> BackendResult:
        if response_schema is None:
            msg = self._model.invoke(list(messages))
            return self._result(
                msg.content if isinstance(msg.content, str) else str(msg.content), msg
            )
        out = self._model.with_structured_output(response_schema, include_raw=True).invoke(
            list(messages)
        )
        if out.get("parsing_error") or out.get("parsed") is None:
            raise ValueError(f"structured output failed: {out.get('parsing_error')}")
        return self._result(out["parsed"].model_dump_json(), out["raw"])

    @staticmethod
    def _result(text: str, raw) -> BackendResult:
        usage = getattr(raw, "usage_metadata", None) or {}
        return BackendResult(
            text=text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )


def build_client(settings: Settings | None = None) -> LLMClient:
    s = settings or load_settings()
    return LLMClient(
        LangChainBackend(s),
        cache=DiskCache(s.llm_cache_dir),
        usage=UsageLog(s.usage_log_path),
        requests_per_minute=s.llm_requests_per_minute,
        max_retries=s.llm_max_retries,
        temperature=s.llm_temperature,
    )
