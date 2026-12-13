"""Provider-neutral types: messages, backend interface and errors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from pydantic import BaseModel

# {"role": "system"|"user"|"assistant", "content": str | list of content blocks}
Message = dict[str, Any]


class BackendResult(BaseModel):
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class ChatBackend(Protocol):
    model_name: str

    def complete(
        self, messages: Sequence[Message], *, response_schema: type[BaseModel] | None = None
    ) -> BackendResult:
        """Return text, or the JSON of a `response_schema` instance when one is given."""
        ...


class NonRetryableError(RuntimeError):
    """A failure retrying cannot fix (model not found, bad key, rejected request)."""


class LLMUnavailable(RuntimeError):
    """The model could not produce a valid answer after all retries (quota, outage, bad JSON)."""


class MissingApiKey(RuntimeError):
    """The environment variable named by LLM_API_KEY_ENV is not set."""
