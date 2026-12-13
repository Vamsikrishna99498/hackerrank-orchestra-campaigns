"""Scripted backend for tests and dry runs: no network, no cost."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from orchestra.llm.types import BackendResult, Message

Response = str | BaseModel | Exception
Responder = Callable[[Sequence[Message], type[BaseModel] | None], Response]


class FakeBackend:
    """Feed responses in order (a list) or compute them (a callable). Exceptions are raised."""

    def __init__(self, responses: Sequence[Response] | Responder, model_name: str = "fake-model"):
        self.model_name = model_name
        self._responses = responses
        self._i = 0
        self.calls: list[dict[str, Any]] = []

    def complete(
        self, messages: Sequence[Message], *, response_schema: type[BaseModel] | None = None
    ) -> BackendResult:
        self.calls.append({"messages": list(messages), "schema": response_schema})
        if callable(self._responses):
            out = self._responses(messages, response_schema)
        else:
            out = self._responses[min(self._i, len(self._responses) - 1)]
            self._i += 1
        if isinstance(out, Exception):
            raise out
        text = out.model_dump_json() if isinstance(out, BaseModel) else out
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        return BackendResult(
            text=text, input_tokens=max(prompt_chars // 4, 1), output_tokens=max(len(text) // 4, 1)
        )
