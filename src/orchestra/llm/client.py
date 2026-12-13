"""LLMClient: cache, rate limit, retry and usage logging around any ChatBackend."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

from pydantic import BaseModel

from orchestra.llm.cache import DiskCache
from orchestra.llm.types import (
    BackendResult,
    ChatBackend,
    LLMUnavailable,
    Message,
    NonRetryableError,
)
from orchestra.llm.usage import UsageLog, UsageRecord

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(
        self,
        backend: ChatBackend,
        *,
        cache: DiskCache | None = None,
        usage: UsageLog | None = None,
        requests_per_minute: int = 10,
        max_retries: int = 4,
        temperature: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.backend = backend
        self.cache = cache
        self.usage = usage
        self.temperature = temperature
        self.max_retries = max_retries
        self._min_interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._sleep, self._clock = sleep, clock
        self._last_call: float | None = None
        self._pace_lock = threading.Lock()

    # ---------------------------------------------------------------- public
    def structured(
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        label: str,
        case_id: str | None = None,
    ) -> T:
        result = self._call(messages, schema, label, case_id)
        return schema.model_validate_json(result.text)

    def text(self, messages: Sequence[Message], *, label: str, case_id: str | None = None) -> str:
        return self._call(messages, None, label, case_id).text

    # -------------------------------------------------------------- internals
    def _call(
        self,
        messages: Sequence[Message],
        schema: type[BaseModel] | None,
        label: str,
        case_id: str | None,
    ) -> BackendResult:
        key = (
            self.cache.key(self.backend.model_name, messages, schema, self.temperature)
            if self.cache
            else None
        )
        if self.cache and key:
            hit = self.cache.get(key)
            if hit is not None:
                self._log(label, case_id, hit, cached=True)
                return hit
        result = self._complete_with_retry(messages, schema)
        if self.cache and key:
            self.cache.set(key, result)
        self._log(label, case_id, result, cached=False)
        return result

    def _complete_with_retry(
        self, messages: Sequence[Message], schema: type[BaseModel] | None
    ) -> BackendResult:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                result = self.backend.complete(messages, response_schema=schema)
                if schema is not None:
                    schema.model_validate_json(result.text)  # invalid JSON counts as a failure
                return result
            except NonRetryableError as exc:
                raise LLMUnavailable(f"not retrying: {exc}") from exc
            except Exception as exc:  # noqa: BLE001 - provider errors vary; the rest are retried
                last = exc
                if attempt < self.max_retries:
                    self._sleep(min(2 ** (attempt + 1), 60))
        raise LLMUnavailable(f"no valid answer after {self.max_retries + 1} attempts: {last}")

    def _throttle(self) -> None:
        with self._pace_lock:  # threads sharing a client share one request pace
            if self._min_interval and self._last_call is not None:
                wait = self._min_interval - (self._clock() - self._last_call)
                if wait > 0:
                    self._sleep(wait)
            self._last_call = self._clock()

    def _log(self, label: str, case_id: str | None, result: BackendResult, cached: bool) -> None:
        if self.usage:
            self.usage.record(
                UsageRecord(
                    label=label,
                    model=self.backend.model_name,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cached=cached,
                    case_id=case_id,
                )
            )
