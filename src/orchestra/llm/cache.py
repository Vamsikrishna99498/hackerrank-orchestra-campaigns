"""On-disk response cache keyed by a hash of everything that shapes the answer."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from orchestra.llm.types import BackendResult, Message


class DiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    @staticmethod
    def key(
        model: str,
        messages: Sequence[Message],
        schema: type[BaseModel] | None,
        temperature: float,
    ) -> str:
        payload = {
            "model": model,
            "temperature": temperature,
            "schema": schema.model_json_schema() if schema else None,
            "messages": list(messages),
        }
        blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> BackendResult | None:
        path = self._path(key)
        if not path.exists():
            return None
        return BackendResult.model_validate_json(path.read_text(encoding="utf-8"))

    def set(self, key: str, result: BackendResult) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(result.model_dump_json(), encoding="utf-8")
        tmp.replace(path)  # atomic, so an interrupted run never leaves a half-written entry
