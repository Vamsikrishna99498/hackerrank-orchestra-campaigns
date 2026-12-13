"""JSON store of finished descriptions, one file per media path (small, safe to commit)."""

from __future__ import annotations

from pathlib import Path

from orchestra.creative.schemas import CreativeRecord


class CreativeStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _file(self, media_path: str) -> Path:
        return self.root / (media_path.replace("/", "__") + ".json")

    def has(self, media_path: str) -> bool:
        return self._file(media_path).exists()

    def get(self, media_path: str) -> CreativeRecord | None:
        f = self._file(media_path)
        return (
            CreativeRecord.model_validate_json(f.read_text(encoding="utf-8"))
            if f.exists()
            else None
        )

    def put(self, record: CreativeRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._file(record.media_path).write_text(record.model_dump_json(indent=2), encoding="utf-8")

    def all(self) -> list[CreativeRecord]:
        return [
            CreativeRecord.model_validate_json(f.read_text(encoding="utf-8"))
            for f in sorted(self.root.glob("*.json"))
        ]
