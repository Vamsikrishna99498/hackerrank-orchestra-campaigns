"""Build submission/code.zip (code, docs, evaluation, cached creative descriptions) and copy
submission/output.csv. No dataset, no environment files, no keys."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path.cwd()
INCLUDE_DIRS = ["src", "scripts", "tests", "docs", "evaluation", "notebooks", "artifacts"]
INCLUDE_FILES = [
    "pyproject.toml",
    "uv.lock",
    "README.md",
    ".env.example",
    ".gitignore",
    "CLAUDE.md",
    "problem_statement.md",
]
SECRET = re.compile(r"AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z]{20,}")


def main() -> None:
    out = ROOT / "submission"
    out.mkdir(exist_ok=True)
    shutil.copy(ROOT / "outputs/output.csv", out / "output.csv")
    zpath = out / "code.zip"
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        files = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
        for d in INCLUDE_DIRS:
            files += [
                p
                for p in (ROOT / d).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
            ]
        for p in files:
            if (
                p.suffix in {".py", ".md", ".sql", ".toml", ".json", ".example", ".ipynb", ""}
                and p.stat().st_size < 3_000_000
            ):
                if SECRET.search(p.read_text(encoding="utf-8", errors="ignore")):
                    raise SystemExit(f"possible secret in {p}; not packaging")
            z.write(p, p.relative_to(ROOT))
            n += 1
    print(f"wrote {zpath} ({n} files, {zpath.stat().st_size // 1024} KB) and {out / 'output.csv'}")


if __name__ == "__main__":
    main()
