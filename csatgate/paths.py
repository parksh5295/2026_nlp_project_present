"""Repo-root-relative image paths.

JSONL stores POSIX relative paths only (``data/.../x.jpg``). Callers that need
a filesystem path for ``Path.is_file()`` / OpenAI uploads resolve via
``resolve_image``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent


def to_repo_rel(path: Path | str, *, root: Path = ROOT) -> str:
    """Return a POSIX path relative to the repo root."""
    p = Path(path)
    if not p.is_absolute():
        # Already relative — normalize separators only.
        return p.as_posix().lstrip("./")
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        # Outside repo — keep name only would be lossy; store as posix abs.
        return p.resolve().as_posix()


def resolve_image(
    row: Mapping[str, Any] | str | None,
    *,
    root: Path = ROOT,
) -> Path | None:
    """Resolve an image row / path string to an absolute existing Path."""
    if row is None:
        return None
    if isinstance(row, str):
        candidates = [row]
    else:
        candidates = [
            str(row.get("image_path_rel") or ""),
            str(row.get("image_path") or ""),
        ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        if p.is_file():
            return p.resolve()
    return None


def looks_like_windows_abs(path: str) -> bool:
    s = path or ""
    if "\\" in s:
        return True
    # C:\... or C:/...
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return True
    return False
