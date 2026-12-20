"""Path allow-list shared by the HTTP API and the MCP server."""
from __future__ import annotations

import os
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def allowed_roots() -> list[Path]:
    """Folders tools may read from and write to.

    Set ``JOINTPOSE_ROOTS`` to folders separated by ``os.pathsep``. Without it only the
    current working directory is allowed.
    """
    raw = os.environ.get("JOINTPOSE_ROOTS", "")
    roots = [Path(r).expanduser().resolve() for r in raw.split(os.pathsep) if r.strip()]
    return roots or [Path.cwd().resolve()]


def resolve_inside(path: str | os.PathLike, must_exist: bool = True) -> Path:
    """Resolve ``path`` and make sure it is inside an allowed root (blocks ``..`` and symlink escapes)."""
    p = Path(path).expanduser().resolve()
    for root in allowed_roots():
        if p == root or root in p.parents:
            if must_exist and not p.exists():
                raise FileNotFoundError(str(p))
            return p
    raise PermissionError(f"{p} is outside the allowed folders. Set JOINTPOSE_ROOTS to change them.")
