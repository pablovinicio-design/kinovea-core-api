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


def cv2_path(path, for_writing: bool = False) -> str:
    """A path OpenCV can open on Windows.

    OpenCV's video I/O takes narrow (ANSI) paths on Windows, so a folder such as
    "C:\\Users\\Pablo Montaño\\Desktop" fails. There we pass the 8.3 short path instead
    (for a file to write, the empty file is created first so it has one). Elsewhere, or
    when the path is plain ASCII, the path is returned unchanged.
    """
    import os
    import sys
    p = str(path)
    if sys.platform != "win32" or p.isascii():
        return p
    try:
        import ctypes
        if for_writing and not os.path.exists(p):
            open(p, "wb").close()
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(p, buf, len(buf))
        short = buf.value if 0 < n < len(buf) else ""
        return short if short and short.isascii() else p
    except Exception:
        return p
