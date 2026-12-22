"""Add the jointpose MCP server to Claude Desktop: ``python -m jointpose_mcp.connect_claude FOLDER``.

FOLDER is where videos may be read and results written (JOINTPOSE_ROOTS). The existing
configuration is copied to a .bak file first. Restart Claude Desktop afterwards.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path


def config_paths() -> list[Path]:
    appdata = os.environ.get("APPDATA", "")
    local = os.environ.get("LOCALAPPDATA", "")
    found = [Path(appdata) / "Claude" / "claude_desktop_config.json"]
    # Claude Desktop installed from the Microsoft Store / MSIX keeps its config here.
    for d in glob.glob(os.path.join(local, "Packages", "Claude_*", "LocalCache", "Roaming", "Claude")):
        found.append(Path(d) / "claude_desktop_config.json")
    return found


def main(folder: str) -> int:
    exe = Path(sys.executable).with_name("jointpose-mcp.exe")
    if not exe.exists():
        exe = Path(sys.executable).with_name("jointpose-mcp")
    entry = {"command": str(exe), "env": {"JOINTPOSE_ROOTS": str(Path(folder).resolve())}}
    targets = [p for p in config_paths() if p.parent.exists()] or config_paths()[:1]
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        cfg = {}
        if p.exists():
            shutil.copy2(p, p.with_suffix(f".json.{time.strftime('%Y%m%d-%H%M%S')}.bak"))
            try:
                cfg = json.loads(p.read_text(encoding="utf-8") or "{}")
            except json.JSONDecodeError:
                print(f"{p} is not valid JSON; left unchanged.")
                return 1
        cfg.setdefault("mcpServers", {})["jointpose"] = entry
        p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Added jointpose to {p}")
    print("Restart Claude Desktop to load it.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "Desktop")))
