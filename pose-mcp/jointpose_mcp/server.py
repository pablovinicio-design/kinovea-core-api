"""MCP server (stdio) so an AI client can analyse videos on this computer.

Run: ``python -m jointpose_mcp``. Set ``JOINTPOSE_ROOTS`` to the folders
the tools may touch (videos in, results out). Tools never return video frames,
only numbers, and everything runs locally.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

import functools

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from jointpose.kva import to_kva, video_timing
from jointpose.geogebra import ggb_frame, ggb_series, gravity_work_between, physics_csv, points_csv
from jointpose.core import analyze_video, compare_with_reference, to_csv, to_json, to_trc, write_overlay
from jointpose.paths import VIDEO_EXT, allowed_roots, resolve_inside

mcp = MCPServer("jointpose")


def _friendly(fn):
    """Show the client why a call failed (bad path, blocked folder, unreadable video)."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except (OSError, ValueError) as e:      # PermissionError and FileNotFoundError are OSError
            raise ToolError(f"{type(e).__name__}: {e}") from e
    return wrapper

# Injected by tests; None means the real MediaPipe model.
_DETECTOR = None


@mcp.tool()
@_friendly
def list_videos(folder: str) -> list[dict[str, Any]]:
    """List video files in a folder (inside the allowed folders)."""
    d = resolve_inside(folder)
    if not d.is_dir():
        raise ValueError(f"Not a folder: {d}")
    return [{"name": p.name, "size_mb": round(p.stat().st_size / 1e6, 2)}
            for p in sorted(d.iterdir()) if p.suffix.lower() in VIDEO_EXT]


@mcp.tool()
@_friendly
def analyze(video_path: str, out_dir: str, meters_per_pixel: Optional[float] = None,
            overlay: bool = False, max_frames: Optional[int] = None,
            body_mass_kg: float = 32.0, height_m: float = 1.38) -> dict[str, Any]:
    """Detect the person in a video and write the whole-body analysis.

    Writes <name>_angles.csv, <name>_angles.json and <name>.kva into out_dir. The .kva is a
    Kinovea annotation file with one trajectory per joint and knee angles bound to them, so a
    person can open it in Kinovea and correct only the wrong frames (plus a TRC file when
    meters_per_pixel is given, and an overlay video when overlay is true). Returns the
    summary, not the per-frame data; use get_angles for that.

    Angles are 2D, valid for a fixed side-view camera, and NOT validated against Kinovea.
    """
    v = resolve_inside(video_path)
    o = resolve_inside(out_dir, must_exist=False)
    o.mkdir(parents=True, exist_ok=True)
    an = analyze_video(v, detector=_DETECTOR, max_frames=max_frames)
    stem = v.stem.replace(" ", "_")
    files = []
    (o / f"{stem}_angles.csv").write_text(to_csv(an), encoding="utf-8"); files.append(f"{stem}_angles.csv")
    (o / f"{stem}_angles.json").write_text(to_json(an), encoding="utf-8"); files.append(f"{stem}_angles.json")
    (o / f"{v.stem}.kva").write_text(to_kva(an, timing=video_timing(v))[0], encoding="utf-8"); files.append(f"{v.stem}.kva")
    (o / f"{stem}_points.csv").write_text(points_csv(an), encoding="utf-8"); files.append(f"{stem}_points.csv")
    (o / f"{stem}_physics.csv").write_text(physics_csv(an, body_mass_kg=body_mass_kg, height_m=height_m, meters_per_pixel=meters_per_pixel), encoding="utf-8"); files.append(f"{stem}_physics.csv")
    (o / f"{stem}_geogebra_series.txt").write_text(ggb_series(an), encoding="utf-8"); files.append(f"{stem}_geogebra_series.txt")
    if meters_per_pixel:
        (o / f"{stem}.trc").write_text(to_trc(an, meters_per_pixel), encoding="utf-8"); files.append(f"{stem}.trc")
    if overlay:
        write_overlay(v, an, o / f"{stem}_overlay.mp4"); files.append(f"{stem}_overlay.mp4")
    return {"summary": an.summary(), "files_written": files, "out_dir": str(o)}


@mcp.tool()
@_friendly
def geogebra_frame(video_path: str, frame: int, meters_per_pixel: Optional[float] = None) -> dict[str, Any]:
    """GeoGebra command that draws the skeleton of one frame (points, segments, knee angles,
    shank angle from the vertical). Paste `command` into the GeoGebra Classic input bar.
    Coordinates are pixels with y up, or metres if meters_per_pixel is given."""
    v = resolve_inside(video_path)
    an = analyze_video(v, detector=_DETECTOR, max_frames=frame + 1)
    cmd, note = ggb_frame(an, frame, meters_per_pixel)
    return {"command": cmd, "note": note, "validated_against_kinovea": False}


@mcp.tool()
@_friendly
def gravity_work(video_path: str, segment: str, frame1: int, frame2: int, body_mass_kg: float = 32.0,
                 height_m: float = 1.38, meters_per_pixel: Optional[float] = None) -> dict[str, Any]:
    """Work done by gravity on a body segment between two key frames, W = -m g (h2 - h1).

    segment: "body" (whole body), "head", "trunk", or upperarm_A/B, forearm_A/B, hand_A/B,
    thigh_A/B, shank_A/B, foot_A/B. Body mass and height default to reference values for
    10-year-olds; the scale is estimated from the shank length unless meters_per_pixel is given.
    """
    v = resolve_inside(video_path)
    an = analyze_video(v, detector=_DETECTOR, max_frames=max(frame1, frame2) + 2)
    return gravity_work_between(an, segment, frame1, frame2, body_mass_kg=body_mass_kg,
                                height_m=height_m, meters_per_pixel=meters_per_pixel)


@mcp.tool()
@_friendly
def get_angles(angles_csv: str, start_frame: int = 0, end_frame: Optional[int] = None, step: int = 1) -> dict[str, Any]:
    """Read rows from an angles CSV written by `analyze` (frame, t_s, knee_A, knee_B, trunk_deg...)."""
    p = resolve_inside(angles_csv)
    with open(p, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sel = [r for r in rows if int(r["frame"]) >= start_frame and (end_frame is None or int(r["frame"]) <= end_frame)]
    sel = sel[:: max(1, step)]
    return {"columns": list(rows[0].keys()) if rows else [], "total_rows": len(rows), "returned": len(sel), "rows": sel[:500]}


@mcp.tool()
@_friendly
def compare_with_manual(video_path: str, reference: list[dict[str, float]], max_frames: Optional[int] = None) -> dict[str, Any]:
    """Compare detector knee angles with angles you measured by hand (for example in Kinovea).

    reference: list of {"frame": 12, "knee_deg": 93.0}. Frame numbers start at 0. This is how
    the detector gets validated against the desktop application.
    """
    v = resolve_inside(video_path)
    an = analyze_video(v, detector=_DETECTOR, max_frames=max_frames)
    return compare_with_reference(an, reference)


@mcp.tool()
def allowed_folders() -> list[str]:
    """Folders these tools can read and write."""
    return [str(r) for r in allowed_roots()]


def main():
    mcp.run()


if __name__ == "__main__":
    main()
