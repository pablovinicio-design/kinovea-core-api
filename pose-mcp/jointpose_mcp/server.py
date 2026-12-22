"""MCP server (stdio) so an AI client can analyse videos on this computer.

Run: ``python -m jointpose_mcp``. Set ``JOINTPOSE_ROOTS`` to the folders
the tools may touch (videos in, results out). Tools never return video frames,
only numbers, and everything runs locally.
"""
from __future__ import annotations

import base64
import csv
import json
import os
from pathlib import Path
from typing import Any, Optional

import functools

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from jointpose.kva import to_kva, video_timing
from jointpose.geogebra import ggb_frame, ggb_series, gravity_work_between, physics_csv, points_csv
from jointpose.core import analyze_video, compare_with_reference, to_csv, to_json, to_trc, write_overlay
from jointpose.paths import VIDEO_EXT, allowed_roots, resolve_inside
from jointpose.people import preview
from jointpose.ggb_construction import to_ggb_file
from mcp.types import ImageContent, TextContent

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
            body_mass_kg: float = 32.0, height_m: float = 1.38,
            person_box: Optional[list[float]] = None, person_label: Optional[str] = None) -> dict[str, Any]:
    """Detect the person in a video and write the whole-body analysis.

    Writes into out_dir a GeoGebra file "<name>.ggb": the joint coordinates measured in the video
    are its only data, and GeoGebra itself computes the scale, the angles, the rate of change, the
    weight components, the torque and the work, with formulas the class can read (slider n = frame).
    Also: angles CSV/JSON, two Kinovea files: "<video>.kva" (clean stick figure,
    angles and centre-of-mass trajectory; Kinovea loads it by itself when it sits next to the video)
    and "<video> - editar.kva" (every joint trajectory visible, to correct wrong frames), joint coordinates,
    GeoGebra series and the physics table (plus TRC with meters_per_pixel, overlay video with overlay).
    Returns the summary; use get_angles for per-frame data.

    Several people in the video: call preview_frames first, look at the numbered boxes, then pass
    person_box = [x, y, width, height] (video pixels, first frame) and a person_label; run once per person.
    body_mass_kg and height_m: the person's values if known (ask the teacher; do not guess a child's
    weight from the picture). Defaults are reference values for 10-year-olds.

    Angles are 2D, valid for a fixed side-view camera, and NOT validated against a manual measurement.
    """
    v = resolve_inside(video_path)
    o = resolve_inside(out_dir, must_exist=False)
    o.mkdir(parents=True, exist_ok=True)
    an = analyze_video(v, detector=_DETECTOR, max_frames=max_frames, person_box=person_box)
    label = "".join(ch for ch in (person_label or "") if ch.isalnum() or ch in "-_")
    stem = v.stem.replace(" ", "_") + (f"_{label}" if label else "")
    kva_name = f"{v.stem}.kva" if not label else f"{v.stem} - {label}.kva"
    files = []
    (o / f"{stem}_angles.csv").write_text(to_csv(an), encoding="utf-8"); files.append(f"{stem}_angles.csv")
    (o / f"{stem}_angles.json").write_text(to_json(an), encoding="utf-8"); files.append(f"{stem}_angles.json")
    timing = video_timing(v)
    (o / kva_name).write_text(to_kva(an, timing=timing)[0], encoding="utf-8"); files.append(kva_name)
    edit_name = kva_name[:-4] + " - editar.kva"
    (o / edit_name).write_text(to_kva(an, timing=timing, style="edit")[0], encoding="utf-8"); files.append(edit_name)
    (o / f"{stem}_points.csv").write_text(points_csv(an), encoding="utf-8"); files.append(f"{stem}_points.csv")
    (o / f"{stem}_physics.csv").write_text(physics_csv(an, body_mass_kg=body_mass_kg, height_m=height_m, meters_per_pixel=meters_per_pixel), encoding="utf-8"); files.append(f"{stem}_physics.csv")
    (o / f"{stem}_geogebra_series.txt").write_text(ggb_series(an), encoding="utf-8"); files.append(f"{stem}_geogebra_series.txt")
    to_ggb_file(an, o / f"{stem}.ggb", body_mass_kg=body_mass_kg, height_m=height_m); files.append(f"{stem}.ggb")
    if meters_per_pixel:
        (o / f"{stem}.trc").write_text(to_trc(an, meters_per_pixel), encoding="utf-8"); files.append(f"{stem}.trc")
    if overlay:
        write_overlay(v, an, o / f"{stem}_overlay.mp4"); files.append(f"{stem}_overlay.mp4")
    return {"summary": an.summary(), "files_written": files, "out_dir": str(o)}


@mcp.tool()
@_friendly
def preview_frames(video_path: str, frames: Optional[list[int]] = None, count: int = 4) -> list:
    """Look at the video: returns a few frames as images, with a pixel grid (every 100 px) and the
    people found numbered in yellow boxes, plus the boxes as JSON. Use it to see who appears, pick
    the person to analyse (person_box in analyze) and check camera angle and framing.
    Frames default to `count` frames spread over the video. Boxes come from a simple detector:
    if a person has no box, read their position from the grid and make the box yourself.
    Set JOINTPOSE_NO_FRAMES=1 to disable this tool (no images leave the computer).
    """
    if os.environ.get("JOINTPOSE_NO_FRAMES"):
        raise ToolError("Frame previews are disabled on this computer (JOINTPOSE_NO_FRAMES).")
    v = resolve_inside(video_path)
    shots = preview(v, frames=frames, count=max(1, min(count, 8)))
    info = [{"frame": p["frame"], "people": p["people"]} for p in shots]
    content: list = [TextContent(type="text", text=json.dumps({"video": v.name, "frames": info}))]
    for p in shots:
        content.append(ImageContent(type="image", data=base64.b64encode(p["jpeg"]).decode(), mime_type="image/jpeg"))
    return content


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
