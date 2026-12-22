"""Export detected joints as a Kinovea annotation file (.kva).

The goal is to give a person a head start in Kinovea: open the video, load the
.kva, and every joint already has a trajectory (one point per frame). Kinovea
lets you drag a trajectory point on any frame to correct it, so the work becomes
"fix the frames that are wrong" instead of "mark every frame from scratch".

What the file contains
* One Kinovea trajectory ("Track") per point of the whole-body model: head,
  shoulders, elbows, wrists, hands, hips, knees, ankles, heels, toes, and the
  derived shoulder and hip centres and body centre of mass.
* Angles bound to the trajectories that define them, so Kinovea recomputes the
  angle when a trajectory point is moved. Kinovea allows each trajectory to be
  bound to a single drawing, so only angles that share no point can be bound:
  knees, elbows and neck. The other joint angles (hips, shoulders, ankles,
  wrists) are in the CSV, GeoGebra and physics outputs.

Format notes, taken from the Kinovea source (MetadataSerializer.cs,
DrawingTrack.cs, DrawingTracker.cs, Keyframe.cs, DrawingAngle.cs):
* Kinovea finds a trajectory point by its exact timestamp, so the file must use
  the video's own timestamps (FFmpeg best_effort_timestamp in the stream time
  base, as Kinovea's reader does). ``video_timing(path)`` reads them with
  ffprobe. The file then names the video (file name and byte length), and
  Kinovea uses the timestamps as they are. Phone videos often have a variable
  frame rate, so frame numbers times an average interval do not match.
* Without ffprobe the file falls back to frame numbers (AverageTimeStampsPerFrame
  = 1) and no video name; Kinovea then remaps them, which only lines up for
  constant frame rate videos.
* Gaps of missing detections inside a trajectory are filled by linear
  interpolation, because a Kinovea trajectory has one point per frame.

Checked in Kinovea 2025.2 (Windows) on one phone video: the file loads, the
trajectories and bound angles follow the runner frame by frame, and the angle
values Kinovea shows match the CSV. Dragging points to correct them was not
tested yet.
"""
from __future__ import annotations

import uuid
from xml.sax.saxutils import escape

import numpy as np

from . import body as B
from .geogebra import ANGLE_NAMES, DRAW_POINTS, POINT_NAMES, _ggb_name

_COLORS = {"A": "255;230;80;60", "B": "255;40;140;230", "C": "255;250;200;40"}


def _color(key: str) -> str:
    return _COLORS.get(key[-1], _COLORS["C"]) if key.endswith(("_A", "_B")) else _COLORS["C"]


ANGLE_PRIORITY = ("knee_A", "knee_B", "elbow_A", "elbow_B", "neck")


def _kinovea_sweep(o, a, b):
    """Angle Kinovea shows for an unsigned, counter-clockwise angle drawing (SweepAngle.Update)."""
    def absolute(p):
        ang = np.arctan2(o[:, 1] - p[:, 1], p[:, 0] - o[:, 0])
        return np.degrees(np.where(ang > 0, 2 * np.pi - ang, -ang))
    oa, ob = absolute(b), absolute(a)
    return np.where(ob > oa, ob - oa, 360 - oa + ob)


def _interior_order(body, pa_, po_, pb_):
    """Order the two end points so Kinovea's unsigned angle is the interior one (<= 180)
    in most frames. The bend direction does not change within a clip filmed from one side."""
    o, a, b = body.points[po_], body.points[pa_], body.points[pb_]
    ok = ~(np.isnan(o).any(1) | np.isnan(a).any(1) | np.isnan(b).any(1))
    if not ok.any():
        return pa_, pb_
    s1 = _kinovea_sweep(o[ok], a[ok], b[ok])
    return (pa_, pb_) if np.mean(s1 <= 180) >= 0.5 else (pb_, pa_)


def _angle_order():
    rest = [a for a in B.ANGLES if a not in ANGLE_PRIORITY]
    return [a for a in ANGLE_PRIORITY if a in B.ANGLES] + rest


def _interp_run(xy: np.ndarray):
    """Return (first, last, filled array, number of filled frames) or None if empty."""
    ok = ~np.isnan(xy).any(axis=1)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    first, last = int(idx[0]), int(idx[-1])
    frames = np.arange(first, last + 1)
    filled = np.column_stack([np.interp(frames, idx, xy[idx, k]) for k in (0, 1)])
    return first, last, filled, int((~ok[first:last + 1]).sum())


def _f(v: float) -> str:
    return f"{v:.2f}"


def _timing_pyav(path) -> dict | None:
    """Frame timestamps with PyAV, which ships its own FFmpeg (no system codecs needed).

    Runs in a child process: PyAV and OpenCV each load their own FFmpeg libraries, and
    using both in one process can crash.
    """
    import json
    import subprocess
    import sys
    try:
        out = subprocess.run([sys.executable, "-m", "jointpose._timing", str(path)],
                             capture_output=True, text=True, timeout=300)
        if out.returncode != 0 or not out.stdout.strip():
            return None
        d = json.loads(out.stdout)
        return d or None
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _timing_ffprobe(path) -> dict | None:
    import json
    import shutil
    import subprocess
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "frame=best_effort_timestamp:stream=time_base,avg_frame_rate,r_frame_rate:format=start_time",
             "-of", "json", str(path)], capture_output=True, text=True, timeout=120, check=True).stdout
        d = json.loads(out)
        st = d["streams"][0]
        num, den = (int(x) for x in st["time_base"].split("/"))
        tps = den / num
        fr = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
        fn, fd = (int(x) for x in fr.split("/"))
        fps = fn / fd if fd else 0.0
        stamps = [int(f["best_effort_timestamp"]) for f in d.get("frames", []) if "best_effort_timestamp" in f]
        start = float(d.get("format", {}).get("start_time", 0) or 0)
        if not stamps or fps <= 0:
            return None
        return {"timestamps": stamps, "ts_per_frame": tps / fps, "first": max(int(round(start * tps)), 0),
                "source": "ffprobe"}
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def video_timing(path) -> dict | None:
    """Timestamps Kinovea will use for each frame of ``path``.

    Tries PyAV first (pip package ``av``, bundles FFmpeg, works the same on Windows),
    then ``ffprobe`` on the PATH. Returns None if neither can read the file; the .kva
    then falls back to frame numbers. Codec packs installed in Windows (K-Lite and the
    like) are not used: Kinovea, OpenCV and PyAV all decode with their own FFmpeg.
    """
    import os
    t = _timing_pyav(path) or _timing_ffprobe(path)
    if t is None:
        return None
    t.update({"file_name": os.path.splitext(os.path.basename(str(path)))[0],
              "full_path": os.path.abspath(str(path)), "byte_length": os.path.getsize(path)})
    return t


def to_kva(an, name_prefix: str = "", timing: dict | None = None, windows_path: str | None = None,
           style: str = "view") -> tuple[str, dict]:
    """Build a .kva for an Analysis. Returns (xml_text, info).

    style "view" (default): a clean stick figure (Kinovea's BodyWithFeet posture) that follows
    the person, the knee, elbow and neck angles, and the trajectory of the body centre of mass.
    The per-joint trajectories that drive them are hidden. Best for watching and presenting.
    style "edit": every joint trajectory visible and interactive, angles bound to them, so a
    person can drag a wrong point and Kinovea recomputes the angle. Busier on screen.
    """
    if style == "view":
        return to_kva_view(an, name_prefix=name_prefix, timing=timing, windows_path=windows_path)
    return to_kva_edit(an, name_prefix=name_prefix, timing=timing, windows_path=windows_path)


def to_kva_edit(an, name_prefix: str = "", timing: dict | None = None, windows_path: str | None = None) -> tuple[str, dict]:
    """Build the editable .kva (all trajectories visible). Returns (xml_text, info).

    ``timing`` comes from ``video_timing``; without it frame numbers are written (see module notes).
    ``windows_path`` is written as FullPath when the video will be opened on another machine path.
    """
    tracks_xml, track_ids, info = [], {}, {"tracks": {}, "angles": [], "verified_in_kinovea": False,
                                          "timestamps": "video" if timing else "frame numbers"}
    stamps = timing["timestamps"] if timing else None

    def ts(frame: int) -> int:
        if stamps is None:
            return frame
        if frame < len(stamps):
            return stamps[frame]
        return stamps[-1] + int(round((frame - len(stamps) + 1) * timing["ts_per_frame"]))
    first_frame = None
    body = an.body
    for key in DRAW_POINTS:
        if True:
            run = _interp_run(body.points[key])
            if run is None:
                continue
            first, last, filled, n_filled = run
            first_frame = first if first_frame is None else min(first_frame, first)
            tid = str(uuid.uuid4())
            track_ids[key] = tid
            info["tracks"][key] = {"first_frame": first, "last_frame": last, "interpolated_frames": n_filled}
            pts = "\n".join(
                f"          <TrackPoint>{_f(x)};{_f(y)};{ts(first + i)};0</TrackPoint>"
                for i, (x, y) in enumerate(filled))
            tracks_xml.append(f"""    <Track id="{tid}" name="{escape(name_prefix + _ggb_name(key, POINT_NAMES))}">
      <TimePosition>{ts(first)}</TimePosition>
      <IsVisible>true</IsVisible>
      <Visible>-1</Visible>
      <Invisible>-1</Invisible>
      <ExtraData>None</ExtraData>
      <TrackPointList Count="{len(filled)}">
{pts}
      </TrackPointList>
      <SeeFuture>false</SeeFuture>
      <ShowTrackLabel>false</ShowTrackLabel>
      <ShowKeyframeLabels>false</ShowKeyframeLabels>
      <UseKeyframeColors>false</UseKeyframeColors>
      <IsInteractiveTrack>true</IsInteractiveTrack>
      <ShowRotationCircle>false</ShowRotationCircle>
      <DrawingStyle>
        <Color Key="color"><Value>{_color(key)}</Value></Color>
      </DrawingStyle>
    </Track>""")

    angles_xml, trackability_xml = [], []
    kf = 0 if first_frame is None else first_frame
    used_tracks = set()
    info["unbound_angles"] = []
    for ang in _angle_order():
        pa_, po_, pb_ = B.ANGLES[ang]
        pa_, pb_ = _interior_order(body, pa_, po_, pb_)
        keys = {"o": po_, "a": pa_, "b": pb_}
        if not all(k in track_ids for k in keys.values()):
            continue
        # Kinovea binds a trajectory to one drawing only (TrackabilityManager keeps a
        # track id -> drawing id map; a second binding throws). Skip angles that would
        # reuse a trajectory; they are still in the CSV, GeoGebra and physics outputs.
        if any(track_ids[k] in used_tracks for k in keys.values()):
            info["unbound_angles"].append(ang)
            continue
        used_tracks.update(track_ids[k] for k in keys.values())
        label = _ggb_name(ang, ANGLE_NAMES)
        pos = {}
        for p, k in keys.items():
            xy = body.points[k]
            ok = np.flatnonzero(~np.isnan(xy).any(axis=1))
            near = ok[np.argmin(np.abs(ok - kf))]
            pos[p] = xy[near]
        aid = str(uuid.uuid4())
        info["angles"].append(ang)
        angles_xml.append(f"""        <Angle id="{aid}" name="{escape(name_prefix + label)}">
          <PointO>{_f(pos['o'][0])};{_f(pos['o'][1])}</PointO>
          <PointA>{_f(pos['a'][0])};{_f(pos['a'][1])}</PointA>
          <PointB>{_f(pos['b'][0])};{_f(pos['b'][1])}</PointB>
          <ReferenceTimestamp>{ts(kf)}</ReferenceTimestamp>
          <Signed>false</Signed>
          <CCW>true</CCW>
          <Supplementary>false</Supplementary>
          <ShowCircle>true</ShowCircle>
          <DrawingStyle>
            <Color Key="line color"><Value>{_color(ang)}</Value></Color>
          </DrawingStyle>
          <InfosFading>
            <Enabled>true</Enabled>
            <Frames>20</Frames>
            <AlwaysVisible>true</AlwaysVisible>
            <UseDefault>false</UseDefault>
          </InfosFading>
        </Angle>""")
        tps = "\n".join(f"""      <TrackablePoint key="{p}">
        <TrackId>{track_ids[k]}</TrackId>
        <ReferenceTimestamp>{ts(kf)}</ReferenceTimestamp>
        <ReferenceValue>{_f(pos[p][0])};{_f(pos[p][1])}</ReferenceValue>
      </TrackablePoint>""" for p, k in keys.items())
        trackability_xml.append(f"""    <TrackableDrawing id="{aid}" name="{escape(name_prefix + label)}">
{tps}
    </TrackableDrawing>""")

    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<KinoveaVideoAnalysis>",
        "  <FormatVersion>2.1</FormatVersion>",
        *([f"  <OriginalFilename>{escape(timing['file_name'])}</OriginalFilename>",
           f"  <FullPath>{escape(windows_path or timing['full_path'])}</FullPath>",
           f"  <ByteLength>{timing['byte_length']}</ByteLength>"] if timing else []),
        "  <Producer>jointpose (experimental, not Kinovea)</Producer>",
        f"  <ImageSize>{body.width};{body.height}</ImageSize>",
        f"  <AverageTimeStampsPerFrame>{timing['ts_per_frame'] if timing else 1}</AverageTimeStampsPerFrame>",
        f"  <CaptureFramerate>{body.fps:.3f}</CaptureFramerate>",
        f"  <FirstTimeStamp>{timing['first'] if timing else 0}</FirstTimeStamp>",
        f"  <TimeOrigin>{ts(0)}</TimeOrigin>",
    ]
    if angles_xml:
        parts += ["  <Keyframes>", f"    <Keyframe id=\"{uuid.uuid4()}\">", f"      <Timestamp>{ts(kf)}</Timestamp>",
                  "      <Drawings>", *angles_xml, "      </Drawings>", "    </Keyframe>", "  </Keyframes>"]
    if tracks_xml:
        parts += ["  <Tracks>", *tracks_xml, "  </Tracks>"]
    if trackability_xml:
        parts += ["  <Trackability>", *trackability_xml, "  </Trackability>"]
    parts.append("</KinoveaVideoAnalysis>")
    return "\n".join(parts) + "\n", info


# Kinovea's built-in "BodyWithFeet" posture tool (Tools/DrawingTools/Custom/body_with_feet.xml).
# Its 22 points, in order, and the model point each one follows. Side A is drawn as "R" and side B
# as "L"; they are not true right and left (see jointpose.body).
BODY_WITH_FEET_ID = "36f52e18-2b39-4699-849a-55f9e9ea6988"
BODY_WITH_FEET = ["hip_mid", "hip_A", "knee_A", "ankle_A", "foot_index_A", "foot_index_A", "heel_A",
                  "hip_B", "knee_B", "ankle_B", "foot_index_B", "foot_index_B", "heel_B",
                  "shoulder_mid", "head", "nose", "shoulder_A", "elbow_A", "wrist_A",
                  "shoulder_B", "elbow_B", "wrist_B"]
VIEW_ANGLES = ("knee_A", "knee_B", "elbow_A", "elbow_B", "neck")


def _header(body, timing, windows_path, ts):
    return [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<KinoveaVideoAnalysis>",
        "  <FormatVersion>2.1</FormatVersion>",
        *([f"  <OriginalFilename>{escape(timing['file_name'])}</OriginalFilename>",
           f"  <FullPath>{escape(windows_path or timing['full_path'])}</FullPath>",
           f"  <ByteLength>{timing['byte_length']}</ByteLength>"] if timing else []),
        "  <Producer>jointpose (experimental, not Kinovea)</Producer>",
        f"  <ImageSize>{body.width};{body.height}</ImageSize>",
        f"  <AverageTimeStampsPerFrame>{timing['ts_per_frame'] if timing else 1}</AverageTimeStampsPerFrame>",
        f"  <CaptureFramerate>{body.fps:.3f}</CaptureFramerate>",
        f"  <FirstTimeStamp>{timing['first'] if timing else 0}</FirstTimeStamp>",
        f"  <TimeOrigin>{ts(0)}</TimeOrigin>",
    ]


def _track(tid, name, first, filled, ts, visible, color, line_size=3, interactive=False):
    pts = "\n".join(f"          <TrackPoint>{_f(x)};{_f(y)};{ts(first + i)};0</TrackPoint>"
                    for i, (x, y) in enumerate(filled))
    return f"""    <Track id="{tid}" name="{escape(name)}">
      <TimePosition>{ts(first)}</TimePosition>
      <IsVisible>{"true" if visible else "false"}</IsVisible>
      <Visible>-1</Visible>
      <Invisible>-1</Invisible>
      <ExtraData>None</ExtraData>
      <TrackPointList Count="{len(filled)}">
{pts}
      </TrackPointList>
      <SeeFuture>false</SeeFuture>
      <ShowTrackLabel>false</ShowTrackLabel>
      <ShowKeyframeLabels>false</ShowKeyframeLabels>
      <UseKeyframeColors>false</UseKeyframeColors>
      <IsInteractiveTrack>{"true" if interactive else "false"}</IsInteractiveTrack>
      <ShowRotationCircle>false</ShowRotationCircle>
      <DrawingStyle>
        <Color Key="color"><Value>{color}</Value></Color>
        <LineSize Key="line size"><Value>{line_size}</Value></LineSize>
      </DrawingStyle>
    </Track>"""


def to_kva_view(an, name_prefix: str = "", timing: dict | None = None, windows_path: str | None = None) -> tuple[str, dict]:
    """Clean view: stick figure + angles + centre-of-mass trajectory (see ``to_kva``)."""
    body = an.body
    stamps = timing["timestamps"] if timing else None

    def ts(frame: int) -> int:
        if stamps is None:
            return frame
        if frame < len(stamps):
            return stamps[frame]
        return stamps[-1] + int(round((frame - len(stamps) + 1) * timing["ts_per_frame"]))

    info = {"style": "view", "angles": [], "timestamps": "video" if timing else "frame numbers",
            "verified_in_kinovea": False}
    runs = {k: _interp_run(body.points[k]) for k in set(BODY_WITH_FEET) | {"body_com"} | {
        p for a in VIEW_ANGLES for p in B.ANGLES[a]}}
    if any(runs[k] is None for k in BODY_WITH_FEET):
        missing = sorted(k for k in BODY_WITH_FEET if runs[k] is None)
        info["missing_points"] = missing
        return "\n".join(_header(body, timing, windows_path, ts) + ["</KinoveaVideoAnalysis>"]) + "\n", info
    kf = min(runs[k][0] for k in BODY_WITH_FEET)

    def pos_at(key, frame):
        first, _, filled, _ = runs[key]
        i = min(max(frame - first, 0), len(filled) - 1)
        return filled[i]

    tracks, keyframe_drawings, trackability = [], [], []
    # Stick figure bound to one hidden track per posture point.
    gid = str(uuid.uuid4())
    posture_points, bindings = [], []
    for idx, key in enumerate(BODY_WITH_FEET):
        first, _, filled, _ = runs[key]
        tid = str(uuid.uuid4())
        tracks.append(_track(tid, f"{name_prefix}Esqueleto.{idx}", first, filled, ts, False, "255;255;255;255"))
        p = pos_at(key, kf)
        posture_points.append(f"            <Point>{_f(p[0])};{_f(p[1])}</Point>")
        bindings.append(f"""      <TrackablePoint key="{idx}">
        <TrackId>{tid}</TrackId>
        <ReferenceTimestamp>{ts(kf)}</ReferenceTimestamp>
        <ReferenceValue>{_f(p[0])};{_f(p[1])}</ReferenceValue>
      </TrackablePoint>""")
    keyframe_drawings.append(f"""        <GenericPosture id="{gid}" name="{escape(name_prefix)}Esqueleto">
          <ToolId>{BODY_WITH_FEET_ID}</ToolId>
          <Positions>
{chr(10).join(posture_points)}
          </Positions>
          <InfosFading>
            <Enabled>true</Enabled>
            <Frames>20</Frames>
            <AlwaysVisible>true</AlwaysVisible>
            <UseDefault>false</UseDefault>
          </InfosFading>
        </GenericPosture>""")
    trackability.append(f"""    <TrackableDrawing id="{gid}" name="{escape(name_prefix)}Esqueleto">
{chr(10).join(bindings)}
    </TrackableDrawing>""")

    # Angles, each with its own hidden tracks (Kinovea binds a track to one drawing only).
    for ang in VIEW_ANGLES:
        pa_, po_, pb_ = B.ANGLES[ang]
        if any(runs[k] is None for k in (pa_, po_, pb_)):
            continue
        pa_, pb_ = _interior_order(body, pa_, po_, pb_)
        keys = {"o": po_, "a": pa_, "b": pb_}
        aid = str(uuid.uuid4())
        label = _ggb_name(ang, ANGLE_NAMES)
        tids, pos = {}, {}
        for p, k in keys.items():
            first, _, filled, _ = runs[k]
            tids[p] = str(uuid.uuid4())
            tracks.append(_track(tids[p], f"{name_prefix}{label}.{p}", first, filled, ts, False, _color(ang)))
            pos[p] = pos_at(k, kf)
        info["angles"].append(ang)
        keyframe_drawings.append(f"""        <Angle id="{aid}" name="{escape(name_prefix + label)}">
          <PointO>{_f(pos['o'][0])};{_f(pos['o'][1])}</PointO>
          <PointA>{_f(pos['a'][0])};{_f(pos['a'][1])}</PointA>
          <PointB>{_f(pos['b'][0])};{_f(pos['b'][1])}</PointB>
          <ReferenceTimestamp>{ts(kf)}</ReferenceTimestamp>
          <Signed>false</Signed>
          <CCW>true</CCW>
          <Supplementary>false</Supplementary>
          <ShowCircle>true</ShowCircle>
          <DrawingStyle>
            <Color Key="line color"><Value>{_color(ang)}</Value></Color>
          </DrawingStyle>
          <InfosFading>
            <Enabled>true</Enabled>
            <Frames>20</Frames>
            <AlwaysVisible>true</AlwaysVisible>
            <UseDefault>false</UseDefault>
          </InfosFading>
        </Angle>""")
        tps = "\n".join(f"""      <TrackablePoint key="{p}">
        <TrackId>{tids[p]}</TrackId>
        <ReferenceTimestamp>{ts(kf)}</ReferenceTimestamp>
        <ReferenceValue>{_f(pos[p][0])};{_f(pos[p][1])}</ReferenceValue>
      </TrackablePoint>""" for p in keys)
        trackability.append(f"""    <TrackableDrawing id="{aid}" name="{escape(name_prefix + label)}">
{tps}
    </TrackableDrawing>""")

    # The one visible trajectory: the body centre of mass.
    if runs["body_com"] is not None:
        first, _, filled, _ = runs["body_com"]
        tracks.append(_track(str(uuid.uuid4()), f"{name_prefix}Centro de masa", first, filled, ts, True,
                             "255;250;200;40", line_size=2, interactive=True))
        info["com_trajectory"] = True

    parts = _header(body, timing, windows_path, ts)
    parts += ["  <Keyframes>", f"    <Keyframe id=\"{uuid.uuid4()}\">", f"      <Timestamp>{ts(kf)}</Timestamp>",
              "      <Drawings>", *keyframe_drawings, "      </Drawings>", "    </Keyframe>", "  </Keyframes>",
              "  <Tracks>", *tracks, "  </Tracks>", "  <Trackability>", *trackability, "  </Trackability>",
              "</KinoveaVideoAnalysis>"]
    return "\n".join(parts) + "\n", info
