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
* Times are written as frame numbers with AverageTimeStampsPerFrame = 1 and
  TimeOrigin = 0. The file names no video, so Kinovea treats it as coming from
  another video context and maps "frame N after the time origin" onto the
  opened video. If the user has moved the time origin in Kinovea, the
  trajectories are shifted by the same amount.
* Gaps of missing detections inside a trajectory are filled by linear
  interpolation, because a Kinovea trajectory has one point per frame.

NOT VERIFIED: this file has not yet been opened in the Kinovea desktop
application. Check it there before relying on it.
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


def to_kva(an, name_prefix: str = "") -> tuple[str, dict]:
    """Build the .kva XML for an Analysis. Returns (xml_text, info)."""
    tracks_xml, track_ids, info = [], {}, {"tracks": {}, "angles": [], "verified_in_kinovea": False}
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
                f"          <TrackPoint>{_f(x)};{_f(y)};{first + i};0</TrackPoint>"
                for i, (x, y) in enumerate(filled))
            tracks_xml.append(f"""    <Track id="{tid}" name="{escape(name_prefix + _ggb_name(key, POINT_NAMES))}">
      <TimePosition>{first}</TimePosition>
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
          <ReferenceTimestamp>{kf}</ReferenceTimestamp>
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
        <ReferenceTimestamp>{kf}</ReferenceTimestamp>
        <ReferenceValue>{_f(pos[p][0])};{_f(pos[p][1])}</ReferenceValue>
      </TrackablePoint>""" for p, k in keys.items())
        trackability_xml.append(f"""    <TrackableDrawing id="{aid}" name="{escape(name_prefix + label)}">
{tps}
    </TrackableDrawing>""")

    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<KinoveaVideoAnalysis>",
        "  <FormatVersion>2.1</FormatVersion>",
        "  <Producer>jointpose (experimental, not Kinovea)</Producer>",
        f"  <ImageSize>{body.width};{body.height}</ImageSize>",
        "  <AverageTimeStampsPerFrame>1</AverageTimeStampsPerFrame>",
        f"  <CaptureFramerate>{body.fps:.3f}</CaptureFramerate>",
        "  <FirstTimeStamp>0</FirstTimeStamp>",
        "  <TimeOrigin>0</TimeOrigin>",
    ]
    if angles_xml:
        parts += ["  <Keyframes>", f"    <Keyframe id=\"{uuid.uuid4()}\">", f"      <Timestamp>{kf}</Timestamp>",
                  "      <Drawings>", *angles_xml, "      </Drawings>", "    </Keyframe>", "  </Keyframes>"]
    if tracks_xml:
        parts += ["  <Tracks>", *tracks_xml, "  </Tracks>"]
    if trackability_xml:
        parts += ["  <Trackability>", *trackability_xml, "  </Trackability>"]
    parts.append("</KinoveaVideoAnalysis>")
    return "\n".join(parts) + "\n", info
