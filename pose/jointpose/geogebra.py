"""Hand the whole-body model to GeoGebra and to spreadsheets.

``ggb_frame(an, frame)`` returns one GeoGebra command (``Execute[{...}]``). Pasted
into the input bar of GeoGebra Classic it draws that frame's skeleton: every
detected point (head, shoulders, elbows, wrists, hands, hips, knees, ankles,
heels, toes, body centre of mass), the segments between them and every joint
angle. Coordinates are pixels with the y axis pointing up, or metres when a
scale is given.

``ggb_series(an)`` returns lists of (time, angle) points for every joint angle,
for graphing and fitting functions.

``points_csv`` and ``physics_csv`` write the coordinates and the physics table
(see ``jointpose.body.physics``).
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np

from . import body as B

# GeoGebra object names (Spanish, no accents, valid identifiers)
POINT_NAMES = {
    "head": "Cabeza", "shoulder_mid": "HombroCentro", "hip_mid": "CaderaCentro", "body_com": "CMcuerpo",
    "shoulder": "Hombro", "elbow": "Codo", "wrist": "Muneca", "index": "Mano",
    "hip": "Cadera", "knee": "Rodilla", "ankle": "Tobillo", "heel": "Talon", "foot_index": "Punta",
}
SEGMENT_NAMES = {"head": "cuello", "trunk": "tronco", "upperarm": "brazo", "forearm": "antebrazo",
                 "hand": "mano", "thigh": "muslo", "shank": "pierna", "foot": "pie"}
ANGLE_NAMES = {"neck": "angCuello", "elbow": "angCodo", "shoulder": "angHombro", "wrist": "angMuneca",
               "hip": "angCadera", "knee": "angRodilla", "ankle": "angTobillo"}

DRAW_POINTS = ["head", "shoulder_mid", "hip_mid", "body_com"] + [f"{k}_{s}" for s in ("A", "B") for k in B.SIDED]


def _ggb_name(key: str, table: dict) -> str:
    if key in table:
        return table[key]
    base, side = key.rsplit("_", 1)
    return table[base] + side


def _pt(body, key, i, mpp):
    xy = body.points[key][i]
    if np.isnan(xy).any():
        return None
    x, y = float(xy[0]), float(body.height - xy[1])
    return (x * mpp, y * mpp) if mpp else (x, y)


def _num(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"


def ggb_frame(an, frame: int, meters_per_pixel: float | None = None) -> tuple[str, str]:
    """Return (command, note): one ``Execute[{...}]`` GeoGebra command drawing ``frame``."""
    body = an.body
    if not 0 <= frame < body.n_frames:
        raise ValueError(f"frame must be between 0 and {body.n_frames - 1}")
    cmds, have, missing = [], {}, []
    for key in DRAW_POINTS:
        v = _pt(body, key, frame, meters_per_pixel)
        if v is None:
            missing.append(key)
            continue
        have[key] = v
        cmds.append(f"{_ggb_name(key, POINT_NAMES)}=({_num(v[0])},{_num(v[1])})")
    for seg, (p, d, _, _) in B.SEGMENTS.items():
        if p in have and d in have:
            cmds.append(f"{_ggb_name(seg, SEGMENT_NAMES)}=Segment({_ggb_name(p, POINT_NAMES)},{_ggb_name(d, POINT_NAMES)})")
    for ang, (a, o, b) in B.ANGLES.items():
        if not all(k in have for k in (a, o, b)):
            continue
        pa, po, pb = have[a], have[o], have[b]
        cross = (pa[0] - po[0]) * (pb[1] - po[1]) - (pa[1] - po[1]) * (pb[0] - po[0])
        first, second = (a, b) if cross >= 0 else (b, a)      # GeoGebra measures counter-clockwise
        cmds.append(f"{_ggb_name(ang, ANGLE_NAMES)}=Angle({_ggb_name(first, POINT_NAMES)},"
                    f"{_ggb_name(o, POINT_NAMES)},{_ggb_name(second, POINT_NAMES)})")
    body_cmd = ",".join(f'"{c}"' for c in cmds)
    note = f"frame {frame}, t = {frame / body.fps:.3f} s"
    if missing:
        note += "; missing: " + ", ".join(missing)
    return f"Execute[{{{body_cmd}}}]", note


def ggb_series(an) -> str:
    """GeoGebra lists of (time, angle) points for every joint angle."""
    body = an.body
    out = []
    for name, arr in body.angles.items():
        pts = [f"({i / body.fps:.4f},{v:.1f})" for i, v in enumerate(arr) if not math.isnan(v)]
        out.append(f"{_ggb_name(name, ANGLE_NAMES)}_t={{{','.join(pts)}}}")
    return "\n".join(out) + "\n"


def points_csv(an) -> str:
    """Coordinates of every point per frame, pixels, y axis up."""
    body = an.body
    keys = DRAW_POINTS
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["frame", "t_s"] + [f"{k}_{c}" for k in keys for c in ("x", "y")])
    for i in range(body.n_frames):
        row = [i, round(i / body.fps, 4)]
        for k in keys:
            xy = body.points[k][i]
            row += ["", ""] if np.isnan(xy).any() else [round(float(xy[0]), 1), round(float(body.height - xy[1]), 1)]
        w.writerow(row)
    return buf.getvalue()


def physics_rows(an, **kw):
    return B.physics_rows(an.body, **kw)


def physics_csv(an, **kw) -> str:
    rows, params = B.physics_rows(an.body, **kw)
    buf = io.StringIO()
    for k, v in params.items():
        buf.write(f"# {k}: {v}\n")
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["frame"], lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    return buf.getvalue()


def gravity_work_between(an, segment: str, frame1: int, frame2: int, **kw) -> dict:
    return B.work_between(an.body, segment, frame1, frame2, **kw)
