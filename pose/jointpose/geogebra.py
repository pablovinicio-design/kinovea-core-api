"""Hand detected joints to GeoGebra and compute simple physics per frame.

GeoGebra
--------
``ggb_frame(an, frame)`` returns one GeoGebra command (``Execute[{...}]``) that,
pasted into the input bar of GeoGebra Classic, creates the skeleton of that
frame: points, segments, the knee angles and the angle of each shank from the
vertical. Coordinates are pixels with the y axis pointing up (GeoGebra
convention), or metres when a scale is given.

``ggb_series(an)`` returns commands that create lists of points (time, angle)
for graphing and fitting functions over the whole clip.

Physics (``physics_rows``)
--------------------------
Without the child's mass, segment lengths or force plates, only these are
honest to compute from 2D video:

* knee angular velocity (deg/s), central difference of the smoothed angle;
* shank angle from the vertical (deg);
* the gravity torque of the shank about the knee, normalised:
  ``tau / (M g L) = 0.0465 * 0.433 * sin(phi)``
  where M is body mass, L shank length and phi the shank angle from the
  vertical. Multiply by the measured M (kg), g (9.81) and L (m) to get N*m.
  0.0465 (shank mass / body mass) and 0.433 (centre of mass from the knee, as a
  fraction of L) are Winter's anthropometric table values for adults; they are
  approximations for children.

Not provided on purpose: ground reaction forces, muscle forces and joint
reaction forces. They need force plates or a full inverse-dynamics model, which
2D video at 30 fps cannot support.
"""
from __future__ import annotations

import math

import numpy as np

SHANK_MASS_FRACTION = 0.0465
SHANK_COM_FRACTION = 0.433
_NAMES = {"shoulder_mid": "Hombro", "hip": "Cadera", "knee": "Rodilla", "ankle": "Tobillo"}


def _pt(an, key, i, mpp):
    xy = an.points[key][i]
    if np.isnan(xy).any():
        return None
    x, y = float(xy[0]), float(an.height - xy[1])  # y up
    if mpp:
        x, y = x * mpp, y * mpp
    return x, y


def _num(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}"


def _interior_order(a, o, b):
    """Order (a, b) so GeoGebra's counter-clockwise Angle(a, o, b) is the interior one (<= 180)."""
    cross = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    return (a, b, False) if cross >= 0 else (b, a, True)


def ggb_frame(an, frame: int, meters_per_pixel: float | None = None) -> str:
    """Return (command, note): one ``Execute[{...}]`` GeoGebra command drawing ``frame``."""
    if not 0 <= frame < an.n_frames:
        raise ValueError(f"frame must be between 0 and {an.n_frames - 1}")
    cmds, missing = [], []
    pts = {}
    for leg in ("A", "B"):
        for j in ("hip", "knee", "ankle"):
            pts[f"{j}_{leg}"] = _pt(an, f"{j}_{leg}", frame, meters_per_pixel)
    pts["shoulder_mid"] = _pt(an, "shoulder_mid", frame, meters_per_pixel)
    for key, v in pts.items():
        base = key.split("_")[0] if key != "shoulder_mid" else "shoulder_mid"
        name = _NAMES[base] + (key[-1] if key != "shoulder_mid" else "")
        if v is None:
            missing.append(key)
            continue
        cmds.append(f"{name}=({_num(v[0])},{_num(v[1])})")
    for leg in ("A", "B"):
        h, k, a = (pts[f"{j}_{leg}"] for j in ("hip", "knee", "ankle"))
        if h is not None and k is not None:
            cmds.append(f"muslo{leg}=Segment(Cadera{leg},Rodilla{leg})")
        if k is not None and a is not None:
            cmds.append(f"pierna{leg}=Segment(Rodilla{leg},Tobillo{leg})")
            # angle of the shank from the vertical, through the knee
            cmds.append(f"Vert{leg}=Rodilla{leg}+(0,-1)")
            p1, p2, _ = _interior_order(a, k, (k[0], k[1] - 1))
            n1 = f"Tobillo{leg}" if p1 == a else f"Vert{leg}"
            n2 = f"Vert{leg}" if n1 == f"Tobillo{leg}" else f"Tobillo{leg}"
            cmds.append(f"phi{leg}=Angle({n1},Rodilla{leg},{n2})")
        if h is not None and k is not None and a is not None:
            p1, _, swapped = _interior_order(h, k, a)
            n1, n2 = (f"Cadera{leg}", f"Tobillo{leg}") if not swapped else (f"Tobillo{leg}", f"Cadera{leg}")
            cmds.append(f"rodilla{leg}=Angle({n1},Rodilla{leg},{n2})")
    if pts["shoulder_mid"] is not None and pts["hip_A"] is not None:
        cmds.append("tronco=Segment(Hombro,CaderaA)")
    body = ",".join(f'"{c}"' for c in cmds)
    note = f"frame {frame}, t = {frame / an.fps:.3f} s"
    if missing:
        note += "; missing: " + ", ".join(missing)
    return f"Execute[{{{body}}}]", note


def ggb_series(an) -> str:
    """GeoGebra commands creating lists of (time, value) points for the whole clip."""
    out = []
    for name, arr in (("rodillaA_t", an.knee_a), ("rodillaB_t", an.knee_b), ("tronco_t", an.trunk)):
        pts = [f"({i / an.fps:.4f},{v:.1f})" for i, v in enumerate(arr) if not math.isnan(v)]
        out.append(f"{name}={{{','.join(pts)}}}")
    return "\n".join(out) + "\n"


def _shank_phi(an, leg):
    k, a = an.points[f"knee_{leg}"], an.points[f"ankle_{leg}"]
    d = a - k
    return np.degrees(np.arctan2(np.abs(d[:, 0]), d[:, 1]))  # image y points down: 0 = ankle straight below


def physics_rows(an) -> list[dict]:
    """Per-frame kinematics and normalised shank gravity torque (see module docstring)."""
    rows = []
    vel = {}
    for leg, arr in (("A", an.knee_a), ("B", an.knee_b)):
        v = np.full(an.n_frames, np.nan)
        if an.n_frames >= 3:
            v[1:-1] = (arr[2:] - arr[:-2]) * an.fps / 2.0
        vel[leg] = v
    phi = {leg: _shank_phi(an, leg) for leg in ("A", "B")}
    for i in range(an.n_frames):
        r = {"frame": i, "t_s": round(i / an.fps, 4)}
        for leg in ("A", "B"):
            p = phi[leg][i]
            r[f"knee_{leg}_angvel_deg_s"] = None if math.isnan(vel[leg][i]) else round(float(vel[leg][i]), 1)
            r[f"shank_{leg}_from_vertical_deg"] = None if math.isnan(p) else round(float(p), 1)
            r[f"shank_{leg}_torque_over_MgL"] = (None if math.isnan(p) else
                                                  round(SHANK_MASS_FRACTION * SHANK_COM_FRACTION * math.sin(math.radians(p)), 5))
        rows.append(r)
    return rows


def physics_csv(an) -> str:
    import csv
    import io
    rows = physics_rows(an)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["frame"], lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    return buf.getvalue()


def points_csv(an) -> str:
    """Joint coordinates per frame, pixels, y axis up (ready for GeoGebra or a spreadsheet)."""
    import csv
    import io
    keys = ["shoulder_mid"] + [f"{j}_{l}" for l in ("A", "B") for j in ("hip", "knee", "ankle")]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["frame", "t_s"] + [f"{k}_{c}" for k in keys for c in ("x", "y")])
    for i in range(an.n_frames):
        row = [i, round(i / an.fps, 4)]
        for k in keys:
            xy = an.points[k][i]
            row += ["", ""] if np.isnan(xy).any() else [round(float(xy[0]), 1), round(float(an.height - xy[1]), 1)]
        w.writerow(row)
    return buf.getvalue()
