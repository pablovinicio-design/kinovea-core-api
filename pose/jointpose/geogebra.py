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
* shank weight split along and across the shank, gravity torque about the
  knee and its moment arm, knee and ankle speed, work of gravity on the shank.
  Shank mass = 0.0465 x body mass and its centre of mass at 0.433 of its length
  from the knee (Winter's adult tables; approximate for children). Body mass and
  height default to reference values for 10-year-olds; the scale is estimated
  from shank length = 0.246 x height unless given. All of these are stated in
  the CSV header.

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


# Reference values used when the real ones are not given. Children of about 10 years
# (Basica Media). Replace them with measured values when available.
DEFAULT_BODY_MASS_KG = 32.0
DEFAULT_HEIGHT_M = 1.38
SHANK_LENGTH_FRACTION = 0.246   # knee to ankle / body height (Winter)
G = 9.81


def estimate_scale(an, height_m: float = DEFAULT_HEIGHT_M) -> float | None:
    """Metres per pixel from the median shank length, assuming shank = 0.246 * height.

    An estimate: it is wrong if the camera is not side-on or the child's height differs.
    A known length in the scene (a cone, a marked distance) is better.
    """
    lens = []
    for leg in ("A", "B"):
        d = np.linalg.norm(an.points[f"ankle_{leg}"] - an.points[f"knee_{leg}"], axis=1)
        lens.append(d[~np.isnan(d)])
    allv = np.concatenate(lens) if lens else np.array([])
    if allv.size == 0 or np.median(allv) <= 0:
        return None
    return SHANK_LENGTH_FRACTION * height_m / float(np.median(allv))


def _r(v, nd):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


def physics_rows(an, body_mass_kg: float = DEFAULT_BODY_MASS_KG, height_m: float = DEFAULT_HEIGHT_M,
                 meters_per_pixel: float | None = None) -> tuple[list[dict], dict]:
    """Per-frame physics of each shank. Returns (rows, parameters used).

    Per leg: knee angular velocity (deg/s); shank angle from the vertical (deg); shank weight
    split into the part along the shank and the part perpendicular to it (N); gravity torque
    about the knee (N*m) and its moment arm (m); knee and ankle speed (m/s); height of the shank
    centre of mass (m) and the work done by gravity on the shank since the previous frame (J).
    """
    mpp = meters_per_pixel or estimate_scale(an, height_m)
    params = {"body_mass_kg": body_mass_kg, "height_m": height_m, "meters_per_pixel": mpp,
              "scale_source": "given" if meters_per_pixel else "estimated from shank length = 0.246 x height",
              "shank_mass_kg": SHANK_MASS_FRACTION * body_mass_kg, "g": G,
              "note": "Reference values, not measured. Angles 2D, fixed side-view camera assumed. Not validated against Kinovea."}
    m = SHANK_MASS_FRACTION * body_mass_kg
    W = m * G
    n, fps = an.n_frames, an.fps
    per = {}
    for leg, arr in (("A", an.knee_a), ("B", an.knee_b)):
        v = np.full(n, np.nan)
        if n >= 3:
            v[1:-1] = (arr[2:] - arr[:-2]) * fps / 2.0
        k, a = an.points[f"knee_{leg}"], an.points[f"ankle_{leg}"]
        phi = _shank_phi(an, leg)
        L_px = np.linalg.norm(a - k, axis=1)
        com = k + SHANK_COM_FRACTION * (a - k)
        def speed(p):
            s = np.full(n, np.nan)
            if n >= 3 and mpp:
                s[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) * mpp * fps / 2.0
            return s
        h = (an.height - com[:, 1]) * mpp if mpp else np.full(n, np.nan)
        work = np.full(n, np.nan)
        work[1:] = -m * G * (h[1:] - h[:-1])
        per[leg] = dict(v=v, phi=phi, L=L_px * (mpp or np.nan), sk=speed(k), sa=speed(a), h=h, work=work)
    rows = []
    for i in range(n):
        r = {"frame": i, "t_s": round(i / fps, 4)}
        for leg in ("A", "B"):
            d = per[leg]
            ph = d["phi"][i]
            sinp, cosp = (math.sin(math.radians(ph)), math.cos(math.radians(ph))) if not math.isnan(ph) else (math.nan, math.nan)
            arm = SHANK_COM_FRACTION * d["L"][i] * sinp
            r[f"knee_{leg}_angvel_deg_s"] = _r(d["v"][i], 1)
            r[f"shank_{leg}_from_vertical_deg"] = _r(ph, 1)
            r[f"shank_{leg}_weight_along_N"] = _r(W * cosp, 2)
            r[f"shank_{leg}_weight_perp_N"] = _r(W * sinp, 2)
            r[f"shank_{leg}_moment_arm_m"] = _r(arm, 4)
            r[f"shank_{leg}_torque_Nm"] = _r(W * arm, 3)
            r[f"knee_{leg}_speed_m_s"] = _r(d["sk"][i], 3)
            r[f"ankle_{leg}_speed_m_s"] = _r(d["sa"][i], 3)
            r[f"shank_{leg}_com_height_m"] = _r(d["h"][i], 4)
            r[f"shank_{leg}_gravity_work_J"] = _r(d["work"][i], 4)
        rows.append(r)
    return rows, params


def gravity_work_between(an, leg: str, frame1: int, frame2: int, **kw) -> dict:
    """Work done by gravity on one shank between two key frames: W = -m g (h2 - h1)."""
    rows, params = physics_rows(an, **kw)
    h1, h2 = rows[frame1][f"shank_{leg}_com_height_m"], rows[frame2][f"shank_{leg}_com_height_m"]
    if h1 is None or h2 is None:
        raise ValueError("the shank is not detected in one of the frames")
    m = params["shank_mass_kg"]
    return {"leg": leg, "frame1": frame1, "frame2": frame2, "delta_h_m": round(h2 - h1, 4),
            "work_J": round(-m * G * (h2 - h1), 4), "formula": "W = F d cos(theta) = -m g (h2 - h1)", **params}


def physics_csv(an, **kw) -> str:
    import csv
    import io
    rows, params = physics_rows(an, **kw)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["frame"], lineterminator="\n")
    for k, v in params.items():
        buf.write(f"# {k}: {v}\n")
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
