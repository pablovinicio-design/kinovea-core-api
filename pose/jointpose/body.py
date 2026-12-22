"""Whole-body model: every landmark, every joint angle, every segment.

Points
------
MediaPipe Pose gives 33 landmarks. We keep the ones a school analysis needs:
nose, ears, shoulders, elbows, wrists, index fingers, hips, knees, ankles, heels
and toes (foot_index). Left/right labels flip when limbs cross, so each limb
group (arms, legs) is followed by continuity and named A and B, like the legs
in ``core``. Arm A is not necessarily on the same side as leg A.

Derived points: ``head`` (midpoint of the ears, or the nose), ``shoulder_mid``,
``hip_mid`` and ``body_com`` (whole-body centre of mass from the segment table).

Segments (Winter, Biomechanics and Motor Control of Human Movement, adult values;
approximate for children):

==========  ===============================  ===========  ==================
segment     from -> to                       mass/body    centre of mass at
==========  ===============================  ===========  ==================
head        shoulder_mid -> head             0.081        the head point
trunk       shoulder_mid -> hip_mid          0.497        0.50
upperarm    shoulder -> elbow                0.028        0.436
forearm     elbow -> wrist                   0.016        0.430
hand        wrist -> index                   0.006        0.506
thigh       hip -> knee                      0.100        0.433
shank       knee -> ankle                    0.0465       0.433
foot        ankle -> foot_index              0.0145       0.50
==========  ===============================  ===========  ==================

The fractions add up to 1.0 for the whole body.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

SIDED = ("shoulder", "elbow", "wrist", "index", "hip", "knee", "ankle", "heel", "foot_index")
CENTRAL = ("nose", "ear_l", "ear_r")
ARM = ("shoulder", "elbow", "wrist", "index")
LEG = ("hip", "knee", "ankle", "heel", "foot_index")

# name: (proximal, distal, mass fraction, com fraction from proximal)
SEGMENTS = {
    "head": ("shoulder_mid", "head", 0.081, 1.0),
    "trunk": ("shoulder_mid", "hip_mid", 0.497, 0.50),
}
for _s in ("A", "B"):
    SEGMENTS.update({
        f"upperarm_{_s}": (f"shoulder_{_s}", f"elbow_{_s}", 0.028, 0.436),
        f"forearm_{_s}": (f"elbow_{_s}", f"wrist_{_s}", 0.016, 0.430),
        f"hand_{_s}": (f"wrist_{_s}", f"index_{_s}", 0.006, 0.506),
        f"thigh_{_s}": (f"hip_{_s}", f"knee_{_s}", 0.100, 0.433),
        f"shank_{_s}": (f"knee_{_s}", f"ankle_{_s}", 0.0465, 0.433),
        f"foot_{_s}": (f"ankle_{_s}", f"foot_index_{_s}", 0.0145, 0.50),
    })

# name: (point, apex, point). Interior angle at the apex, 180 = straight.
ANGLES = {"neck": ("hip_mid", "shoulder_mid", "head")}
for _s in ("A", "B"):
    ANGLES.update({
        f"elbow_{_s}": (f"shoulder_{_s}", f"elbow_{_s}", f"wrist_{_s}"),
        f"shoulder_{_s}": (f"hip_mid", f"shoulder_{_s}", f"elbow_{_s}"),
        f"wrist_{_s}": (f"elbow_{_s}", f"wrist_{_s}", f"index_{_s}"),
        f"hip_{_s}": (f"shoulder_mid", f"hip_{_s}", f"knee_{_s}"),
        f"knee_{_s}": (f"hip_{_s}", f"knee_{_s}", f"ankle_{_s}"),
        f"ankle_{_s}": (f"knee_{_s}", f"ankle_{_s}", f"foot_index_{_s}"),
    })

G = 9.81
DEFAULT_BODY_MASS_KG = 32.0
DEFAULT_HEIGHT_M = 1.38
SHANK_LENGTH_FRACTION = 0.246


@dataclass
class Body:
    fps: float
    width: int
    height: int
    n_frames: int
    points: dict                       # name -> (n, 2) pixels, image coordinates (y down), NaN if missing
    angles: dict = field(default_factory=dict)   # name -> (n,) degrees
    swaps: dict = field(default_factory=dict)    # group -> frames with exchanged labels
    raw_points: dict = field(default_factory=dict)  # detector output before smoothing
    smoothed: bool = False


def _get(p: dict, k: str):
    v = p.get(k) if p is not None else None
    return None if v is None else np.asarray(v, dtype=float)


def _decide_swaps(poses, keys) -> tuple[list[bool], int]:
    """Per frame, whether the detector's left/right labels must be exchanged for this group."""
    flags, prev, count = [False] * len(poses), None, 0
    for i, p in enumerate(poses):
        if p is None:
            continue
        L = [_get(p, f"{k}_l") for k in keys]
        R = [_get(p, f"{k}_r") for k in keys]
        usable = [j for j in range(len(keys)) if L[j] is not None and R[j] is not None]
        if not usable:
            continue
        if prev is not None:
            pa, pb = prev
            def cost(a, b):
                return sum(float(np.linalg.norm(a[j] - pa[j])) + float(np.linalg.norm(b[j] - pb[j]))
                           for j in usable if pa[j] is not None and pb[j] is not None)
            if cost(R, L) < cost(L, R):
                flags[i] = True
                count += 1
        a, b = (R, L) if flags[i] else (L, R)
        if prev is None:
            prev = (a, b)
        else:
            prev = ([a[j] if a[j] is not None else prev[0][j] for j in range(len(keys))],
                    [b[j] if b[j] is not None else prev[1][j] for j in range(len(keys))])
    return flags, count


def joint_angle_arrays(a: np.ndarray, o: np.ndarray, b: np.ndarray) -> np.ndarray:
    v1, v2 = a - o, b - o
    n = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(np.einsum("ij,ij->i", v1, v2) / n, -1.0, 1.0)
        out = np.degrees(np.arccos(cos))
    out[~(n > 0)] = np.nan
    return out


def smooth_points(xy: np.ndarray, window: int = 7) -> np.ndarray:
    """Clean a point trajectory: fill gaps of up to 3 frames, remove one-frame spikes
    (median of 3), then Savitzky-Golay inside continuous runs. Gaps longer than 3 stay empty."""
    from scipy.signal import medfilt
    from .core import fill_gaps, smooth_segments
    out = np.full_like(xy, np.nan)
    for c in (0, 1):
        x = fill_gaps(xy[:, c].astype(float), max_gap=3)
        ok = ~np.isnan(x)
        y = x.copy()
        if ok.sum() >= 3:
            y[ok] = medfilt(x[ok], 3)
        out[:, c] = smooth_segments(y, window=window, order=2)
    return out


def build_body(poses: Sequence[Optional[dict]], fps: float, width: int, height: int,
               leg_flags: Optional[list] = None, smooth: bool = True) -> Body:
    """Build the whole-body model. ``leg_flags`` lets callers reuse the leg identity from ``core``.

    With ``smooth`` (default) every point trajectory is cleaned with ``smooth_points`` before
    angles and physics are computed; the detector's raw points are kept in ``body.raw_points``.
    """
    n = len(poses)
    arm_flags, arm_swaps = _decide_swaps(poses, ("elbow", "wrist"))
    if leg_flags is None:
        leg_flags, leg_swaps = _decide_swaps(poses, ("knee", "ankle"))
    else:
        leg_swaps = int(sum(leg_flags))
    pts = {}
    for k in SIDED:
        flags = arm_flags if k in ARM else leg_flags
        A, B = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
        for i, p in enumerate(poses):
            l, r = _get(p, f"{k}_l"), _get(p, f"{k}_r")
            if flags[i]:
                l, r = r, l
            if l is not None:
                A[i] = l
            if r is not None:
                B[i] = r
        pts[f"{k}_A"], pts[f"{k}_B"] = A, B
    for k in CENTRAL:
        arr = np.full((n, 2), np.nan)
        for i, p in enumerate(poses):
            v = _get(p, k)
            if v is not None:
                arr[i] = v
        pts[k] = arr
    with np.errstate(invalid="ignore"):
        ears = (pts["ear_l"] + pts["ear_r"]) / 2.0
    head = np.where(np.isnan(ears), pts["nose"], ears)
    pts["head"] = head
    raw = {k: v.copy() for k, v in pts.items()}
    if smooth and len(poses) >= 7:
        pts = {k: smooth_points(v) for k, v in pts.items()}
    pts["shoulder_mid"] = (pts["shoulder_A"] + pts["shoulder_B"]) / 2.0
    pts["hip_mid"] = (pts["hip_A"] + pts["hip_B"]) / 2.0

    body = Body(float(fps), int(width), int(height), n, pts, swaps={"arms": arm_swaps, "legs": leg_swaps})
    for name, (a, o, b) in ANGLES.items():
        body.angles[name] = joint_angle_arrays(pts[a], pts[o], pts[b])
    body.points["body_com"] = body_com(body)
    body.raw_points = raw
    body.smoothed = bool(smooth and len(poses) >= 7)
    return body


def segment_com(body: Body, seg: str) -> np.ndarray:
    p, d, _, f = SEGMENTS[seg]
    return body.points[p] + f * (body.points[d] - body.points[p])


def body_com(body: Body) -> np.ndarray:
    """Whole-body centre of mass. NaN in frames where any segment is missing."""
    total = np.zeros((body.n_frames, 2))
    for seg, (_, _, m, _) in SEGMENTS.items():
        total = total + m * segment_com(body, seg)
    return total


def estimate_scale(body: Body, height_m: float = DEFAULT_HEIGHT_M) -> Optional[float]:
    """Metres per pixel from the median shank length, assuming shank = 0.246 x height."""
    lens = []
    for s in ("A", "B"):
        d = np.linalg.norm(body.points[f"ankle_{s}"] - body.points[f"knee_{s}"], axis=1)
        lens.append(d[~np.isnan(d)])
    allv = np.concatenate(lens)
    if allv.size == 0 or float(np.median(allv)) <= 0:
        return None
    return SHANK_LENGTH_FRACTION * height_m / float(np.median(allv))


def _central_speed(xy: np.ndarray, fps: float, mpp: float) -> np.ndarray:
    s = np.full(len(xy), np.nan)
    if len(xy) >= 3:
        s[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) * mpp * fps / 2.0
    return s


def _r(v, nd):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


def physics(body: Body, body_mass_kg: float = DEFAULT_BODY_MASS_KG, height_m: float = DEFAULT_HEIGHT_M,
            meters_per_pixel: Optional[float] = None) -> tuple[dict, dict]:
    """Per-segment and whole-body physics. Returns ({name: {column: array}}, parameters used).

    For every segment: angle from the vertical (deg), weight split along the segment and across
    it (N), gravity torque about its proximal joint and the moment arm (m), speed of its centre of
    mass (m/s), height of its centre of mass (m), work done by gravity since the previous frame (J).
    For the whole body: centre of mass speed (m/s), height (m), vertical velocity (m/s) and work
    of gravity (J). Every joint angle also gets its angular velocity (deg/s).
    """
    mpp = meters_per_pixel or estimate_scale(body, height_m)
    params = {"body_mass_kg": body_mass_kg, "height_m": height_m, "meters_per_pixel": mpp,
              "scale_source": "given" if meters_per_pixel else "estimated from shank length = 0.246 x height",
              "g": G, "segment_table": "Winter (adult values, approximate for children)",
              "points": "smoothed (gap fill <= 3 frames, median of 3, Savitzky-Golay 7)" if body.smoothed else "raw",
              "note": "Reference values, not measured. 2D, fixed side-view camera assumed. Not validated against Kinovea."}
    m_to = mpp if mpp else float("nan")
    # Heights are measured from the ground, taken as the lowest foot point seen in the clip.
    feet = np.concatenate([body.points[f"{k}_{s}"][:, 1] for s in ("A", "B") for k in ("ankle", "heel", "foot_index")])
    feet = feet[~np.isnan(feet)]
    ground_y = float(feet.max()) if feet.size else float(body.height)
    params["height_reference"] = "lowest foot point in the clip (ground)"
    out = {}
    for seg, (p, d, frac, f) in SEGMENTS.items():
        P, D = body.points[p], body.points[d]
        v = D - P
        phi = np.degrees(np.arctan2(np.abs(v[:, 0]), v[:, 1]))         # 0 = distal end straight below
        theta = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))              # signed, 0 = pointing up
        m = frac * body_mass_kg
        W = m * G
        com = segment_com(body, seg)
        arm = np.abs(com[:, 0] - P[:, 0]) * m_to                       # horizontal distance to the pivot
        h = (ground_y - com[:, 1]) * m_to
        work = np.full(body.n_frames, np.nan)
        work[1:] = -m * G * (h[1:] - h[:-1])
        out[seg] = {
            "from_vertical_deg": phi, "direction_deg": theta,
            "weight_N": np.full(body.n_frames, W),
            "weight_along_N": W * np.cos(np.radians(phi)), "weight_perp_N": W * np.sin(np.radians(phi)),
            "moment_arm_m": arm, "torque_Nm": W * arm,
            "com_speed_m_s": _central_speed(com, body.fps, m_to), "com_height_m": h, "gravity_work_J": work,
        }
    com = body.points["body_com"]
    h = (ground_y - com[:, 1]) * m_to
    vz = np.full(body.n_frames, np.nan)
    if body.n_frames >= 3:
        vz[1:-1] = (h[2:] - h[:-2]) * body.fps / 2.0
    work = np.full(body.n_frames, np.nan)
    work[1:] = -body_mass_kg * G * (h[1:] - h[:-1])
    out["body"] = {"com_speed_m_s": _central_speed(com, body.fps, m_to), "com_height_m": h,
                   "com_vertical_velocity_m_s": vz, "gravity_work_J": work}
    for name, ang in body.angles.items():
        w = np.full(body.n_frames, np.nan)
        if body.n_frames >= 3:
            w[1:-1] = (ang[2:] - ang[:-2]) * body.fps / 2.0
        out.setdefault("angles", {})[f"{name}_deg"] = ang
        out["angles"][f"{name}_angvel_deg_s"] = w
    return out, params


def physics_rows(body: Body, **kw) -> tuple[list[dict], dict]:
    data, params = physics(body, **kw)
    rows = []
    for i in range(body.n_frames):
        r = {"frame": i, "t_s": round(i / body.fps, 4)}
        for group, cols in data.items():
            for col, arr in cols.items():
                key = col if group == "angles" else f"{group}_{col}"
                nd = 1 if col.endswith("deg") or col.endswith("deg_s") else 4
                r[key] = _r(arr[i], nd)
        rows.append(r)
    return rows, params


def work_between(body: Body, segment: str, frame1: int, frame2: int, **kw) -> dict:
    """Work of gravity on a segment ('body' for the whole body) between two frames: W = -m g (h2 - h1)."""
    data, params = physics(body, **kw)
    if segment != "body" and segment not in SEGMENTS:
        raise ValueError(f"segment must be 'body' or one of {sorted(SEGMENTS)}")
    h = data[segment]["com_height_m"]
    h1, h2 = float(h[frame1]), float(h[frame2])
    if math.isnan(h1) or math.isnan(h2):
        raise ValueError("the segment is not detected in one of the frames")
    m = params["body_mass_kg"] * (1.0 if segment == "body" else SEGMENTS[segment][2])
    return {"segment": segment, "frame1": frame1, "frame2": frame2, "mass_kg": round(m, 3),
            "delta_h_m": round(h2 - h1, 4), "work_J": round(-m * G * (h2 - h1), 4),
            "formula": "W = F d cos(theta) = -m g (h2 - h1)", **params}
