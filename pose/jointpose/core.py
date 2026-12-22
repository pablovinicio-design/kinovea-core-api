"""Core pipeline: detect landmarks, follow each leg, compute and export angles.

Design notes
------------
* One person per video is assumed. MediaPipe returns the most confident one.
* The detector labels legs "left" and "right", but those labels flip when the
  legs cross. Legs are therefore tracked by continuity and called A and B.
  A and B are NOT identified as left or right.
* Angles are in image space (2D). They are only meaningful when the camera is
  fixed and looks at the runner from the side.
* Nothing here is validated against Kinovea. Use ``compare_with_reference`` with
  measurements made by hand in Kinovea to quantify the difference.
"""
from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .paths import cv2_path

# A detector takes a BGR frame (H x W x 3 uint8) and returns None when nobody
# is found, or a dict of 2D pixel points with these keys.
LANDMARKS = (
    "shoulder_l", "shoulder_r", "hip_l", "hip_r",
    "knee_l", "knee_r", "ankle_l", "ankle_r",
)
Detector = Callable[[np.ndarray], Optional[dict]]


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------
def joint_angle(a, b, c) -> float:
    """Interior angle at ``b`` in degrees (180 = straight). NaN if degenerate."""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    v1, v2 = a - b, c - b
    n = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if n == 0.0:
        return float("nan")
    cos = max(-1.0, min(1.0, float(v1 @ v2) / n))
    return math.degrees(math.acos(cos))


def fill_gaps(x: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """Linearly fill runs of NaN no longer than ``max_gap`` that have data on both sides."""
    x = np.asarray(x, dtype=float).copy()
    n = len(x)
    i = 0
    while i < n:
        if np.isnan(x[i]):
            j = i
            while j < n and np.isnan(x[j]):
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                x[i:j] = np.interp(range(i, j), [i - 1, j], [x[i - 1], x[j]])
            i = j
        else:
            i += 1
    return x


def smooth_segments(x: np.ndarray, window: int = 7, order: int = 2) -> np.ndarray:
    """Savitzky-Golay filter applied only inside continuous runs of valid data.

    Runs shorter than ``window`` are returned unchanged (never invented).
    """
    from scipy.signal import savgol_filter

    x = np.asarray(x, dtype=float)
    y = x.copy()
    ok = ~np.isnan(x)
    n = len(x)
    i = 0
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            if j - i >= window:
                y[i:j] = savgol_filter(x[i:j], window, order)
            i = j
        else:
            i += 1
    return y


def _trunk_angle(p: dict) -> float:
    """Angle of the mid-shoulder to mid-hip line from the vertical, unsigned."""
    s = (p["shoulder_l"] + p["shoulder_r"]) / 2.0
    h = (p["hip_l"] + p["hip_r"]) / 2.0
    d = s - h
    return math.degrees(math.atan2(abs(d[0]), -d[1]))


def reject_trunk_outliers(poses: Sequence[Optional[dict]], max_dev: float = 30.0, half: int = 3) -> list:
    """Frames whose trunk angle is far from the median of their neighbours.

    The detector sometimes returns an upside-down or collapsed skeleton for a single frame
    (trunk near 150-180 degrees while the neighbours are near 15). Those frames are not
    trustworthy for any joint, so callers drop them.
    """
    n = len(poses)
    trunk = np.array([np.nan if p is None else _trunk_angle(p) for p in poses], dtype=float)
    out = []
    for i in range(n):
        if np.isnan(trunk[i]):
            continue
        nb = np.concatenate([trunk[max(0, i - half):i], trunk[i + 1:min(n, i + half + 1)]])
        nb = nb[~np.isnan(nb)]
        if len(nb) >= 3 and abs(trunk[i] - float(np.median(nb))) > max_dev:
            out.append(i)
    return out


# --------------------------------------------------------------------------
# Leg tracking
# --------------------------------------------------------------------------
def assign_legs(poses: Sequence[Optional[dict]]):
    """Give each frame's two legs a stable identity (A, B) by continuity.

    Returns ``(A, B, swaps)`` where A and B are lists of ``(hip, knee, ankle)``
    tuples (or None where nothing was detected) and ``swaps`` counts the frames
    in which the detector's left/right labels disagreed with the tracked legs
    and had to be exchanged.
    """
    A: list = [None] * len(poses)
    B: list = [None] * len(poses)
    prev = None
    swaps = 0
    d = lambda p, q: float(np.linalg.norm(p - q))
    for i, p in enumerate(poses):
        if p is None:
            continue
        left = (p["hip_l"], p["knee_l"], p["ankle_l"])
        right = (p["hip_r"], p["knee_r"], p["ankle_r"])
        if prev is None:
            a, b = left, right
        else:
            keep = d(left[1], prev[0][1]) + d(left[2], prev[0][2]) + d(right[1], prev[1][1]) + d(right[2], prev[1][2])
            swap = d(right[1], prev[0][1]) + d(right[2], prev[0][2]) + d(left[1], prev[1][1]) + d(left[2], prev[1][2])
            if swap < keep:
                a, b = right, left
                swaps += 1
            else:
                a, b = left, right
        A[i], B[i] = a, b
        prev = (a, b)
    return A, B, swaps


# --------------------------------------------------------------------------
# Analysis container
# --------------------------------------------------------------------------
@dataclass
class Analysis:
    video: str
    fps: float
    width: int
    height: int
    n_frames: int
    detected: np.ndarray                 # bool per frame
    knee_a_raw: np.ndarray
    knee_a: np.ndarray                   # smoothed
    knee_b_raw: np.ndarray
    knee_b: np.ndarray
    trunk: np.ndarray                    # raw, unsigned degrees from vertical
    points: dict                         # name -> (n, 2) array of pixel coords, NaN where missing
    swaps: int
    warnings: list = field(default_factory=list)
    body: object = None                  # jointpose.body.Body, all landmarks and segments
    rejected_frames: list = field(default_factory=list)

    @property
    def detection_rate(self) -> float:
        return float(self.detected.mean()) if self.n_frames else 0.0

    def summary(self) -> dict:
        def rng(x):
            return [None, None] if np.all(np.isnan(x)) else [round(float(np.nanmin(x)), 1), round(float(np.nanmax(x)), 1)]
        return {
            "video": Path(self.video).name,
            "frames": self.n_frames,
            "fps": round(self.fps, 3),
            "size": [self.width, self.height],
            "detected_frames": int(self.detected.sum()),
            "detection_rate": round(self.detection_rate, 3),
            "frames_with_swapped_leg_labels": self.swaps,
            "knee_A_range_deg": rng(self.knee_a),
            "knee_B_range_deg": rng(self.knee_b),
            "trunk_range_deg": rng(self.trunk),
            "rejected_outlier_frames": list(self.rejected_frames),
            "warnings": list(self.warnings),
            "validated_against_kinovea": False,
        }


def analyze_frames(poses: Sequence[Optional[dict]], fps: float, width: int, height: int,
                   video: str = "", smooth_window: int = 7, max_gap: int = 3) -> Analysis:
    """Turn a list of per-frame detections into angles. Pure function, no video needed."""
    poses = list(poses)
    n = len(poses)
    rejected = reject_trunk_outliers(poses)
    for i in rejected:
        poses[i] = None
    A, B, swaps = assign_legs(poses)

    def knee(T):
        return np.array([np.nan if t is None else joint_angle(*t) for t in T], dtype=float)

    raw_a, raw_b = knee(A), knee(B)
    ka = smooth_segments(fill_gaps(raw_a, max_gap), smooth_window)
    kb = smooth_segments(fill_gaps(raw_b, max_gap), smooth_window)
    trunk = np.array([np.nan if p is None else _trunk_angle(p) for p in poses], dtype=float)

    pts = {}
    for name, seq in (("hip_A", [None if t is None else t[0] for t in A]),
                      ("knee_A", [None if t is None else t[1] for t in A]),
                      ("ankle_A", [None if t is None else t[2] for t in A]),
                      ("hip_B", [None if t is None else t[0] for t in B]),
                      ("knee_B", [None if t is None else t[1] for t in B]),
                      ("ankle_B", [None if t is None else t[2] for t in B])):
        arr = np.full((n, 2), np.nan)
        for i, v in enumerate(seq):
            if v is not None:
                arr[i] = v
        pts[name] = arr

    sh = np.full((n, 2), np.nan)
    for i, p in enumerate(poses):
        if p is not None:
            sh[i] = (np.asarray(p["shoulder_l"], float) + np.asarray(p["shoulder_r"], float)) / 2.0
    pts["shoulder_mid"] = sh

    detected = np.array([p is not None for p in poses], dtype=bool)
    an = Analysis(video, float(fps), int(width), int(height), n, detected,
                  raw_a, ka, raw_b, kb, trunk, pts, swaps)
    an.rejected_frames = rejected
    from .body import build_body
    an.body = build_body(poses, fps, width, height)
    if rejected:
        an.warnings.append(f"Dropped {len(rejected)} frame(s) with an implausible trunk angle (detector glitch): {rejected}")
    if n and an.detection_rate < 0.8:
        an.warnings.append(f"Person detected in only {an.detection_rate:.0%} of frames; angles have gaps.")
    if n == 0:
        an.warnings.append("No frames were read.")
    an.warnings.append("Angles are 2D in image space and valid only for a fixed side-view camera.")
    return an


# --------------------------------------------------------------------------
# Video + MediaPipe
# --------------------------------------------------------------------------
def mediapipe_detector(model_complexity: int = 1, min_detection_confidence: float = 0.3) -> Detector:
    """MediaPipe Pose (legacy solutions API, model bundled in the wheel, runs offline)."""
    import cv2
    import mediapipe as mp

    P = mp.solutions.pose
    L = P.PoseLandmark
    ids = {"nose": L.NOSE, "ear_l": L.LEFT_EAR, "ear_r": L.RIGHT_EAR}
    for name, mp_name in (("shoulder", "SHOULDER"), ("elbow", "ELBOW"), ("wrist", "WRIST"),
                          ("index", "INDEX"), ("hip", "HIP"), ("knee", "KNEE"), ("ankle", "ANKLE"),
                          ("heel", "HEEL"), ("foot_index", "FOOT_INDEX")):
        ids[f"{name}_l"] = getattr(L, f"LEFT_{mp_name}")
        ids[f"{name}_r"] = getattr(L, f"RIGHT_{mp_name}")
    pose = P.Pose(static_image_mode=True, model_complexity=model_complexity,
                  min_detection_confidence=min_detection_confidence)

    def detect(frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        r = pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not r.pose_landmarks:
            return None
        lm = r.pose_landmarks.landmark
        return {k: np.array([lm[i].x * w, lm[i].y * h]) for k, i in ids.items()}

    detect.close = pose.close  # type: ignore[attr-defined]
    return detect


def analyze_video(path: str | Path, detector: Optional[Detector] = None, max_frames: Optional[int] = None,
                  smooth_window: int = 7, person_box: Optional[Sequence[float]] = None) -> Analysis:
    """Read a video, detect the person in every frame and compute angles.

    ``person_box`` (x, y, width, height in pixels of the first frame) restricts the analysis to the
    person inside it and follows them; use it when several people appear (see ``jointpose.people``).
    """
    import cv2

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    own = detector is None
    det = detector or mediapipe_detector()
    cap = cv2.VideoCapture(cv2_path(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    reported_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps = reported_fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    poses = []
    run = det
    if person_box is not None:
        from .people import PersonFollower
        run = PersonFollower(det, person_box)
    try:
        while max_frames is None or len(poses) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            poses.append(run(frame))
    finally:
        cap.release()
        if own and hasattr(det, "close"):
            det.close()
    if fps <= 0:
        fps = 30.0
    an = analyze_frames(poses, fps, w, h, video=str(path), smooth_window=smooth_window)
    if reported_fps <= 0:
        an.warnings.append("Video reports no frame rate; 30 fps assumed.")
    if person_box is not None:
        an.warnings.append(f"Analysis restricted to the person in box {list(person_box)} (first frame), followed through the video.")
    return an


def write_overlay(video: str | Path, analysis: Analysis, out_path: str | Path) -> Path:
    """Write a copy of the video with the tracked legs and trunk drawn on it."""
    import cv2

    cap = cv2.VideoCapture(cv2_path(video))
    out = cv2.VideoWriter(cv2_path(out_path, for_writing=True), cv2.VideoWriter_fourcc(*"mp4v"), analysis.fps,
                          (analysis.width, analysis.height))
    colors = {"A": (60, 60, 255), "B": (255, 120, 40)}
    for i in range(analysis.n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        for leg, col in colors.items():
            pts = [analysis.points[f"{j}_{leg}"][i] for j in ("hip", "knee", "ankle")]
            if not any(np.isnan(p).any() for p in pts):
                ip = [tuple(int(round(v)) for v in p) for p in pts]
                cv2.line(frame, ip[0], ip[1], col, 3)
                cv2.line(frame, ip[1], ip[2], col, 3)
                for q in ip:
                    cv2.circle(frame, q, 4, (255, 255, 255), -1)
        out.write(frame)
    cap.release()
    out.release()
    return Path(out_path)


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def _f(v, nd=1):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


def to_csv(an: Analysis) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["frame", "t_s", "knee_A_raw", "knee_A", "knee_B_raw", "knee_B", "trunk_deg", "detected"])
    for i in range(an.n_frames):
        w.writerow([i, round(i / an.fps, 4), _f(an.knee_a_raw[i]), _f(an.knee_a[i]),
                    _f(an.knee_b_raw[i]), _f(an.knee_b[i]), _f(an.trunk[i]), int(an.detected[i])])
    return buf.getvalue()


def to_json(an: Analysis, include_frames: bool = True) -> str:
    doc = {"summary": an.summary()}
    if include_frames:
        doc["frames"] = [
            {"frame": i, "t_s": round(i / an.fps, 4), "knee_A": _f(an.knee_a[i]), "knee_B": _f(an.knee_b[i]),
             "knee_A_raw": _f(an.knee_a_raw[i]), "knee_B_raw": _f(an.knee_b_raw[i]),
             "trunk_deg": _f(an.trunk[i]), "detected": bool(an.detected[i])}
            for i in range(an.n_frames)
        ]
    return json.dumps(doc, indent=1, ensure_ascii=False)


def to_trc(an: Analysis, meters_per_pixel: float, units: str = "mm", flip_y: bool = True,
           smooth_window: int = 7) -> str:
    """Multi-marker TRC (2D, Z = 0). Same conventions as the C# exporter: Y inverted.

    Markers are Hip_A, Knee_A, Ankle_A, Hip_B, Knee_B, Ankle_B. Needs a scale:
    on a panning camera the coordinates are not real displacements.
    """
    if not meters_per_pixel or meters_per_pixel <= 0:
        raise ValueError("TRC needs a positive meters_per_pixel scale.")
    if units not in ("m", "mm"):
        raise ValueError("units must be 'm' or 'mm'.")
    k = meters_per_pixel * (1000.0 if units == "mm" else 1.0)
    names = ["hip_A", "knee_A", "ankle_A", "hip_B", "knee_B", "ankle_B"]
    marker_names = ["Hip_A", "Knee_A", "Ankle_A", "Hip_B", "Knee_B", "Ankle_B"]
    cols = {}
    for nme in names:
        xy = an.points[nme]
        cols[nme] = (smooth_segments(fill_gaps(xy[:, 0]), smooth_window),
                     smooth_segments(fill_gaps(xy[:, 1]), smooth_window))
    fps = f"{an.fps:.6g}"
    n = an.n_frames
    out = [
        f"PathFileType\t4\t(X/Y/Z)\t{Path(an.video).stem}.trc",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{fps}\t{fps}\t{n}\t{len(names)}\t{units}\t{fps}\t1\t{n}",
        "Frame#\tTime\t" + "\t\t\t".join(marker_names) + "\t\t",
        "\t\t" + "\t".join(f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(len(names))),
        "",
    ]
    for i in range(n):
        row = [str(i + 1), f"{i / an.fps:.6g}"]
        for nme in names:
            x, y = cols[nme][0][i], cols[nme][1][i]
            if math.isnan(x) or math.isnan(y):
                row += ["", "", ""]
            else:
                row += [f"{x * k:.6g}", f"{(-y if flip_y else y) * k:.6g}", "0"]
        out.append("\t".join(row))
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# Validation against hand measurements (for example made in Kinovea)
# --------------------------------------------------------------------------
def compare_with_reference(an: Analysis, reference: Iterable[dict]) -> dict:
    """Compare detector knee angles with angles measured by hand.

    ``reference`` items: ``{"frame": int, "knee_deg": float}``. Because legs A
    and B are not identified as left or right, each reference is compared with
    the closer of the two legs and the leg chosen is reported.
    """
    rows = []
    for r in reference:
        i = int(r["frame"])
        if not (0 <= i < an.n_frames):
            rows.append({"frame": i, "error": "frame out of range"})
            continue
        ref = float(r["knee_deg"])
        cand = {"A": an.knee_a_raw[i], "B": an.knee_b_raw[i]}
        cand = {k: v for k, v in cand.items() if not math.isnan(v)}
        if not cand:
            rows.append({"frame": i, "reference_deg": ref, "error": "no detection in this frame"})
            continue
        leg = min(cand, key=lambda k: abs(cand[k] - ref))
        rows.append({"frame": i, "reference_deg": ref, "detector_deg": round(float(cand[leg]), 1),
                     "leg": leg, "difference_deg": round(float(cand[leg] - ref), 1)})
    diffs = [abs(r["difference_deg"]) for r in rows if "difference_deg" in r]
    return {
        "n_compared": len(diffs),
        "mean_abs_diff_deg": round(float(np.mean(diffs)), 2) if diffs else None,
        "max_abs_diff_deg": round(float(np.max(diffs)), 1) if diffs else None,
        "rows": rows,
        "note": "Raw (unsmoothed) angles. Picking the closer leg per frame makes the error look smaller than it is.",
    }
