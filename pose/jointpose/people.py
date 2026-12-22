"""Who is in the video, and following one person.

The pose model analyses one person per image. When several people appear, the
analysis can be pointed at one of them with a box (``person_box`` = x, y, width,
height in pixels of the first analysed frame). ``PersonFollower`` crops around
that box, enlarges small people before detection (which also helps with
low-resolution phone videos), maps the joints back to full-frame coordinates and
moves the box with the person from frame to frame.

``detect_people`` finds people with OpenCV's built-in HOG detector. It needs no
download and is meant to help a person or an AI client pick a box, not to be
precise. ``preview`` renders a few frames with those boxes numbered, so an AI
client with vision can look at them and decide who is who.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .paths import cv2_path


def _clip_box(box, w, h):
    x, y, bw, bh = (float(v) for v in box)
    bw, bh = max(8.0, min(bw, w)), max(8.0, min(bh, h))
    x = min(max(0.0, x), w - bw)
    y = min(max(0.0, y), h - bh)
    return [x, y, bw, bh]


class PersonFollower:
    """Wrap a detector so it only looks at one person, following them through the video."""

    def __init__(self, detector, box: Sequence[float], margin: float = 0.35, min_height: int = 384,
                 smoothing: float = 0.6):
        self.det = detector
        self.box = [float(v) for v in box]
        self.margin = margin
        self.min_height = min_height
        self.smoothing = smoothing
        self.lost = 0

    def _crop_rect(self, w, h):
        x, y, bw, bh = self.box
        mx, my = bw * self.margin, bh * self.margin
        x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
        x1, y1 = int(min(w, x + bw + mx)), int(min(h, y + bh + my))
        return x0, y0, x1, y1

    def __call__(self, frame):
        import cv2
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self._crop_rect(w, h)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        scale = max(1.0, self.min_height / crop.shape[0])
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pose = self.det(crop)
        if pose is None:
            self.lost += 1
            return None
        self.lost = 0
        out = {k: np.asarray(v, dtype=float) / scale + np.array([x0, y0], dtype=float) for k, v in pose.items()}
        pts = np.array(list(out.values()))
        cx, cy = float(np.nanmean(pts[:, 0])), float(np.nanmean(pts[:, 1]))
        bx, by, bw, bh = self.box
        ocx, ocy = bx + bw / 2, by + bh / 2
        a = self.smoothing
        ncx, ncy = a * ocx + (1 - a) * cx, a * ocy + (1 - a) * cy
        self.box = _clip_box([ncx - bw / 2, ncy - bh / 2, bw, bh], w, h)
        return out


def detect_people(frame, min_height_px: int = 40) -> list[dict]:
    """Boxes of people in a frame (OpenCV HOG). Returns [{"box": [x, y, w, h], "score": s}], biggest first."""
    import cv2
    if not hasattr(cv2, "HOGDescriptor"):            # removed in OpenCV 5; pyproject pins < 5
        return []
    h, w = frame.shape[:2]
    scale = 2.0 if h < 1200 else 1.0                  # HOG needs people taller than ~128 px
    img = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame
    if img.shape[0] < 136 or img.shape[1] < 72:       # smaller than the 64x128 window: OpenCV can crash
        return []
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
    boxes, scores = [], []
    for (x, y, bw, bh), s in zip(rects, np.ravel(weights) if len(rects) else []):
        if bh / scale < min_height_px:
            continue
        boxes.append([int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)])
        scores.append(float(s))
    if boxes:
        keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.4)
        keep = sorted((int(i) for i in np.ravel(keep)), key=lambda i: -boxes[i][2] * boxes[i][3])
        return [{"box": boxes[i], "score": round(scores[i], 3)} for i in keep]
    return []


def read_frames(path, frames: Sequence[int]) -> dict:
    """Read the given frame numbers from a video. Returns {frame: image}."""
    import cv2
    want = sorted(set(int(f) for f in frames))
    out = {}
    cap = cv2.VideoCapture(cv2_path(path))
    try:
        i = 0
        while want and i <= want[-1]:
            ok, img = cap.read()
            if not ok:
                break
            if i in want:
                out[i] = img
            i += 1
    finally:
        cap.release()
    return out


def frame_count(path) -> int:
    import cv2
    cap = cv2.VideoCapture(cv2_path(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def preview(path, frames: Optional[Sequence[int]] = None, count: int = 4, show_people: bool = True,
            max_height: int = 720) -> list[dict]:
    """Frames as JPEG with a pixel grid and numbered people boxes, for a person or an AI client to look at.

    Returns [{"frame": n, "jpeg": bytes, "people": [{"id": k, "box": [...], "score": s}], "scale": f}].
    Boxes are in the video's own pixels; ``scale`` is the factor applied to the picture.
    """
    import cv2
    n = frame_count(path)
    if frames is None:
        frames = [int(round(k * (n - 1) / max(1, count - 1))) for k in range(count)] if n else [0]
    imgs = read_frames(path, frames)
    out = []
    for f in sorted(imgs):
        img = imgs[f].copy()
        h, w = img.shape[:2]
        people = [dict(id=k + 1, **p) for k, p in enumerate(detect_people(img))] if show_people else []
        s = min(1.0, max_height / h) if h > max_height else max(1.0, min(2.0, max_height / h))
        if s != 1.0:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        step = 100
        for gx in range(0, w, step):
            cv2.line(img, (int(gx * s), 0), (int(gx * s), img.shape[0]), (200, 200, 200), 1)
            cv2.putText(img, str(gx), (int(gx * s) + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        for gy in range(0, h, step):
            cv2.line(img, (0, int(gy * s)), (img.shape[1], int(gy * s)), (200, 200, 200), 1)
            cv2.putText(img, str(gy), (2, int(gy * s) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        for p in people:
            x, y, bw, bh = p["box"]
            cv2.rectangle(img, (int(x * s), int(y * s)), (int((x + bw) * s), int((y + bh) * s)), (0, 220, 255), 2)
            cv2.putText(img, str(p["id"]), (int(x * s) + 3, int(y * s) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 220, 255), 2)
        cv2.putText(img, f"frame {f}", (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        out.append({"frame": f, "jpeg": buf.tobytes(), "people": people, "scale": round(s, 3)})
    return out
