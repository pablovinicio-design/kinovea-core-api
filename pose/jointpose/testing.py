"""Scripted pose data and a fake detector, so tests (here and in the API and MCP packages) need neither a person nor MediaPipe."""
import numpy as np


def pose(i, flip=False):
    """Two legs that swing in opposition but never cross (so identity is unambiguous).

    ``flip`` swaps the left/right labels, as a real detector does when legs cross.
    """
    p = lambda x, y: np.array([float(x), float(y)])
    sw = np.sin(i / 3)
    leg1 = (p(200, 200), p(160 + 15 * sw, 300), p(160 + 25 * sw, 400))
    leg2 = (p(200, 200), p(240 - 15 * sw, 300), p(240 - 25 * sw, 400))
    l, r = (leg2, leg1) if flip else (leg1, leg2)
    arm1 = (p(190, 100), p(170 - 10 * sw, 150), p(185 - 20 * sw, 190), p(188 - 22 * sw, 200))
    arm2 = (p(210, 100), p(230 + 10 * sw, 150), p(215 + 20 * sw, 190), p(212 + 22 * sw, 200))
    la, ra = (arm2, arm1) if flip else (arm1, arm2)
    return {
        "nose": p(215, 60), "ear_l": p(195, 55), "ear_r": p(205, 55),
        "shoulder_l": la[0], "elbow_l": la[1], "wrist_l": la[2], "index_l": la[3],
        "shoulder_r": ra[0], "elbow_r": ra[1], "wrist_r": ra[2], "index_r": ra[3],
        "hip_l": l[0], "knee_l": l[1], "ankle_l": l[2], "heel_l": l[2] + p(-8, 5), "foot_index_l": l[2] + p(20, 8),
        "hip_r": r[0], "knee_r": r[1], "ankle_r": r[2], "heel_r": r[2] + p(-8, 5), "foot_index_r": r[2] + p(20, 8),
    }


class FakeDetector:
    """Returns the scripted pose for each successive frame; ``missing`` frames return None."""

    def __init__(self, missing=(), flip_from=None):
        self.i = -1
        self.missing = set(missing)
        self.flip_from = flip_from

    def __call__(self, frame):
        self.i += 1
        if self.i in self.missing:
            return None
        return pose(self.i, flip=self.flip_from is not None and self.i >= self.flip_from)
