"""Scripted 'pose' data so tests need neither a real person nor MediaPipe."""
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
    return {
        "shoulder_l": p(190, 100), "shoulder_r": p(210, 100),
        "hip_l": l[0], "knee_l": l[1], "ankle_l": l[2],
        "hip_r": r[0], "knee_r": r[1], "ankle_r": r[2],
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
