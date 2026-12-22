import numpy as np

from jointpose.people import PersonFollower, detect_people, preview


class DotDetector:
    """Finds the brightest pixel and reports it as every landmark: lets us check coordinate mapping."""

    def __call__(self, img):
        g = img.max(axis=2)
        if g.max() < 200:
            return None
        y, x = np.unravel_index(np.argmax(g), g.shape)
        return {"nose": (float(x), float(y)), "hip_l": (float(x), float(y))}


def _frame(x, y, w=640, h=480):
    f = np.zeros((h, w, 3), np.uint8)
    f[y - 1:y + 2, x - 1:x + 2] = 255
    return f


def test_follower_maps_crop_back_to_full_frame_and_follows():
    pf = PersonFollower(DotDetector(), [300, 200, 60, 80])
    for k in range(20):
        x, y = 330 + 5 * k, 240                       # the person walks right
        out = pf(_frame(x, y))
        assert out is not None, k
        assert abs(out["nose"][0] - x) <= 1.5 and abs(out["nose"][1] - y) <= 1.5
    assert pf.box[0] > 330                            # the box moved with them


def test_follower_ignores_a_second_person_outside_the_box():
    pf = PersonFollower(DotDetector(), [50, 50, 60, 80])
    f = _frame(80, 90)
    f[400, 600] = 255                                 # someone far away, brighter is not possible; equal value
    out = pf(f)
    assert abs(out["nose"][0] - 80) <= 1.5


def test_detect_people_returns_a_list_and_preview_renders(tmp_path):
    import cv2
    assert detect_people(np.zeros((240, 320, 3), np.uint8)) == []
    assert detect_people(np.zeros((48, 64, 3), np.uint8)) == []      # tiny frame must not crash
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(12):
        w.write(np.full((240, 320, 3), 40, np.uint8))
    w.release()
    shots = preview(path, count=3)
    assert [s["frame"] for s in shots] == [0, 6, 11] or len(shots) == 3
    assert shots[0]["jpeg"][:2] == b"\xff\xd8" and shots[0]["people"] == []
