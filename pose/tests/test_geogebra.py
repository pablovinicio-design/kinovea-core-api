import math
import re

import numpy as np

from jointpose.body import joint_angle_arrays
from jointpose.core import analyze_frames
from jointpose.geogebra import ggb_frame, ggb_series, physics_csv, points_csv
from fakes import pose


def _an(n=20, missing=()):
    return analyze_frames([None if i in missing else pose(i) for i in range(n)], 30, 640, 480)


def _eval(cmd):
    """Evaluate the GeoGebra subset used: points and Angle(P,O,Q) measured counter-clockwise."""
    env, angles = {}, {}
    for c in re.findall(r'"([^"]+)"', cmd):
        name, expr = c.split("=", 1)
        m = re.fullmatch(r"\(([-\d.]+),([-\d.]+)\)", expr)
        if m:
            env[name] = (float(m[1]), float(m[2]))
            continue
        m = re.fullmatch(r"Angle\((\w+),(\w+),(\w+)\)", expr)
        if m:
            p, o, q = env[m[1]], env[m[2]], env[m[3]]
            a1 = math.atan2(p[1] - o[1], p[0] - o[0])
            a2 = math.atan2(q[1] - o[1], q[0] - o[0])
            angles[name] = math.degrees(a2 - a1) % 360
    return env, angles


def test_ggb_frame_reproduces_every_joint_angle():
    an = _an()
    names = {"knee_A": "angRodillaA", "knee_B": "angRodillaB", "elbow_A": "angCodoA", "elbow_B": "angCodoB",
             "hip_A": "angCaderaA", "shoulder_B": "angHombroB", "ankle_A": "angTobilloA"}
    for f in (0, 4, 9, 15):
        cmd, note = ggb_frame(an, f)
        assert cmd.startswith("Execute[{") and f"frame {f}" in note
        _, ang = _eval(cmd)
        for k, g in names.items():
            assert abs(ang[g] - an.body.angles[k][f]) < 0.05, (f, k)
            assert ang[g] <= 180.0001
        assert abs(ang["angRodillaA"] - an.knee_a_raw[f]) < 0.05   # same as the legacy knee output


def test_ggb_frame_y_axis_points_up_and_scale_applies():
    an = _an()
    env, _ = _eval(ggb_frame(an, 0)[0])
    assert env["Cabeza"][1] > env["HombroCentro"][1] > env["CaderaA"][1] > env["TobilloA"][1]
    assert "CMcuerpo" in env and "MunecaA" in env and "PuntaB" in env
    env2, _ = _eval(ggb_frame(an, 0, meters_per_pixel=0.01)[0])
    assert abs(env2["CaderaA"][0] - env["CaderaA"][0] * 0.01) < 1e-3


def test_ggb_frame_with_missing_person_lists_missing_points():
    cmd, note = ggb_frame(_an(missing=set(range(3, 9))), 5)    # gaps longer than 3 frames stay empty
    assert "missing" in note and "Rodilla" not in cmd


def test_series_and_csvs():
    an = _an()
    s = ggb_series(an)
    for g in ("angRodillaA_t=", "angCodoB_t=", "angCuello_t=", "angTobilloA_t="):
        assert g in s
    header = points_csv(an).splitlines()[0]
    assert header.startswith("frame,t_s,head_x,head_y") and "wrist_A_x" in header and "body_com_y" in header
    text = physics_csv(an)
    assert text.startswith("# body_mass_kg: 32.0")
    assert sum(1 for l in text.splitlines() if not l.startswith("#")) == 21


def test_joint_angle_arrays_known_values():
    o = np.zeros((3, 2))
    a = np.array([[1, 0], [1, 0], [0, 0]], float)
    b = np.array([[0, 1], [-1, 0], [1, 1]], float)
    r = joint_angle_arrays(a, o, b)
    assert abs(r[0] - 90) < 1e-9 and abs(r[1] - 180) < 1e-9 and math.isnan(r[2])
