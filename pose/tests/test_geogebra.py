import math
import re

import numpy as np

from jointpose.core import analyze_frames
from jointpose.geogebra import ggb_frame, ggb_series, physics_rows, points_csv, physics_csv
from fakes import pose


def _an(n=20, missing=()):
    return analyze_frames([None if i in missing else pose(i) for i in range(n)], 30, 640, 480)


def _eval(cmd):
    """Evaluate the subset of GeoGebra used: points, P+(dx,dy), Angle(P,O,Q) counter-clockwise."""
    env, angles = {}, {}
    for c in re.findall(r'"([^"]+)"', cmd):
        name, expr = c.split("=", 1)
        m = re.fullmatch(r"\(([-\d.]+),([-\d.]+)\)", expr)
        if m:
            env[name] = (float(m[1]), float(m[2])); continue
        m = re.fullmatch(r"(\w+)\+\(([-\d.]+),([-\d.]+)\)", expr)
        if m:
            p = env[m[1]]; env[name] = (p[0] + float(m[2]), p[1] + float(m[3])); continue
        m = re.fullmatch(r"Angle\((\w+),(\w+),(\w+)\)", expr)
        if m:
            p, o, q = env[m[1]], env[m[2]], env[m[3]]
            a1 = math.atan2(p[1] - o[1], p[0] - o[0]); a2 = math.atan2(q[1] - o[1], q[0] - o[0])
            angles[name] = math.degrees(a2 - a1) % 360
    return env, angles


def test_ggb_frame_reproduces_knee_angles_and_shank_angle():
    an = _an()
    for f in (0, 4, 9, 15):
        cmd, note = ggb_frame(an, f)
        assert cmd.startswith("Execute[{") and f"frame {f}" in note
        env, ang = _eval(cmd)
        assert abs(ang["rodillaA"] - an.knee_a_raw[f]) < 0.05
        assert abs(ang["rodillaB"] - an.knee_b_raw[f]) < 0.05
        rows, _ = physics_rows(an)
        assert abs(ang["phiA"] - rows[f]["shank_A_from_vertical_deg"]) < 0.1
        assert ang["rodillaA"] <= 180 and ang["phiA"] <= 180


def test_ggb_frame_y_axis_points_up_and_scale_applies():
    an = _an()
    env, _ = _eval(ggb_frame(an, 0)[0])
    assert env["Hombro"][1] > env["CaderaA"][1] > env["TobilloA"][1]
    env2, _ = _eval(ggb_frame(an, 0, meters_per_pixel=0.01)[0])
    assert abs(env2["CaderaA"][0] - env["CaderaA"][0] * 0.01) < 1e-3


def test_ggb_frame_with_missing_person_lists_missing_points():
    cmd, note = ggb_frame(_an(missing={3}), 3)
    assert "missing" in note and "Rodilla" not in cmd


def test_series_and_csvs():
    an = _an()
    s = ggb_series(an)
    assert s.startswith("rodillaA_t={(0.0000,") and "tronco_t=" in s
    assert points_csv(an).splitlines()[0].startswith("frame,t_s,shoulder_mid_x")
    rows, params = physics_rows(an)
    assert rows[0]["knee_A_angvel_deg_s"] is None and rows[5]["knee_A_angvel_deg_s"] is not None
    csv_text = physics_csv(an)
    assert csv_text.startswith("# body_mass_kg: 32.0")
    assert sum(1 for l in csv_text.splitlines() if not l.startswith("#")) == 21


def test_physics_values_by_hand():
    from jointpose.geogebra import gravity_work_between
    an = _an()
    mpp = 0.002
    rows, p = physics_rows(an, body_mass_kg=40, meters_per_pixel=mpp)
    W = 0.0465 * 40 * 9.81
    i = 5
    k, a = an.points["knee_A"][i], an.points["ankle_A"][i]
    phi = math.degrees(math.atan2(abs(a[0] - k[0]), a[1] - k[1]))
    L = float(np.linalg.norm(a - k)) * mpp
    r = rows[i]
    assert abs(r["shank_A_from_vertical_deg"] - phi) < 0.06
    assert abs(r["shank_A_weight_perp_N"] - W * math.sin(math.radians(phi))) < 0.01
    assert abs(r["shank_A_weight_along_N"] - W * math.cos(math.radians(phi))) < 0.01
    assert abs(r["shank_A_torque_Nm"] - W * 0.433 * L * math.sin(math.radians(phi))) < 0.002
    # speed of the knee: central difference
    k0, k2 = an.points["knee_A"][i - 1], an.points["knee_A"][i + 1]
    assert abs(r["knee_A_speed_m_s"] - np.linalg.norm(k2 - k0) * mpp * 30 / 2) < 0.002
    # work of gravity between two frames equals -m g dh and matches the per-frame sum
    w = gravity_work_between(an, "A", 2, 8, body_mass_kg=40, meters_per_pixel=mpp)
    assert abs(w["work_J"] - sum(rows[j]["shank_A_gravity_work_J"] for j in range(3, 9))) < 0.002


def test_scale_estimate_uses_shank_length():
    from jointpose.geogebra import estimate_scale
    an = _an()
    d = np.linalg.norm(an.points["ankle_A"] - an.points["knee_A"], axis=1)
    mpp = estimate_scale(an, height_m=1.5)
    assert mpp is not None and 0.0001 < mpp < 0.01
