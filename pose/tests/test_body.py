import math

import numpy as np

from jointpose.body import SEGMENTS, body_com, physics, physics_rows, work_between, estimate_scale
from jointpose.core import analyze_frames
from fakes import pose


def _an(n=20, flip_from=None):
    return analyze_frames([pose(i, flip=flip_from is not None and i >= flip_from) for i in range(n)], 30, 640, 480)


def test_segment_masses_add_up_to_one():
    assert abs(sum(m for _, _, m, _ in SEGMENTS.values()) - 1.0) < 1e-9


def test_arms_and_legs_keep_identity_when_labels_flip():
    a, b = _an(), _an(flip_from=8)
    for k in ("elbow_A", "wrist_B", "knee_A", "foot_index_B"):
        assert np.allclose(a.body.points[k], b.body.points[k]), k
    assert b.body.swaps["arms"] > 0 and b.body.swaps["legs"] > 0


def test_physics_values_by_hand():
    an = _an()
    mpp, M = 0.002, 40.0
    data, p = physics(an.body, body_mass_kg=M, meters_per_pixel=mpp)
    i = 5
    for seg in ("shank_A", "forearm_B", "thigh_A", "upperarm_A"):
        prox, dist, frac, f = SEGMENTS[seg]
        P, D = an.body.points[prox][i], an.body.points[dist][i]
        W = frac * M * 9.81
        phi = math.degrees(math.atan2(abs(D[0] - P[0]), D[1] - P[1]))
        com = P + f * (D - P)
        d = data[seg]
        assert abs(d["from_vertical_deg"][i] - phi) < 1e-6
        assert abs(d["weight_perp_N"][i] - W * math.sin(math.radians(phi))) < 1e-6
        assert abs(d["weight_along_N"][i] - W * math.cos(math.radians(phi))) < 1e-6
        assert abs(d["torque_Nm"][i] - W * abs(com[0] - P[0]) * mpp) < 1e-6
    # body centre of mass is the mass-weighted average of the segment centres
    com = body_com(an.body)
    assert np.allclose(com, an.body.points["body_com"], equal_nan=True)
    # work of gravity between two frames equals the per-frame sum
    w = work_between(an.body, "forearm_A", 2, 8, body_mass_kg=M, meters_per_pixel=mpp)
    s = sum(data["forearm_A"]["gravity_work_J"][3:9])
    assert abs(w["work_J"] - s) < 1e-3
    wb = work_between(an.body, "body", 2, 8, body_mass_kg=M, meters_per_pixel=mpp)
    assert wb["mass_kg"] == M


def test_rows_have_every_segment_and_angle():
    rows, params = physics_rows(_an().body)
    r = rows[5]
    for col in ("head_from_vertical_deg", "trunk_torque_Nm", "hand_B_com_speed_m_s", "foot_A_gravity_work_J",
                "body_com_vertical_velocity_m_s", "elbow_A_deg", "neck_angvel_deg_s", "knee_B_angvel_deg_s"):
        assert col in r, col
    assert params["scale_source"].startswith("estimated")
    assert estimate_scale(_an().body) is not None


def test_smoothing_removes_a_one_frame_spike_and_keeps_raw():
    from jointpose.body import build_body
    poses = [pose(i) for i in range(30)]
    bad = dict(poses[12]); bad["knee_l"] = bad["knee_l"] + np.array([40.0, 0.0])
    poses[12] = bad
    b = build_body(poses, 30, 640, 480)
    clean = build_body([pose(i) for i in range(30)], 30, 640, 480)
    assert abs(b.points["knee_A"][12, 0] - clean.points["knee_A"][12, 0]) < 5      # spike removed
    assert abs(b.raw_points["knee_A"][12, 0] - clean.raw_points["knee_A"][12, 0]) > 30   # raw kept
