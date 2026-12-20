import math

import numpy as np
import pytest

from fakes import FakeDetector, pose
from jointpose import (analyze_frames, assign_legs, compare_with_reference, fill_gaps,
                       joint_angle, smooth_segments, to_csv, to_json, to_trc)
from jointpose.paths import resolve_inside


def test_joint_angle_known_values():
    assert joint_angle((0, 1), (0, 0), (1, 0)) == pytest.approx(90.0)
    assert joint_angle((0, 1), (0, 0), (0, -1)) == pytest.approx(180.0)
    assert joint_angle((1, 0), (0, 0), (1, 1)) == pytest.approx(45.0)
    assert math.isnan(joint_angle((0, 0), (0, 0), (1, 1)))


def test_fill_gaps_only_short_interior_gaps():
    x = np.array([1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, np.nan, 9, np.nan])
    y = fill_gaps(x, max_gap=3)
    assert y[1] == pytest.approx(2) and y[2] == pytest.approx(3)
    assert np.isnan(y[4:8]).all()      # gap of 4 left alone
    assert np.isnan(y[9])              # trailing gap left alone


def test_smooth_leaves_short_runs_and_gaps():
    x = np.array([5.0, 7.0, np.nan, 1.0, 2.0, 3.0, np.nan] + [10.0] * 8)
    y = smooth_segments(x, window=7)
    assert list(y[:2]) == [5.0, 7.0]           # run shorter than window: unchanged
    assert list(y[3:6]) == [1.0, 2.0, 3.0]
    assert np.isnan(y[2]) and np.isnan(y[6])
    assert np.allclose(y[-8:], 10.0)           # constant run stays constant


def test_assign_legs_follows_physical_leg_through_label_flip():
    poses = [pose(i, flip=(i >= 5)) for i in range(12)]
    A, B, swaps = assign_legs(poses)
    assert swaps == 7                      # frames 5..11 arrive with exchanged labels
    # leg A is physical leg 1 in every frame: its knee x is 160 + 15 sin(i/3)
    for i in range(12):
        assert A[i][1][0] == pytest.approx(160 + 15 * math.sin(i / 3))


def test_analysis_matches_hand_computed_angle_and_trunk():
    # i=0, leg 1: hip (200,200), knee (160,300), ankle (160,400).
    # Independent check with atan2: vector knee->hip is (40,-100), knee->ankle is (0,100).
    expected = abs(math.degrees(math.atan2(-100, 40)) - math.degrees(math.atan2(100, 0)))
    an = analyze_frames([pose(0)] * 10, fps=30, width=640, height=480)
    assert expected == pytest.approx(158.199, abs=0.01)
    assert an.knee_a_raw[0] == pytest.approx(expected)
    assert an.knee_b_raw[0] == pytest.approx(expected)       # mirror image leg
    assert an.trunk[0] == pytest.approx(0.0)    # shoulders directly above hips
    assert an.detection_rate == 1.0
    assert an.summary()["validated_against_kinovea"] is False


def test_swapped_labels_do_not_change_angles():
    plain = analyze_frames([pose(i) for i in range(30)], 30, 640, 480)
    flipped = analyze_frames([pose(i, flip=(i >= 10)) for i in range(30)], 30, 640, 480)
    assert np.allclose(plain.knee_a_raw, flipped.knee_a_raw, equal_nan=True)
    assert plain.swaps == 0 and flipped.swaps == 20


def test_missing_frames_warn_and_stay_nan():
    poses = [None if i % 2 else pose(i) for i in range(20)]
    an = analyze_frames(poses, 30, 640, 480)
    assert an.detection_rate == 0.5
    assert any("only 50%" in w for w in an.warnings)
    assert np.isnan(an.knee_a_raw[1])          # raw keeps the gap
    assert not np.isnan(an.knee_a[1])          # a one-frame gap is filled in the smoothed series


def test_csv_and_json_shapes():
    an = analyze_frames([pose(i) for i in range(5)], 25, 640, 480, video="clip.mp4")
    lines = to_csv(an).strip().split("\n")
    assert lines[0] == "frame,t_s,knee_A_raw,knee_A,knee_B_raw,knee_B,trunk_deg,detected"
    assert len(lines) == 6
    assert lines[1].startswith("0,0.0,")
    import json
    doc = json.loads(to_json(an))
    assert doc["summary"]["frames"] == 5 and len(doc["frames"]) == 5
    assert "frames" not in json.loads(to_json(an, include_frames=False))


def test_trc_structure_and_conventions():
    poses = [pose(i) for i in range(6)]
    poses[3] = None
    an = analyze_frames(poses, 30, 640, 480, video="clip.mp4")
    text = to_trc(an, meters_per_pixel=0.002, units="mm")
    lines = text.split("\n")
    assert lines[0].startswith("PathFileType\t4\t(X/Y/Z)\tclip.trc")
    hdr = lines[2].split("\t")
    assert hdr[2] == "6" and hdr[3] == "6" and hdr[4] == "mm"      # frames, markers, units
    assert lines[3].startswith("Frame#\tTime\tHip_A\t\t\tKnee_A")
    assert lines[4].split("\t")[2:5] == ["X1", "Y1", "Z1"]
    first = lines[6].split("\t")
    assert first[0] == "1"
    assert float(first[2]) == pytest.approx(200 * 0.002 * 1000)       # Hip_A x scaled to mm
    assert float(first[3]) == pytest.approx(-200 * 0.002 * 1000)      # y inverted like the C# exporter
    assert first[4] == "0"
    assert len([l for l in lines[6:] if l]) == 6
    with pytest.raises(ValueError):
        to_trc(an, meters_per_pixel=0)


def test_compare_with_reference_reports_difference_and_leg():
    an = analyze_frames([pose(i) for i in range(20)], 30, 640, 480)
    truth = float(an.knee_b_raw[7])
    res = compare_with_reference(an, [{"frame": 7, "knee_deg": truth + 3.0}, {"frame": 99, "knee_deg": 90}])
    ok = res["rows"][0]
    assert ok["difference_deg"] == pytest.approx(-3.0, abs=0.11)
    assert res["rows"][1]["error"] == "frame out of range"
    assert res["n_compared"] == 1


def test_resolve_inside_blocks_escapes(tmp_path, monkeypatch):
    monkeypatch.setenv("JOINTPOSE_ROOTS", str(tmp_path))
    (tmp_path / "a.mp4").write_bytes(b"x")
    assert resolve_inside(tmp_path / "a.mp4").name == "a.mp4"
    with pytest.raises(PermissionError):
        resolve_inside(tmp_path / ".." / "etc")
    with pytest.raises(PermissionError):
        resolve_inside("/etc/passwd")
    with pytest.raises(FileNotFoundError):
        resolve_inside(tmp_path / "missing.mp4")


def test_single_frame_upside_down_skeleton_is_dropped():
    poses = [pose(i) for i in range(20)]
    bad = dict(poses[9])
    bad["shoulder_l"] = np.array([190.0, 300.0])      # shoulders below the hips: trunk ~180 degrees
    bad["shoulder_r"] = np.array([210.0, 300.0])
    poses[9] = bad
    an = analyze_frames(poses, 30, 640, 480)
    assert an.rejected_frames == [9]
    assert not an.detected[9] and an.detected.sum() == 19
    assert np.isnan(an.knee_a_raw[9]) and np.isnan(an.trunk[9])
    assert any("Dropped 1 frame" in w for w in an.warnings)
    assert analyze_frames([pose(i) for i in range(20)], 30, 640, 480).rejected_frames == []
