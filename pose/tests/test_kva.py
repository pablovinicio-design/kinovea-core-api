import xml.etree.ElementTree as ET

import numpy as np

from jointpose.core import analyze_frames
from jointpose.kva import to_kva
from fakes import pose  # noqa: E402


def _an(n=20, missing=()):
    return analyze_frames([None if i in missing else pose(i) for i in range(n)], 30, 640, 480)


def test_kva_is_well_formed_and_has_tracks_angles_and_bindings():
    xml, info = to_kva(_an(), style="edit")
    root = ET.fromstring(xml)
    assert root.tag == "KinoveaVideoAnalysis"
    assert root.findtext("ImageSize") == "640;480"
    assert root.findtext("AverageTimeStampsPerFrame") == "1"
    tracks = root.findall("Tracks/Track")
    assert len(tracks) == 22
    ids = {t.get("id") for t in tracks}
    for t in tracks:
        tps = t.findall("TrackPointList/TrackPoint")
        assert int(t.find("TrackPointList").get("Count")) == len(tps) == 20
        assert [int(tp.text.split(";")[2]) for tp in tps] == list(range(20))
    angles = root.findall("Keyframes/Keyframe/Drawings/Angle")
    assert len(angles) == 5
    assert {a.get("name") for a in angles} == {"angRodillaA", "angRodillaB", "angCodoA", "angCodoB", "angCuello"}
    bound = root.findall("Trackability/TrackableDrawing")
    assert {b.get("id") for b in bound} == {a.get("id") for a in angles}
    for b in bound:
        keys = {tp.get("key"): tp.findtext("TrackId") for tp in b.findall("TrackablePoint")}
        assert set(keys) == {"o", "a", "b"} and set(keys.values()) <= ids
    assert info["verified_in_kinovea"] is False
    # Kinovea throws if one trajectory is bound to two drawings
    all_bound = [tp.findtext("TrackId") for tp in root.findall("Trackability/TrackableDrawing/TrackablePoint")]
    assert len(all_bound) == len(set(all_bound))
    assert "hip_A" in info["unbound_angles"]


def test_kva_track_points_match_detected_positions():
    an = _an()
    root = ET.fromstring(to_kva(an, style="edit")[0])
    knee_a = next(t for t in root.findall("Tracks/Track") if t.get("name") == "RodillaA")
    x, y, _, _ = knee_a.findall("TrackPointList/TrackPoint")[5].text.split(";")
    assert np.allclose([float(x), float(y)], an.body.points["knee_A"][5], atol=0.01)


def test_kva_interpolates_gaps_and_reports_them():
    xml, info = to_kva(_an(missing=set(range(7, 12))), style="edit")   # 5 frames: too long for smoothing
    assert info["tracks"]["knee_A"]["interpolated_frames"] == 5
    root = ET.fromstring(xml)
    t = next(t for t in root.findall("Tracks/Track") if t.get("name") == "RodillaA")
    assert len(t.findall("TrackPointList/TrackPoint")) == 20


def test_kva_with_nobody_detected_has_no_drawings():
    xml, info = to_kva(_an(n=5, missing=set(range(5))), style="edit")
    root = ET.fromstring(xml)
    assert root.find("Tracks") is None and root.find("Keyframes") is None and info["tracks"] == {}


def test_kinovea_angle_shows_interior_value():
    from jointpose.kva import _kinovea_sweep
    an = _an()
    root = ET.fromstring(to_kva(an, style="edit")[0])
    names = {"angRodillaA": "knee_A", "angRodillaB": "knee_B", "angCodoA": "elbow_A", "angCodoB": "elbow_B"}
    tracks = {t.get("id"): t.get("name") for t in root.findall("Tracks/Track")}
    inv = {"RodillaA": "knee_A", "CaderaA": "hip_A", "TobilloA": "ankle_A", "RodillaB": "knee_B", "CaderaB": "hip_B",
           "TobilloB": "ankle_B", "CodoA": "elbow_A", "HombroA": "shoulder_A", "MunecaA": "wrist_A",
           "CodoB": "elbow_B", "HombroB": "shoulder_B", "MunecaB": "wrist_B"}
    for td in root.findall("Trackability/TrackableDrawing"):
        if td.get("name") not in names:
            continue
        k = {tp.get("key"): inv[tracks[tp.findtext("TrackId")]] for tp in td.findall("TrackablePoint")}
        shown = _kinovea_sweep(an.body.points[k["o"]], an.body.points[k["a"]], an.body.points[k["b"]])
        assert np.allclose(shown, an.body.angles[names[td.get("name")]], atol=1e-6)


def test_kva_uses_the_video_timestamps_when_known():
    an = _an(n=6)
    stamps = [0, 512, 1030, 1536, 2060, 2560]        # variable frame rate
    timing = {"timestamps": stamps, "ts_per_frame": 512.0, "first": 0, "file_name": "clip",
              "full_path": "C:/x/clip.mp4", "byte_length": 12345}
    xml, info = to_kva(an, timing=timing, style="edit")
    root = ET.fromstring(xml)
    assert root.findtext("ByteLength") == "12345" and root.findtext("OriginalFilename") == "clip"
    assert root.findtext("AverageTimeStampsPerFrame") == "512.0"
    t = root.find("Tracks/Track")
    assert [int(tp.text.split(";")[2]) for tp in t.findall("TrackPointList/TrackPoint")] == stamps
    assert root.findtext("Keyframes/Keyframe/Timestamp") == "0"
    assert info["timestamps"] == "video"


def test_video_timing_reads_a_real_file(tmp_path):
    import shutil
    import cv2
    import pytest
    from jointpose.kva import video_timing
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (32, 32))
    for i in range(10):
        w.write(np.zeros((32, 32, 3), np.uint8))
    w.release()
    t = video_timing(path)
    assert t is not None and len(t["timestamps"]) == 10 and t["byte_length"] == path.stat().st_size
    assert t["source"] == "pyav"
    if shutil.which("ffprobe"):                       # both readers agree
        from jointpose.kva import _timing_ffprobe
        assert _timing_ffprobe(path)["timestamps"] == t["timestamps"]


def test_view_kva_has_a_stick_figure_angles_and_one_visible_trajectory():
    from jointpose.kva import BODY_WITH_FEET, BODY_WITH_FEET_ID, to_kva_view
    an = _an()
    xml, info = to_kva(an)                      # default style is the clean view
    root = ET.fromstring(xml)
    post = root.find("Keyframes/Keyframe/Drawings/GenericPosture")
    assert post is not None and post.findtext("ToolId") == BODY_WITH_FEET_ID
    assert len(post.findall("Positions/Point")) == 22
    assert len(root.findall("Keyframes/Keyframe/Drawings/Angle")) == 5
    tracks = root.findall("Tracks/Track")
    visible = [t for t in tracks if t.findtext("IsVisible") == "true"]
    assert [t.get("name") for t in visible] == ["Centro de masa"]
    # every track bound at most once (Kinovea throws otherwise)
    bound = [tp.findtext("TrackId") for tp in root.findall("Trackability/TrackableDrawing/TrackablePoint")]
    assert len(bound) == len(set(bound)) == 22 + 15
    keys = [tp.get("key") for tp in root.findall("Trackability/TrackableDrawing")[0].findall("TrackablePoint")]
    assert keys == [str(i) for i in range(22)]
    # posture point 2 (RKnee) follows knee_A
    t2 = next(t for t in tracks if t.get("name") == "Esqueleto.2")
    x, y = (float(v) for v in t2.findall("TrackPointList/TrackPoint")[4].text.split(";")[:2])
    assert np.allclose([x, y], an.body.points["knee_A"][4], atol=0.01)
    assert info["style"] == "view"
