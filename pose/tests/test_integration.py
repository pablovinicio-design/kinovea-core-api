import asyncio
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakes import FakeDetector
from jointpose import analyze_video


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip one.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()
    return path


def test_analyze_video_reads_every_frame(video):
    an = analyze_video(video, detector=FakeDetector(missing=[4]))
    assert an.n_frames == 20 and (an.width, an.height) == (64, 48)
    assert an.fps == pytest.approx(25)
    assert not an.detected[4] and an.detected[5]
    assert analyze_video(video, detector=FakeDetector(), max_frames=7).n_frames == 7


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_video(tmp_path / "nope.mp4", detector=FakeDetector())


def _client():
    from jointpose import api
    api.app.dependency_overrides[api.get_detector] = lambda: FakeDetector()
    return TestClient(api.app)


def test_api_health_and_formats(video):
    c = _client()
    assert c.get("/health").json()["status"] == "ok"
    data = {"format": "json"}
    r = c.post("/analyze", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}, data=data)
    assert r.status_code == 200
    doc = r.json()
    assert doc["summary"]["frames"] == 20 and len(doc["frames"]) == 20
    r = c.post("/analyze", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}, data={"format": "csv"})
    assert r.text.startswith("frame,t_s,knee_A_raw")
    r = c.post("/analyze", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")},
               data={"format": "trc", "meters_per_pixel": "0.001"})
    assert r.text.startswith("PathFileType\t4")
    r = c.post("/analyze", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}, data={"format": "kva"})
    assert r.status_code == 200 and "<KinoveaVideoAnalysis>" in r.text


def test_api_rejects_bad_requests(video):
    c = _client()
    f = {"video": ("clip.mp4", video.read_bytes(), "video/mp4")}
    assert c.post("/analyze", files=f, data={"format": "trc"}).status_code == 400
    assert c.post("/analyze", files=f, data={"format": "xml"}).status_code == 400
    assert c.post("/analyze", files={"video": ("notes.txt", b"hi", "text/plain")}).status_code == 400
    assert c.post("/analyze", files={"video": ("bad.mp4", b"not a video", "video/mp4")}).status_code == 400


def test_mcp_tools_in_memory(video, tmp_path, monkeypatch):
    from mcp import Client
    from jointpose import mcp_server

    monkeypatch.setenv("JOINTPOSE_ROOTS", str(tmp_path))
    monkeypatch.setattr(mcp_server, "_DETECTOR", FakeDetector())

    async def run():
        async with Client(mcp_server.mcp) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert names == {"list_videos", "analyze", "get_angles", "compare_with_manual", "allowed_folders", "geogebra_frame", "gravity_work"}
            r = await c.call_tool("list_videos", {"folder": str(tmp_path)})
            assert "clip one.mp4" in json.dumps(r.structured_content)
            r = await c.call_tool("analyze", {"video_path": str(video), "out_dir": str(tmp_path / "out")})
            assert not r.is_error
            s = r.structured_content["summary"]
            assert s["frames"] == 20 and s["validated_against_kinovea"] is False
            assert any(f.endswith(".kva") for f in r.structured_content["files_written"])
            assert any(f.endswith("_physics.csv") for f in r.structured_content["files_written"])
            r = await c.call_tool("geogebra_frame", {"video_path": str(video), "frame": 2})
            assert not r.is_error and r.structured_content["command"].startswith("Execute[{")
            r = await c.call_tool("gravity_work", {"video_path": str(video), "leg": "a", "frame1": 1, "frame2": 4})
            assert not r.is_error and "work_J" in r.structured_content
            r = await c.call_tool("get_angles", {"angles_csv": str(tmp_path / "out" / "clip_one_angles.csv"), "step": 5})
            assert r.structured_content["returned"] == 4
            monkeypatch.setattr(mcp_server, "_DETECTOR", FakeDetector())
            r = await c.call_tool("compare_with_manual", {"video_path": str(video), "reference": [{"frame": 3, "knee_deg": 150}]})
            assert r.structured_content["n_compared"] == 1
            bad = await c.call_tool("list_videos", {"folder": "/etc"})
            assert bad.is_error and "outside the allowed folders" in bad.content[0].text

    asyncio.run(run())
    assert (tmp_path / "out" / "clip_one_angles.json").exists()
