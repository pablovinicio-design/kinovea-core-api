import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from jointpose.testing import FakeDetector


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip one.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()
    return path


def _client():
    from jointpose_api import app as api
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
