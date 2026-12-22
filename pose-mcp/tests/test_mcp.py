import asyncio
import json

import cv2
import numpy as np
import pytest

from jointpose.testing import FakeDetector


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip one.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()
    return path


def test_mcp_tools_in_memory(video, tmp_path, monkeypatch):
    from mcp import Client
    from jointpose_mcp import server as mcp_server

    monkeypatch.setenv("JOINTPOSE_ROOTS", str(tmp_path))
    monkeypatch.setattr(mcp_server, "_DETECTOR", FakeDetector())

    async def run():
        async with Client(mcp_server.mcp) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert names == {"list_videos", "analyze", "get_angles", "compare_with_manual", "allowed_folders", "geogebra_frame", "gravity_work", "preview_frames"}
            r = await c.call_tool("list_videos", {"folder": str(tmp_path)})
            assert "clip one.mp4" in json.dumps(r.structured_content)
            r = await c.call_tool("analyze", {"video_path": str(video), "out_dir": str(tmp_path / "out")})
            assert not r.is_error
            s = r.structured_content["summary"]
            assert s["frames"] == 20 and s["validated_against_kinovea"] is False
            assert any(f.endswith(".kva") for f in r.structured_content["files_written"])
            assert any(f.endswith("_physics.csv") for f in r.structured_content["files_written"])
            assert any(f.endswith(".ggb") for f in r.structured_content["files_written"])
            r = await c.call_tool("geogebra_frame", {"video_path": str(video), "frame": 2})
            assert not r.is_error and r.structured_content["command"].startswith("Execute[{")
            r = await c.call_tool("preview_frames", {"video_path": str(video), "count": 2})
            assert not r.is_error and [b.type for b in r.content] == ["text", "image", "image"]
            r = await c.call_tool("analyze", {"video_path": str(video), "out_dir": str(tmp_path / "out"),
                                              "person_box": [10, 5, 30, 30], "person_label": "nina1"})
            assert not r.is_error and "clip one - nina1.kva" in r.structured_content["files_written"]
            r = await c.call_tool("gravity_work", {"video_path": str(video), "segment": "forearm_A", "frame1": 1, "frame2": 4})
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
