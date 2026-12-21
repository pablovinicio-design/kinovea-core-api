import cv2
import numpy as np
import pytest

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
