"""jointpose: joint angles from video using a pose estimator.

Unofficial companion of kinovea-core-toolkit. It is NOT part of Kinovea and its
numbers have not been compared with the Kinovea desktop application.
"""

from .core import (
    Analysis,
    analyze_frames,
    analyze_video,
    assign_legs,
    compare_with_reference,
    fill_gaps,
    joint_angle,
    smooth_segments,
    to_csv,
    to_json,
    to_trc,
)

__all__ = [
    "Analysis", "analyze_frames", "analyze_video", "assign_legs",
    "compare_with_reference", "fill_gaps", "joint_angle", "smooth_segments",
    "to_csv", "to_json", "to_trc",
]
__version__ = "0.1.0"
