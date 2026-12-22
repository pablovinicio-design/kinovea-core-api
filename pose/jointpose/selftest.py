"""Installation check: ``python -m jointpose.selftest [FOLDER]``.

Imports the detector, analyses the first 30 frames of the first video found in FOLDER (or a
generated clip if there is none), writes the outputs to FOLDER/analisis_pose/prueba_instalacion
and reports how frame timestamps were read. Exit code 0 means everything worked.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(folder: str | None = None) -> int:
    import numpy as np
    from .core import analyze_video, mediapipe_detector
    from .geogebra import physics_csv, points_csv
    from .kva import to_kva, video_timing
    from .paths import VIDEO_EXT, cv2_path

    report = {"python": sys.version.split()[0]}
    det = mediapipe_detector()
    report["detector"] = "mediapipe ok"
    base = Path(folder) if folder else Path.cwd()
    videos = sorted(p for p in base.glob("*") if p.suffix.lower() in VIDEO_EXT)
    out = base / "analisis_pose" / "prueba_instalacion"
    out.mkdir(parents=True, exist_ok=True)
    if videos:
        video = videos[0]
    else:
        import cv2
        video = out / "clip_de_prueba.mp4"
        w = cv2.VideoWriter(cv2_path(video, for_writing=True), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
        for i in range(30):
            w.write(np.full((240, 320, 3), 60, np.uint8))
        w.release()
    report["video"] = str(video)
    an = analyze_video(video, detector=det, max_frames=30)
    report["frames_read"] = an.n_frames
    report["frames_with_person"] = int(an.detected.sum())
    timing = video_timing(video)
    report["timestamps"] = timing["source"] if timing else "frame numbers (no PyAV/ffprobe)"
    (out / f"{video.stem}.kva").write_text(to_kva(an, timing=timing)[0], encoding="utf-8")
    (out / "points.csv").write_text(points_csv(an), encoding="utf-8")
    (out / "physics.csv").write_text(physics_csv(an), encoding="utf-8")
    report["outputs"] = str(out)
    ok = an.n_frames > 0 and timing is not None
    report["result"] = "OK" if ok else "PROBLEM"
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
