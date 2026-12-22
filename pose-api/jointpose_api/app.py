"""Local HTTP API. ``uvicorn jointpose_api.app:app --host 127.0.0.1 --port 5090``.

No authentication: bind it to localhost only. Uploaded videos are written to a
temporary file, analysed and deleted; nothing is kept.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

from jointpose import __version__
from jointpose.core import analyze_video, to_csv, to_json, to_trc
from jointpose.kva import to_kva, video_timing
from jointpose.paths import VIDEO_EXT

MAX_UPLOAD_BYTES = int(os.environ.get("JOINTPOSE_MAX_UPLOAD_MB", "200")) * 1024 * 1024

app = FastAPI(title="jointpose", version=__version__)


def get_detector():
    """Dependency so tests can swap the pose model for a fake one."""
    return None


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/analyze")
def analyze(
    video: UploadFile = File(...),
    format: str = Form("json"),
    kva_style: str = Form("view"),
    meters_per_pixel: Optional[float] = Form(None),
    units: str = Form("mm"),
    max_frames: Optional[int] = Form(None),
    detector=Depends(get_detector),
):
    fmt = format.lower()
    if fmt not in ("json", "summary", "csv", "trc", "kva"):
        raise HTTPException(400, "format must be json, summary, csv, trc or kva")
    if fmt == "trc" and not meters_per_pixel:
        raise HTTPException(400, "trc needs meters_per_pixel")
    suffix = Path(video.filename or "v.mp4").suffix.lower()
    if suffix not in VIDEO_EXT:
        raise HTTPException(400, f"unsupported video type '{suffix}'")
    tmpdir = tempfile.mkdtemp(prefix="jointpose_")
    try:
        path = Path(tmpdir) / f"upload{suffix}"
        size = 0
        with open(path, "wb") as fh:
            while chunk := video.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "video too large")
                fh.write(chunk)
        try:
            an = analyze_video(path, detector=detector, max_frames=max_frames)
        except ValueError as e:
            raise HTTPException(400, str(e))
        an.video = video.filename or an.video
        if fmt == "csv":
            return PlainTextResponse(to_csv(an), media_type="text/csv")
        if fmt == "kva":
            timing = video_timing(path)
            if timing:
                timing["file_name"] = Path(video.filename or "video").stem   # the user's file, not the temp copy
                timing["full_path"] = video.filename or "video"
            return Response(to_kva(an, timing=timing, style=kva_style)[0], media_type="application/xml")
        if fmt == "trc":
            try:
                return PlainTextResponse(to_trc(an, meters_per_pixel, units), media_type="text/plain")
            except ValueError as e:
                raise HTTPException(400, str(e))
        return Response(to_json(an, include_frames=(fmt == "json")), media_type="application/json")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
