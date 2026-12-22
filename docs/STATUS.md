# Project status

Last updated: 2026-12-19

Notes for whoever continues this work (a person or another Claude session).

## What exists

| Piece | Where | State |
| --- | --- | --- |
| Line calibration (pixels to real units) | `src/KinoveaCore/LineCalibration.cs` | Done, unit tested. Original code, not a port. |
| Template matching tracker | `src/KinoveaCore/Tracking/TemplateTracker.cs` | Ported from Kinovea's `TrackerTemplateMatching.cs`. Tested on synthetic images. |
| Video tracking and export (CSV, JSON, TRC) | `src/KinoveaCore/Tracking/VideoTracker.cs`, `TrackingExport.cs` | Done, tested on synthetic video. TRC is single marker, 2D (Z = 0), units m or mm. |
| Command line tool | `src/KinoveaCore.Cli` | Done. `kinovea-core track <video> --point X,Y [--format csv|json|trc] ...` |
| Joint angles from video (Python) | `pose/` (library and CLI), `pose-api/` (REST API), `pose-mcp/` (MCP server) | Three separate packages; the API and the MCP server depend on the library. Whole body: all joints, segments and simple physics. Tests use a fake detector. The knee-only version was run with the real MediaPipe model on 6 short side-view clips; the whole-body version was run on 10 real clips (478x850, phone, side view). Angles are still not compared with a manual measurement. See `pose/README.md`. |
| REST API | `src/KinoveaCore.Api` | Minimal: `GET /health`, `POST /track` (multipart: `video`, `point`, optional `calib`, `format`, `startFrame`, `endFrame`, `block`, `search`, `threshold`, `flipY`). No authentication; listens on 127.0.0.1:5080 unless `ASPNETCORE_URLS` is set. Upload limit 200 MB. Tested with `WebApplicationFactory`. |

CI: `.github/workflows/build.yml` builds and tests on Ubuntu and Windows for every push.

## Decisions

- Target .NET 8, OpenCvSharp 4.13 (Kinovea itself uses 4.10 on .NET Framework 4.8; the
  template matching call is the same).
- Native OpenCV runtimes: `OpenCvSharp4.runtime.win` on Windows and
  `OpenCvSharp4.official.runtime.linux-x64` on Linux. The old
  `runtime.ubuntu.22.04-x64` package is no longer published for recent versions.
- Files taken from Kinovea keep the original copyright header and list the changes.
  New files are GPL-2.0 too. The project is unofficial and must not be named "Kinovea".
- The tracker keeps Kinovea's pixel conventions: the point is the template center,
  using the truncated half size, and positions are rounded with `Math.Round`
  (banker's rounding, like the original C# code).

## Not verified yet

- Results were never compared with the Kinovea desktop application. Tests use synthetic
  images and synthetic videos only. The comparison needs Kinovea installed on Windows.
- The C# tracker was never run on real footage. `pose/` was run on six short real clips, but its angles were not compared with Kinovea or any manual measurement (`jointpose compare` exists for that).
- `pose/` got a visual check only: skeleton overlays on 5 frames of one clip (runner about 100 px tall, motion blur) put the joints in plausible places and knee angles agreed with a by-eye reading within roughly 10 to 25 degrees. At that resolution a hand measurement in Kinovea has about the same error, so it would not be a usable reference. A real comparison needs higher resolution footage.
- `pose/` writes a pre-filled Kinovea .kva (trajectories per joint, knee angles bound to them). Opened in Kinovea 2025.2 on a real clip: loads, trajectories and bound angles (knees, elbows, neck) follow the runner, and Kinovea's angle values match the CSV. Two bugs were found that way and fixed (a trajectory bound to two drawings crashed Kinovea; frame-number timestamps did not match a variable frame rate video). The old `kva.2.0.allinone.xsd` in the Kinovea repo is out of date with the current writer (element order), so it is not used for validation.
- `pose/` is 2D and assumes a fixed side-view camera; leg identity (A/B) is by continuity only.

## Pending

1. Compare tracker output with Kinovea on a real video (needs a Windows machine with Kinovea).
2. REST API: authentication, several points per request, an async job model for long videos.
3. TRC with several markers, and a check that OpenSim opens the files (not tried yet).
4. Plane calibration, lens distortion, circle tracker (`TrackerCircle.cs` in Kinovea).
5. Python helpers for reading Kinovea exports (JSON, CSV, KVA) to live under `tools/`.

## Building locally

```
dotnet test tests/KinoveaCore.Tests/KinoveaCore.Tests.csproj
dotnet run --project src/KinoveaCore.Cli -- track video.mp4 --point 320,240
dotnet run --project src/KinoveaCore.Api   # then POST a video to http://127.0.0.1:5080/track
```

## Source of the algorithm

Kinovea repository, path `Kinovea.ScreenManager/Tracking/Tracking/TemplateMatching/`.
The similarity map uses `TM_CCOEFF_NORMED`; the best location is refined with a parabola
fit on each axis; the reference template is refreshed only when the score is below the
update threshold (0.8) and above the failure threshold (0.5).
