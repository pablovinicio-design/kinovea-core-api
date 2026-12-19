# Project status

Last updated: 2026-12-19

Notes for whoever continues this work (a person or another Claude session).

## What exists

| Piece | Where | State |
| --- | --- | --- |
| Line calibration (pixels to real units) | `src/KinoveaCore/LineCalibration.cs` | Done, unit tested. Original code, not a port. |
| Template matching tracker | `src/KinoveaCore/Tracking/TemplateTracker.cs` | Ported from Kinovea's `TrackerTemplateMatching.cs`. Tested on synthetic images. |
| Video tracking and export (CSV, JSON) | `src/KinoveaCore/Tracking/VideoTracker.cs`, `TrackingExport.cs` | In progress, see git log. |
| Command line tool | `src/KinoveaCore.Cli` | In progress. `kinovea-core track <video> --point X,Y ...` |
| REST API | not started | Planned on top of the library. |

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
- Nothing was run on real footage.

## Pending

1. Compare tracker output with Kinovea on a real video (needs a Windows machine with Kinovea).
2. TRC export (for OpenSim); a Python version exists in the author's separate toolkit.
3. REST API (ASP.NET minimal API): upload a video, define points, return trajectories.
4. Plane calibration, lens distortion, circle tracker (`TrackerCircle.cs` in Kinovea).
5. Python helpers for reading Kinovea exports (JSON, CSV, KVA) to live under `tools/`.

## Building locally

```
dotnet test tests/KinoveaCore.Tests/KinoveaCore.Tests.csproj
dotnet run --project src/KinoveaCore.Cli -- track video.mp4 --point 320,240
```

## Source of the algorithm

Kinovea repository, path `Kinovea.ScreenManager/Tracking/Tracking/TemplateMatching/`.
The similarity map uses `TM_CCOEFF_NORMED`; the best location is refined with a parabola
fit on each axis; the reference template is refreshed only when the score is below the
update threshold (0.8) and above the failure threshold (0.5).
