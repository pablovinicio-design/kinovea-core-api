# jointpose

Joint angles (knees, trunk) from videos of a person running, using MediaPipe Pose.
Part of this repository but independent from the C# core: it does not use Kinovea code.

> **Experimental.** This package is an experiment and its API can change. Improvements are
> welcome: open an issue or a pull request in this repository.

## Status

- Unit and integration tests use a scripted fake detector. A real-model run was done on six
  short clips of a runner filmed from the side (478x850, about 30 fps). The clips are not in
  this repository because they show minors.
- **The angles were NOT compared with Kinovea or any other reference.** Use
  `jointpose compare` with measurements made by hand to quantify the difference.
- Angles are 2D, in image space. They are valid only when the camera is fixed and sees the
  runner from the side. With a moving camera, only angles and timing are usable, not
  distances or speeds.
- Legs are followed by continuity and called A and B. They are not identified as left or right.
- A single frame with an implausible trunk angle (detector glitch) is dropped and reported.

## Install

```
pip install -e "pose[detector,serve]"   # Python 3.10 to 3.12
```

## Command line

```
python -m jointpose analyze clip1.mp4 clip2.mp4 --out results [--overlay] [--meters-per-pixel 0.004 --units mm] [--max-frames N]
python -m jointpose compare clip1.mp4 reference.json
```

`reference.json` is a list such as `[{"frame": 12, "knee_deg": 93.4}]`.
Output per video: `<stem>_angles.csv`, `<stem>_angles.json`, `<video name>.kva`, optional `.trc` (needs a scale) and
overlay video, plus `summary.json`.

## Kinovea pre-filled annotations (.kva)

`analyze` also writes a Kinovea annotation file: one trajectory per joint (hip, knee, ankle of
legs A and B, one point per frame) and a knee angle per leg bound to those trajectories. Open
the video in Kinovea, load the .kva (File > Load annotations), and correct only the frames where
a point is off by dragging it; Kinovea recomputes the angle. Gaps in the detection are filled by
linear interpolation and counted per joint.

**Not verified yet:** the file follows the Kinovea 2025 reader code but has not been opened in
the desktop application. If the time origin was moved in Kinovea, points shift with it.

## GeoGebra and simple physics

`analyze` also writes, per video:

- `<stem>_points.csv`: joint coordinates per frame (pixels, y axis up).
- `<stem>_geogebra_frames.txt`: for every frame with a detection, one `Execute[{...}]` command.
  Paste it into the GeoGebra Classic input bar to get that frame's skeleton: points, thigh and
  shank segments, knee angles (`rodillaA`, `rodillaB`) and shank angle from the vertical (`phiA`, `phiB`).
- `<stem>_geogebra_series.txt`: lists of (time, angle) points for graphing and fitting.
- `<stem>_physics.csv`: per leg, knee angular velocity (deg/s), shank angle from the vertical,
  shank weight split along and across the shank (N), gravity torque about the knee (N*m) and its
  moment arm (m), knee and ankle speed (m/s), shank centre-of-mass height (m) and work of gravity
  on the shank since the previous frame (J). Shank mass = 0.0465 x body mass, centre of mass at
  0.433 of its length (Winter's adult tables; approximate for children). Body mass (32 kg) and
  height (1.38 m) default to reference values for 10-year-olds (`--body-mass`, `--height`); the
  scale is estimated from shank length = 0.246 x height unless `--meters-per-pixel` is given.
  The values used are written at the top of the CSV.

Not computed on purpose: ground reaction forces, muscle and joint forces. They need force plates
or full inverse dynamics, which 2D phone video cannot support.

MCP tools: `geogebra_frame(video_path, frame)` returns the command for one frame;
`gravity_work(video_path, leg, frame1, frame2)` returns the work of gravity on a shank between two key frames.

## Local REST API

```
uvicorn jointpose.api:app --host 127.0.0.1 --port 5090
curl -F video=@clip.mp4 -F format=summary -F max_frames=30 localhost:5090/analyze
```

Formats: `json`, `summary`, `csv`, `trc`, `kva`. No authentication: keep it on 127.0.0.1. Upload limit
200 MB (`JOINTPOSE_MAX_UPLOAD_MB`).

## MCP server (stdio)

```
JOINTPOSE_ROOTS=/path/to/videos python -m jointpose.mcp_server
```

Tools: `list_videos`, `analyze`, `get_angles`, `geogebra_frame`, `gravity_work`, `compare_with_manual`, `allowed_folders`.
Only files inside the folders listed in `JOINTPOSE_ROOTS` (default: current directory) can be read
or written; `..` and symlinks that leave those folders are refused.
Claude Desktop entry: command `python`, args `["-m", "jointpose.mcp_server"]`, env `JOINTPOSE_ROOTS`.

## Privacy

Everything runs locally. Do not commit videos of students. Get the signed authorization of
the representatives before using such footage outside your own computer.

## Tests

```
cd pose && pytest
```
