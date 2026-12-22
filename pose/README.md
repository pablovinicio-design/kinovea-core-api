# jointpose

Whole-body joint angles, Kinovea annotations, GeoGebra commands and simple physics from video,
using MediaPipe Pose. This is the core library and command line tool.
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
pip install -e "pose[detector]"   # Python 3.10 to 3.12
```

## Command line

```
python -m jointpose analyze clip1.mp4 clip2.mp4 --out results [--overlay] [--meters-per-pixel 0.004 --units mm] [--max-frames N]
python -m jointpose compare clip1.mp4 reference.json
```

`reference.json` is a list such as `[{"frame": 12, "knee_deg": 93.4}]`.
Output per video: `<stem>_angles.csv`, `<stem>_angles.json`, `<video name>.kva`, optional `.trc` (needs a scale) and
overlay video, plus `summary.json`.

## Video reading

Videos are decoded with the FFmpeg that comes inside OpenCV and PyAV, so codec packs installed
in Windows (K-Lite and the like) are neither needed nor used. Frame timestamps for Kinovea are
read with PyAV (falls back to `ffprobe` if present).

## Several people

`jointpose preview VIDEO --out DIR` saves frames with numbered people boxes and a pixel grid.
`jointpose analyze VIDEO --person-box x,y,w,h` analyses only that person and follows them.
Small people are enlarged before detection, which also helps with low-resolution phone videos.

## What it measures

Points (MediaPipe Pose): head (ears or nose), shoulders, elbows, wrists, hands, hips, knees,
ankles, heels and toes, plus shoulder centre, hip centre and whole-body centre of mass. Arms and
legs are followed by continuity and named A and B; arm A is not necessarily on the same side as leg A.

Point trajectories are cleaned before anything is computed: gaps of up to 3 frames are filled, one-frame spikes removed (median of 3) and the rest smoothed (Savitzky-Golay, 7 frames). The raw detector points are kept in `body.raw_points`.

Joint angles (interior, 180 = straight): neck, shoulders, elbows, wrists, hips, knees, ankles.

Segments (Winter's table, adult values, approximate for children): head, trunk, upper arms,
forearms, hands, thighs, shanks, feet. For each one, per frame: angle from the vertical, weight
split along and across the segment (N), gravity torque about its proximal joint and moment arm,
centre-of-mass speed and height above the ground (the lowest foot point in the clip), work of gravity since the previous frame (J). For the whole
body: centre-of-mass speed, height, vertical velocity and work of gravity. Every joint angle also
gets its angular velocity (deg/s).

Body mass (32 kg) and height (1.38 m) default to reference values for 10-year-olds
(`--body-mass`, `--height`). The scale is estimated from shank length = 0.246 x height unless
`--meters-per-pixel` is given. The values used are written at the top of the physics CSV.

Speeds are relative to the camera: if the camera pans to follow the runner, they are not speeds over the ground.

Not computed on purpose: ground reaction forces, muscle forces, joint reaction forces and
mechanical efficiency. They need force plates or metabolic measurements.

## GeoGebra file (`<stem>.ggb`)

The joint coordinates measured in the video are the only data in the file. GeoGebra draws the
phases of one stride side by side as stick figures: apoyo (support), transition, despegue
(take-off), transition, vuelo (flight). The phases are estimated from the 2D points (without a
support frame it starts at take-off; if no take-off is found, it shows each knee at its most bent
and most extended). Slider
`cuadro_k` is the video frame of figure k and can be moved to any other frame. Each figure stands
on its own lowest ankle. GeoGebra computes everything else with formulas visible in its algebra
view: the scale (0.246 x height / median shank length), each knee angle (drawn as an arc, and as
arccos of the dot product over the product of lengths), the shank weight and its components, the
moment arm and the torque on each figure, and between consecutive figures the rate of change of
the knee angle and the work of gravity on the shank. Mass and height are numbers the class can
change. Checked in GeoGebra Classic (web): it loads, every object is defined, and the knee angles
match the CSV.

## Output files (per video)

- `<stem>_angles.csv`, `<stem>_angles.json`: knee and trunk angles (the original output).
- `<video name>.kva`: Kinovea annotations. One trajectory per point, with angles bound to
  its three trajectories (knees, elbows and neck: Kinovea binds a trajectory to one drawing only, so angles that share a point cannot all be bound). Load it in Kinovea (File > Load annotations) and drag the points that
  are off; Kinovea recomputes the angles. Gaps are filled by linear interpolation. The file uses the
  video's own timestamps (read with ffprobe), needed for variable frame rate phone videos.
  Checked in Kinovea 2025.2: it loads, and the angles follow the runner with the same values as
  the CSV. Correcting points by dragging was not tested yet.
- `<stem>_points.csv`: coordinates of every point, pixels, y axis up.
- `<stem>_geogebra_frames.txt`: one `Execute[{...}]` command per frame. Paste it into the GeoGebra
  Classic input bar to draw that frame: points, segments and joint angles.
- `<stem>_geogebra_series.txt`: (time, angle) lists for every joint, for graphs and fits.
- `<stem>_physics.csv`: the physics table described above.
- optional `.trc` (with `--meters-per-pixel`) and overlay video (`--overlay`).

## REST API and MCP server

They are separate packages that depend on this one:

- [`pose-api/`](../pose-api): local HTTP API.
- [`pose-mcp/`](../pose-mcp): MCP server for AI clients.

## Privacy

Everything runs locally. Do not commit videos of students. Get the signed authorization of
the representatives before using such footage outside your own computer.

## Tests

```
cd pose && pytest
```
