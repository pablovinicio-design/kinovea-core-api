# jointpose-mcp

> **Experimental.** Interfaces can change and results are not validated against Kinovea.
> Improvements are welcome: open an issue or a pull request.

MCP server (stdio) for [`jointpose`](../pose), so an AI client (Claude Desktop and others) can
analyse videos on your computer. Everything runs locally. Only `preview_frames` sends pictures (a few frames) to the AI
client; set `JOINTPOSE_NO_FRAMES=1` to turn it off.

## Install and run

```
pip install -e "pose[detector]" -e pose-mcp      # Python 3.10 to 3.12
JOINTPOSE_ROOTS=/path/to/videos jointpose-mcp     # or: python -m jointpose_mcp
```

Only files inside the folders in `JOINTPOSE_ROOTS` (separated by `:` on Linux/macOS, `;` on
Windows; default: current folder) can be read or written. `..` and symlinks that leave them are refused.

Claude Desktop entry:

```json
{"mcpServers": {"jointpose": {"command": "jointpose-mcp",
  "env": {"JOINTPOSE_ROOTS": "C:\\Users\\you\\Desktop"}}}}
```

## Several people in a video

1. `preview_frames` shows a few frames with the people found numbered (a simple detector; if
   someone has no box, read their position from the 100 px grid).
2. `analyze` once per person with `person_box` = [x, y, width, height] in the first frame and a
   `person_label`. The pose model then looks only inside that box and follows the person.
3. Give `body_mass_kg` and `height_m` per person when the teacher knows them; otherwise the
   reference values are used and stated in the physics CSV.

## Tools

| Tool | What it does |
| --- | --- |
| `list_videos(folder)` | Videos in an allowed folder |
| `analyze(video_path, out_dir, ..., person_box, person_label, body_mass_kg, height_m)` | Whole analysis; writes angles, Kinovea .kva, points, GeoGebra series and physics CSV. With `person_box` it analyses and follows one person |
| `get_angles(angles_csv, ...)` | Rows of an angles CSV |
| `preview_frames(video_path, frames, count)` | Frames as images with a pixel grid and numbered people boxes, so an AI client with vision sees who appears |
| `geogebra_frame(video_path, frame)` | GeoGebra command that draws one frame |
| `gravity_work(video_path, segment, frame1, frame2)` | Work of gravity on a segment or the whole body between two frames |
| `compare_with_manual(video_path, reference)` | Compare with angles measured by hand |
| `allowed_folders()` | The folders the server may use |

## Tests

```
pip install -e "pose-mcp[test]" && cd pose-mcp && pytest
```
