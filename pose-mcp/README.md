# jointpose-mcp

> **Experimental.** Interfaces can change and results are not validated against Kinovea.
> Improvements are welcome: open an issue or a pull request.

MCP server (stdio) for [`jointpose`](../pose), so an AI client (Claude Desktop and others) can
analyse videos on your computer. Everything runs locally; tools return numbers and file names,
never video frames.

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

## Tools

| Tool | What it does |
| --- | --- |
| `list_videos(folder)` | Videos in an allowed folder |
| `analyze(video_path, out_dir, ...)` | Whole analysis; writes angles, Kinovea .kva, points, GeoGebra series and physics CSV |
| `get_angles(angles_csv, ...)` | Rows of an angles CSV |
| `geogebra_frame(video_path, frame)` | GeoGebra command that draws one frame |
| `gravity_work(video_path, segment, frame1, frame2)` | Work of gravity on a segment or the whole body between two frames |
| `compare_with_manual(video_path, reference)` | Compare with angles measured by hand |
| `allowed_folders()` | The folders the server may use |

## Tests

```
pip install -e "pose-mcp[test]" && cd pose-mcp && pytest
```
