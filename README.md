# kinovea-core-toolkit

Unofficial toolkit around
[Kinovea](https://github.com/Kinovea/Kinovea), the open-source video motion
analysis application for Windows.

Kinovea is a desktop program with no API: its analysis logic lives inside the
user interface. This project aims to pull the useful, interface-free parts out
and expose them as libraries, command line tools, an HTTP API and an MCP server for AI
clients, so they can be used from scripts, notebooks and other software.

| Folder | What it is |
| --- | --- |
| `src/`, `tests/` | C# core: template tracker ported from Kinovea, calibration, CLI, REST API |
| `pose/` | Python library and CLI: whole-body joint angles, Kinovea .kva, GeoGebra, simple physics |
| `pose-api/` | Python REST API on top of `pose/` |
| `pose-mcp/` | Python MCP server on top of `pose/` |

> **Experimental.** Everything here, including the REST API, the MCP server and the
> `pose/`, `pose-api/` and `pose-mcp/` packages, is an experiment built for a school project. Interfaces can change and
> results are not validated against Kinovea. If you can improve it, go ahead: issues and
> pull requests are welcome. See [Contributing](#contributing).

## Status

Early development. The tracker, line calibration and a command line tool exist and are
tested on synthetic data only. See `docs/STATUS.md` for the details and what is pending.

## Plan

1. **Core library (.NET 8):** point tracking by template matching (the same
   OpenCV approach Kinovea uses), line calibration, no UI dependencies.
   Checked against sample data from the Kinovea repository.
2. **CLI and REST API:** upload a video, define points, get trajectories as
   JSON, CSV or TRC.
3. **More pieces** as needed: plane calibration, lens distortion, joint angles.

## Related work

Python helpers for reading Kinovea exports (JSON, CSV, KVA), filtering,
joint angles and TRC conversion are planned to live here as `tools/`.

## Contributing

Contributions of any size are welcome: bug reports, tests on real footage, a comparison
with the Kinovea desktop application, better docs, or new features from the pending list in
`docs/STATUS.md`.

1. Open an issue to describe the problem or idea (optional for small fixes).
2. Fork the repository, make the change on a branch and add tests where it makes sense.
3. Run the tests: `dotnet test tests/KinoveaCore.Tests/KinoveaCore.Tests.csproj` for C#,
   `cd pose && pytest` (and the same in `pose-api` and `pose-mcp`) for Python.
4. Open a pull request.

Rules that keep the project healthy: files derived from Kinovea keep the original copyright
header and list the changes; new code is GPL-2.0; do not claim results match Kinovea unless
you compared them; do not commit videos of identifiable people without their consent.

## License

GPL-2.0, same as Kinovea. See `LICENSE` and `NOTICE.md`.
