# kinovea-core-api

Unofficial headless core and REST API extracted from
[Kinovea](https://github.com/Kinovea/Kinovea), the open-source video motion
analysis application for Windows.

Kinovea is a desktop program with no API: its analysis logic lives inside the
user interface. This project aims to pull the useful, interface-free parts out
and expose them as a library, a command line tool and an HTTP API, so they can
be used from scripts, notebooks and other software.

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

## License

GPL-2.0, same as Kinovea. See `LICENSE` and `NOTICE.md`.
