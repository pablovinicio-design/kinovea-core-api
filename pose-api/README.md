# jointpose-api

> **Experimental.** Interfaces can change and results are not validated against Kinovea.
> Improvements are welcome: open an issue or a pull request.

Local HTTP API for [`jointpose`](../pose). Send a video, get angles back.

## Install and run

```
pip install -e "pose[detector]" -e pose-api      # Python 3.10 to 3.12
python -m jointpose_api                          # http://127.0.0.1:5090
```

`JOINTPOSE_HOST` and `JOINTPOSE_PORT` change the address. There is **no authentication**: keep it
on 127.0.0.1. Upload limit 200 MB (`JOINTPOSE_MAX_UPLOAD_MB`). Uploaded videos are written to a
temporary file, analysed and deleted.

## Endpoints

- `GET /health`
- `POST /analyze` (multipart): `video` file; `format` = `json` | `summary` | `csv` | `trc` | `kva`;
  optional `max_frames`, `meters_per_pixel` and `units` (for `trc`).

```
curl -F video=@clip.mp4 -F format=summary -F max_frames=30 http://127.0.0.1:5090/analyze
```

## Tests

```
pip install -e "pose-api[test]" && cd pose-api && pytest
```
