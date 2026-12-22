"""Command line: ``python -m jointpose analyze VIDEO... --out DIR``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import analyze_video, compare_with_reference, to_csv, to_json, to_trc, write_overlay
from .kva import to_kva, video_timing
from .ggb_construction import to_ggb_file
from .geogebra import ggb_frame, ggb_series, physics_csv, points_csv


def _analyze(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for v in args.video:
        v = Path(v)
        an = analyze_video(v, max_frames=args.max_frames, person_box=args.person_box)
        stem = v.stem.replace(" ", "_")
        (out / f"{stem}_angles.csv").write_text(to_csv(an), encoding="utf-8")
        (out / f"{stem}_angles.json").write_text(to_json(an), encoding="utf-8")
        if args.meters_per_pixel:
            (out / f"{stem}.trc").write_text(to_trc(an, args.meters_per_pixel, args.units), encoding="utf-8")
        timing = video_timing(v)
        (out / f"{v.stem}.kva").write_text(to_kva(an, timing=timing)[0], encoding="utf-8")
        (out / f"{v.stem} - editar.kva").write_text(to_kva(an, timing=timing, style="edit")[0], encoding="utf-8")
        _write_geogebra(out, stem, an, args.body_mass, args.height, args.meters_per_pixel)
        to_ggb_file(an, out / f"{stem}.ggb", body_mass_kg=args.body_mass, height_m=args.height)
        if args.overlay:
            write_overlay(v, an, out / f"{stem}_overlay.mp4")
        summaries.append(an.summary())
        print(json.dumps(summaries[-1], ensure_ascii=False), flush=True)
    (out / "summary.json").write_text(json.dumps(summaries, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def _write_geogebra(out, stem, an, body_mass=32.0, height=1.38, mpp=None):
    (out / f"{stem}_points.csv").write_text(points_csv(an), encoding="utf-8")
    (out / f"{stem}_physics.csv").write_text(physics_csv(an, body_mass_kg=body_mass, height_m=height, meters_per_pixel=mpp), encoding="utf-8")
    (out / f"{stem}_geogebra_series.txt").write_text(ggb_series(an), encoding="utf-8")
    lines = []
    for i in range(an.n_frames):
        if an.detected[i]:
            cmd, note = ggb_frame(an, i)
            lines.append(f"# {note}\n{cmd}\n")
    (out / f"{stem}_geogebra_frames.txt").write_text("\n".join(lines), encoding="utf-8")


def _preview(args):
    from .people import preview
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in preview(args.video, frames=args.frames, count=args.count):
        f = out / f"{Path(args.video).stem}_frame{p['frame']}.jpg"
        f.write_bytes(p["jpeg"])
        print(json.dumps({"frame": p["frame"], "image": str(f), "people": p["people"]}))


def _compare(args) -> int:
    an = analyze_video(args.video, max_frames=args.max_frames)
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    print(json.dumps(compare_with_reference(an, ref), indent=1, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="jointpose", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="detect the person and write angles (CSV, JSON, Kinovea KVA, optional TRC and overlay)")
    a.add_argument("video", nargs="+")
    a.add_argument("--out", required=True)
    a.add_argument("--meters-per-pixel", type=float, help="scale; enables TRC output")
    a.add_argument("--units", choices=["m", "mm"], default="mm")
    a.add_argument("--overlay", action="store_true", help="also write a video with the legs drawn on it")
    a.add_argument("--max-frames", type=int)
    a.add_argument("--person-box", type=lambda t: [float(x) for x in t.split(",")],
                   help="x,y,w,h of the person to analyse in the first frame (when several people appear)")
    a.add_argument("--body-mass", type=float, default=32.0, help="kg, for the physics table (default: reference 10-year-old)")
    a.add_argument("--height", type=float, default=1.38, help="m, used to estimate the scale when --meters-per-pixel is not given")
    a.set_defaults(fn=_analyze)

    pv = sub.add_parser("preview", help="save a few frames with a pixel grid and numbered people boxes")
    pv.add_argument("video")
    pv.add_argument("--out", default=".")
    pv.add_argument("--frames", type=lambda t: [int(x) for x in t.split(",")])
    pv.add_argument("--count", type=int, default=4)
    pv.set_defaults(fn=_preview)
    c = sub.add_parser("compare", help="compare with hand measurements: JSON list of {frame, knee_deg}")
    c.add_argument("video")
    c.add_argument("reference")
    c.add_argument("--max-frames", type=int)
    c.set_defaults(fn=_compare)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
