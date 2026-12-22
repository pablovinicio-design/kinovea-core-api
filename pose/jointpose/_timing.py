"""Child process for ``kva._timing_pyav``: prints the frame timestamps of a video as JSON."""
import json
import sys


def main(path: str) -> dict:
    try:
        import av
    except ImportError:
        return {}
    with av.open(path) as c:
        st = c.streams.video[0]
        tb = st.time_base
        tps = tb.denominator / tb.numerator
        rate = st.average_rate or st.guessed_rate
        fps = float(rate) if rate else 0.0
        stamps = []
        for f in c.decode(st):
            t = f.pts if f.pts is not None else f.dts
            if t is None:
                return {}
            stamps.append(int(t))
        start = (c.start_time or 0) / 1_000_000          # AV_TIME_BASE
    if not stamps or fps <= 0:
        return {}
    return {"timestamps": stamps, "ts_per_frame": tps / fps, "first": max(int(round(start * tps)), 0),
            "source": "pyav"}


if __name__ == "__main__":
    try:
        print(json.dumps(main(sys.argv[1])))
    except Exception:
        print("{}")
