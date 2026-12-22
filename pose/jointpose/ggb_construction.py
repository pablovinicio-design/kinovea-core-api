"""A GeoGebra construction where GeoGebra does the maths.

The only data handed to GeoGebra are the joint coordinates measured by the detector, one list
per coordinate (pixels, y axis up), and the frame times. Everything else is a GeoGebra
definition the class can read, change and explain:

* a few key postures (each knee most bent and most extended) are drawn side by side as stick
  figures; slider ``cuadro_k`` is the video frame of figure k, and each joint is
  ``(escala Element(xRodillaA, cuadro_k) + dx_k, escala (Element(yRodillaA, cuadro_k) - suelo_k))``;
* ``escala`` (metres per pixel) = 0.246 x ``estatura`` / median shank length in pixels
  (Winter: shank = 0.246 of body height), computed in GeoGebra with ``Median`` and ``Sequence``;
* knee angle: drawn on the figure with ``Angle`` and computed as arccos of the dot product over
  the product of lengths;
* rate of change = difference of angle over difference of time between consecutive figures;
* shank weight ``W = 0.0465 masa g``, its components ``W cos(phi)`` and ``W sin(phi)``, the
  moment arm (horizontal distance from the shank centre of mass to the knee) and the torque;
* each figure stands on its own lowest ankle (``suelo_k``), so the camera moving does not lift it;
* work of gravity on the shank between consecutive figures: ``-m g (h2 - h1)``.

``construction_commands`` returns the commands in order. ``to_ggb_script`` joins them for
pasting into GeoGebra Classic's input bar (one per line, or wrapped in one ``Execute``).
``to_ggb_file`` writes a .ggb file built from the same commands.
"""
from __future__ import annotations

import math

import numpy as np

# GeoGebra name -> model point
POINTS = {
    "Cabeza": "head", "Hombro": "shoulder_mid",
    "CaderaA": "hip_A", "RodillaA": "knee_A", "TobilloA": "ankle_A",
    "CaderaB": "hip_B", "RodillaB": "knee_B", "TobilloB": "ankle_B",
    "CodoA": "elbow_A", "MunecaA": "wrist_A", "CodoB": "elbow_B", "MunecaB": "wrist_B",
}
SEGMENTS = [("Hombro", "Cabeza"), ("Hombro", "CaderaA"), ("Hombro", "CaderaB"),
            ("CaderaA", "RodillaA"), ("RodillaA", "TobilloA"), ("CaderaB", "RodillaB"), ("RodillaB", "TobilloB"),
            ("Hombro", "CodoA"), ("CodoA", "MunecaA"), ("Hombro", "CodoB"), ("CodoB", "MunecaB")]


def _num_list(values) -> str:
    return "{" + ",".join("?" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{v:.1f}"
                          for v in values) + "}"


SPACING = 1.5          # metres between the figures on the plane
N_POSTURES = 4


def _complete_frames(body) -> list[int]:
    ok = np.ones(body.n_frames, dtype=bool)
    for key in POINTS.values():
        ok &= ~np.isnan(body.points[key]).any(axis=1)
    return [int(i) for i in np.flatnonzero(ok)]


def key_frames(an, k: int = N_POSTURES) -> list[int]:
    """Frames worth drawing as figures: each knee at its most bent and most extended (0-based, in time order)."""
    body = an.body
    good = _complete_frames(body)
    if not good:
        return []
    picks: list[int] = []
    for key in ("knee_A", "knee_B"):
        a = np.asarray(body.angles[key], dtype=float)
        cand = [i for i in good if not np.isnan(a[i])]
        for pick in (min, max):                       # most bent, most extended
            rest = [i for i in cand if all(abs(i - j) >= 3 for j in picks)]
            if rest:
                picks.append(pick(rest, key=lambda i: a[i]))
    for i in np.linspace(good[0], good[-1], k + 2)[1:-1].astype(int):      # fill if a knee was missing
        i = min(good, key=lambda g: abs(g - i))
        if len(picks) < k and all(abs(i - j) >= 3 for j in picks):
            picks.append(i)
    return sorted(picks[:k])


def construction_commands(an, body_mass_kg: float = 32.0, height_m: float = 1.38) -> list[str]:
    """GeoGebra commands: data lists, then one stick figure per key posture, then the maths on each figure."""
    body = an.body
    n = body.n_frames
    frames = key_frames(an)
    cmds = []
    # 1. Data from the detector (the only input).
    cmds.append("t=" + "{" + ",".join(f"{i / body.fps:.4f}" for i in range(n)) + "}")
    for name, key in POINTS.items():
        xy = body.points[key]
        cmds.append(f"x{name}=" + _num_list(xy[:, 0]))
        cmds.append(f"y{name}=" + _num_list(body.height - xy[:, 1]))
    # 2. Parameters the class can change.
    cmds += [f"masa={body_mass_kg}", f"estatura={height_m}", "g=9.81",
             "piernaPx=Median(Sequence(sqrt((Element(xRodillaA,k)-Element(xTobilloA,k))^2+(Element(yRodillaA,k)-Element(yTobilloA,k))^2),k,1,Length(t)))",
             "escala=0.246*estatura/piernaPx",
             "mPierna=0.0465*masa", "W=mPierna*g"]
    # 3. One figure per posture. cuadro_k (a slider) is the video frame; the figure stands on y = 0
    # and is moved sideways so that its hips sit at x = SPACING*(k-1).
    for k, f in enumerate(frames, start=1):
        c = f"cuadro_{k}"
        cmds.append(f"{c}=Slider(1,{n},1)")
        cmds.append(f"dx_{k}={SPACING * (k - 1):g}-escala*(Element(xCaderaA,{c})+Element(xCaderaB,{c}))/2")
        cmds.append(f"suelo_{k}=Min(Element(yTobilloA,{c}),Element(yTobilloB,{c}))")
        for name in POINTS:
            cmds.append(f"{name}_{k}=(escala*Element(x{name},{c})+dx_{k},escala*(Element(y{name},{c})-suelo_{k}))")
        for a, b in SEGMENTS:
            cmds.append(f"s{a}{b}_{k}=Segment({a}_{k},{b}_{k})")
        for leg in ("A", "B"):
            C, R, T = f"Cadera{leg}_{k}", f"Rodilla{leg}_{k}", f"Tobillo{leg}_{k}"
            cmds.append(f"rodilla{leg}_{k}=Angle({C},{R},{T})")                     # the arc drawn on the figure
            cmds.append(f"angRodilla{leg}_{k}=acos((({C}-{R})*({T}-{R}))/(Distance({C},{R})*Distance({T},{R})))/°")
            cmds += [
                f"CMpierna{leg}_{k}={R}+0.433*({T}-{R})",
                f"phi{leg}_{k}=acos((({T}-{R})*(0,-1))/Distance({R},{T}))/°",
                f"Wparalelo{leg}_{k}=W*cos(phi{leg}_{k}°)",
                f"Wperpendicular{leg}_{k}=W*sin(phi{leg}_{k}°)",
                f"brazo{leg}_{k}=abs(x(CMpierna{leg}_{k})-x({R}))",
                f"torque{leg}_{k}=W*brazo{leg}_{k}",
            ]
        x0 = SPACING * (k - 1) - 0.45
        cmds.append(f'titulo_{k}=Text("Postura {k}  (t = "+Element(t,{c})+" s)",({x0:g},-0.12))')
        cmds.append(f'torques_{k}=Text("Torque A: "+torqueA_{k}+"  B: "+torqueB_{k}+" N·m",({x0:g},-0.24))')
    # 4. Between consecutive figures: rate of change of the knee angle and work of gravity on the shank.
    for k in range(1, len(frames)):
        j = k + 1
        for leg in ("A", "B"):
            cmds.append(f"razonCambio{leg}_{k}{j}=(angRodilla{leg}_{j}-angRodilla{leg}_{k})/(Element(t,cuadro_{j})-Element(t,cuadro_{k}))")
            cmds.append(f"trabajo{leg}_{k}{j}=-mPierna*g*(y(CMpierna{leg}_{j})-y(CMpierna{leg}_{k}))")
    return cmds


def to_ggb_script(an, **kw) -> str:
    """Commands one per line (paste them into GeoGebra Classic's input bar, or run them with the API)."""
    return "\n".join(construction_commands(an, **kw)) + "\n"


def to_ggb_execute(an, **kw) -> str:
    """The whole construction as one ``Execute[{...}]`` command for the input bar."""
    cmds = construction_commands(an, **kw)
    return "Execute({" + ",".join('"' + c.replace('"', '""') + '"' for c in cmds) + "})"


COLORS = {"A": (194, 65, 12), "B": (15, 118, 110), "body": (60, 60, 70)}


def _leg_of(label: str):
    base = label.split("_")[0]
    return "A" if base.endswith("A") else "B" if base.endswith("B") else None


def _style(label: str, exp: str) -> tuple[str, str]:
    """(expression type attribute, element XML) for the objects worth drawing."""
    base = label.split("_")[0]
    r, g, b = COLORS.get(_leg_of(label), COLORS["body"])
    color = f'<objColor r="{r}" g="{g}" b="{b}" alpha="0.25"/>'
    if base in POINTS or base.startswith("CMpierna"):
        size = 3 if base in POINTS else 2
        return "point", (f'<element type="point" label="{label}"><show object="true" label="false"/>'
                         f'{color}<pointSize val="{size}"/></element>')
    if exp.startswith("Segment("):
        side = "A" if "A" in base[1:] else "B" if "B" in base[1:] else None
        r, g, b = COLORS.get(side, COLORS["body"])
        return "", (f'<element type="segment" label="{label}"><show object="true" label="false"/>'
                    f'<objColor r="{r}" g="{g}" b="{b}" alpha="0"/><lineStyle thickness="8" type="0"/></element>')
    if exp.startswith("Angle("):
        return "", (f'<element type="angle" label="{label}"><show object="true" label="true"/>{color}'
                    f'<labelMode val="2"/><angleStyle val="1"/><arcSize val="30"/><lineStyle thickness="3" type="0"/></element>')
    if exp.startswith("Text("):
        return "", f'<element type="text" label="{label}"><show object="true" label="true"/><objColor r="40" g="40" b="40" alpha="0"/></element>'
    return "", ""


def _split(cmd: str) -> tuple[str, str]:
    label, exp = cmd.split("=", 1)
    return label, exp


def to_ggb_xml(an, **kw) -> str:
    """geogebra.xml for a .ggb file: every object is defined by its formula; GeoGebra computes the values."""
    from xml.sax.saxutils import escape
    body = an.body
    n = body.n_frames
    frames = key_frames(an)
    kx, ky = body.points["knee_A"], body.points["ankle_A"]
    d = np.linalg.norm(kx - ky, axis=1)
    d = d[~np.isnan(d)]
    escala = 0.246 * kw.get("height_m", 1.38) / float(np.median(d)) if d.size else 0.004
    tops = [(body.height - body.points["head"][f, 1]) - min(body.height - body.points["ankle_A"][f, 1],
                                                               body.height - body.points["ankle_B"][f, 1]) for f in frames]
    top = max(tops) if tops else 1.0
    x0, x1 = -1.1, SPACING * max(len(frames) - 1, 0) + 0.9
    y0, y1 = -0.4, max(1.0, top * escala) + 0.45
    width, height = 1000, 620
    scale = min(width / (x1 - x0), height / (y1 - y0))
    head = f"""<?xml version="1.0" encoding="utf-8"?>
<geogebra format="5.0" app="classic">
<euclidianView>
\t<size width="{width}" height="{height}"/>
\t<coordSystem xZero="{-x0 * scale:.1f}" yZero="{y1 * scale:.1f}" scale="{scale:.3f}" yscale="{scale:.3f}"/>
\t<evSettings axes="true" grid="true" gridIsBold="false" pointCapturing="3" rightAngleStyle="1" gridType="3"/>
</euclidianView>
<kernel>
\t<decimals val="1"/>
\t<angleUnit val="degree"/>
\t<algebraStyle val="0" spreadsheet="0"/>
</kernel>
<construction title="BioMech-Art" author="jointpose" date="">
"""
    parts = [head]
    for cmd in construction_commands(an, **kw):
        label, exp = _split(cmd)
        if exp.startswith("Slider("):
            lo, hi, step = exp[len("Slider("):-1].split(",")
            k = int(label.split("_")[1])
            parts.append(f"""<element type="numeric" label="{label}">
\t<value val="{frames[k - 1] + 1}"/>
\t<slider min="{lo}" max="{hi}" width="160" x="{20 + 200 * (k - 1)}" y="20" fixed="true" horizontal="true" showAlgebra="true" absoluteScreenLocation="true"/>
\t<show object="true" label="true"/>
\t<animation step="{step}" speed="1" type="0" playing="false"/>
</element>
""")
        else:
            typ, element = _style(label, exp)
            type_attr = f' type="{typ}"' if typ else ""
            parts.append(f'<expression label="{label}" exp="{escape(exp, {chr(34): "&quot;"})}"{type_attr}/>\n')
            if element:
                parts.append(element + "\n")
    parts.append("</construction>\n</geogebra>\n")
    return "".join(parts)


def to_ggb_file(an, path, **kw):
    """Write a .ggb file (a zip with geogebra.xml) that opens in GeoGebra Classic, web or desktop."""
    import zipfile
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("geogebra.xml", to_ggb_xml(an, **kw))
    return path
