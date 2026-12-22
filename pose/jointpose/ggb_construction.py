"""A GeoGebra construction where GeoGebra does the maths.

The only data handed to GeoGebra are the joint coordinates measured by the detector, one list
per coordinate (pixels, y axis up), and the frame times. Everything else is a GeoGebra
definition the class can read, change and explain:

* slider ``n`` picks the frame; each joint is ``(Element(xRodillaA, n), Element(yRodillaA, n))``
  scaled by ``escala``;
* ``escala`` (metres per pixel) = 0.246 x ``estatura`` / median shank length in pixels
  (Winter: shank = 0.246 of body height), computed in GeoGebra with ``Median`` and ``Sequence``;
* knee angle = arccos of the dot product over the product of lengths;
* rate of change = difference of angle over difference of time between frames ``n`` and ``n+1``;
* shank weight ``W = 0.0465 masa g``, its components ``W cos(phi)`` and ``W sin(phi)``, the
  moment arm (horizontal distance from the shank centre of mass to the knee) and the torque;
* work of gravity on the shank between frames ``n1`` and ``n2``: ``-m g (h2 - h1)``.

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


def construction_commands(an, body_mass_kg: float = 32.0, height_m: float = 1.38) -> list[str]:
    body = an.body
    n = body.n_frames
    cmds = []
    # 1. Data from the detector (the only input).
    cmds.append("t=" + "{" + ",".join(f"{i / body.fps:.4f}" for i in range(n)) + "}")
    for name, key in POINTS.items():
        xy = body.points[key]
        cmds.append(f"x{name}=" + _num_list(xy[:, 0]))
        cmds.append(f"y{name}=" + _num_list(body.height - xy[:, 1]))
    # 2. Parameters the class can change.
    cmds += [f"n=Slider(1,{n},1)", f"masa={body_mass_kg}", f"estatura={height_m}", "g=9.81",
             "piernaPx=Median(Sequence(sqrt((Element(xRodillaA,k)-Element(xTobilloA,k))^2+(Element(yRodillaA,k)-Element(yTobilloA,k))^2),k,1,Length(t)))",
             "escala=0.246*estatura/piernaPx",
             "suelo=Min(Join(yTobilloA,yTobilloB))"]
    # 3. The skeleton at frame n, in metres, standing on y = 0 (the lowest ankle point is the ground).
    for name in POINTS:
        cmds.append(f"{name}=escala*(Element(x{name},n),Element(y{name},n)-suelo)")
    for a, b in SEGMENTS:
        cmds.append(f"s{a}{b}=Segment({a},{b})")
    # 4. Mathematics. The angle-vs-time graph is drawn to the right of the body:
    # x = xGrafico + time (s), y = angle / 100 (so 1.5 on the axis means 150 degrees).
    cmds.append("xGrafico=escala*Max(Join(xCabeza,xHombro,xCaderaA,xCaderaB,xRodillaA,xRodillaB,xTobilloA,xTobilloB))+0.5")
    for leg in ("A", "B"):
        c, r, t_ = f"Cadera{leg}", f"Rodilla{leg}", f"Tobillo{leg}"
        cmds.append(f"angRodilla{leg}=acos((({c}-{r})*({t_}-{r}))/(Distance({c},{r})*Distance({t_},{r})))/°")
        cmds.append(
            f"listaRodilla{leg}=Sequence(acos(((Element(x{c},k)-Element(x{r},k))*(Element(x{t_},k)-Element(x{r},k))"
            f"+(Element(y{c},k)-Element(y{r},k))*(Element(y{t_},k)-Element(y{r},k)))"
            f"/(sqrt((Element(x{c},k)-Element(x{r},k))^2+(Element(y{c},k)-Element(y{r},k))^2)"
            f"*sqrt((Element(x{t_},k)-Element(x{r},k))^2+(Element(y{t_},k)-Element(y{r},k))^2)))/°,k,1,Length(t))")
        cmds.append(f"graficoRodilla{leg}=Sequence((xGrafico+Element(t,k),Element(listaRodilla{leg},k)/100),k,1,Length(t))")
        cmds.append(f"marcaRodilla{leg}=(xGrafico+Element(t,n),Element(listaRodilla{leg},n)/100)")
        cmds.append(f"razonCambio{leg}=(Element(listaRodilla{leg},n+1)-Element(listaRodilla{leg},n))/(Element(t,n+1)-Element(t,n))")
    cmds.append('tituloGrafico=Text("Ángulo de rodilla vs tiempo (eje y = ángulo/100)",(xGrafico,1.95))')
    # 5. Physics of each shank (pierna).
    cmds += ["mPierna=0.0465*masa", "W=mPierna*g"]
    for leg in ("A", "B"):
        r, t_ = f"Rodilla{leg}", f"Tobillo{leg}"
        cmds += [
            f"CMpierna{leg}={r}+0.433*({t_}-{r})",
            f"phi{leg}=acos((({t_}-{r})*(0,-1))/Distance({r},{t_}))/°",
            f"Wparalelo{leg}=W*cos(phi{leg}°)",
            f"Wperpendicular{leg}=W*sin(phi{leg}°)",
            f"brazo{leg}=abs(x(CMpierna{leg})-x({r}))",
            f"torque{leg}=W*brazo{leg}",
        ]
    cmds += [f"n1=Slider(1,{n},1)", f"n2=Slider(1,{n},1)"]
    for leg in ("A", "B"):
        cmds.append(
            f"trabajo{leg}=-mPierna*g*escala*((Element(yRodilla{leg},n2)+0.433*(Element(yTobillo{leg},n2)-Element(yRodilla{leg},n2)))"
            f"-(Element(yRodilla{leg},n1)+0.433*(Element(yTobillo{leg},n1)-Element(yRodilla{leg},n1))))")
    return cmds


def to_ggb_script(an, **kw) -> str:
    """Commands one per line (paste them into GeoGebra Classic's input bar, or run them with the API)."""
    return "\n".join(construction_commands(an, **kw)) + "\n"


def to_ggb_execute(an, **kw) -> str:
    """The whole construction as one ``Execute[{...}]`` command for the input bar."""
    cmds = construction_commands(an, **kw)
    return "Execute({" + ",".join('"' + c.replace('"', '""') + '"' for c in cmds) + "})"


COLORS = {"A": (194, 65, 12), "B": (15, 118, 110), "body": (60, 60, 70)}


def _style(label: str, exp: str) -> tuple[str, str]:
    """(expression type attribute, element XML) for the objects worth drawing; others are hidden."""
    leg = "A" if label.endswith("A") else "B" if label.endswith("B") else None
    r, g, b = COLORS.get(leg, COLORS["body"])
    if label in POINTS or label.startswith("CMpierna"):
        size = 3 if label in POINTS else 4
        return "point", (f'<element type="point" label="{label}"><show object="true" label="false"/>'
                         f'<objColor r="{r}" g="{g}" b="{b}" alpha="0"/><pointSize val="{size}"/></element>')
    if label.startswith("marcaRodilla"):
        return "point", (f'<element type="point" label="{label}"><show object="true" label="false"/>'
                         f'<objColor r="{r}" g="{g}" b="{b}" alpha="0"/><pointSize val="7"/></element>')
    if exp.startswith("Segment("):
        side = "A" if "A" in label[1:] else "B" if "B" in label[1:] else None
        r, g, b = COLORS.get(side, COLORS["body"])
        return "", (f'<element type="segment" label="{label}"><show object="true" label="false"/>'
                    f'<objColor r="{r}" g="{g}" b="{b}" alpha="0"/><lineStyle thickness="7" type="0"/></element>')
    if label.startswith("graficoRodilla"):
        return "", (f'<element type="list" label="{label}"><show object="true" label="false"/>'
                    f'<objColor r="{r}" g="{g}" b="{b}" alpha="0"/><pointSize val="2"/></element>')
    return "", ""


def _split(cmd: str) -> tuple[str, str]:
    label, exp = cmd.split("=", 1)
    return label, exp


def to_ggb_xml(an, **kw) -> str:
    """geogebra.xml for a .ggb file: every object is defined by its formula; GeoGebra computes the values."""
    from xml.sax.saxutils import escape
    body = an.body
    n = body.n_frames
    # Fit the view: body coordinates in metres (same scale formula as in GeoGebra) plus the graph.
    kx, ky = body.points["knee_A"], body.points["ankle_A"]
    d = np.linalg.norm(kx - ky, axis=1)
    d = d[~np.isnan(d)]
    escala = 0.246 * kw.get("height_m", 1.38) / float(np.median(d)) if d.size else 0.004
    xs = np.concatenate([body.points[k][:, 0] for k in POINTS.values()])
    ys = np.concatenate([body.height - body.points[k][:, 1] for k in POINTS.values()])
    ground = np.nanmin(np.concatenate([body.height - body.points[k][:, 1] for k in ("ankle_A", "ankle_B")]))
    ys = ys - ground
    x0, x1 = np.nanmin(xs) * escala - 0.3, np.nanmax(xs) * escala + 0.5 + n / body.fps + 0.3
    y0, y1 = min(0.0, np.nanmin(ys) * escala) - 0.2, max(1.9, np.nanmax(ys) * escala) + 0.2
    width, height = 900, 600
    scale = min(width / (x1 - x0), height / (y1 - y0))
    head = f"""<?xml version="1.0" encoding="utf-8"?>
<geogebra format="5.0" app="classic">
<euclidianView>
\t<size width="{width}" height="{height}"/>
\t<coordSystem xZero="{-x0 * scale:.1f}" yZero="{y1 * scale:.1f}" scale="{scale:.3f}" yscale="{scale:.3f}"/>
\t<evSettings axes="true" grid="true" gridIsBold="false" pointCapturing="3" rightAngleStyle="1" gridType="3"/>
</euclidianView>
<kernel>
\t<decimals val="2"/>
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
            parts.append(f"""<element type="numeric" label="{label}">
\t<value val="{lo}"/>
\t<slider min="{lo}" max="{hi}" width="300" x="20" y="{20 + 40 * ['n', 'n1', 'n2'].index(label) if label in ('n', 'n1', 'n2') else 20}" fixed="true" horizontal="true" showAlgebra="true" absoluteScreenLocation="true"/>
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
