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
             "escala=0.246*estatura/piernaPx"]
    # 3. The skeleton at frame n, in metres.
    for name in POINTS:
        cmds.append(f"{name}=escala*(Element(x{name},n),Element(y{name},n))")
    for a, b in SEGMENTS:
        cmds.append(f"s{a}{b}=Segment({a},{b})")
    # 4. Mathematics.
    for leg in ("A", "B"):
        c, r, t_ = f"Cadera{leg}", f"Rodilla{leg}", f"Tobillo{leg}"
        cmds.append(f"angRodilla{leg}=acos((({c}-{r})*({t_}-{r}))/(Distance({c},{r})*Distance({t_},{r})))/°")
        cmds.append(
            f"listaRodilla{leg}=Sequence(acos(((Element(x{c},k)-Element(x{r},k))*(Element(x{t_},k)-Element(x{r},k))"
            f"+(Element(y{c},k)-Element(y{r},k))*(Element(y{t_},k)-Element(y{r},k)))"
            f"/(sqrt((Element(x{c},k)-Element(x{r},k))^2+(Element(y{c},k)-Element(y{r},k))^2)"
            f"*sqrt((Element(x{t_},k)-Element(x{r},k))^2+(Element(y{t_},k)-Element(y{r},k))^2)))/°,k,1,Length(t))")
        cmds.append(f"graficoRodilla{leg}=Sequence((Element(t,k),Element(listaRodilla{leg},k)/100),k,1,Length(t))")
        cmds.append(f"razonCambio{leg}=(Element(listaRodilla{leg},n+1)-Element(listaRodilla{leg},n))/(Element(t,n+1)-Element(t,n))")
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
