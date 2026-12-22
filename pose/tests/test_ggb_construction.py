import math
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from jointpose.core import analyze_frames
from jointpose.ggb_construction import construction_commands, key_frames, phases, to_ggb_file, to_ggb_xml
from fakes import pose


def _an(n=12):
    return analyze_frames([pose(i) for i in range(n)], 30, 640, 480)


def test_only_coordinates_are_data_everything_else_is_a_formula():
    cmds = construction_commands(_an())
    data = [c for c in cmds if re.fullmatch(r"[xyt]\w*=\{[-\d.,?]+\}", c)]
    assert len(data) == 1 + 2 * 12                        # times + x,y of 12 points
    formulas = [c for c in cmds if c not in data]
    assert any(c.startswith("angRodillaA_1=acos(") for c in formulas)
    assert any(c.startswith("rodillaA_1=Angle(") for c in formulas)
    assert any(c.startswith("torqueA_1=W*brazoA_1") for c in formulas)
    assert any(c.startswith("razonCambioA_12=") for c in formulas)
    assert "escala=0.246*estatura/piernaPx" in formulas


def test_ggb_file_is_a_valid_zip_with_parseable_xml(tmp_path):
    p = to_ggb_file(_an(), tmp_path / "x.ggb")
    with zipfile.ZipFile(p) as z:
        root = ET.fromstring(z.read("geogebra.xml"))
    labels = [e.get("label") for e in root.iter("expression")]
    assert "angRodillaA_1" in labels and "trabajoB_12" in labels
    sliders = [e for e in root.iter("element") if e.find("slider") is not None]
    assert [e.get("label") for e in sliders] == [f"cuadro_{k}" for k in range(1, len(sliders) + 1)]
    assert 2 <= len(sliders) <= 5
    frames = [f for _, f in phases(_an())]
    assert [int(e.find("value").get("val")) for e in sliders] == [f + 1 for f in frames]
    assert root.find("kernel/angleUnit").get("val") == "degree"


def test_list_formula_matches_python_angle():
    # Evaluate the knee-angle formula exactly as GeoGebra would, from the data lists.
    an = _an()
    cmds = dict(c.split("=", 1) for c in construction_commands(an))
    xs = {k: [float(v) for v in cmds[k][1:-1].split(",")] for k in ("xCaderaA", "yCaderaA", "xRodillaA", "yRodillaA", "xTobilloA", "yTobilloA")}
    i = 5
    v1 = (xs["xCaderaA"][i] - xs["xRodillaA"][i], xs["yCaderaA"][i] - xs["yRodillaA"][i])
    v2 = (xs["xTobilloA"][i] - xs["xRodillaA"][i], xs["yTobilloA"][i] - xs["yRodillaA"][i])
    ang = math.degrees(math.acos((v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2))))
    assert abs(ang - an.body.angles["knee_A"][i]) < 0.2      # data rounded to 0.1 px


def test_key_frames_are_distinct_complete_and_in_time_order():
    an = _an(30)
    f = key_frames(an)
    assert f == sorted(f) and len(set(f)) == len(f) and len(f) == 4
    assert all(b - a >= 3 for a, b in zip(f, f[1:]))


def _run_pose(i, period=20):
    """A runner moving to +x: each leg 40 % of the stride on the ground, then a swing."""
    p = lambda x, y: np.array([float(x), float(y)])
    hip = p(300, 200)
    out = {"nose": p(320, 60), "ear_l": p(300, 55), "ear_r": p(304, 55)}
    for L, shift in (("l", 0.0), ("r", 0.5)):
        ph = (i / period + shift) % 1.0
        if ph < 0.4:                                    # stance: foot sweeps backwards on the ground
            ax, ay, k = 60 - 350 * ph, 400, 25 * (1 - ph / 0.4)
        else:                                           # swing: foot lifts and comes forward
            s_ = (ph - 0.4) / 0.6
            ax, ay, k = -80 + 140 * s_, 400 - 80 * np.sin(np.pi * s_), 70 * np.sin(np.pi * s_)
        ankle = hip + p(ax, ay - 200)
        knee = (hip + ankle) / 2 + p(k, 0)
        out.update({f"hip_{L}": hip.copy(), f"knee_{L}": knee, f"ankle_{L}": ankle,
                    f"heel_{L}": ankle + p(-8, 5), f"foot_index_{L}": ankle + p(20, 8)})
        sh = p(300, 100)
        out.update({f"shoulder_{L}": sh, f"elbow_{L}": sh + p(-10, 50), f"wrist_{L}": sh + p(10, 90),
                    f"index_{L}": sh + p(12, 100)})
    return out


def test_phases_of_a_stride_in_order():
    an = analyze_frames([_run_pose(i) for i in range(40)], 30, 640, 480)
    ph = phases(an)
    assert [n for n, _ in ph] == ["Apoyo", "Transición", "Despegue", "Transición", "Vuelo"]
    f = [i for _, i in ph]
    assert f == sorted(f) and len(set(f)) == 5
    # take-off: the support leg is behind the hips and nearly straight
    cmds = construction_commands(an)
    assert any('Text("3. Despegue' in c for c in cmds)
