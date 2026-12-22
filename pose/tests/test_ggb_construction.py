import math
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from jointpose.core import analyze_frames
from jointpose.ggb_construction import construction_commands, key_frames, to_ggb_file, to_ggb_xml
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
    assert 2 <= len(sliders) <= 4
    frames = key_frames(_an())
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
