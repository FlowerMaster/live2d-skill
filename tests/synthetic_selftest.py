# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10", "numpy>=1.26"]
# ///
"""Offline self-test: draw a toy character as if NB3 had split it, then run assemble -> rig -> pack.

  uv run tests/synthetic_selftest.py [--serve]
No API key needed. Checks the layer spec, rig curves, .k2d packing and the stage loading.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import forge  # noqa: E402
import imaging as im  # noqa: E402

W = 2048
OUT = ROOT / "tests" / "_out" / "toy"


def layer(draw_fn):
    img = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(img))
    return np.array(img)


SKIN, HAIR, LINE = (252, 222, 204, 255), (190, 196, 230, 255), (60, 40, 50, 255)
CX, FY0, FY1 = 1024, 430, 1130  # face top / chin


def build():
    L = {}
    L["back_hair__back_hair_center"] = layer(lambda d: d.ellipse([600, 300, 1448, 1700], fill=(150, 156, 200, 255)))
    L["body__neck"] = layer(lambda d: d.rectangle([950, 1040, 1098, 1260], fill=(240, 205, 188, 255)))
    L["body__topwear"] = layer(lambda d: d.polygon([(760, 1220), (1288, 1220), (1420, 2047), (628, 2047)], fill=(70, 80, 140, 255)))
    L["head_base__ears"] = layer(lambda d: (d.ellipse([700, 760, 780, 900], fill=SKIN), d.ellipse([1268, 760, 1348, 900], fill=SKIN)))
    L["head_base__face_skin"] = layer(lambda d: d.chord([730, FY0, 1318, FY1 + 260], 180, 360, fill=SKIN) or d.ellipse([730, FY0, 1318, FY1], fill=SKIN))
    L["head_base__nose"] = layer(lambda d: d.line([(1030, 900), (1022, 940)], fill=LINE, width=5))
    L["head_base__mouth_closed"] = layer(lambda d: d.arc([980, 980, 1068, 1020], 20, 160, fill=LINE, width=6))
    L["head_base__eyebrows"] = layer(lambda d: (d.line([(850, 700), (960, 690)], fill=LINE, width=10), d.line([(1088, 690), (1198, 700)], fill=LINE, width=10)))

    def eyes(fill, shrink=0.0, kind="ellipse"):
        def f(d):
            for ex in (905, 1143):
                w, h = 70 * (1 - shrink), 62 * (1 - shrink)
                box = [ex - w, 820 - h, ex + w, 820 + h]
                getattr(d, kind)(box, fill=fill)
        return f

    L["eyes__sclera"] = layer(eyes((255, 255, 255, 255)))
    L["eyes__iris"] = layer(eyes((90, 120, 220, 255), 0.4))
    L["eyes__pupil"] = layer(eyes((30, 30, 60, 255), 0.72))
    L["eyes__highlight"] = layer(lambda d: [d.ellipse([ex - 30, 790, ex - 12, 808], fill=(255, 255, 255, 255)) for ex in (905, 1143)])
    L["eyes__lower_lash"] = layer(lambda d: [d.arc([ex - 70, 760, ex + 70, 884], 30, 150, fill=LINE, width=4) for ex in (905, 1143)])
    L["eyes__upper_lash"] = layer(lambda d: [d.arc([ex - 78, 752, ex + 78, 890], 200, 340, fill=LINE, width=12) for ex in (905, 1143)])
    L["fringe__fringe_center"] = layer(lambda d: d.chord([700, 330, 1348, 900], 180, 360, fill=HAIR))
    return L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sdir = OUT / "split"
    sdir.mkdir(exist_ok=True)
    layers = build()
    order = ["back_hair__back_hair_center", "body__neck", "body__topwear", "head_base__ears", "head_base__face_skin",
             "head_base__nose", "eyes__sclera", "eyes__iris", "eyes__pupil", "eyes__highlight", "eyes__lower_lash",
             "eyes__upper_lash", "head_base__mouth_closed", "head_base__eyebrows", "fringe__fringe_center"]
    comp = np.zeros((W, W, 4), np.float32)
    for k in order:
        im.save(layers[k], sdir / f"{k}.png")
        comp = im.over(comp, layers[k].astype(np.float32))
    portrait = np.clip(comp, 0, 255).astype(np.uint8)
    im.save(portrait, OUT / "portrait.png")
    om = portrait.copy()
    Image.fromarray(om).save(OUT / "_tmp.png")
    om_img = Image.open(OUT / "_tmp.png")
    ImageDraw.Draw(om_img).ellipse([985, 985, 1063, 1060], fill=(120, 40, 60, 255))
    om_img.save(sdir / "open_mouth__open_mouth.png")
    (OUT / "_tmp.png").unlink()
    for p in ("layers.json",):
        (OUT / p).unlink(missing_ok=True)

    meta = forge.step_assemble(OUT)
    model = forge.step_rig(OUT, "toy", "测试角色")
    forge.step_pack(OUT, "toy")
    names = [m["name"] for m in meta]
    assert "口腔" in names and "閉口" in names, names
    c = model["curves"]
    assert c["eyeR"]["iris"][0] < c["eyeL"]["iris"][0], "R must be viewer-left"
    assert len(c["eyeR"]["U"]) == c["eyeR"]["xb"] - c["eyeR"]["xa"] + 1
    data = (OUT / "toy.k2d").read_bytes()
    assert data[:4] == b"K2D1"
    hl = int.from_bytes(data[4:8], "little")
    hdr = json.loads(data[8:8 + hl])
    assert sum(L["len"] for L in hdr["layers"]) == len(data) - 8 - hl
    print("SELFTEST OK:", len(names), "layers ->", OUT / "toy.k2d")
    site = forge.install_site(OUT, "toy", "测试角色")
    if "--serve" in sys.argv:
        forge.serve(site, "toy", 8798, open_browser=False)


if __name__ == "__main__":
    main()
