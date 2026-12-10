# Copyright (c) 2026 live2d-skill contributors
# SPDX-License-Identifier: MIT
"""Regression tests using copies of the offline toy and mock outputs."""

import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "_out"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture(out, source, *, perceive=True):
    shutil.copytree(OUT / source / "model", out / "model")
    if perceive and (OUT / source / "perceive").is_dir():
        shutil.copytree(OUT / source / "perceive", out / "perceive")
    return read_json(out / "model" / "model.json")


def write_model(out, model):
    (out / "model" / "model.json").write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")


def run(*args):
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def convert(out):
    run("uv", "run", "scripts/rig2.py", "--out", str(out))
    return read_json(out / "rig" / "rig.json")


def layers_by_id(rig):
    return {part["id"]: part for part in rig["layers"]}


def test_toy_schema_and_legacy_mapping(tmp_path):
    original = fixture(tmp_path, "toy")
    rig = convert(tmp_path)
    required = {"format", "canvas", "view", "head", "features", "curves", "skeleton", "defaults", "layers", "perception"}
    assert required <= rig.keys()
    assert rig["format"] == "live2d-skill-rig/1"
    assert rig["canvas"] == original["size"]
    assert rig["curves"] == original["curves"]
    assert rig["defaults"] == {"browShow": 0.45}
    assert rig["head"]["headR"] == max(original["curves"]["face"]["R"])
    face = original["curves"]["face"]
    assert rig["head"]["chinY"] == face["y0"] + len(face["R"])
    assert rig["features"]["eyeR"]["center"] == original["curves"]["eyeR"]["iris"]
    assert rig["features"]["nose"]["center"]
    assert rig["perception"] == {"part_seg": "../perceive/part_seg.png"}
    assert rig["view"]["cx"] == original["view"]["cx"]
    assert rig["view"]["halfH"] > 0 and rig["view"]["halfW"] > 0
    assert rig["view"]["bottomClipped"] is True
    assert rig["motion"]["collarSource"] == "clothing_overlap"
    assert rig["head"]["chinY"] < rig["motion"]["collarY"] < rig["motion"]["bottomStartY"] < rig["canvas"][1]
    assert max(rig["headSurface"]["halfWidths"]) <= 1
    assert not any("depthResiduals" in layer["mesh"] for layer in rig["layers"])

    layers = layers_by_id(rig)
    assert len(layers) == len(rig["layers"]) == len(original["layers"]) + 1
    assert layers["ear_r"]["group"] == layers["ear_l"]["group"] == "head_back"
    assert layers["ear_r"]["x"] < layers["ear_l"]["x"]
    assert layers["ear_r"]["sourceIndex"] == layers["ear_l"]["sourceIndex"]
    assert layers["face_skin"]["maskWrite"] == ["B"]
    assert layers["neck_chest"]["maskWrite"] == ["A"]
    assert layers["hair_bangs"]["maskWrite"] == ["G"]
    assert layers["eye_r_sclera"]["maskWrite"] == ["R"]
    assert layers["eye_r_iris"]["maskWrite"] == ["R"]
    for layer_id in ("eye_r_iris", "eye_l_pupil", "eye_l_highlight"):
        assert layers[layer_id]["clipBy"] == "R"
    assert layers["brow_r"]["overHairPass"] is True
    assert layers["mouth_cavity"]["visible"] is False

    fields = {"id", "role", "group", "zOrder", "parent", "side", "sourceIndex", "clipBy", "maskWrite",
              "overHairPass", "visible", "blend", "opacity", "src", "x", "y", "w", "h", "mesh", "restFillPixels"}
    assert [p["zOrder"] for p in rig["layers"]] == list(range(len(layers)))
    for part in layers.values():
        assert fields <= part.keys()
        assert re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", part["id"])
        assert part["parent"] in rig["skeleton"]
        assert 1 <= part["mesh"]["cols"] <= 64 and 1 <= part["mesh"]["rows"] <= 64
        with (tmp_path / "rig" / part["src"]).open("rb") as image:
            header = image.read(24)
        assert header[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", header[16:24]) == (part["w"], part["h"])
    for node in rig["skeleton"]:
        visited = set()
        while node is not None:
            assert node not in visited
            visited.add(node)
            node = rig["skeleton"][node]["parent"]


def test_mock_schema_and_fringe_shadow(tmp_path):
    original = fixture(tmp_path, "mock")
    rig = convert(tmp_path)
    assert rig["curves"] == original["curves"]
    assert len(rig["layers"]) == len(original["layers"]) + 1
    layers = layers_by_id(rig)
    assert layers["hair_bangs_center"]["maskWrite"] == ["G"]
    assert layers["hair_bangs_center"]["group"] == "front_hair"
    shadows = [part for part in rig["layers"] if part["role"] == "bangs_shadow"]
    assert len(shadows) == 1
    assert shadows[0]["clipBy"] == "B" and shadows[0]["visible"] is True
    assert layers["face_skin"]["zOrder"] < shadows[0]["zOrder"] < layers["hair_bangs_center"]["zOrder"]
    assert "depth" in rig["perception"]
    assert layers["hair_bangs_center"]["depthBand"] > layers["face_skin"]["depthBand"] > layers["ear_r"]["depthBand"]
    assert layers["hair_back_center"]["depthBand"] < layers["ear_r"]["depthBand"]


def test_missing_entries_and_textures_and_unknown_groups(tmp_path):
    model = fixture(tmp_path, "mock", perceive=False)
    layer_dir = tmp_path / "model" / "parts"
    absent = {"耳", "前髪1", "前髪1影", "口腔", "首"}
    model["layers"] = [p for p in model["layers"] if p["name"] not in absent]
    (layer_dir / next(p["src"] for p in model["layers"] if p["name"] == "眉L")).unlink()
    source = next(p for p in model["layers"] if p["name"] == "上衣")
    groups = {"頭/前髪/new": "front_hair", "頭/new": "face", "上半身/腕/new": "body", "new": "body"}
    start = len(model["layers"])
    for index, path in enumerate(groups):
        model["layers"].append({**source, "name": f"unknown {index}", "path": path,
                                "blend": "add", "opacity": 0.27})
    write_model(tmp_path, model)
    rig = convert(tmp_path)
    layers = layers_by_id(rig)
    assert not {"ear_r", "ear_l", "hair_bangs_center", "brow_l", "mouth_cavity", "neck_chest"} & layers.keys()
    assert rig["perception"] == {}
    assert layers["eye_l_iris"]["visible"] is True
    for index, group in enumerate(groups.values(), start):
        part = layers[f"extra_{index}"]
        assert part["group"] == part["parent"] == group
        assert part["role"] == "extra" and part["sourceIndex"] == index
        assert part["visible"] and part["blend"] == "add" and part["opacity"] == 0.27
        assert part["clipBy"] is None and part["maskWrite"] == []


def pixel_case(case, out):
    # uv supplies the image libraries in the worker, including when pytest is the only outer dependency.
    run("uv", "run", "--with", "numpy>=1.26", "--with", "pillow>=10", "python", __file__, case, str(out))


def test_connected_and_asymmetric_bilateral_parts(tmp_path):
    fixture(tmp_path, "toy")
    pixel_case("bilateral", tmp_path)


def test_back_head_and_sclera_repairs_are_invisible_at_rest(tmp_path):
    fixture(tmp_path, "mock")
    pixel_case("repairs", tmp_path)


def test_denoise_preserves_soft_feather_and_opaque_edges(tmp_path):
    fixture(tmp_path, "toy")
    pixel_case("denoise", tmp_path)


def test_motion_rig_detects_collar_and_uses_visible_depth(tmp_path):
    fixture(tmp_path, "toy")
    pixel_case("motion_rig", tmp_path)


def test_pose_metrics_track_old_openings_and_find_new_seams(tmp_path):
    pixel_case("metrics", tmp_path)


def test_stage_pose_api_and_pointer_follow(tmp_path):
    fixture(tmp_path, "toy")
    pixel_case("stage", tmp_path)


def test_face_parameters_idle_and_metrics(tmp_path):
    fixture(tmp_path, "toy")
    pixel_case("face", tmp_path)


def test_physics_step_swing_and_rest(tmp_path):
    fixture(tmp_path, "mock")
    pixel_case("physics", tmp_path)


def test_face_without_mouth_cavity(tmp_path):
    model = fixture(tmp_path, "mock")
    model["layers"] = [p for p in model["layers"] if p["name"] != "口腔"]
    write_model(tmp_path, model)
    pixel_case("face_no_cavity", tmp_path)


def put_part(out, model, name, path, x, y, image, *, opacity=1, at=None):
    src = f"test_{len(list((out / 'model' / 'parts').glob('test_*.png')))}.png"
    image.save(out / "model" / "parts" / src)
    entry = {"name": name, "path": path, "src": src, "x": x, "y": y,
             "w": image.width, "h": image.height, "opacity": opacity, "blend": "normal"}
    for i, old in enumerate(model["layers"]):
        if old["name"] == name:
            model["layers"][i] = entry
            return
    model["layers"].insert(len(model["layers"]) if at is None else at, entry)


def on_canvas(out, layer, canvas, *, source=False):
    from PIL import Image

    path = out / ("model/parts" if source else "rig") / layer["src"]
    image = Image.new("RGBA", canvas)
    with Image.open(path) as part:
        image.paste(part, (layer["x"], layer["y"]))
    return image


def check_bilateral(out):
    import numpy as np
    from PIL import Image, ImageDraw

    model = read_json(out / "model" / "model.json")
    cx = int(model["curves"]["face"]["cx"])
    y = model["curves"]["face"]["y0"]
    pair = Image.new("RGBA", (64, 36))
    draw = ImageDraw.Draw(pair)
    draw.ellipse((1, 3, 20, 30), fill=(120, 88, 200, 255))
    draw.ellipse((46, 24, 51, 30), fill=(90, 62, 174, 255))
    put_part(out, model, "耳", "頭/耳", cx - 32, y, pair)
    put_part(out, model, "耳飾", "頭/耳飾", cx - 32, y, pair)
    connected = Image.new("RGBA", (56, 12), (140, 56, 100, 255))
    put_part(out, model, "お団子", "結び髪", cx - 28, y, connected)
    single = Image.new("RGBA", (12, 13), (140, 56, 100, 255))
    put_part(out, model, "お団子L", "結び髪", cx + 36, y, single)
    write_model(out, model)
    rig = convert(out)
    layers = layers_by_id(rig)
    for stem in ("ear", "earring"):
        right, left = layers[f"{stem}_r"], layers[f"{stem}_l"]
        assert right["w"] > left["w"] and right["x"] < cx < left["x"]
        right_image = on_canvas(out, right, rig["canvas"])
        left_image = on_canvas(out, left, rig["canvas"])
        assert not np.any((np.asarray(right_image)[..., 3] > 0) & (np.asarray(left_image)[..., 3] > 0))
        original = model["layers"][right["sourceIndex"]]
        np.testing.assert_array_equal(Image.alpha_composite(right_image, left_image),
                                      on_canvas(out, original, rig["canvas"], source=True))
    assert {p["id"] for p in rig["layers"] if p["role"] == "bun"} == {"bun", "bun_l"}
    assert layers["bun"]["side"] is None and layers["bun_l"]["side"] == "l"


def check_repairs(out):
    import numpy as np
    from PIL import Image, ImageDraw

    model = read_json(out / "model" / "model.json")
    face = model["curves"]["face"]
    cap = Image.new("RGBA", (120, 96))
    draw = ImageDraw.Draw(cap)
    draw.rectangle((0, 0, 11, 95), fill=(40, 41, 67, 255))
    draw.rectangle((108, 0, 119, 95), fill=(40, 41, 67, 255))
    put_part(out, model, "後頭部", "後ろ髪", int(face["cx"]) - 60, face["y0"] - 20, cap, at=1)
    for side, opacity in (("R", 1), ("L", 0.6)):
        cx, cy = map(int, model["curves"][f"eye{side}"]["iris"])
        sclera = Image.new("RGBA", (32, 24), (254, 252, 241, 255))
        iris = Image.new("RGBA", (24, 28), (100, 125, 152, 255))
        put_part(out, model, f"白目{side}", f"頭/顔/瞳{side}", cx - 16, cy - 6, sclera)
        put_part(out, model, f"瞳ベース{side}", f"頭/顔/瞳{side}", cx - 12, cy - 22, iris, opacity=opacity)
    write_model(out, model)
    rig = convert(out)
    layers = layers_by_id(rig)
    for patched, cover in (("hair_back_cap", "face_skin"), ("eye_r_sclera", "eye_r_iris")):
        part = layers[patched]
        original = on_canvas(out, model["layers"][part["sourceIndex"]], rig["canvas"], source=True)
        converted = on_canvas(out, part, rig["canvas"])
        occluder = on_canvas(out, layers[cover], rig["canvas"])
        before, after = np.asarray(original)[..., 3], np.asarray(converted)[..., 3]
        filled = (before == 0) & (after == 255)
        assert filled.sum() == part["restFillPixels"] > 0
        assert np.all(np.asarray(occluder)[..., 3][filled] == 255)
        np.testing.assert_array_equal(Image.alpha_composite(original, occluder),
                                      Image.alpha_composite(converted, occluder))
    assert layers["eye_l_sclera"]["restFillPixels"] == 0
    assert np.asarray(on_canvas(out, layers["hair_back_cap"], rig["canvas"]))[
        face["y0"] - 1, int(face["cx"]), 3] == 0


def check_denoise(out):
    import numpy as np
    from PIL import Image

    model = read_json(out / "model" / "model.json")
    cx = int(model["curves"]["face"]["cx"])
    y = model["curves"]["face"]["y0"]
    for name, peak in (("unknown matte", 255), ("頬", 64)):
        pixels = np.zeros((40, 64, 4), dtype=np.uint8)
        pixels[10:26, 6:22] = (140, 60, 80, peak)
        pixels[12:24, 22:24] = (128, 77, 90, 4)
        pixels[14:22, 24:26] = (128, 77, 90, 1)
        pixels[35, 60] = (128, 77, 90, 5)
        put_part(out, model, name, "頭/顔/輪郭", cx, y, Image.fromarray(pixels))
    write_model(out, model)
    rig = convert(out)
    effects = [p for p in rig["layers"] if p["sourceIndex"] >= len(model["layers"]) - 2]
    assert len(effects) == 2
    for part in effects:
        original = np.asarray(on_canvas(out, model["layers"][part["sourceIndex"]], rig["canvas"], source=True))
        actual = np.asarray(on_canvas(out, part, rig["canvas"]))
        np.testing.assert_array_equal(actual[y+10:y+26, cx+6:cx+26], original[y+10:y+26, cx+6:cx+26])
        assert actual[y+35, cx+60, 3] == 0


def check_motion_rig(out):
    import numpy as np
    from PIL import Image, ImageDraw

    sys.path.insert(0, str(ROOT / "scripts"))
    from rig2 import Part, Spec, depth_residuals, top_surface

    model = read_json(out / "model" / "model.json")
    face = model["curves"]["face"]
    chin = face["y0"] + len(face["R"])
    neck = Image.new("RGBA", (200, 160))
    draw = ImageDraw.Draw(neck)
    draw.rectangle((78, 0, 122, 84), fill=(251, 213, 170, 255))
    draw.rectangle((0, 85, 199, 159), fill=(251, 213, 170, 255))
    y = chin - 20
    put_part(out, model, "首", "上半身/首", int(face["cx"]) - 100, y, neck)
    model["motion"] = {"limits": {"yaw": [-17, 22]}}
    write_model(out, model)
    rig = convert(out)
    assert rig["motion"]["limits"]["yaw"] == [-17, 22]
    assert rig["motion"]["collarSource"] == "neck_width"
    collar = rig["motion"]["collarY"]
    assert abs(collar - (y + 85)) < 0.05 * rig["head"]["headR"]
    assert collar in layers_by_id(rig)["neck_chest"]["mesh"]["y"]
    assert rig["skeleton"]["head"]["pivotZ"] < 0 and rig["skeleton"]["torso"]["pivotZ"] < 0
    assert rig["motion"]["torsoPerspective"] is True
    layers = layers_by_id(rig)
    assert "skinProfile" not in layers["hair_bangs"]
    hair = layers["hair_back"]
    assert hair["skinProfile"] == "hair"
    blend = rig["motion"]["hairBlend"]
    radius = rig["head"]["headR"]
    for boundary in (chin + blend["headUntil"] * radius, chin + blend["torsoFrom"] * radius):
        assert any(abs(boundary - row) < 0.001 for row in hair["mesh"]["y"])

    base = np.full((32, 40, 4), 255, dtype=np.uint8)
    front = base[:, :24].copy()
    parts = [
        Part(Spec("rear", "back_hair", "back_hair"), None, 0, 0, 0, base, 1, "normal", True),
        Part(Spec("front", "bangs", "front_hair"), None, 1, 0, 0, front, 1, "normal", True),
    ]
    depth = np.full((32, 40), 60, dtype=np.uint8)
    depth[:, 8:15] = 200
    depth[:, 30:37] = 195
    owners = top_surface(parts, [40, 32])
    xs, ys = np.arange(0, 41, 2), np.arange(0, 33, 2)
    residual = np.asarray(depth_residuals(parts[0], 0, xs, ys, owners, depth, 32)).reshape(len(ys), len(xs))
    assert not np.any(residual[:, xs < 24])
    assert np.any(residual[:, xs >= 24])
    assert abs(residual).max() <= 0.055


def check_metrics(_out):
    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts"))
    from engine_check import enclosed_holes, hole_counts, motion_checks, rest_constraints, rest_openings, seam_pixels

    rig = {
        "canvas": [48, 48], "head": {"center": [24, 24], "headR": 12},
        "motion": {"bottomStartY": None, "torsoDepth": 0.45}, "layers": [],
    }
    rest = np.zeros((48, 48), dtype=np.uint8)
    rest[5:40, 4:36] = 255
    rest[11:14, 12:15] = 0
    rest_labels, raw = rest_openings(rest)
    assert raw == 9
    posed = np.roll(rest, 6, axis=1)
    posed[22:25, 27:30] = 0
    projection = [1, 0, 0, 0, 1, 0, 0.5, 0]
    assert hole_counts(posed, rest_labels, rig, {"torsoProjection": projection}) == (9, 0, 18)

    rest[27:36, 10:19] = 0
    rest[31, 4:10] = 0
    labels, raw = rest_openings(rest)
    assert raw == 9 and labels[31, 15] and labels[31, 25] == 0
    posed = rest.copy()
    posed[31, 7:10] = 255
    posed[27:30, 25:28] = 0
    body = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert hole_counts(posed, labels, rig, {"torsoProjection": projection, "torsoHomography": body})[:2] == (9, 0)

    movement = {"faceFeatures": [0.5, 0], "headOutline": [0.3, 0], "longHairUpper": [0.24, 0],
                "longHairLower": [0.15, 0], "topwear": [0.10, 0], "lowerGarment": None, "sleeve": None}
    assert all(motion_checks("yaw", 26, movement).values())
    assert not motion_checks("yaw", -26, movement)["headOutline"]
    assert not motion_checks("yaw", 26, movement | {"longHairLower": [0.07, 0]})["longHairLower"]

    # A breathing lift moves an authored opening; the transport through the
    # published field matches it to the rest opening instead of reporting a hole.
    lifted = rest.copy()
    lifted[:, :] = np.roll(rest, -3, axis=0)
    field = {"lift": 3.0, "widen": 0.0, "collar": 60.0, "low": 80.0, "cx": 24.0, "neck": 4.0}
    frame = {"torsoProjection": [1, 0, 0, 0, 1, 0, 0, 0], "torsoHomography": body}
    assert hole_counts(lifted, labels, rig, frame | {"breathField": field})[0] == 0

    neutral = np.zeros((48, 48, 2), dtype=np.uint8)
    neutral[12:34, 12:24, 0] = 255
    neutral[12:34, 24:36, 1] = 255
    alpha = neutral.max(axis=2)
    contact = rest_constraints(alpha, neutral)
    assert seam_pixels(alpha, neutral, contact, rig, [1, 0, 0, 0, 1, 0, 0, 0]) == 0
    separated = neutral.copy()
    separated[12:23, 24, 1] = 0
    assert seam_pixels(separated.max(axis=2), separated, contact, rig, [1, 0, 0, 0, 1, 0, 0, 0]) == 10
    assert not enclosed_holes(separated.max(axis=2) >= 8).any()


FACE_SCRIPT = """(async () => {
    const renderer = await (await import('/engine/stage.js')).stageReady;
    const stage = window.__stage;
    const reset = () => {
        for (const [k, v] of Object.entries({ blink: 0, eyeOpenL: 1, eyeOpenR: 1, gazeX: 0, gazeY: 0,
            mouthOpen: 0, brow: 0, breath: 0 })) stage.setParam(k, v);
        stage.setPose({});
    };
    const measure = async (values) => {
        reset();
        for (const [k, v] of Object.entries(values)) stage.setParam(k, v);
        const png = await stage.capturePNG();
        return { png, ...renderer.measureFace(8) };
    };
    const neutral = await stage.capturePNG();
    const out = { rest: await measure({}) };
    for (const [name, values] of Object.entries(CASES)) out[name] = await measure(values);
    let invalid = false;
    try { stage.setParam("wink", 1); } catch (error) { invalid = error instanceof TypeError; }
    reset();
    out.invalid = invalid;
    out.reset = neutral === await stage.capturePNG();
    out.lids = renderer.layers.filter(({ part }) => part.role === "sclera").map(({ part }) => part.mesh.cols);
    return out;
})()"""


def check_face(out):
    sys.path.insert(0, str(ROOT / "scripts"))
    from engine_check import browser_stage

    rig = convert(out)
    cases = {"closed": {"blink": 1}, "wink": {"eyeOpenR": 0}, "half": {"blink": 0.5},
             "corner": {"gazeX": 1, "gazeY": -1}, "far": {"gazeX": 3, "gazeY": 3}, "mouth": {"mouthOpen": 1},
             "brow": {"brow": 1}, "breath": {"breath": 1}}
    with browser_stage(out / "rig", 720, 720) as (chrome, session, _version):
        result = chrome.evaluate(session, FACE_SCRIPT.replace("CASES", json.dumps(cases)))
        rest = result["rest"]
        assert result["invalid"] and result["reset"]
        assert all(cols >= 8 for cols in result["lids"])
        assert rest["eyeContent"] > 0 and rest["mouthCavity"] == 0 and rest["mouthClosed"] > 0
        assert result["closed"]["eyeContent"] == 0 and result["closed"]["flippedTriangles"] == 0
        assert 0.3 < result["wink"]["eyeContent"] / rest["eyeContent"] < 0.7
        assert all(abs(r - 1) < 0.01 for r in result["half"]["irisAspectRatio"].values())
        for name in ("corner", "far"):
            assert result[name]["irisOutsideMask"] == 0
            assert result[name]["eyeMask"] <= rest["eyeMask"]
            assert result[name]["png"] != rest["png"]
        assert result["mouth"]["mouthClosed"] == 0 and result["mouth"]["mouthCavity"] > 0
        for name in ("brow", "breath"):
            assert result[name]["png"] != rest["png"]

        # The autonomous motion runs on its own and stops for repeatable captures.
        live = chrome.evaluate(session, """(async () => {
            const stage = window.__stage;
            stage.setParam("idle", 1);
            const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
            const states = [];
            for (let i = 0; i < 12; i++) { await wait(400); states.push(stage.state()); }
            stage.setParam("idle", 0);
            stage.setPose({});
            // The swing the idle motion left behind settles on its own; drop it for a repeatable capture.
            stage.resetPhysics();
            const a = await stage.capturePNG();
            await wait(300);
            return { states, stable: a === await stage.capturePNG(), after: stage.state() };
        })()""", timeout=60)
        states = live["states"]
        assert live["stable"]
        assert len({round(state["pose"]["yaw"], 3) for state in states}) > 3
        assert max(state["face"]["breath"] for state in states) > 0.5
        assert min(state["face"]["breath"] for state in states) < 0.5
        assert live["after"]["pose"] == {"yaw": 0, "pitch": 0, "roll": 0}
        assert live["after"]["face"]["openR"] == 1 and live["after"]["face"]["breath"] == 0

        # Pointer follow still turns the head while the idle layer is on, and the eyes lead it.
        chrome.evaluate(session, "window.__stage.setParam('idle', 1)")
        chrome.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 700, "y": 360}, session)
        followed = chrome.evaluate(session, """(async () => {
            await new Promise((resolve) => setTimeout(resolve, 900));
            return window.__stage.state();
        })()""")
        assert followed["pose"]["yaw"] > 15 and followed["face"]["gazeX"] > 0.2


def check_physics(out):
    sys.path.insert(0, str(ROOT / "scripts"))
    from engine_check import browser_stage

    convert(out)
    with browser_stage(out / "rig", 720, 720) as (chrome, session, _version):
        result = chrome.evaluate(session, """(async () => {
            const renderer = await (await import('/engine/stage.js')).stageReady;
            const stage = window.__stage;
            const still = await stage.capturePNG();
            const hair = renderer.layers.find(({ part }) => part.role === "back_hair");
            const tipIndex = hair.positions.length - 2;
            // A pose jump without stepping does not start the swing.
            stage.setPose({ yaw: 26 });
            stage.setPose({});
            const jumpRest = renderer.physics.resting && still === await stage.capturePNG();
            const run = () => {
                stage.resetPhysics();
                const tips = [];
                for (let i = 0; i < 40; i++) {
                    stage.setPose({ yaw: 26 * Math.sin(i / 4) });
                    stage.step(1000 / 60);
                    tips.push(hair.positions[tipIndex]);
                }
                return tips;
            };
            const first = run(), second = run();
            const swing = renderer.physics.tips().find((chain) => chain.kind === "hair").tip[0];
            stage.setParam("physics", 0);
            stage.setPose({ yaw: 26 * Math.sin(39 / 4) });
            const off = Array.from(hair.positions);
            stage.setParam("physics", 1);
            const on = Array.from(hair.positions);
            stage.setPose({});
            for (let i = 0; i < 600; i++) stage.step(1000 / 60);
            const settled = renderer.physics.resting && still === await stage.capturePNG();
            let invalid = false;
            try { stage.step(-1); } catch (error) { invalid = error instanceof TypeError; }
            return { jumpRest, same: JSON.stringify(first) === JSON.stringify(second), swing,
                changed: off.some((v, i) => v !== on[i]), settled, invalid,
                kinds: renderer.physics.chains.map((chain) => chain.kind),
                hairLayers: renderer.physics.chains.filter((c) => c.kind === "hair").flatMap((c) => c.layers.map(({ part }) => part.role)) };
        })()""", timeout=60)
    assert result["jumpRest"] and result["same"] and result["changed"] and result["settled"] and result["invalid"]
    assert abs(result["swing"]) > 0.02
    assert "hair" in result["kinds"] and "ear" in result["kinds"]
    assert "bangs" not in result["hairLayers"]


def check_face_no_cavity(out):
    sys.path.insert(0, str(ROOT / "scripts"))
    from engine_check import browser_stage

    rig = convert(out)
    assert not any(layer["role"] == "mouth_cavity" for layer in rig["layers"])
    with browser_stage(out / "rig", 720, 720) as (chrome, session, _version):
        result = chrome.evaluate(session, FACE_SCRIPT.replace("CASES", json.dumps({"mouth": {"mouthOpen": 1}})))
        assert result["reset"]
        assert result["mouth"]["mouthClosed"] > 0 and result["mouth"]["mouthCavity"] == 0
        # With nothing to reveal, the closed mouth stays as authored.
        assert result["mouth"]["png"] == result["rest"]["png"]


def check_stage(out):
    sys.path.insert(0, str(ROOT / "scripts"))
    from engine_check import browser_stage

    rig = convert(out)
    bottom = rig["canvas"][1]
    cloth = layers_by_id(rig)["topwear"]
    base = [cloth["x"] + cloth["w"] / 2, bottom]
    joint = [base[0], rig["motion"]["collarY"] + 10]
    radius = rig["head"]["headR"]
    samples = {"hem": {"layer": "topwear", "at": base}, "cloth": {"layer": "topwear", "at": joint},
               "skin": {"layer": "neck_chest", "at": joint},
               "near": {"layer": "topwear", "at": [joint[0] - 0.6 * radius, joint[1]]},
               "far": {"layer": "topwear", "at": [joint[0] + 0.6 * radius, joint[1]]}}
    with browser_stage(out / "rig", 720, 720) as (chrome, session, _version):
        result = chrome.evaluate(session, f"""(async () => {{
            const renderer = await (await import('/engine/stage.js')).stageReady;
            const stage = window.__stage;
            const neutral = await stage.capturePNG();
            stage.setPose({{ yaw: 18, pitch: 6, roll: 8 }});
            const first = await stage.capturePNG();
            const stable = first === await stage.capturePNG();
            const pose = renderer.measurePose({json.dumps(samples)});
            stage.setPose({{ yaw: 26 }});
            const turned = renderer.measurePose({json.dumps(samples)}).points;
            const hair = renderer.byId.get("hair_back");
            const stride = hair.part.mesh.cols + 1;
            const weights = Array.from({{ length: hair.part.mesh.rows + 1 }}, (_, row) => [
                hair.rest[2 * row * stride + 1],
                hair.binding.headWeights[row * stride],
                hair.binding.headWeights[(row + 1) * stride - 1],
            ]);
            stage.setPose({{ pitch: -22 }});
            const down = renderer.measurePose();
            stage.setPose({{}});
            return {{ changed: first !== neutral, stable, neutral: neutral === await stage.capturePNG(),
                pose, turned, weights, down }};
        }})()""")
        assert result["changed"] and result["stable"] and result["neutral"]
        pose = result["pose"]
        assert pose["effectivePose"] == {"yaw": 18, "pitch": 6, "roll": 8}
        assert pose["flippedTriangles"] == 0
        assert pose["points"]["hem"] == base
        assert all(abs(a - b) < 0.001 for a, b in zip(pose["points"]["cloth"], pose["points"]["skin"]))
        turned = result["turned"]
        assert turned["hem"] == base
        assert turned["cloth"][0] - joint[0] > 0.1 * radius
        assert turned["cloth"][0] - turned["near"][0] > turned["far"][0] - turned["cloth"][0]
        weights = result["weights"]
        assert weights[0][1] == 1 and weights[-1][1] == 0
        assert any(0 < weight < 1 for _, weight, _ in weights)
        blend = rig["motion"]["hairBlend"]
        max_slope = 1.5 / (blend["torsoFrom"] - blend["headUntil"])
        for (ya, wa, other), (yb, wb, _) in zip(weights, weights[1:]):
            assert wa == other
            assert 0 <= wa - wb <= max_slope * (yb - ya) / radius + 1e-6
        assert result["down"]["effectivePose"] == {"yaw": 0, "pitch": -22, "roll": 0}
        assert result["down"]["flippedTriangles"] == 0

        chrome.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 627, "y": 220}, session)
        state = """(async () => {
            const renderer = await (await import('/engine/stage.js')).stageReady;
            await new Promise((resolve) => setTimeout(resolve, 400));
            return renderer.motion.effective;
        })()"""
        aimed = chrome.evaluate(session, state)
        assert aimed["yaw"] > 5 and aimed["pitch"] > 1
        chrome.evaluate(session, """document.querySelector('canvas').dispatchEvent(
            new PointerEvent('pointerleave', { isPrimary: true, pointerType: 'mouse' }))""")
        settled = chrome.evaluate(session, state.replace("400", "1000"))
        assert settled == {"yaw": 0, "pitch": 0, "roll": 0}

        chrome.call("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": 120, "y": 500}]}, session)
        touch = chrome.evaluate(session, state)
        assert touch["yaw"] < -5 and touch["pitch"] < -1
        chrome.call("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []}, session)
        assert chrome.evaluate(session, state.replace("400", "1000")) == {"yaw": 0, "pitch": 0, "roll": 0}


if __name__ == "__main__":
    cases = {"bilateral": check_bilateral, "repairs": check_repairs, "denoise": check_denoise,
             "motion_rig": check_motion_rig, "metrics": check_metrics, "stage": check_stage,
             "face": check_face, "face_no_cavity": check_face_no_cavity, "physics": check_physics}
    cases[sys.argv[1]](Path(sys.argv[2]))
