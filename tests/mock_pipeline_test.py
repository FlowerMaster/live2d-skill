# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10", "numpy>=1.26"]
# ///
"""Full `forge.py run` with NB3 mocked by the toy character: exercises --until gates, 5 perception maps,
the clay guide, video assets and stats. No API key, no spending.

  uv run tests/mock_pipeline_test.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import forge  # noqa: E402
import imaging as im  # noqa: E402
import nb3  # noqa: E402
import prompts as P  # noqa: E402
import synthetic_selftest as toy  # noqa: E402

OUT = ROOT / "tests" / "_out" / "mock"
LAYERS = toy.build()
PAL = dict(P.PALETTE)
SEEN = []


def portrait():
    comp = np.zeros((2048, 2048, 4), np.float32)
    for k in ["back_hair__back_hair_center", "body__neck", "body__topwear", "head_base__ears", "head_base__face_skin",
              "head_base__nose", "eyes__sclera", "eyes__iris", "eyes__pupil", "eyes__highlight", "eyes__lower_lash",
              "eyes__upper_lash", "head_base__mouth_closed", "head_base__eyebrows", "fringe__fringe_center"]:
        comp = im.over(comp, LAYERS[k].astype(np.float32))
    return np.clip(comp, 0, 255).astype(np.uint8)


PORTRAIT = portrait()


def fake_seg():
    seg = np.zeros((2048, 2048, 4), np.uint8)
    seg[..., 3] = 255
    for k, c in [("back_hair__back_hair_center", "back_hair"), ("body__neck", "neck_chest"), ("body__topwear", "topwear"),
                 ("head_base__face_skin", "face"), ("fringe__fringe_center", "front_hair")]:
        seg[im.alpha_mask(LAYERS[k], 24), :3] = PAL[c]
    return seg


def fake_call(prompt, images=None, image_size="2K", thinking="medium", tag="nb3", log_dir=None, retries=3):
    SEEN.append((tag, len(images or [])))
    with open(log_dir / "calls.jsonl", "a") as f:
        f.write(json.dumps({"tag": tag, "images": 1}) + "\n")
    if tag == "normalize":
        return [im.png_bytes(PORTRAIT)]
    if tag == "part_seg":
        return [im.png_bytes(fake_seg())]
    if tag in ("clay", "depth", "normals", "metalness"):
        g = PORTRAIT.copy()
        g[..., :3] = PORTRAIT[..., :3].mean(axis=2, keepdims=True).astype(np.uint8)
        return [im.png_bytes(g)]
    plan = json.loads((OUT / "plan.json").read_text())
    task = next(t for t in plan["tasks"] if t["id"] == tag)
    box, size = task["box"], (1024 if task["box"] else 2048)
    if tag == "open_mouth":
        om = PORTRAIT.copy()
        x0, y0, x1, y1 = 985, 985, 1063, 1060
        om[y0:y1, x0:x1, :3] = (120, 40, 60)
        return [im.png_bytes(im.crop(om, box, size))]
    out = []
    for n in task["layers"]:
        lay = LAYERS.get(f"{tag}__{n}", np.zeros((2048, 2048, 4), np.uint8))
        out.append(im.png_bytes(im.crop(lay, box, size) if box else lay))
    return out


def run(*args):
    sys.argv = ["forge.py", "run", "--spec", str(ROOT / "examples/gemini/角色设定.md"),
                "--ref", str(ROOT / "examples/gemini/ref_front.png"), "--id", "mock", "--out", str(OUT), "--no-serve", *args]
    forge.main()


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    nb3.call = fake_call
    forge.nb3.call = fake_call
    run("--until", "normalize")
    assert [t for t, _ in SEEN] == ["normalize"] and SEEN[0][1] == 1, SEEN
    run("--until", "perceive")
    assert len(SEEN) == 6 and forge.perceive_done(OUT), SEEN
    run()
    split_tags = [t for t, n in SEEN[6:]]
    assert all(n == 3 for t, n in SEEN[6:] if t != "open_mouth"), "split must send original + part map + clay"
    stats = json.loads((OUT / "video" / "stats.json").read_text())
    assert stats["感知图"] == 5 and stats["图层"] >= 20 and stats["次序判定"] > 0, stats
    n_before = len(SEEN)
    run()  # resume: nothing re-requested
    assert len(SEEN) == n_before, "cached run must not call NB3"
    frames = sorted(p.relative_to(OUT / "video").as_posix() for p in (OUT / "video").rglob("*.png"))
    print("MOCK PIPELINE OK  calls:", len(SEEN), "split:", split_tags)
    print("stats:", {k: v for k, v in stats.items() if k != "次序关系"})
    print("frames:", len(frames), frames[:3], "...", frames[-3:])


if __name__ == "__main__":
    main()
