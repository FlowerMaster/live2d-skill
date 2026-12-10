"""Video material for the 7-part process video (原画 → 感知图 → 部件类 → 图层 → 次序判定 → 绑定 → 动起来).

Writes <out>/video/ frames (1024², dark backdrop) and <out>/video/stats.json counters. Costs no API calls.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import imaging as im
import prompts as P

BG = (24, 28, 32)
S = 1024


def _dark(img: np.ndarray) -> Image.Image:
    base = Image.new("RGBA", img.shape[1::-1], BG + (255,))
    base.alpha_composite(Image.fromarray(img, "RGBA"))
    return base.convert("RGB").resize((S, S), Image.LANCZOS)


def _save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def build(out: Path) -> dict:
    vdir = out / "video"
    if vdir.exists():
        shutil.rmtree(vdir)
    portrait = im.load(out / "portrait.png")
    _save(_dark(portrait), vdir / "01_input.png")

    # 02 perception maps + grid
    order = ["clay", "depth", "normals", "metalness", "part_seg"]
    maps = []
    for k in order:
        p = out / "perceive" / f"{k}.png"
        if p.exists():
            m = Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS)
            _save(m, vdir / "02_perceive" / f"{len(maps) + 1}_{k}.png")
            maps.append(m)
    if maps:
        cell = S // 2
        grid = Image.new("RGB", (cell * len(maps), cell), BG)
        for i, m in enumerate(maps):
            grid.paste(m.resize((cell, cell)), (i * cell, 0))
        _save(grid, vdir / "02_perceive_strip.png")

    # 03 part classes, lit one by one
    n_classes = 0
    seg_p = out / "perceive" / "part_seg.png"
    if seg_p.exists():
        seg = im.load(seg_p)
        masks = im.palette_masks(seg, P.PALETTE, im.alpha_mask(portrait, 20))
        dim = (portrait.astype(np.float32) * np.array([0.35, 0.35, 0.35, 1])).astype(np.uint8)
        acc = dim.copy()
        for name, col in P.PALETTE[1:]:
            m = masks[name]
            if m.sum() < 300:
                continue
            n_classes += 1
            acc[m, :3] = (0.45 * portrait[m, :3] + 0.55 * np.array(col)).astype(np.uint8)
            _save(_dark(acc), vdir / "03_parts" / f"{n_classes:02d}_{name}.png")

    # 04 layers: each alone + cumulative stack
    meta = json.loads((out / "layers.json").read_text()) if (out / "layers.json").exists() else {"layers": []}
    layers = [(m["name"], im.load(out / "layers" / m["file"])) for m in meta["layers"]]
    stack = np.zeros((im.W, im.W, 4), np.float32)
    for i, (name, img) in enumerate(layers):
        _save(_dark(img), vdir / "04_layers" / f"{i + 1:02d}_{name}.png")
        if name != "口腔":
            stack = im.over(stack, img.astype(np.float32))
        _save(_dark(np.clip(stack, 0, 255).astype(np.uint8)), vdir / "04_stack" / f"{i + 1:02d}.png")

    # 05 order relations: pairs of layers that overlap (someone must be in front)
    # decided in assemble (_judge_order): [front, back, evidence]
    pairs = [[d["front"], d["back"], d["by"]] for d in meta.get("order", [])]
    if (out / "qa_recomposite.png").exists():
        rec = im.load(out / "qa_recomposite.png")
        diff = np.abs(rec[..., :3].astype(np.int16) - portrait[..., :3].astype(np.int16)).max(axis=2)
        heat = np.clip(diff * 5, 0, 255).astype(np.uint8)
        heat_rgba = np.dstack([heat, (heat * 0.3).astype(np.uint8), (255 - heat) // 3, portrait[..., 3]])
        row = Image.new("RGB", (S * 3, S), BG)
        for k, a in enumerate([portrait, rec, heat_rgba]):
            row.paste(_dark(a), (k * S, 0))
        _save(row, vdir / "05_recomposite_original_vs_layers_vs_diffx5.png")

    # 06 rig overlay
    mp = out / "model" / "model.json"
    if mp.exists():
        model = json.loads(mp.read_text())
        c = model["curves"]
        base = Image.new("RGBA", (im.W, im.W), BG + (255,))
        base.alpha_composite(Image.fromarray(portrait, "RGBA"))
        d = ImageDraw.Draw(base)
        f = c["face"]
        left = [(f["cx"] - r, f["y0"] + i) for i, r in enumerate(f["R"])]
        right = [(f["cx"] + r, f["y0"] + i) for i, r in enumerate(f["R"])]
        d.line(left, fill=(0, 238, 255, 255), width=5)
        d.line(right, fill=(0, 238, 255, 255), width=5)
        for k in ("eyeR", "eyeL"):
            e = c[k]
            xs = range(e["xa"], e["xa"] + len(e["U"]))
            d.line(list(zip(xs, e["U"])), fill=(255, 238, 0, 255), width=5)
            d.line(list(zip(xs, e["L"])), fill=(255, 238, 0, 255), width=5)
            x, y = e["iris"]
            d.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(255, 34, 34, 255))
        for k in ("browR", "browL"):
            x, y = c[k]
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(0, 221, 68, 255))
        m = c["mouth"]
        d.line(list(zip(range(m["xa"], m["xa"] + len(m["Y"])), m["Y"])), fill=(255, 68, 170, 255), width=6)
        _save(base.convert("RGB").resize((S, S), Image.LANCZOS), vdir / "06_rig.png")

    calls = 0
    if (out / "calls.jsonl").exists():
        calls = sum(1 for _ in open(out / "calls.jsonl"))
    stats = {
        "原画": 1,
        "感知图": len(maps),
        "部件类": n_classes,
        "图层": len(layers),
        "次序判定": len(pairs),
        "叠回色差": meta.get("qa_error"),
        "NB3请求": calls,
        "次序关系": pairs,
    }
    (vdir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats
