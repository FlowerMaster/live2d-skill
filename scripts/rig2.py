# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10"]
# ///
# Copyright (c) 2026 live2d-skill contributors
# SPDX-License-Identifier: MIT
"""Convert a live2d-skill model directory to a textured stage rig."""

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

FORMAT = "live2d-skill-rig/1"
GROUP_PARENTS = {
    "back_hair": "head", "body": "torso", "head_back": "head",
    "face": "head", "front_hair": "head",
}
POSE_LIMITS = {"yaw": [-26, 26], "pitch": [-22, 16], "roll": [-16, 16]}
GROUP_DEPTH = {"face": 0, "front_hair": 0.13, "head_back": -0.22, "back_hair": -0.20}
ROLE_DEPTH = {
    "back_head": -0.25, "bun": -0.25, "ear": -0.16,
    "side_hair": GROUP_DEPTH["back_hair"], "earring": -0.10,
    "nose": 0.10, "mouth_closed": 0.025, "mouth_cavity": 0.025, "brow": 0.025,
    "sclera": -0.015, "iris": -0.015, "pupil": -0.015, "eye_highlight": -0.015,
    "upper_lash": -0.015, "lower_lash": -0.015, "bangs_shadow": 0.078,
}

LID_ROLES = {"sclera", "iris", "upper_lash", "lower_lash"}


@dataclass(frozen=True)
class Spec:
    id: str
    role: str
    group: str
    parent: str | None = None
    mask: str | None = None
    clip: str | None = None
    soft: bool = False
    bilateral: bool = False
    show_over_hair: bool = False
    at_rest: bool = True


# Trailing slashes mark path prefixes for the unknown-layer fallback.
LEGACY = {
    "後ろ髪/": "back_hair", "上半身/": "body", "下装/": "body",
    "結び髪/": "front_hair", "頭/": "face", "頭/顔/": "face",
    "頭/耳/": "head_back", "頭/前髪/": "front_hair",
    "頭/耳飾/": "front_hair", "頭/ピン留め/": "front_hair",
    "後ろ髪": Spec("hair_back", "back_hair", "back_hair"),
    "後ろ髪2": Spec("hair_back_center", "back_hair", "back_hair"),
    "後ろ髪1": Spec("hair_back{side}", "back_hair", "back_hair"),
    "後頭部": Spec("hair_back_cap", "back_head", "back_hair"),
    "首": Spec("neck_chest", "neck_chest", "body", parent="neck", mask="A"),
    "下装": Spec("lower_garment", "lower_garment", "body"),
    "上衣": Spec("topwear", "topwear", "body"),
    "腕": Spec("arm{side}", "arm", "body"),
    "袖": Spec("sleeve{side}", "sleeve", "body"),
    "腰帯": Spec("sash_band", "sash_band", "body"),
    "腰帯飾": Spec("sash_tails", "sash_tails", "body"),
    "胸飾": Spec("chest_accessory", "chest_accessory", "body"),
    "お団子": Spec("bun{side}", "bun", "head_back", bilateral=True),
    "耳": Spec("ear{side}", "ear", "head_back", bilateral=True),
    "耳飾": Spec("earring{side}", "earring", "front_hair", bilateral=True),
    "輪郭ベース": Spec("face_skin", "face_skin", "face", mask="B"),
    "頬": Spec("blush", "blush", "face", clip="B", soft=True),
    "顎影": Spec("chin_shadow", "chin_shadow", "body", parent="head", clip="A", soft=True),
    "鼻": Spec("nose", "nose", "face", soft=True),
    "白目": Spec("eye{side}_sclera", "sclera", "face", mask="R"),
    "瞳ベース": Spec("eye{side}_iris", "iris", "face", mask="R", clip="R"),
    "瞳孔": Spec("eye{side}_pupil", "pupil", "face", clip="R", soft=True),
    "ハイライト1": Spec("eye{side}_highlight", "eye_highlight", "face", clip="R", soft=True),
    "下まつ毛": Spec("eye{side}_lower_lash", "lower_lash", "face", soft=True),
    "上まつ毛": Spec("eye{side}_upper_lash", "upper_lash", "face"),
    "口腔": Spec("mouth_cavity", "mouth_cavity", "face", at_rest=False),
    "閉口": Spec("mouth_closed", "mouth_closed", "face", soft=True),
    "眉": Spec("brow{side}", "brow", "face", soft=True, show_over_hair=True),
    "横髪": Spec("hair_side{side}", "side_hair", "front_hair"),
    "アホ毛": Spec("hair_ahoge", "ahoge", "front_hair"),
    "ピン留め": Spec("headwear", "headwear", "front_hair"),
    "前髪": Spec("hair_bangs", "bangs", "front_hair", mask="G"),
    **{
        f"前髪{i}": Spec(f"hair_{suffix}", "bangs", "front_hair", mask="G")
        for i, suffix in enumerate(
            ("bangs_center", "bangs_r", "bangs_l", "bangs_4", "bangs_5", "frame_r", "frame_l"), 1
        )
    },
    **{
        f"前髪{suffix}影": Spec(f"bangs_shadow{suffix}", "bangs_shadow", "face", clip="B", soft=True)
        for suffix in ("", *range(1, 8))
    },
}


def layer_spec(entry, index):
    name = entry["name"]
    spec = LEGACY.get(name)
    if isinstance(spec, Spec):
        return spec, None
    spec = LEGACY.get(name[:-1])
    if name.endswith(("R", "L")) and isinstance(spec, Spec) and "{side}" in spec.id:
        return spec, name[-1].lower()
    path = entry.get("path", "").strip("/").split("/")
    for length in range(len(path), 0, -1):
        group = LEGACY.get("/".join(path[:length]) + "/")
        if group in GROUP_PARENTS:
            return Spec(f"extra_{index}", "extra", group), None
    group = path[0] if path[0] in GROUP_PARENTS else "body"
    return Spec(f"extra_{index}", "extra", group), None


def bounds(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1] + 1), int(rows[-1] + 1)


def components(mask):
    """Label 8-connected horizontal runs. Label zero is the background."""
    rows, edges = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    rows, starts, stops = rows[::2], edges[::2], edges[1::2]
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=mask.shape[0]))].tolist()
    starts, stops = starts.tolist(), stops.tolist()
    parents = list(range(len(rows)))

    def root(run):
        while parents[run] != run:
            parents[run] = parents[parents[run]]
            run = parents[run]
        return run

    for y in range(1, mask.shape[0]):
        previous, end = offsets[y - 1], offsets[y]
        for run in range(end, offsets[y + 1]):
            while previous < end and stops[previous] < starts[run]:
                previous += 1
            neighbor = previous
            while neighbor < end and starts[neighbor] <= stops[run]:
                parents[root(run)] = root(neighbor)
                neighbor += 1

    labels = np.zeros(mask.shape, dtype=np.int32)
    for run, y in enumerate(rows):
        labels[y, starts[run]:stops[run]] = root(run) + 1
    return labels


def expand(mask, radius):
    """Square dilation by separable, doubling shifts on a boolean image."""
    for axis in (0, 1):
        lines = mask.swapaxes(0, axis)
        reach = 0
        while reach < radius:
            step = min(reach + 1, radius - reach)
            grown = lines.copy()
            grown[step:] |= lines[:-step]
            grown[:-step] |= lines[step:]
            lines = grown
            reach += step
        mask = lines.swapaxes(0, axis)
    return mask


def clean_alpha(pixels, soft, head_r):
    alpha = pixels[..., 3]
    if alpha.max() < 24:
        soft = True
    if soft:
        radius = max(1, round(0.01 * head_r))
        mean = np.asarray(Image.fromarray(alpha).filter(ImageFilter.BoxBlur(radius)))
        peak = int(mean.max())
        if not peak:
            return
        seeds = (mean >= min(6, peak)) & (alpha > 0)
        labels = components(alpha > 0)
        keep = np.bincount(labels.ravel()) >= max(1, round((0.05 * head_r) ** 2))
    else:
        seeds = alpha >= 24
        labels = components(alpha >= 2)
        keep = np.zeros(int(labels.max()) + 1, dtype=bool)

    keep[labels[seeds]] = True
    keep[0] = False
    near = expand(keep[labels], max(1, round(0.035 * head_r)))
    if soft:
        keep[labels[near]] = True
        keep[0] = False
        near = keep[labels]
    pixels[~near] = 0


@dataclass
class Part:
    spec: Spec
    side: str | None
    source_index: int
    x: int
    y: int
    pixels: np.ndarray
    opacity: float
    blend: str
    visible: bool
    rest_fill_pixels: int = 0
    motion_fill_pixels: int = 0

    @property
    def box(self):
        h, w = self.pixels.shape[:2]
        return self.x, self.y, self.x + w, self.y + h

    def cropped(self):
        box = bounds(self.pixels[..., 3] > 0)
        if box is None:
            return None
        x0, y0, x1, y1 = box
        return replace(self, x=self.x + x0, y=self.y + y0, pixels=self.pixels[y0:y1, x0:x1].copy())


def split_bilateral(part, cx, head_r):
    alpha = part.pixels[..., 3]
    labels = components(alpha > 0)
    split_x = max(0, min(alpha.shape[1], math.ceil(cx - part.x)))
    size = int(labels.max()) + 1
    right = np.bincount(labels[:, :split_x].ravel(), weights=alpha[:, :split_x].ravel(), minlength=size)
    left = np.bincount(labels[:, split_x:].ravel(), weights=alpha[:, split_x:].ravel(), minlength=size)
    mass = right + left
    large = mass >= max(255, 255 * (0.008 * head_r) ** 2)
    if np.any(large & (right > 0.1 * mass) & (left > 0.1 * mass)):
        return [part]
    right_side = right >= left
    has_right = np.any(large & right_side)
    has_left = np.any(large & ~right_side)
    if has_right and has_left:
        side_mask = right_side[labels]
        return [replace(part, side=side, pixels=np.where(mask[..., None], part.pixels, 0)).cropped()
                for side, mask in (("r", side_mask), ("l", ~side_mask))]
    side = "r" if has_right else "l" if has_left else part.side
    return [replace(part, side=side)]


def aligned(part, box):
    """Place a part in a rectangle in source-canvas coordinates."""
    x, y, x1, y1 = box
    px, py, px1, py1 = part.box
    result = np.zeros((y1 - y, x1 - x, 4), dtype=np.uint8)
    l, t, r, b = max(x, px), max(y, py), min(x1, px1), min(y1, py1)
    if l < r and t < b:
        result[t-y:b-y, l-x:r-x] = part.pixels[t-py:b-py, l-px:r-px]
    return result


def opaque_interior(alpha):
    # A one-texel margin keeps the repair covered during linear sampling too.
    return ~expand(~np.pad(alpha == 255, 1), 1)[1:-1, 1:-1]


def covers(occluder, part):
    return occluder.visible and occluder.opacity == 1 and occluder.blend == "normal" and (
        occluder.source_index > part.source_index
    )


def fill_sclera(sclera, iris):
    if not covers(iris, sclera) or (sclera.side and iris.side and sclera.side != iris.side):
        return sclera
    sx, sy, sx1, sy1 = sclera.box
    ix, iy, ix1, iy1 = iris.box
    if max(sx, ix) >= min(sx1, ix1) or iy >= sy1 or iy1 <= sy:
        return sclera
    box = sx, min(sy, iy), sx1, sy1
    pixels = aligned(sclera, box)
    alpha = pixels[..., 3]
    solid = alpha >= 128
    top = solid.argmax(axis=0)
    cover = aligned(iris, box)[..., 3]
    repair = (np.arange(len(alpha))[:, None] < top) & solid.any(axis=0) & opaque_interior(cover)
    if not repair.any():
        return sclera
    cols = np.nonzero(repair)[1]
    pixels[repair, :3] = pixels[top[cols], cols, :3]
    pixels[repair, 3] = 255
    return replace(sclera, y=box[1], pixels=pixels,
                   rest_fill_pixels=sclera.rest_fill_pixels + int(repair.sum())).cropped()


def fill_back_head(cap, face, head_r):
    if not covers(face, cap):
        return cap
    alpha = cap.pixels[..., 3]
    solid = alpha >= 8
    cols = np.arange(alpha.shape[1])
    between = (cols > solid.argmax(axis=1)[:, None]) & (
        cols < (alpha.shape[1] - 1 - solid[:, ::-1].argmax(axis=1))[:, None]
    ) & solid.any(axis=1)[:, None]
    repair = (alpha == 0) & between & opaque_interior(aligned(face, cap.box)[..., 3])
    if not repair.any():
        return cap
    edge = expand(repair, max(1, round(0.025 * head_r))) & (alpha >= 128)
    if not edge.any():
        edge = alpha >= (alpha.max() / 2)
    pixels = cap.pixels.copy()
    pixels[repair, :3] = np.median(pixels[edge, :3], axis=0).astype(np.uint8)
    pixels[repair, 3] = 255
    return replace(cap, pixels=pixels, rest_fill_pixels=cap.rest_fill_pixels + int(repair.sum()))


def read_parts(out, model, head):
    parts_dir = (out / "model" / "parts").resolve()
    parts = []
    for index, entry in enumerate(model["layers"]):
        spec, side = layer_spec(entry, index)
        src = Path(entry["src"])
        path = (parts_dir.parent / src if src.parts[:1] == ("parts",) else parts_dir / src).resolve()
        if not path.is_relative_to(parts_dir):
            raise ValueError(f"Part URL must be relative to model/parts: {src}")
        if not path.is_file():
            continue
        with Image.open(path) as image:
            if image.size != (entry["w"], entry["h"]):
                raise ValueError(f"Part dimensions do not match model.json: {src}")
            pixels = np.array(image.convert("RGBA"))
        blend = entry.get("blend", "normal")
        if blend not in {"normal", "add", "multiply"}:
            raise ValueError(f"Unsupported blend: {blend}")
        opacity = max(0.0, min(1.0, float(entry.get("opacity", 1))))
        clean_alpha(pixels, spec.soft, head["headR"])
        part = Part(spec, side, index, entry["x"], entry["y"], pixels, opacity, blend,
                    spec.at_rest and not entry.get("hidden", False)).cropped()
        if part is not None:
            parts.extend(split_bilateral(part, head["center"][0], head["headR"]) if spec.bilateral else [part])
    return parts


def repair_and_order(parts, head_r):
    irises = [part for part in parts if part.spec.role == "iris"]
    faces = [part for part in parts if part.spec.role == "face_skin"]
    result = []
    shadows = []
    for part in parts:
        if part.spec.role == "sclera":
            for iris in irises:
                part = fill_sclera(part, iris)
        if part.spec.role == "back_head":
            for face in faces:
                part = fill_back_head(part, face, head_r)
        if part.spec.role == "chin_shadow":
            shadows.append(part)
        else:
            result.append(part)
    after_neck = max((i + 1 for i, part in enumerate(result) if part.spec.mask == "A"), default=0)
    result[after_neck:after_neck] = shadows
    return result


def extend_hidden_edge(part, opaque, head):
    """Continue rear material under its opaque foreground neighbors."""
    radius = head["headR"]
    margin = math.ceil(0.82 * radius)
    height, width = opaque.shape
    x, y, x1, y1 = part.box
    box = l, t, r, b = max(0, x - margin), max(0, y - margin), min(width, x1 + margin), min(height, y1 + margin)
    if l >= r or t >= b:
        return part
    cover = opaque_interior(opaque[t:b, l:r] * 255)
    if not cover.any():
        return part
    pixels = aligned(part, box)
    solid = pixels[..., 3] >= 128
    iy, ix = np.indices(solid.shape, dtype=np.int32)
    outside = 2 * max(width, height)
    distance = np.full(solid.shape, outside, dtype=np.int32)
    src_y, src_x = iy.copy(), ix.copy()
    for axis, grid, source in ((1, ix, src_x), (0, iy, src_y)):
        before = np.maximum.accumulate(np.where(solid, grid, -outside), axis=axis)
        after = np.flip(np.minimum.accumulate(np.flip(
            np.where(solid, grid, outside), axis=axis), axis=axis), axis=axis)
        for nearest in (before, after):
            steps = abs(nearest - grid)
            take = steps < distance
            distance[take] = steps[take]
            src_x[take] = ix[take]
            src_y[take] = iy[take]
            source[take] = nearest[take]
    reach = np.minimum(0.82 * radius, 0.19 * radius + 0.17 * np.maximum(0, t + iy - head["chinY"]))
    extension = cover & ~solid & (distance <= reach)
    labels = components(solid | extension)
    extension &= np.isin(labels, np.unique(labels[solid]))
    if not extension.any():
        return part
    pixels[extension, :3] = pixels[src_y[extension], src_x[extension], :3]
    pixels[extension, 3] = 255
    return replace(part, x=l, y=t, pixels=pixels, motion_fill_pixels=int(extension.sum())).cropped()


def support_back_layers(parts, head, canvas):
    visible_roles = [part.spec.role for part in parts if part.visible and part.opacity > 0]
    # Interleaved hair plates and cuffs need more hidden overlap. A single continuous
    # rear plate behind a torso can carry its authored edge through the pose.
    if visible_roles.count("back_hair") < 2 and not {"arm", "sleeve"}.intersection(visible_roles):
        return parts
    width, height = canvas
    opaque = np.zeros((height, width), dtype=bool)
    result = parts.copy()
    for i in range(len(parts) - 1, -1, -1):
        part = parts[i]
        if not part.visible or part.opacity != 1 or part.blend != "normal" or part.spec.clip:
            continue
        if part.spec.role == "back_hair":
            result[i] = extend_hidden_edge(part, opaque, head)
        x, y, x1, y1 = part.box
        l, t, r, b = max(0, x), max(0, y), min(width, x1), min(height, y1)
        if l < r and t < b:
            opaque[t:b, l:r] |= part.pixels[t-y:b-y, l-x:r-x, 3] >= 250
    return result


def head_geometry(model, canvas):
    face = model.get("curves", {}).get("face") or {}
    if face.get("R") and max(face["R"]) > 0:
        cx, top = face["cx"], face["y0"]
        chin, radius = top + len(face["R"]), max(face["R"])
    else:
        skin = next((p for i, p in enumerate(model["layers"])
                     if layer_spec(p, i)[0].role == "face_skin"), None)
        width, height = canvas
        cx, top, chin, radius = width / 2, height / 8, height / 2, width / 8
        if skin:
            cx, top, radius = skin["x"] + skin["w"] / 2, skin["y"], max(1, skin["w"] / 2)
            chin = top + skin["h"]
    return {"center": [cx, (top + chin) / 2], "headR": radius, "topY": top, "chinY": chin}


def feature_geometry(curves):
    features = {}
    for side in ("R", "L"):
        eye, brow = curves.get(f"eye{side}"), curves.get(f"brow{side}")
        if eye:
            features[f"eye{side}"] = {"center": eye["iris"], "x": eye["xa"], "y": eye["y"],
                                      "w": eye["xb"] - eye["xa"] + 1, "h": eye["h"]}
        if brow:
            features[f"brow{side}"] = {"center": brow}
    mouth = curves.get("mouth") or {}
    if mouth.get("Y"):
        features["mouth"] = {"center": [(mouth["xa"] + mouth["xb"]) / 2, float(np.mean(mouth["Y"]))],
                             "width": mouth["xb"] - mouth["xa"] + 1}
    return features


def head_surface(head, face):
    """Smooth the measured half widths over a fraction of the head height."""
    heights = np.linspace(0, 1, 33)
    if face.get("R") and max(face["R"]) > 0:
        radii = np.clip(np.asarray(face["R"]) / head["headR"], 0, 1)
        samples = np.linspace(0, 1, radii.size)
        widths = np.mean([np.interp(heights + offset, samples, radii)
                          for offset in np.linspace(-0.045, 0.045, 9)], axis=0)
    else:
        widths = np.sqrt(np.maximum(0, 1 - (2 * heights - 1) ** 2))
    return {
        "halfWidths": widths.round(5).tolist(), "relief": 0.90, "rimDepth": 0.44, "widthFloor": 0.72,
        "latitudeFalloff": 0.80, "focalLength": 13,
        "rimBand": {"start": 1.05, "end": 1.60, "depth": GROUP_DEPTH["back_hair"]},
    }


def find_collar(parts, head):
    chin, radius = head["chinY"], head["headR"]
    neck = next((part for part in parts if part.spec.role == "neck_chest" and part.visible), None)
    if neck is None:
        return chin + 0.3 * radius, "head_scale", None
    solid = neck.pixels[..., 3] >= 128
    height = len(solid)
    rows = neck.y + np.arange(height)
    widths = solid.sum(axis=1)
    span = max(1, round(0.045 * radius))
    padded = np.pad(widths, span, mode="edge")
    smooth = np.convolve(padded, np.ones(2 * span + 1) / (2 * span + 1), mode="valid")
    near_chin = (np.abs(rows - chin) <= 0.12 * radius) & (smooth > 0)
    # The mesh spans the full chest width, while head rotation only acts on the throat
    # above the collar. Extend that motion past the painted throat by its edge values.
    throat = bounds(solid[rows <= chin])
    span_x = [neck.x + throat[0], neck.x + throat[2]] if throat else [neck.x, neck.box[2]]
    if near_chin.any():
        throat_width = np.median(smooth[near_chin])
        wider = (rows > chin) & (rows < chin + 1.2 * radius) & (smooth >= 1.8 * throat_width)
        starts = np.flatnonzero(wider[:-span] & wider[span:])
        if starts.size:
            return int(rows[starts[0]]), "neck_width", span_x

    # A layer containing just the neck has no shoulder width jump. Use its covered end.
    covered = np.zeros_like(solid)
    for part in parts:
        if (part.spec.group == "body" and part.spec.parent is None and
                part.source_index > neck.source_index and part.visible and part.opacity > 0.5):
            covered |= aligned(part, neck.box)[..., 3] >= 128 / part.opacity
    overlap = (solid & covered).sum(axis=1)
    meets_clothes = (rows > chin) & (overlap >= np.maximum(1, 0.25 * widths))
    starts = np.flatnonzero(meets_clothes[:-span] & meets_clothes[span:])
    if starts.size:
        return int(rows[starts[0]]), "clothing_overlap", span_x
    return max(chin + 0.12 * radius, neck.box[3] - 0.08 * radius), "neck_bounds", span_x


def nose_center(parts, head):
    part = next((part for part in parts if part.spec.role == "nose" and part.visible), None)
    if part is None:
        return None
    alpha = part.pixels[..., 3]
    rows, cols = np.where(alpha >= max(1, 0.5 * alpha.max()))
    weights = alpha[rows, cols]
    x, y = part.x + cols + 0.5, part.y + rows + 0.5
    middle = (abs(x - head["center"][0]) <= 0.5 * head["headR"]) & (y < head["chinY"])
    if middle.any():
        x, y, weights = x[middle], y[middle], weights[middle]
    return [float(np.average(x, weights=weights)), float(np.average(y, weights=weights))]


def is_hair(role, group):
    return role in {"back_head", "bun"} or (
        group in {"back_hair", "front_hair"} and role not in {"earring", "headwear"}
    )


def mesh_axes(part, head, motion, long_hair):
    x, y, x1, y1 = part.box
    radius, chin = head["headR"], head["chinY"]
    # Lids close along measured curves. Give those layers enough columns to follow them.
    spacing = max(1, (0.035 if part.spec.role in LID_ROLES else 0.12) * radius)
    xs = np.linspace(x, x1, min(64, math.ceil((x1 - x) / spacing)) + 1)
    breaks = [y, y1]
    if part.spec.role == "neck_chest":
        start = chin + radius * motion["neckHeadUntil"]
        breaks.extend(cut for cut in (start, chin, motion["collarY"]) if y < cut < y1)
    if long_hair:
        for offset in motion["hairBlend"].values():
            cut = chin + radius * offset
            if y < cut < y1:
                breaks.append(cut)
    bottom = motion["bottomStartY"]
    if bottom is not None and y < bottom < y1:
        breaks.append(bottom)
    breaks = sorted(set(breaks))
    row_spacing = max(spacing, (y1 - y) / (65 - len(breaks)))
    ys = np.concatenate([np.linspace(a, b, math.ceil((b - a) / row_spacing), endpoint=False)
                         for a, b in zip(breaks, breaks[1:])] + [np.array([y1])])
    return xs, ys


def top_surface(parts, canvas):
    width, height = canvas
    owners = np.full((height, width), -1, dtype=np.int32)
    for index, part in enumerate(parts):
        if not part.visible or part.opacity < 0.5 or part.blend != "normal":
            continue
        x, y, x1, y1 = part.box
        l, t, r, b = max(0, x), max(0, y), min(width, x1), min(height, y1)
        if l < r and t < b:
            solid = part.pixels[t-y:b-y, l-x:r-x, 3] * part.opacity >= 128
            owners[t:b, l:r][solid] = index
    return owners


def depth_residuals(part, index, xs, ys, owners, depth, head_r):
    """Compare two local averages of the same visible surface. Store depths in head radii."""
    x, y, x1, y1 = part.box
    height, width = depth.shape
    l, t, r, b = max(0, x), max(0, y), min(width, x1), min(height, y1)
    if l >= r or t >= b:
        return None
    window = depth[t:b, l:r]
    visible = (owners[t:b, l:r] == index) & (window > 0)
    if not visible.any():
        return None
    gx, gy = np.meshgrid(np.clip(xs.astype(int), x, x1 - 1) - l, np.clip(ys.astype(int), y, y1 - 1) - t)
    yi, xi = gy.clip(0, b - t - 1), gx.clip(0, r - l - 1)
    valid = (yi == gy) & (xi == gx) & visible[yi, xi]
    if not valid.any():
        return None
    totals = np.pad((window * visible).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    counts = np.pad(visible.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    def local_mean(radius):
        left, right = np.maximum(0, xi - radius), np.minimum(r - l, xi + radius + 1)
        top, bottom = np.maximum(0, yi - radius), np.minimum(b - t, yi + radius + 1)

        def sum_box(summed):
            return summed[bottom, right] + summed[top, left] - summed[top, right] - summed[bottom, left]

        return sum_box(totals) / np.maximum(1, sum_box(counts))

    detail = local_mean(max(1, round(0.035 * head_r))) - local_mean(max(1, round(0.18 * head_r)))
    residuals = np.where(valid, np.clip(detail * (0.30 / 255), -0.055, 0.055), 0).round(5)
    return residuals.ravel().tolist() if residuals.any() else None


def view_geometry(parts, canvas, source_view):
    boxes = []
    for part in parts:
        if part.visible and part.opacity > 0:
            box = bounds(part.pixels[..., 3] >= 8)
            if box:
                x0, y0, x1, y1 = box
                boxes.append((part.x + x0, part.y + y0, part.x + x1, part.y + y1))
    width, height = canvas
    x0 = min((box[0] for box in boxes), default=0)
    y0 = min((box[1] for box in boxes), default=0)
    x1 = max((box[2] for box in boxes), default=width)
    y1 = max((box[3] for box in boxes), default=height)
    cx, cy = source_view.get("cx", (x0 + x1) / 2), source_view.get("cy", (y0 + y1) / 2)
    zoom = max(0.01, float(source_view.get("zoom", 1)))
    return {"cx": cx, "cy": cy,
            "halfW": max(0.5, 1.06 * max(cx - x0, x1 - cx) / zoom),
            "halfH": max(0.5, source_view.get("half", 0.53 * (y1 - y0)) / zoom),
            "bottomClipped": bool(boxes) and y1 >= height}


def perception_images(out, canvas):
    aligned_images = {}
    for key in ("depth", "normals", "clay", "part_seg", "metalness"):
        for folder in ("perceive", "perception"):
            path = out / folder / f"{key}.png"
            if not path.is_file():
                continue
            try:
                with Image.open(path) as image:
                    if image.size == tuple(canvas):
                        aligned_images[key] = f"../{folder}/{path.name}"
                        break
            except OSError:
                continue
    return aligned_images


def skeleton(head, waist, canvas):
    cx = head["center"][0]
    return {
        "root": {"parent": None, "pivot": [canvas[0] / 2, canvas[1]]},
        "torso": {"parent": "root", "pivot": [cx, waist], "pivotZ": -0.58},
        "neck": {"parent": "torso", "pivot": [cx, head["chinY"]], "pivotZ": -0.32},
        "head": {"parent": "neck", "pivot": head["center"], "pivotZ": -0.88, "pitchPivotZ": 0.7},
        **{group: {"parent": parent, "pivot": head["center"] if parent == "head" else [cx, waist]}
           for group, parent in GROUP_PARENTS.items()},
    }


def build_rig(out):
    model = json.loads((out / "model" / "model.json").read_text(encoding="utf-8"))
    canvas = model["size"]
    head = head_geometry(model, canvas)
    parts = repair_and_order(read_parts(out, model, head), head["headR"])
    radius, chin = head["headR"], head["chinY"]
    long_hair_parts = [part for part in parts if is_hair(part.spec.role, part.spec.group) and part.box[3] > chin]
    long_hair_indices = {part.source_index for part in long_hair_parts}
    parts = support_back_layers(parts, head, canvas)
    curves = model.get("curves", {})
    waist = max(0, min(canvas[1], model.get("waistY", canvas[1])))
    view = view_geometry(parts, canvas, model.get("view", {}))
    collar, collar_source, neck_span = find_collar(parts, head)
    motion = {
        "limits": POSE_LIMITS | model.get("motion", {}).get("limits", {}),
        "torsoFollow": {"yaw": 0.32, "pitch": 0.12, "roll": 0.40},
        "neckFollow": {"yaw": 0.10, "pitch": 0.08, "roll": 0.18},
        "torsoDepth": 0.45, "collarY": collar, "collarSource": collar_source,
        "torsoPerspective": True, "neckSpan": neck_span, "neckHeadUntil": -0.90,
        "bottomStartY": max(0, min(waist, canvas[1] - 1.4 * radius)) if view["bottomClipped"] else None,
    }
    if long_hair_parts:
        # One curve keeps adjoining locks at the same weight where their layers overlap.
        tip = max(part.box[3] for part in long_hair_parts)
        motion["hairBlend"] = {
            "headUntil": -0.40,
            "torsoFrom": (min(tip, collar + 3.8 * radius) - chin) / radius,
        }
    features = feature_geometry(curves)
    nose = nose_center(parts, head)
    if nose is not None:
        features["nose"] = {"center": nose}
    rig = {
        "format": FORMAT, "canvas": canvas, "head": head, "curves": curves,
        "features": features, "view": view, "motion": motion,
        "headSurface": head_surface(head, curves.get("face") or {}),
        "skeleton": skeleton(head, waist, canvas), "perception": perception_images(out, canvas),
        "defaults": {"browShow": max(0, min(1, float(model.get("params", {}).get("browShow", 0.45))))},
        "layers": [],
    }
    folder = out / "rig"
    depth = owners = None
    if "depth" in rig["perception"]:
        with Image.open(out / rig["perception"]["depth"].removeprefix("../")) as image:
            depth = np.asarray(image.convert("L"))
        owners = top_surface(parts, canvas)
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rig2-", dir=folder) as scratch:
        scratch = Path(scratch)
        used_ids = set()
        for z, part in enumerate(parts):
            x, y, x1, y1 = part.box
            w, h = x1 - x, y1 - y
            spec = part.spec
            stem = spec.id.format(side=f"_{part.side}" if part.side else "")
            part_id, suffix = stem, 2
            while part_id in used_ids:
                part_id = f"{stem}_{suffix}"
                suffix += 1
            used_ids.add(part_id)
            long_hair = part.source_index in long_hair_indices and y1 > chin
            xs, ys = mesh_axes(part, head, motion, long_hair)
            mesh = {"cols": len(xs) - 1, "rows": len(ys) - 1}
            if not np.allclose(ys, np.linspace(y, y1, len(ys))):
                mesh["y"] = ys.tolist()
            layer = {
                "id": part_id, "role": spec.role, "group": spec.group, "zOrder": z,
                "parent": spec.parent or spec.group, "side": part.side, "sourceIndex": part.source_index,
                "clipBy": spec.clip, "maskWrite": [spec.mask] if spec.mask else [],
                "overHairPass": spec.show_over_hair, "visible": part.visible,
                "blend": part.blend, "opacity": part.opacity, "src": f"parts/{part_id}.png",
                "x": x, "y": y, "w": w, "h": h,
                "mesh": mesh,
                "restFillPixels": part.rest_fill_pixels,
            }
            if long_hair:
                layer["skinProfile"] = "hair"
            if spec.parent == "head" or spec.group in GROUP_DEPTH:
                layer["depthBand"] = ROLE_DEPTH.get(spec.role, GROUP_DEPTH.get(spec.group, 0))
                if depth is not None:
                    residuals = depth_residuals(part, z, xs, ys, owners, depth, head["headR"])
                    if residuals is not None:
                        mesh["depthResiduals"] = residuals
            if part.motion_fill_pixels:
                layer["motionFillPixels"] = part.motion_fill_pixels
            rig["layers"].append(layer)
            Image.fromarray(part.pixels).save(scratch / f"{part_id}.png")
        manifest = scratch / "rig.json"
        manifest.write_text(json.dumps(rig, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for layer in rig["layers"]:
            filename = f"{layer['id']}.png"
            os.replace(scratch / filename, folder / layer["src"])
        os.replace(manifest, folder / "rig.json")
    return rig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rig = build_rig(args.out)
    print(f"{len(rig['layers'])} layers -> {args.out / 'rig' / 'rig.json'}")


if __name__ == "__main__":
    main()
