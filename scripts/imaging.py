"""Image helpers (Pillow + numpy). All canvases are W x W RGBA uint8 arrays."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

W = 2048


def load(path: Path | str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"))


def from_bytes(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)).convert("RGBA"))


def save(img: np.ndarray, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, "RGBA").save(path)


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG")
    return buf.getvalue()


def resize(img: np.ndarray, w: int, h: int, nearest: bool = False) -> np.ndarray:
    if img.shape[1] == w and img.shape[0] == h:
        return img
    return np.array(Image.fromarray(img, "RGBA").resize((w, h), Image.NEAREST if nearest else Image.LANCZOS))


def ensure_alpha(img: np.ndarray, tol: int = 26) -> np.ndarray:
    """If the image is fully opaque, key out the flat border color (white / any solid backdrop)."""
    a = img[..., 3]
    if (a < 250).mean() > 0.01:
        return img
    rgb = img[..., :3].astype(np.int16)
    border = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3), rgb[:, :8].reshape(-1, 3), rgb[:, -8:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.abs(rgb - bg).max(axis=2)
    if (np.abs(border - bg).max(axis=1) <= tol).mean() < 0.5:
        return img  # border is not a flat backdrop (half-body art may touch the bottom edge; that is fine)
    # flood from the border so interior white (eyes, shirts) survives
    cand = dist <= tol
    keep = _flood_from_border(cand)
    alpha = np.where(keep, 0, 255).astype(np.uint8)
    soft = np.clip((dist - tol * 0.5) / (tol * 0.5) * 255, 0, 255).astype(np.uint8)
    alpha = np.where(keep, np.minimum(soft, 255), alpha)
    alpha = np.array(Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(0.8)))
    out = img.copy()
    out[..., 3] = alpha
    return out


def _flood_from_border(cand: np.ndarray) -> np.ndarray:
    from PIL import ImageDraw

    h, w = cand.shape
    im = Image.fromarray(np.where(cand, 255, 0).astype(np.uint8)).copy()  # copy: floodfill is a no-op on numpy-backed images
    px = im.load()
    seeds = [(x, 0) for x in range(0, w, 8)] + [(x, h - 1) for x in range(0, w, 8)]
    seeds += [(0, y) for y in range(0, h, 8)] + [(w - 1, y) for y in range(0, h, 8)]
    for s in seeds:
        if px[s] == 255:
            ImageDraw.floodfill(im, s, 128)
    return np.array(im) == 128


def fit_square(img: np.ndarray, size: int = W, fill: float = 0.94) -> np.ndarray:
    """Square inputs (NB3 output) keep their composition and are only resized. Other inputs: center the subject
    on a square canvas; a half-body that touches the bottom edge stays anchored to the bottom."""
    if img.shape[0] == img.shape[1]:
        return resize(img, size, size)
    box = bbox(img[..., 3] > 16)
    if box is None:
        return resize(img, size, size)
    x0, y0, x1, y1 = box
    sub = img[y0:y1, x0:x1]
    s = fill * size / max(x1 - x0, y1 - y0)
    nw, nh = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))
    sub = resize(sub, nw, nh)
    out = np.zeros((size, size, 4), np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    if y1 >= img.shape[0] - 2:
        oy = size - nh
    out[oy:oy + nh, ox:ox + nw] = sub
    return out


def bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def square_box(mask: np.ndarray, scale: float, min_side: int, y_shift: float = 0.0, size: int = W):
    b = bbox(mask)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    side = int(max(min_side, max(x1 - x0, y1 - y0) * scale))
    side = min(side, size)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + y_shift * side
    bx = int(round(min(max(cx - side / 2, 0), size - side)))
    by = int(round(min(max(cy - side / 2, 0), size - side)))
    return [bx, by, bx + side, by + side]


def crop(img: np.ndarray, box, out_size: int, nearest: bool = False) -> np.ndarray:
    x0, y0, x1, y1 = box
    return resize(img[y0:y1, x0:x1], out_size, out_size, nearest)


def paste(layer: np.ndarray, box, size: int = W) -> np.ndarray:
    """Place a crop-space layer back onto a full transparent canvas."""
    canvas = np.zeros((size, size, 4), np.uint8)
    if box is None:
        canvas[:] = resize(layer, size, size)
        return canvas
    x0, y0, x1, y1 = box
    canvas[y0:y1, x0:x1] = resize(layer, x1 - x0, y1 - y0)
    return canvas


def palette_masks(seg: np.ndarray, palette, alpha_gate: np.ndarray | None = None, tol: int = 70) -> dict[str, np.ndarray]:
    rgb = seg[..., :3].astype(np.int32)
    best = np.full(rgb.shape[:2], np.iinfo(np.int32).max, np.int32)
    idx = np.zeros(rgb.shape[:2], np.int16)
    for i, (_, c) in enumerate(palette):
        d = ((rgb - np.array(c, np.int32)) ** 2).sum(axis=2)
        better = d < best
        best[better] = d[better]
        idx[better] = i
    ok = best <= tol * tol
    out = {}
    for i, (name, _) in enumerate(palette):
        m = (idx == i) & ok
        if alpha_gate is not None:
            m &= alpha_gate
        out[name] = m
    return out


def alpha_mask(img: np.ndarray, thr: int = 100) -> np.ndarray:
    return img[..., 3] > thr


def split_lr(img: np.ndarray, cx: float):
    """Split a layer into (viewer-left, viewer-right) halves at x=cx."""
    left, right = img.copy(), img.copy()
    c = int(round(cx))
    left[:, c:, 3] = 0
    right[:, :c, 3] = 0
    return left, right


def over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Alpha-composite src over dst (float in, float out, premultiplied-free)."""
    sa = src[..., 3:4] / 255.0
    da = dst[..., 3:4] / 255.0
    oa = sa + da * (1 - sa)
    rgb = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
    return np.concatenate([rgb, oa * 255], axis=2)


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * r + 1))
    return np.array(m) > 127


def feather(mask: np.ndarray, r: float) -> np.ndarray:
    m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.array(m).astype(np.float32) / 255.0


def clean_mask(mask: np.ndarray, keep: str = "largest", min_rel: float = 0.15) -> np.ndarray:
    """Drop stray specks (anti-aliased palette edges) before computing crop boxes.
    keep='largest' keeps one blob (face); keep='major' keeps every blob >= min_rel of the largest (two earrings)."""
    n = 256
    small = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((n, n), Image.BOX)) > 40
    lab = np.zeros((n, n), np.int32)
    sizes = [0]
    cur = 0
    for y0, x0 in zip(*np.nonzero(small)):
        if lab[y0, x0]:
            continue
        cur += 1
        stack, cnt = [(y0, x0)], 0
        lab[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            cnt += 1
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < n and 0 <= xx < n and small[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur
                    stack.append((yy, xx))
        sizes.append(cnt)
    if cur == 0:
        return mask
    sizes = np.array(sizes)
    big = sizes.max()
    ok = (sizes == big) if keep == "largest" else (sizes >= max(4, min_rel * big))
    ok[0] = False
    keep_small = ok[lab]
    up = np.array(Image.fromarray((keep_small * 255).astype(np.uint8)).resize(mask.shape[::-1], Image.NEAREST)) > 0
    return mask & dilate(up, 4)
