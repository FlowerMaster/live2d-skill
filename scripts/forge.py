# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10", "numpy>=1.26"]
# ///
"""live2d-skill: one image (or one sentence) -> animated Live2D-style avatar in the browser.

Usage (only GEMINI_API_KEY is required):
  uv run scripts/forge.py run --image my.png
  uv run scripts/forge.py run --prompt "silver-haired cat-eared girl in a hoodie"
  uv run scripts/forge.py serve --out live2d_out/my
See references/规范.md for the full spec.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import imaging as im  # noqa: E402
import nb3  # noqa: E402
import prompts as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STEPS = ["normalize", "perceive", "plan", "split", "assemble", "rig", "pack"]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 1 normalize
def step_normalize(out: Path, image: str | None, prompt: str | None, keep_art: bool, refs: list[str] | None = None) -> None:
    dst = out / "portrait.png"
    if image and keep_art:
        src = im.ensure_alpha(im.load(image))
        im.save(im.fit_square(src), dst)
        log("[1/8] 定稿：沿用原图，只做透明化与居中")
        return
    if image:
        data = Path(image).read_bytes()
        res = nb3.call(P.normalize_from_image(), [("Image 1:", data)], "2K", "high", "normalize", out)
    elif refs:
        imgs = [(f"Reference {i + 1}:", Path(r).read_bytes()) for i, r in enumerate(refs)]
        res = nb3.call(P.normalize_from_design(prompt or "", len(imgs)), imgs, "2K", "high", "normalize", out)
    else:
        res = nb3.call(P.normalize_from_text(prompt or ""), None, "2K", "high", "normalize", out)
    portrait = im.ensure_alpha(im.from_bytes(res[0]))
    im.save(im.fit_square(portrait), dst)
    log(f"[1/8] 定稿完成 -> {dst}")


# ---------------------------------------------------------------- 2 perceive
def step_perceive(out: Path) -> None:
    portrait = im.load(out / "portrait.png")
    data = im.png_bytes(portrait)
    jobs = perceive_jobs()

    def run(name):
        dst = out / "perceive" / f"{name}.png"
        if dst.exists():
            return
        res = nb3.call(jobs[name], [("Image 1:", data)], "2K", "high", name, out)
        img = im.resize(im.from_bytes(res[0]), im.W, im.W, nearest=(name == "part_seg"))
        im.save(img, dst)

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(run, jobs))
    log("[2/8] 感知图完成：" + "、".join(PERCEIVE_CN[k] for k in jobs))


PERCEIVE_CN = {"clay": "泥塑", "depth": "深度", "normals": "法线", "metalness": "金属度", "part_seg": "部件"}


def perceive_jobs() -> dict:
    return {"clay": P.clay(), "depth": P.depth(), "normals": P.normals(), "metalness": P.metalness(), "part_seg": P.part_seg()}


def perceive_done(out: Path) -> bool:
    return all((out / "perceive" / f"{k}.png").exists() for k in PERCEIVE_CN)


# ---------------------------------------------------------------- 3 plan
TASKS = {
    "back_hair": dict(min_px=1500, sem=["back_hair"], layers=[
        ("back_head", "ONLY the back of the head: the dome of hair behind the crown and bangs, around the top and sides of the head down to about ear level, painted as one complete smooth hair cap where the face and bangs were; NO long hanging hair, NO bangs, NO side locks, NO ears, NO buns, NO ornaments"),
        ("back_hair_right", "ONLY the long back hair hanging behind the shoulder on the VIEWER-LEFT side, from ear level down to its tips, painted in where the body and front hair hide it; NO bangs, NO side locks in front of the shoulder"),
        ("back_hair_left", "ONLY the long back hair hanging behind the shoulder on the VIEWER-RIGHT side, from ear level down to its tips, painted in where the body and front hair hide it; NO bangs, NO side locks in front of the shoulder"),
        ("back_hair_center", "ONLY the central back hair hanging straight down behind the neck and torso between the left and right masses, fully painted in as a darker inner hair sheet where the head and body hide it; NO bangs, NO fringe")]),
    "body": dict(min_px=0, sem=["neck_chest", "topwear", "lower_garment", "arms_hands", "sleeves_outer", "waist_belt"], layers=[
        ("neck", "the neck and ALL exposed torso skin - collarbone, chest, bare shoulders, bare midriff / belly / waist - extended a little upward behind the chin so the head can tilt without a gap"),
        ("lower_garment", "ONLY the skirt / pants and anything below the waist; the area under the sash or belt painted in as skirt; NO sash, NO belt, NO sleeves; transparent if not visible"),
        ("topwear", "ONLY the bodice / top with its collar and chest details, from the neck to its hem; the area behind the hair painted in; NO detached or wide outer sleeves, NO sash, NO belt"),
        ("arm_left", "ONLY the bare viewer-left arm and hand (skin only); the part hidden by a sleeve painted in as arm; transparent if not visible"),
        ("arm_right", "ONLY the bare viewer-right arm and hand (skin only); the part hidden by a sleeve painted in as arm; transparent if not visible")]),
    "outfit": dict(min_px=2000, sem=["sleeves_outer", "waist_belt"], layers=[
        ("sleeve_right", "ONLY the outer / detached sleeve on the VIEWER-LEFT arm, complete with its cuff and ruffles; transparent if none"),
        ("sleeve_left", "ONLY the outer / detached sleeve on the VIEWER-RIGHT arm, complete with its cuff and ruffles; transparent if none"),
        ("sash_band", "ONLY the waist sash / belt band going around the waist, with its knot or bow; NO hanging tails; transparent if none"),
        ("sash_tails", "ONLY the hanging ribbon tails of the sash / bow, from the knot down to their ends; transparent if none")]),
    "head_base": dict(min_px=0, sem=["face"], layers=[
        ("face_skin", "the complete bald head and face skin down to the chin line, keeping the original shading but WITHOUT the cheek blush, with hair, eyes, brows, nose, mouth and ears removed and painted over with matching skin"),
        ("ears", "the visible ears only"),
        ("nose", "the nose line and its shading only"),
        ("mouth_closed", "the closed mouth line and lip shading only"),
        ("eyebrows", "both eyebrows only"),
        ("blush", "ONLY the pink cheek blush (and blush hatching) of both cheeks, soft-edged; transparent if none")]),
    "eyes": dict(min_px=0, sem=["face"], layers=[
        ("sclera", "the whites of both eyes, with the upper-lid shadow"),
        ("iris", "the iris color of both eyes, without the dark pupil and without highlights"),
        ("pupil", "ONLY the small dark pupil at the centre of each iris plus a thin dark outline along the iris edge; everything between them stays TRANSPARENT so the iris color shows through - never a solid dark disc"),
        ("highlight", "the white catchlight highlights inside both eyes"),
        ("lower_lash", "the lower lash lines of both eyes"),
        ("upper_lash", "the upper eyelashes, lash line and eyelid creases of both eyes")]),
    "open_mouth": dict(min_px=0, sem=["face"], layers=[("open_mouth", "")]),
    "front_hair": dict(min_px=1200, sem=["front_hair"], layers=[
        ("bangs", "the crown and the fringe/bangs over the forehead and framing the face, ending at about cheek / jaw level on each side; NOT the long side locks below the jaw, NOT buns, NOT the ahoge, NOT any animal ears; hair under ornaments painted in"),
        ("side_hair_right", "ONLY the long side lock(s) hanging in front of the shoulder on the VIEWER-LEFT side of the image (braids included), from where they leave the bangs at jaw level down to their tips; top end painted in smoothly"),
        ("side_hair_left", "ONLY the long side lock(s) hanging in front of the shoulder on the VIEWER-RIGHT side of the image (braids included), from where they leave the bangs at jaw level down to their tips; top end painted in smoothly"),
        ("buns", "ONLY the hair buns / pigtail roots on the sides or top of the head, each complete and round, ornaments removed; transparent if none"),
        ("ahoge", "ONLY the single upstanding ahoge strand on top of the head, complete down to its root; transparent if none")]),
    "neck": dict(min_px=0, sem=["neck_chest", "face"], layers=[
        ("neck_full", "ONLY the neck as one complete smooth cylinder of skin with its two side outlines, from where it meets the collar / chest UP TO the jaw line and continuing behind the chin and jaw (the part normally hidden by the chin painted in), evenly lit with NO chin shadow on it; no face, no chin, no hair, no clothing"),
        ("chin_shadow", "ONLY the soft shadow the chin and jaw cast on the neck (the darker band right under the chin), as a semi-transparent soft-edged shape, nothing else; transparent if none")]),
    "fringe": dict(min_px=1200, sem=["front_hair"], layers=[
        ("fringe_center", "ONLY the crown and the central bangs strands over the middle of the forehead. (The five layers of this task together are exactly the bangs: no animal ears, no buns, no ahoge, no long side locks below the jaw.)"),
        ("fringe_right", "ONLY the bangs strands over the VIEWER-LEFT part of the forehead and eye, next to the central strands"),
        ("fringe_left", "ONLY the bangs strands over the VIEWER-RIGHT part of the forehead and eye, next to the central strands"),
        ("frame_right", "ONLY the face-framing lock along the VIEWER-LEFT cheek, ending at about jaw level"),
        ("frame_left", "ONLY the face-framing lock along the VIEWER-RIGHT cheek, ending at about jaw level")]),
    "headwear": dict(min_px=1200, sem=["headwear"], layers=[
        ("headwear", "only the hair ornaments / headwear (Yellow in Image 2), no hair pixels")]),
    "accessories": dict(min_px=350, sem=["accessories"], layers=[
        ("accessories", "only the earrings, necklace, glasses or other hanging accessories (Red in Image 2)")]),
}


def _neck_box(fb) -> list[int]:
    """Square crop from mid-face down to below the collar, centred on the chin."""
    fh = fb[3] - fb[1]
    side = int(1.2 * fh)
    cx = (fb[0] + fb[2]) // 2
    x0 = max(0, min(im.W - side, cx - side // 2))
    y0 = max(0, min(im.W - side, fb[3] - int(0.42 * side)))
    return [x0, y0, x0 + side, y0 + side]


def step_plan(out: Path) -> dict:
    portrait = im.load(out / "portrait.png")
    seg = im.load(out / "perceive" / "part_seg.png")
    masks = im.palette_masks(seg, P.PALETTE, im.alpha_mask(portrait, 20))
    counts = {k: int(v.sum()) for k, v in masks.items()}
    face = im.clean_mask(masks["face"], "largest")
    for k in ("front_hair", "headwear", "accessories"):
        masks[k] = im.clean_mask(masks[k], "major")
    if counts["face"] < 2000:
        raise SystemExit("部件图里几乎没有脸部区域：请换一张正面、脸部清晰的图，或用 --prompt 重新生成。")
    head_box = im.square_box(face, 2.15, 520, -0.12)
    fb = im.bbox(face)
    band = np.zeros_like(face)
    fh = fb[3] - fb[1]
    band[fb[1] + int(0.12 * fh): fb[1] + int(0.65 * fh)] = True
    eyes_box = im.square_box(face & band, 1.4, 340)
    fh_union = masks["front_hair"] | masks["headwear"]
    fh_box = im.square_box(fh_union, 1.35, 520) if fh_union.any() else None
    if fh_box and fh_box[2] - fh_box[0] > 1180:
        fh_box = None
    boxes = {
        "back_hair": None, "body": None, "head_base": head_box, "eyes": eyes_box, "open_mouth": head_box,
        "front_hair": fh_box, "fringe": head_box, "outfit": None, "neck": _neck_box(fb),
        "headwear": im.square_box(masks["headwear"], 1.45, 320) if masks["headwear"].any() else None,
        "accessories": im.square_box(masks["accessories"], 1.45, 320) if masks["accessories"].any() else None,
    }
    tasks, skipped = [], []
    for tid, spec in TASKS.items():
        px = sum(counts[s] for s in spec["sem"])
        if px < spec["min_px"]:
            log(f"  跳过 {tid}（部件像素 {px} < {spec['min_px']}）")
            skipped.append(tid)
            continue
        tasks.append({"id": tid, "box": boxes[tid], "layers": [n for n, _ in spec["layers"]]})
    plan = {"counts": counts, "tasks": tasks, "skipped": skipped}
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    log(f"[3/8] 排出 {len(tasks)} 个拆层任务：" + ", ".join(t["id"] for t in tasks))
    return plan


# ---------------------------------------------------------------- 4 split
def _plan_stale(out: Path) -> bool:
    """plan.json was made with an older task table (layers renamed / tasks added): re-plan, it costs no NB3 call."""
    plan = json.loads((out / "plan.json").read_text())
    have = {t["id"]: t["layers"] for t in plan["tasks"]}
    skipped = set(plan.get("skipped", []))
    for tid, spec in TASKS.items():
        if tid in skipped:
            continue
        if have.get(tid) != [n for n, _ in spec["layers"]]:
            log("  计划表与当前拆层任务不一致，重新规划（不花钱）")
            return True
    return False


def step_split(out: Path, workers: int = 4) -> None:
    plan = json.loads((out / "plan.json").read_text())
    portrait = im.load(out / "portrait.png")
    seg = im.load(out / "perceive" / "part_seg.png")
    clay = im.load(out / "perceive" / "clay.png")
    sdir = out / "split"
    sdir.mkdir(exist_ok=True)

    def run(task):
        tid, box = task["id"], task["box"]
        names = [n for n, _ in TASKS[tid]["layers"]]  # always the current task table, never a stale plan
        if all((sdir / f"{tid}__{n}.png").exists() for n in names):
            return tid, "cached"
        size, size_tag = (1024, "1K") if box else (im.W, "2K")
        src = im.crop(portrait, box, size) if box else portrait
        if tid == "open_mouth":
            res = nb3.call(P.OPEN_MOUTH, [("Image 1:", im.png_bytes(src))], size_tag, "medium", tid, out)
        else:
            segc = im.crop(seg, box, size, nearest=True) if box else seg
            clayc = im.crop(clay, box, size) if box else clay
            body = ("This is a zoomed crop of the original artwork. " if box else "") + \
                f"Extract the parts listed below. Part map colors involved: {', '.join(TASKS[tid]['sem'])}.\n"
            prompt = P.split_prompt(body, TASKS[tid]["layers"])
            res = nb3.call(prompt, [("Image 1 (original):", im.png_bytes(src)), ("Image 2 (part map):", im.png_bytes(segc)),
                                    ("Image 3 (clay):", im.png_bytes(clayc))], size_tag, "medium", tid, out)
        if len(res) != len(names):
            log(f"  ! {tid}: 期望 {len(names)} 层，返回 {len(res)} 层，按顺序对应")
        for n, data in zip(names, res):
            layer = im.from_bytes(data)
            if tid != "open_mouth":
                layer = im.ensure_alpha(layer)
            im.save(im.paste(layer, box), sdir / f"{tid}__{n}.png")
        return tid, f"{len(res)} 层"

    with ThreadPoolExecutor(workers) as ex:
        for tid, msg in ex.map(run, plan["tasks"]):
            log(f"  {tid}: {msg}")
    log("[4/8] 拆层完成")


# ---------------------------------------------------------------- 5 assemble
def _get(sdir: Path, key: str):
    p = sdir / f"{key}.png"
    return im.load(p) if p.exists() else None


def step_assemble(out: Path) -> list[dict]:
    sdir = out / "split"
    portrait = im.load(out / "portrait.png")
    face = _get(sdir, "head_base__face_skin")
    if face is None:
        raise SystemExit("缺少脸部层（head_base），请用 --force split 重拆。")
    segp = out / "perceive" / "part_seg.png"
    fmask = im.clean_mask(im.palette_masks(im.load(segp), P.PALETTE, im.alpha_mask(portrait, 20))["face"], "largest") if segp.exists() else im.alpha_mask(face)
    fb = im.bbox(fmask)
    if segp.exists():  # face_skin must end at the chin; the neck/shoulders belong to 首
        face = face.copy()
        keep = im.dilate(fmask, 4)
        keep[: fb[1] + int(0.55 * (fb[3] - fb[1]))] = True  # hairline is unreliable in the part map; trust it only for the jaw
        face[..., 3] = (face[..., 3].astype(np.float32) * im.feather(keep, 2)).astype(np.uint8)
    cx = (fb[0] + fb[2]) / 2
    seq: list[tuple[str, str, np.ndarray | None, dict]] = []

    def add(name, path, img, **extra):
        if img is not None and im.alpha_mask(img, 24).sum() > 30:
            seq.append((name, path, img, extra))

    G = lambda k: _get(sdir, k)
    if (sdir / "back_hair__back_head.png").exists():
        add("後ろ髪2", "後ろ髪", _fill_behind_head(G("back_hair__back_hair_center"), face, fb, portrait))
        add("後ろ髪1R", "後ろ髪", G("back_hair__back_hair_right"))
        add("後ろ髪1L", "後ろ髪", G("back_hair__back_hair_left"))
        add("後頭部", "後ろ髪", G("back_hair__back_head"))
    else:
        add("後ろ髪", "後ろ髪", G("back_hair__back_hair"))
    nk = G("neck__neck_full")
    add("首", "上半身", _merge_neck(G("body__neck"), nk, fb) if nk is not None else _extend_neck(G("body__neck"), face, fb))
    add("下装", "下装", G("body__lower_garment"), dressHem=True)
    add("上衣", "上半身", G("body__topwear"), bustTarget=True)
    add("腕R", "上半身/腕", G("body__arm_left"))
    add("腕L", "上半身/腕", G("body__arm_right"))
    add("袖R", "上半身/腕", G("outfit__sleeve_right"))
    add("袖L", "上半身/腕", G("outfit__sleeve_left"))
    add("腰帯", "上半身", G("outfit__sash_band"))
    add("腰帯飾", "上半身", G("outfit__sash_tails"))
    acc = G("accessories__accessories")
    head_acc = None
    if acc is not None:  # split by height: charms above the chin follow the head, the rest (chest emblem) the body
        chin = fb[3]
        head_acc, body_acc = acc.copy(), acc.copy()
        head_acc[chin:, :, 3] = 0
        body_acc[:chin, :, 3] = 0
        add("胸飾", "上半身", body_acc)
    add("お団子", "結び髪", G("front_hair__buns"))
    add("耳", "頭/耳", G("head_base__ears"))
    add("輪郭ベース", "頭/顔/輪郭", face)
    add("頬", "頭/顔/輪郭", G("head_base__blush"))
    add("顎影", "頭/顔", G("neck__chin_shadow"))
    fringe = [("前髪6", "fringe__frame_right"), ("前髪7", "fringe__frame_left"), ("前髪2", "fringe__fringe_right"),
              ("前髪3", "fringe__fringe_left"), ("前髪1", "fringe__fringe_center")]
    use_fringe = all((sdir / f"{k}.png").exists() for _, k in fringe)
    if use_fringe:
        fh = fb[3] - fb[1]
        for jp, k in fringe:
            add(jp + "影", "頭/顔/輪郭/前髪影", _bang_shadow(G(k), face, int(0.035 * fh)), qa=False)
    add("鼻", "頭/顔/鼻", G("head_base__nose"))
    eye_parts = [("sclera", "白目"), ("iris", "瞳ベース"), ("pupil", "瞳孔"), ("highlight", "ハイライト1"),
                 ("lower_lash", "下まつ毛"), ("upper_lash", "上まつ毛")]
    for side, key in (("R", 0), ("L", 1)):
        for src, jp in eye_parts:
            img = G(f"eyes__{src}")
            if img is not None:
                add(jp + side, "頭/顔/瞳" + side, im.split_lr(img, cx)[key])
    closed = G("head_base__mouth_closed")
    add("口腔", "頭/顔/口", _mouth_cavity(out, portrait, closed, face), qa=False)
    add("閉口", "頭/顔/口", closed)
    brows = G("head_base__eyebrows")
    if brows is not None:
        l, r = im.split_lr(brows, cx)
        add("眉R", "頭/顔/眉毛", l)
        add("眉L", "頭/顔/眉毛", r)
    if head_acc is not None:
        l, r = im.split_lr(head_acc, cx)
        add("耳飾R", "頭/耳飾", l, phys=True)
        add("耳飾L", "頭/耳飾", r, phys=True)
    add("横髪R", "結び髪", G("front_hair__side_hair_right"))
    add("横髪L", "結び髪", G("front_hair__side_hair_left"))
    if use_fringe:
        for jp, k in fringe:
            add(jp, "頭/前髪", G(k))
    else:
        add("前髪", "頭/前髪", G("front_hair__bangs") if (sdir / "front_hair__bangs.png").exists() else G("front_hair__front_hair"))
    add("アホ毛", "結び髪", G("front_hair__ahoge"))
    add("ピン留め", "頭/ピン留め", G("headwear__headwear"))

    seq, decisions = _judge_order(seq, portrait, out)
    flips = sum(1 for d in decisions if d["flip"])
    log(f"  次序判定：{len(decisions)} 对重叠图层，{flips} 对按原画改了前后")

    names = {s[0] for s in seq}
    missing = [n for n in ("輪郭ベース", "白目R", "白目L", "瞳ベースR", "瞳ベースL", "閉口", "眉R", "眉L") if n not in names]
    if missing:
        log(f"  ! 缺少必需层 {missing}：舞台可能无法加载，建议 --force split 重拆")

    # recomposite QA (warn only)
    comp = np.zeros((im.W, im.W, 4), np.float32)
    for name, _, img, ex in seq:
        if ex.get("qa") is False:
            continue
        comp = im.over(comp, img.astype(np.float32))
    m = portrait[..., 3] > 128
    err = float(np.abs(comp[..., :3] - portrait[..., :3].astype(np.float32))[m].mean()) if m.any() else 0.0
    verdict = "合格" if err <= 8 else ("可能有错位" if err <= 15 else "偏差大，建议重拆")
    im.save(np.clip(comp, 0, 255).astype(np.uint8), out / "qa_recomposite.png")
    log(f"[5/8] 组装 {len(seq)} 层；叠回平均色差 {err:.2f}（{verdict}）")

    ldir = out / "layers"
    if ldir.exists():
        shutil.rmtree(ldir)
    meta = []
    for i, (name, path, img, extra) in enumerate(seq):
        fn = f"{i:02d}_{name}.png"
        im.save(img, ldir / fn)
        meta.append({"name": name, "path": path, "file": fn, **{k: v for k, v in extra.items() if k != "qa"}})
    (out / "layers.json").write_text(json.dumps({"qa_error": round(err, 2), "layers": meta, "order": decisions},
                                                ensure_ascii=False, indent=2))
    return meta


def _fill_behind_head(hair, face, fb, portrait):
    """Paint dark hair into the hollow behind the jaw (hidden at rest), so a lifted chin shows hair, not background."""
    if hair is None or face is None:
        return hair
    hair = hair.copy()
    fh = fb[3] - fb[1]
    ring = im.dilate(face[..., 3] > 0, max(3, int(0.12 * fh)))
    ring[: fb[1] + fh // 3] = False
    ring[fb[3] + int(0.12 * fh):] = False
    ring &= portrait[..., 3] > 0  # only where something already covers it at rest
    ha = hair[..., 3] > 128
    fill = ring & ~ha
    if not ha.any() or not fill.any():
        return hair
    col = np.median(hair[ha][:, :3], axis=0) * 0.7
    hair[fill, :3] = col.astype(np.uint8)
    hair[fill, 3] = 255
    return hair


def _merge_neck(body_neck, neck_full, fb):
    """Upper neck from the dedicated NB3 neck (complete behind the chin, no baked chin shadow);
    torso skin below stays from body.neck. Cross-fade over a short band so there is no seam."""
    if body_neck is None:
        return neck_full
    fh = fb[3] - fb[1]
    y_to = fb[3] + int(0.28 * fh)  # NB3 neck fully owns everything above this
    y_end = y_to + int(0.10 * fh)  # ...and fades out by here
    w = np.clip((y_end - np.arange(body_neck.shape[0])) / max(1, y_end - y_to), 0, 1)[:, None, None]  # per row
    b = neck_full.astype(np.float32)
    b[..., 3:4] *= w  # NB3 neck laid OVER the torso skin, fading out below the collar line: no gaps at its edge
    return np.clip(im.over(body_neck.astype(np.float32), b), 0, 255).astype(np.uint8)


def _extend_neck(neck, face, fb):
    """Extend the neck straight up behind the chin (as wide as the neck), so tilting the head never opens a hole.
    The column top sits deep inside the face, so its corners stay hidden in every pose."""
    if neck is None or face is None:
        return neck
    neck = neck.copy()
    fh, fw = fb[3] - fb[1], fb[2] - fb[0]
    na = neck[..., 3] > 128
    best = None
    for y in range(fb[3], fb[3] + int(0.3 * fh)):
        xs = np.nonzero(na[y])[0]
        if len(xs) and xs.max() - xs.min() > 0.15 * fw and (best is None or xs.max() - xs.min() < best[2] - best[1]):
            best = (y, xs.min(), xs.max())
    if best is None:
        return neck
    y1, xl, xr = best
    y0 = fb[3] - int(0.32 * fh)
    xs = np.arange(xl, xr + 1)
    col = np.median(neck[y1 + 2, xs, :3], axis=0) * 0.85  # under-chin shadow tone
    fill = np.zeros(na.shape, bool)
    fill[y0:y1 + 3, xl + 2:xr - 1] = True
    fill &= ~na
    neck[fill, :3] = col.astype(np.uint8)
    neck[fill, 3] = 255
    return neck


def _bang_shadow(bang, face, drop: int):
    """Soft shadow a bangs strand casts on the forehead; follows the strand when it sways."""
    if bang is None:
        return None
    a = bang[..., 3].astype(np.float32) / 255
    sh = np.zeros_like(a)
    sh[drop:] = a[:-drop] if drop > 0 else a
    sh = np.array(Image.fromarray((sh * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(drop * 0.6))) / 255
    sh *= face[..., 3].astype(np.float32) / 255
    sh *= 1 - a
    outp = np.zeros_like(bang)
    outp[..., 0], outp[..., 1], outp[..., 2] = 150, 90, 130
    outp[..., 3] = np.clip(sh * 0.22 * 255, 0, 255).astype(np.uint8)
    return outp


# Layers whose relative order the engine relies on (eyes, mouth, brows stack inside the face) stay as listed.
_FIXED = ("頭/顔/瞳", "頭/顔/口", "頭/顔/眉毛", "頭/顔/鼻", "頭/顔/輪郭")


def _layer_group(name: str, path: str) -> int:
    """Depth bands the engine assumes; 次序判定 only reorders layers inside one band.
    0 back hair · 1 body/clothes · 2 behind-face head parts · 3 face · 4 front hair & ornaments."""
    if path == "後ろ髪":
        return 0
    if path.startswith("上半身") or path == "下装":
        return 1
    if name in ("お団子", "耳"):
        return 2
    if path.startswith("頭/顔"):
        return 3
    return 4


def _judge_order(seq, portrait, out: Path):
    """次序判定: for every pair of overlapping layers decide who is in front.
    Evidence 1: in the overlap the front layer's colours match the original art.
    Evidence 2 (tie-break): the depth map - the nearer (brighter) layer is in front.
    Pairs with no clear evidence keep the canonical order; cycles are broken by dropping the weakest decision."""
    n, R = len(seq), 384
    def small(a, rgb=False):
        return np.asarray(Image.fromarray(a).resize((R, R), Image.BILINEAR), np.float32)
    P = small(portrait)[..., :3]
    dp = out / "perceive" / "depth.png"
    D = small(im.load(dp))[..., :3].mean(axis=2) if dp.exists() else None
    A, C = [], []
    for _, _, img, _ in seq:
        s_ = small(img)
        A.append(s_[..., 3] > 140)
        C.append(s_[..., :3])
    fixed = [seq[i][1].startswith(_FIXED) for i in range(n)]
    grp = [_layer_group(nm, pth) for nm, pth, _, _ in seq]
    edges, decisions = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if grp[i] != grp[j] or seq[i][3].get("qa") is False or seq[j][3].get("qa") is False or (fixed[i] and fixed[j]):
                continue
            ov = A[i] & A[j]
            if ov.sum() < 25:
                continue
            ei = float(np.abs(C[i][ov] - P[ov]).mean())
            ej = float(np.abs(C[j][ov] - P[ov]).mean())
            how, front, conf = "default", j, 0.0
            if abs(ei - ej) > 6:
                front, conf, how = (i if ei < ej else j), abs(ei - ej), "colour"
            elif max(ei, ej) < 14:
                how = "same"  # both match the art here: either order looks identical at rest, keep canonical
            elif D is not None:
                di, dj = float(D[A[i]].mean()), float(D[A[j]].mean())
                if abs(di - dj) > 6:
                    front, conf, how = (i if di > dj else j), abs(di - dj) / 4, "depth"
            back = i if front == j else j
            edges.append((conf, back, front))
            decisions.append({"front": seq[front][0], "back": seq[back][0], "by": how, "flip": front == i})
    # canonical chain for fixed face layers
    fx = [i for i in range(n) if fixed[i]]
    for a, b in zip(fx, fx[1:]):
        edges.append((1e9, a, b))
    adj = {i: set() for i in range(n)}
    def reach(a, b):
        st, seen = [a], set()
        while st:
            u = st.pop()
            if u == b:
                return True
            if u not in seen:
                seen.add(u)
                st.extend(adj[u])
        return False
    dropped = set()
    for conf, b, f in sorted(edges, key=lambda e: -e[0]):
        if reach(f, b):
            dropped.add((b, f))
            continue
        adj[b].add(f)
    for d in decisions:
        bi = next(k for k in range(n) if seq[k][0] == d["back"])
        fi = next(k for k in range(n) if seq[k][0] == d["front"])
        if (bi, fi) in dropped:
            d["flip"], d["by"] = False, d["by"] + "(冲突,保持原序)"
    indeg = [0] * n
    for u in adj:
        for v in adj[u]:
            indeg[v] += 1
    import heapq
    h = [(grp[i], i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(h)
    order = []
    while h:
        _, u = heapq.heappop(h)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(h, (grp[v], v))
    order.sort(key=lambda u: grp[u])  # stable: groups never mix
    return [seq[i] for i in order], decisions


def _mouth_cavity(out: Path, portrait, closed, face):
    om_p = out / "split" / "open_mouth__open_mouth.png"
    if not om_p.exists():
        return None
    om = im.load(om_p)
    ref = closed if closed is not None and im.alpha_mask(closed).any() else None
    if ref is not None:
        x0, y0, x1, y1 = im.bbox(im.alpha_mask(ref))
    else:
        fx0, fy0, fx1, fy1 = im.bbox(im.alpha_mask(face))
        x0, x1 = int(fx0 + 0.38 * (fx1 - fx0)), int(fx0 + 0.62 * (fx1 - fx0))
        y0 = y1 = int(fy0 + 0.82 * (fy1 - fy0))
    mw = max(x1 - x0, 24)
    rx0, rx1 = int(x0 - 0.5 * mw), int(x1 + 0.5 * mw)
    ry0, ry1 = int(y0 - 0.4 * mw), int(y1 + 1.1 * mw)
    region = np.zeros(portrait.shape[:2], bool)
    region[max(ry0, 0):ry1, max(rx0, 0):rx1] = True
    diff = np.abs(om[..., :3].astype(np.int16) - portrait[..., :3].astype(np.int16)).max(axis=2)
    mask = (diff > 28) & region & (om[..., 3] > 100)
    if mask.sum() < 50:
        return None
    a = im.feather(im.dilate(mask, 4), 2.0)
    layer = om.copy()
    layer[..., 3] = (a * om[..., 3]).astype(np.uint8)
    return layer


# ---------------------------------------------------------------- 6 rig
def _interp(vals: np.ndarray) -> np.ndarray:
    idx = np.arange(len(vals))
    ok = ~np.isnan(vals)
    if not ok.any():
        return np.zeros_like(vals)
    return np.interp(idx, idx[ok], vals[ok])


def _smooth(v: np.ndarray, k: int = 5) -> np.ndarray:
    if len(v) < k:
        return v
    pad = np.pad(v, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _r2(a) -> list:
    return [round(float(x), 2) for x in a]


def curve_face(mask):
    x0, y0, x1, y1 = im.bbox(mask)
    rows = mask[y0:y1]
    lefts = np.array([np.argmax(r) if r.any() else np.nan for r in rows], float)
    rights = np.array([len(r) - 1 - np.argmax(r[::-1]) if r.any() else np.nan for r in rows], float)
    lefts, rights = _interp(lefts), _interp(rights)
    n = len(rows)
    mid = slice(int(0.3 * n), int(0.8 * n))
    cx = float(np.median((lefts[mid] + rights[mid]) / 2))
    R = _smooth(np.maximum(cx - lefts, rights - cx), 7)
    return {"cx": round(cx, 2), "y0": int(y0), "R": _r2(R)}


def curve_eye(open_mask, iris_mask):
    b = im.bbox(open_mask)
    if b is None:
        raise SystemExit("眼睛层为空，无法绑定：请 --force split 重拆。")
    xa, ya, xb, yb = b
    cols = open_mask[:, xa:xb]
    U = np.array([np.argmax(c) if c.any() else np.nan for c in cols.T], float)
    L = np.array([len(c) - 1 - np.argmax(c[::-1]) if c.any() else np.nan for c in cols.T], float)
    U, L = _smooth(_interp(U), 5), _smooth(_interp(L), 5)
    ib = iris_mask if iris_mask.any() else open_mask
    ys, xs = np.nonzero(ib)
    return {"xa": int(xa), "xb": int(xb - 1), "y": int(ya), "h": int(yb - ya), "U": _r2(U), "L": _r2(L),
            "iris": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)]}


def curve_mouth(mask):
    xa, _, xb, _ = im.bbox(mask)
    cols = mask[:, xa:xb]
    Y = np.array([np.nonzero(c)[0].mean() if c.any() else np.nan for c in cols.T], float)
    return {"xa": int(xa), "xb": int(xb - 1), "Y": _r2(_smooth(_interp(Y), 5))}


def step_rig(out: Path, char_id: str, label: str) -> dict:
    meta = json.loads((out / "layers.json").read_text())["layers"]
    ldir = out / "layers"
    imgs = {m["name"]: im.load(ldir / m["file"]) for m in meta}
    A = {k: im.alpha_mask(v, 100) for k, v in imgs.items()}
    empty = np.zeros((im.W, im.W), bool)
    g = lambda k: A.get(k, empty)  # noqa: E731

    face = curve_face(g("輪郭ベース"))
    eyeR = curve_eye(g("白目R") | g("瞳ベースR"), g("瞳ベースR"))
    eyeL = curve_eye(g("白目L") | g("瞳ベースL"), g("瞳ベースL"))

    def centroid(k, fallback):
        ys, xs = np.nonzero(g(k))
        return [round(float(xs.mean()), 2), round(float(ys.mean()), 2)] if len(xs) else fallback

    browR = centroid("眉R", [eyeR["iris"][0], eyeR["y"] - 0.6 * eyeR["h"]])
    browL = centroid("眉L", [eyeL["iris"][0], eyeL["y"] - 0.6 * eyeL["h"]])
    if g("閉口").any():
        mouth = curve_mouth(g("閉口"))
    else:
        chin = face["y0"] + len(face["R"])
        my = int(chin - 0.18 * len(face["R"]))
        mouth = {"xa": int(face["cx"] - 30), "xb": int(face["cx"] + 30), "Y": [my] * 61}

    body = np.zeros((im.W, im.W), bool)
    for v in A.values():
        body |= v
    bx0, by0, bx1, by1 = im.bbox(body)
    half = max(by1 - by0, (bx1 - bx0) * 0.65) * 0.53
    chin_y = face["y0"] + len(face["R"])
    waist = im.bbox(g("下装"))[1] if g("下装").any() else int(chin_y + 1.6 * len(face["R"]))

    pdir = out / "model" / "parts"
    if pdir.exists():
        shutil.rmtree(pdir)
    layers = []
    for i, m in enumerate(meta):
        img = imgs[m["name"]]
        b = im.bbox(img[..., 3] > 0)
        x0, y0, x1, y1 = b
        src = f"{i:02d}.png"
        im.save(img[y0:y1, x0:x1], pdir / src)
        ent = {"id": i, "name": m["name"], "path": m["path"], "src": src, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
               "opacity": 1.0, "blend": "normal", "clip": False, "hidden": False}
        for k in ("dressHem", "bustTarget"):
            if m.get(k):
                ent[k] = True
        layers.append(ent)

    names = {m["name"] for m in meta}
    physics = [{"id": "p_" + m["name"], "type": "pendulum", "layers": [m["name"]], "pivot": [0.5, 0], "attach": "skin"}
               for m in meta if m.get("phys")]
    if "腰帯飾" in names:
        physics.append({"id": "p_sash", "type": "cloth", "layers": ["腰帯飾"], "pivot": [0.5, 0], "attach": "body"})
    model = {
        "name": char_id, "label": label, "pipeline": "live2d-skill",
        "size": [im.W, im.W], "yMax": im.W, "waistY": int(waist),
        "head3dMode": "true3d", "hideExprUI": True, "cornealGloss": False, "cheekBulge": 0.25,
        "view": {"cx": round((bx0 + bx1) / 2, 1), "cy": round((by0 + by1) / 2, 1), "half": round(half, 1), "zoom": 1.0},
        "pitch": {"top": 0.0, "upK": 0.9, "downK": 0.96, "chinUp": 0.14, "cheekUpZ": -0.1, "jawUpZ": -0.04},
        "noseSpec": {"z": 0.88, "asym": 0.16, "lead": 0.02},
        "backShellZ": [-0.14, -0.26],
        "tune": {"yawMax": 26, "upMax": 16, "downMax": 24, "rollMax": 16, "depth": 0.92, "sway": 1.2, "inertia": 1.0,
                 "solid": 0.8, "faceFit": 1, "mouthFit": 1, "mouthDownSize": 0, "mouthPitchBend": 0, "eyeFit": 0.85,
                 "headTilt": 0.82, "faceDown": 0.72, "turn": 1.0, "strand": 1.1, "fluff": 1.15, "exprLive": 1,
                 "link": 0.75, "browBounce": 0.65, "bodyMove": 1, "lash": 0},
        "params": {"mouthForm": 0, "mouthWidth": 1, "browShow": 0.45},
        "neck": {"complete": True},
        "eyeTune": {"puru": 0.45, "lens": 0.5, "shimmer": 0.45, "gazeBounce": 0.75},
        "browAmp": 8, "hairWrap": 0.55, "hairRigid": [n for n in ("前髪1", "前髪2", "前髪3", "前髪6", "前髪7") if n in names], "rigidPins": {}, "physics": physics,
        "limbs": {"arms": [], "legs": {"waistY": int(waist), "hasLower": bool(g("下装").any())}},
        "voices": [],
        "curves": {"face": face, "eyeR": eyeR, "eyeL": eyeL, "browR": browR, "browL": browL, "mouth": mouth},
        "layers": layers,
    }
    (out / "model" / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=1))
    log(f"[6/8] 绑定完成：{len(layers)} 层，脸宽 {2 * max(face['R']):.0f}px")
    return model


# ---------------------------------------------------------------- 7 pack
def step_pack(out: Path, char_id: str) -> Path:
    import hashlib
    import io
    import struct

    from PIL import Image, features

    model = json.loads((out / "model" / "model.json").read_text())
    use_webp = features.check("webp")
    chunks, layers, off = [], [], 0
    for L in model["layers"]:
        img = Image.open(out / "model" / "parts" / L["src"]).convert("RGBA")
        buf = io.BytesIO()
        if use_webp:
            img.save(buf, "WEBP", quality=92, method=4)
            mime = "image/webp"
        else:
            img.save(buf, "PNG")
            mime = "image/png"
        raw = buf.getvalue()
        ent = {k: v for k, v in L.items() if k != "src"}
        ent.update(off=off, len=len(raw), mime=mime)
        layers.append(ent)
        chunks.append(raw)
        off += len(raw)
    model["layers"] = layers
    head = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode()
    payload = b"K2D1" + struct.pack("<I", len(head)) + head + b"".join(chunks)
    dst = out / f"{char_id}.k2d"
    dst.write_bytes(payload)
    h = hashlib.sha256(payload).hexdigest()[:10]
    (out / "k2d.sha").write_text(h)
    log(f"[7/8] 打包 {dst.name}（{len(payload) / 1048576:.2f} MB，{len(layers)} 层）")
    return dst


# ---------------------------------------------------------------- 8 serve
def install_site(out: Path, char_id: str, label: str) -> Path:
    site = out / "site"
    shutil.copytree(ROOT / "stage", site, dirs_exist_ok=True)
    shutil.copy2(out / f"{char_id}.k2d", site / f"{char_id}.k2d")
    h = (out / "k2d.sha").read_text().strip() if (out / "k2d.sha").exists() else str(int(time.time()))
    entry = {"id": char_id, "label": label, "labelEn": label, "rigManifest": False, "voiceId": char_id,
             "zoom": 1.0, "offsetY": 0, "voiceZh": False, "voiceEn": False,
             "k2d": f"./{char_id}.k2d", "k2dHash": h}
    (site / "manifest.json").write_text(json.dumps([entry], ensure_ascii=False, indent=2))
    return site


def serve(site: Path, char_id: str, port: int, open_browser: bool = True) -> None:
    import functools
    import http.server
    import socket
    import webbrowser

    class H(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                          ".wasm": "application/wasm", ".js": "text/javascript", ".k2d": "application/octet-stream"}

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass

    for p in range(port, port + 30):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                port = p
                break
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=str(site)))
    url = f"http://127.0.0.1:{port}/?char={char_id}"
    log(f"[8/8] 舞台已启动：{url}  （Ctrl+C 结束；需 Chrome/Edge 等支持 WebGPU 的浏览器）")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------- CLI
def slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_").lower()
    return s[:40] or "avatar"


def read_spec(path: str) -> str:
    """Use the '> ' quoted block of a character card (markdown) as the design text."""
    lines = [ln[2:].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.startswith("> ")]
    if not lines:
        raise SystemExit(f"{path} 里没有以 '> ' 开头的提示词段")
    return " ".join(lines)


def dry_run(out: Path, a, desc: str | None) -> None:
    """Print every NB3 call this run would make, with full prompts. Costs nothing."""
    calls: list[tuple[str, str, str]] = []
    if not (out / "portrait.png").exists():
        if a.image and a.keep_art:
            pass
        elif a.image:
            calls.append(("normalize", f"输入图 {a.image}", P.normalize_from_image()))
        elif a.ref:
            calls.append(("normalize", "参考图 " + ", ".join(a.ref), P.normalize_from_design(desc or "", len(a.ref))))
        else:
            calls.append(("normalize", "无图", P.normalize_from_text(desc or "")))
    for k, pr in perceive_jobs().items():
        if not (out / "perceive" / f"{k}.png").exists():
            calls.append((k, "定稿立绘", pr))
    if (out / "plan.json").exists():
        tasks = json.loads((out / "plan.json").read_text())["tasks"]
        note = "按 plan.json"
    else:
        tasks = [{"id": t, "box": "部件图出来后确定"} for t in TASKS]
        note = "部件图未出，按最多任务估（部件太少的任务会自动跳过）"
    for t in tasks:
        tid = t["id"]
        if all((out / "split" / f"{tid}__{n}.png").exists() for n, _ in TASKS[tid]["layers"]):
            continue
        if tid == "open_mouth":
            pr = P.OPEN_MOUTH
        else:
            pr = P.split_prompt(f"[裁剪框 {t['box']}] Extract the parts listed below. Part map colors involved: "
                                f"{', '.join(TASKS[tid]['sem'])}.\n", TASKS[tid]["layers"])
        calls.append((f"split:{tid}", "立绘(+部件图+泥塑)裁剪", pr))
    lines = [f"DRY RUN · 工作目录 {out}", f"模型 {nb3.DEFAULT_MODEL}（可被 NB3_MODEL 覆盖）",
             f"将要调用 NB3 {len(calls)} 次（{note}；不含失败重试，单次最多重试 3 次）", ""]
    for n, (tag, inp, pr) in enumerate(calls, 1):
        lines += [f"## {n}. {tag}  输入：{inp}", pr, ""]
    txt = "\n".join(lines)
    (out / "dry_run.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"（已存到 {out / 'dry_run.txt'}）")


def main() -> None:
    ap = argparse.ArgumentParser(description="一张图/一句话 -> 浏览器里会动的 Live2D 角色（只需 GEMINI_API_KEY）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="完整流程")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", help="输入图片（立绘、照片、自拍都可）")
    g.add_argument("--prompt", help="一句话描述角色，从零生成")
    g.add_argument("--spec", help="角色设定卡 .md，取其中 '> ' 开头的提示词段")
    r.add_argument("--ref", action="append", default=[], help="设计参考图，可多次给（配合 --prompt/--spec）")
    r.add_argument("--out", help="工作目录，默认 ./live2d_out/<id>")
    r.add_argument("--id", help="角色 ID（英文），默认取文件名")
    r.add_argument("--label", help="舞台上显示的名字")
    r.add_argument("--keep-art", action="store_true", help="输入已是合格立绘，不重绘")
    r.add_argument("--force", choices=STEPS, help="从这一步起重跑")
    r.add_argument("--until", choices=["normalize", "perceive", "all"], default="all",
                   help="跑到这一步就停，先看结果再决定是否继续花钱")
    r.add_argument("--dry-run", action="store_true", help="不调 API，只打印将要发出的全部请求与提示词")
    r.add_argument("--no-serve", action="store_true", help="只生成，不启动舞台")
    r.add_argument("--port", type=int, default=8798)
    s = sub.add_parser("serve", help="启动已生成角色的舞台")
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=8798)
    s.add_argument("--no-open", action="store_true")
    a = ap.parse_args()

    if a.cmd == "serve":
        out = Path(a.out)
        info = json.loads((out / "job.json").read_text())
        site = install_site(out, info["id"], info["label"])
        serve(site, info["id"], a.port, not a.no_open)
        return

    desc = read_spec(a.spec) if a.spec else a.prompt
    base = a.id or (Path(a.image).stem if a.image else Path(a.spec).stem if a.spec else a.prompt)
    char_id = slug(base)
    label = a.label or base[:16]
    out = Path(a.out or f"live2d_out/{char_id}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.force:
        _invalidate(out, a.force)
    if a.dry_run:
        dry_run(out, a, desc)
        return
    (out / "job.json").write_text(json.dumps({"id": char_id, "label": label, "image": a.image, "spec": a.spec,
                                              "ref": a.ref, "prompt": desc}, ensure_ascii=False, indent=2))
    t0 = time.time()
    log(f"角色 {char_id}，工作目录 {out}")
    if not (out / "portrait.png").exists():
        step_normalize(out, a.image, desc, a.keep_art, a.ref)
    if a.until == "normalize":
        log(f"已停在定稿。先看 {out / 'portrait.png'}，满意再去掉 --until 继续；不满意用 --force normalize 重画。")
        return
    if not perceive_done(out):
        step_perceive(out)
    if not (out / "plan.json").exists() or _plan_stale(out):
        step_plan(out)
    if a.until == "perceive":
        log(f"已停在感知。先看 {out / 'perceive'} 和 plan.json，满意再去掉 --until 继续拆层。")
        return
    step_split(out)
    if not (out / "layers.json").exists():
        step_assemble(out)
    if not (out / "model" / "model.json").exists():
        step_rig(out, char_id, label)
    step_pack(out, char_id)
    import video_assets
    stats = video_assets.build(out)
    log("视频素材 -> " + str(out / "video") + "  计数：" + " · ".join(f"{k} {v}" for k, v in stats.items() if k != "次序关系"))
    calls = sum(1 for _ in open(out / "calls.jsonl")) if (out / "calls.jsonl").exists() else 0
    log(f"完成，用时 {time.time() - t0:.0f}s，NB3 请求 {calls} 次（含重试）。产物：{out / (char_id + '.k2d')}")
    site = install_site(out, char_id, label)
    if not a.no_serve:
        serve(site, char_id, a.port)


def _invalidate(out: Path, step: str) -> None:
    idx = STEPS.index(step)
    targets = {
        "normalize": ["portrait.png"], "perceive": ["perceive"], "plan": ["plan.json"], "split": ["split"],
        "assemble": ["layers.json", "layers", "qa_recomposite.png"], "rig": ["model"], "pack": ["video"],
    }
    for s in STEPS[idx:]:
        for t in targets[s]:
            p = out / t
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()


if __name__ == "__main__":
    try:
        main()
    except nb3.NB3Error as e:
        print(f"\n✗ {e}\n  修好后重跑同一条命令即可从断点继续。", file=sys.stderr)
        sys.exit(1)
