# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
"""合成过程视频（3:4 竖屏 720×960，30fps）。不调 API。

结构：先放成品 2 秒，再倒回讲 5 节（看懂 / 拆开 / 排好 / 绑上 / 动起来），片尾定格。
画面满屏；每节大标题排在人物身后（被头发挡住一部分，演示"分层"），关键数字和一行说明做成底部字幕；
顶部 5 颗四角星标进度。

输入：<out>/portrait.png、perceive/、layers/ + layers.json、video/stats.json，
以及 video_record.py 录下的 video/stage_frames/（live/ 帧、meshes.json、skeleton.json、live_telemetry.json）。
输出：<out>/video/成片/live2d_process.mp4 和几张检查截图。
配色取自角色本身：深夜蓝紫底、发色蓝→紫→粉渐变、银色四角星。

用法：uv run scripts/video_compose.py --out live2d_out/gemini [--preview]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import imaging as im  # noqa: E402
import prompts as P  # noqa: E402

W, H = 720, 960
IMG_H = H
FPS = 30
SQ = 880               # 角色方图边长
CX, CY = (W - SQ) // 2, 166   # 角色方图在画布上的位置：头顶约 y=210，裙摆略出底边

# —— 配色（取自角色）——
BG_TOP = (18, 15, 38)
BG_BOT = (31, 24, 66)
GLOW = (120, 90, 230)
PANEL = (244, 241, 251)
INK = (27, 24, 56)
SUB = (92, 86, 122)
MUTED = (143, 137, 181)
ACCENT = (107, 95, 209)
SILVER = (205, 208, 228)
GRAD = [(79, 123, 255), (139, 92, 246), (232, 121, 249)]
FG, SHADE, GHOST_A, STARS = (255, 255, 255), (10, 8, 22), 31, True

# 候选配色（--theme）。字段：底色上/下、光晕、强调渐变、文字色、底部压暗色、身后淡字不透明度、星点
THEMES = {
    "graphite": dict(name="石墨银", top=(20, 21, 24), bot=(30, 31, 35), glow=(58, 60, 68),
                     grad=[(150, 152, 162), (206, 206, 214), (246, 245, 248)], fg=(236, 234, 230),
                     shade=(12, 12, 14), ghost=26, stars=False),
    "ink_pearl": dict(name="墨蓝珍珠", top=(9, 13, 24), bot=(16, 23, 38), glow=(36, 54, 86),
                      grad=[(140, 168, 214), (190, 186, 226), (234, 224, 238)], fg=(232, 234, 242),
                      shade=(6, 9, 18), ghost=28, stars=True),
    "plum_gold": dict(name="黑梅香槟", top=(17, 12, 17), bot=(27, 19, 27), glow=(66, 42, 66),
                      grad=[(160, 130, 90), (201, 179, 126), (230, 214, 172)], fg=(240, 234, 224),
                      shade=(11, 8, 11), ghost=26, stars=False),
    "paper": dict(name="纸本暖灰", top=(238, 234, 227), bot=(225, 220, 211), glow=(246, 243, 238),
                  grad=[(88, 80, 138), (122, 106, 168), (166, 138, 188)], fg=(28, 26, 32),
                  shade=(232, 228, 220), ghost=22, stars=False),
    "midnight": dict(name="现版深夜蓝紫", top=(18, 15, 38), bot=(31, 24, 66), glow=(120, 90, 230),
                     grad=[(79, 123, 255), (139, 92, 246), (232, 121, 249)], fg=(255, 255, 255),
                     shade=(10, 8, 22), ghost=31, stars=True),
}


def apply_theme(key: str):
    global BG_TOP, BG_BOT, GLOW, GRAD, FG, SHADE, GHOST_A, STARS, SILVER
    t = THEMES[key]
    BG_TOP, BG_BOT, GLOW, GRAD = t["top"], t["bot"], t["glow"], t["grad"]
    FG, SHADE, GHOST_A, STARS = t["fg"], t["shade"], t["ghost"], t["stars"]
    SILVER = t["grad"][2] if key != "paper" else (90, 84, 120)
LABEL = (169, 166, 214)

PART_CN = {
    "back_hair": "后发", "front_hair": "前发", "headwear": "头饰", "accessories": "饰品", "face": "脸",
    "neck_chest": "颈胸", "sleeves_outer": "外袖", "arms_hands": "手臂", "topwear": "上衣",
    "waist_belt": "腰带", "lower_garment": "下装",
}
PERC = [("clay", "CLAY 泥塑"), ("depth", "DEPTH 深度"), ("normals", "NORMALS 法线"),
        ("metalness", "METAL 金属度"), ("part_seg", "PARTS 部件")]
JP = [("後ろ髪", "后发"), ("後頭部", "后脑"), ("前髪", "刘海"), ("横髪", "侧发"), ("お団子", "丸子头"),
      ("アホ毛", "呆毛"), ("ピン留め", "发卡"), ("腰帯飾", "腰带饰"), ("腰帯", "腰带"), ("胸飾", "胸饰"),
      ("首", "脖子"), ("腕", "手臂"), ("袖", "袖"), ("耳", "耳"), ("輪郭ベース", "脸型"), ("頬", "腮红"),
      ("顎影", "下巴影"), ("影", "影"), ("鼻", "鼻"), ("白目", "眼白"), ("瞳ベース", "虹膜"), ("瞳孔", "瞳孔"),
      ("ハイライト1", "高光"), ("下まつ毛", "下睫毛"), ("上まつ毛", "上睫毛"), ("口腔", "口腔"),
      ("閉口", "闭嘴"), ("眉", "眉")]
HIDDEN_BY_DEFAULT = {"口腔"}
BY_CN = {"colour": "颜色", "same": "同组", "depth": "深度", "default": "默认"}


def cn(name: str) -> str:
    for a, b in JP:
        name = name.replace(a, b)
    return name.replace("R", "右").replace("L", "左")


def font_path(pattern: str) -> tuple[str, int]:
    out = subprocess.run(["fc-match", "-f", "%{file}|%{index}", pattern], capture_output=True, text=True).stdout
    f, i = out.split("|")
    return f, int(i)


def F(pattern: str, size: int) -> ImageFont.FreeTypeFont:
    f, i = font_path(pattern)
    return ImageFont.truetype(f, size, index=i)


# —— 基础图 ——
def load_rgba(p: Path, size=SQ) -> Image.Image:
    return Image.open(p).convert("RGBA").resize((size, size), Image.LANCZOS)


def place(sq: Image.Image) -> Image.Image:
    """角色方图放到 720×960 透明画布上。"""
    c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    c.alpha_composite(sq, (CX, CY)) if CX >= 0 else c.alpha_composite(sq.crop((-CX, 0, SQ, SQ)), (0, CY))
    return c


def make_bg() -> Image.Image:
    y = np.linspace(0, 1, IMG_H)[:, None, None]
    a, b = np.array(BG_TOP), np.array(BG_BOT)
    g = (a * (1 - y) + b * y) * np.ones((1, W, 1))
    yy, xx = np.mgrid[0:IMG_H, 0:W]
    r = np.hypot((xx - W / 2) / (W * 0.55), (yy - IMG_H * 0.42) / (IMG_H * 0.5))
    glow = np.clip(1 - r, 0, 1) ** 2 * 0.16
    g = g * (1 - glow[..., None]) + np.array(GLOW) * glow[..., None]
    img = Image.fromarray(g.clip(0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(7)
    vig = np.clip((np.hypot((xx - W / 2) / (W * 0.62), (yy - IMG_H / 2) / (IMG_H * 0.62)) - 0.55) / 0.6, 0, 1) ** 1.6 * 0.55
    g = g * (1 - vig[..., None])
    img = Image.fromarray(g.clip(0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    for _ in range(12 if STARS else 0):  # 稀疏星点
        x, yv, s = rng.uniform(0, W), rng.uniform(0, IMG_H), rng.uniform(0.8, 1.6)
        al = int(rng.uniform(25, 70))
        star(d, x, yv, s, SILVER + (al,))
    return img


def star(d: ImageDraw.ImageDraw, x, y, r, fill):
    """四角星（角色胸饰的形状）。"""
    k = r * 0.28
    d.polygon([(x, y - r * 2), (x + k, y - k), (x + r * 2, y), (x + k, y + k),
               (x, y + r * 2), (x - k, y + k), (x - r * 2, y), (x - k, y - k)], fill=fill)


def grad_bar(w: int, h: int) -> Image.Image:
    xs = np.linspace(0, 1, max(w, 1))
    cols = []
    for t in xs:
        if t < 0.5:
            u = t / 0.5; a, b = GRAD[0], GRAD[1]
        else:
            u = (t - 0.5) / 0.5; a, b = GRAD[1], GRAD[2]
        cols.append([a[i] * (1 - u) + b[i] * u for i in range(3)])
    arr = np.array(cols, np.uint8)[None].repeat(h, 0)
    return Image.fromarray(arr, "RGB")


def ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


# —— 素材预处理 ——
class Assets:
    def __init__(self, out: Path):
        self.out = out
        sf = out / "video" / "stage_frames"
        self.stats = json.loads((out / "video" / "stats.json").read_text())
        portrait = Image.open(out / "portrait.png").convert("RGBA")
        self.portrait = portrait.resize((SQ, SQ), Image.LANCZOS)
        alpha = np.array(self.portrait)[..., 3]
        self.alpha = alpha
        # 感知图：用原画透明度做遮罩
        self.perc = []
        for key, _ in PERC:
            p = np.array(load_rgba(out / "perceive" / f"{key}.png"))
            p[..., 3] = alpha
            self.perc.append(Image.fromarray(p, "RGBA"))
        # 部件类遮罩
        seg = im.load(out / "perceive" / "part_seg.png")
        pa = im.load(out / "portrait.png")
        masks = im.palette_masks(seg, P.PALETTE, im.alpha_mask(pa, 20))
        self.parts = []
        for name, col in P.PALETTE[1:]:
            m = masks[name]
            if m.sum() < 300:
                continue
            mi = Image.fromarray((m * 255).astype(np.uint8), "L").resize((SQ, SQ), Image.BILINEAR)
            self.parts.append((name, col, mi))
        # 图层累计叠加
        lj = json.loads((out / "layers.json").read_text())
        self.layer_names = [l["name"] for l in lj["layers"]]
        self.order = lj["order"]
        self.qa = lj["qa_error"]
        acc = Image.new("RGBA", (SQ, SQ), (0, 0, 0, 0))
        self.stack = []
        for l in lj["layers"]:
            acc = acc.copy()
            if l["name"] not in HIDDEN_BY_DEFAULT:  # 张嘴口腔默认隐藏，同舞台
                acc.alpha_composite(load_rgba(out / "layers" / l["file"]))
            self.stack.append(acc)
        # 网格线框（按各层透明度剔除空白三角形）与骨骼
        self.sk = json.loads((sf / "skeleton.json").read_text())
        self.wire = self._wire(json.loads((sf / "meshes.json").read_text()), lj)
        self.tel = json.loads((sf / "live_telemetry.json").read_text())
        self.live = sorted((sf / "live").glob("*.png"))
        self.live_fit = self._fit_live()
        # 皮肤层（脖子起）到上衣叠上之前画面会露身体：这段画面停在前一层，计数照常
        names = self.layer_names
        self.skin_gap = (names.index("首"), names.index("上衣")) if "首" in names and "上衣" in names else None

    def shown_index(self, k: int) -> int:
        if self.skin_gap and self.skin_gap[0] < k <= self.skin_gap[1]:
            return self.skin_gap[0]
        return k

    def _fit_live(self):
        """让舞台帧里的角色与原画同大同位：按头顶和左右最宽处对齐。"""
        def box(a):
            ys, xs = np.nonzero(a > 40)
            return xs.min(), xs.max(), ys.min()
        lf = np.array(Image.open(self.live[0]).convert("RGBA"))[..., 3]
        lx0, lx1, ly0 = box(lf)
        px0, px1, py0 = box(self.alpha)
        k = (px1 - px0) / (lx1 - lx0)
        return k, px0 - lx0 * k, py0 - ly0 * k

    def _wire(self, meshes, lj) -> Image.Image:
        files = {l["name"]: l["file"] for l in lj["layers"]}
        SS = 2  # 2 倍画再缩小，抗锯齿
        size = SQ * SS
        k = size / 2048
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        col = (225, 220, 255, 150)
        col_diag = (225, 220, 255, 70)   # 斜边淡一些：完整三角网，又不糊成一片
        all_y, dots = [], []
        for m in meshes:
            pos = np.array(m["pos"], np.float32).reshape(-1, 2)
            all_y.append(pos[:, 1] * SQ / 2048)
            f = files.get(m["name"])
            if not f:
                continue
            a = np.array(Image.open(self.out / "layers" / f).convert("RGBA"))[..., 3]
            idx = np.array(m["idx"], np.int64).reshape(-1, 3)
            tri = pos[idx]                               # (n,3,2)
            c = tri.mean(1).round().astype(int).clip(0, 2047)
            keep = a[c[:, 1], c[:, 0]] > 25
            dots.append(pos[np.unique(idx[keep])] * SQ / 2048)
            for t in tri[keep]:
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    (x0, y0), (x1, y1) = t[i], t[j]
                    diag = abs(x0 - x1) > 0.5 and abs(y0 - y1) > 0.5
                    d.line([(x0 * k, y0 * k), (x1 * k, y1 * k)], fill=col_diag if diag else col, width=1)
        # 扫描计数用全部顶点的纵坐标；光点只用画在角色上的顶点
        self.vy_all = np.sort(np.concatenate(all_y))
        self.dots = np.concatenate(dots)
        return img.resize((SQ, SQ), Image.LANCZOS)


# —— 文字层 ——
EN = {0: "LIVE2D FROM ONE IMAGE", 1: "SEE", 2: "SPLIT", 3: "ORDER", 4: "RIG", 5: "LIVE"}
WHITE = (240, 238, 250)
CORNER = {1: "2048² · 5 MAPS · 11 PARTS", 2: "50 LAYERS · INPAINTED", 3: "36 PAIRS · DIFF 4.15",
          4: "188,562 VERTS · 7 CLUMPS", 5: "WEBGPU · 30 FPS"}
GHOST = {0: "会动", 1: "看懂", 2: "拆开", 3: "排好", 4: "绑上", 5: "动起来"}


class Fonts:
    def __init__(self):
        self.ghost = F("Songti SC:light", 200)        # 人物身后的淡字
        self.title = F("Songti SC:regular", 40)
        self.kick = F("Menlo", 12)
        self.num = F("PingFang SC:thin", 64)
        self.unit = F("PingFang SC:light", 19)
        self.desc = F("PingFang SC:light", 16)
        self.small = F("PingFang SC:light", 12)
        self.mono = F("Menlo", 12)
        self.cn_s = F("PingFang SC:light", 12)
        self.cover_title = F("Songti SC:black", 60)
        self.cover_sub = F("PingFang SC:medium", 28)


def tracked(d: ImageDraw.ImageDraw, xy, text: str, font, fill, track: float):
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=font, fill=fill)
        x += d.textlength(ch, font=font) + track
    return x


def big_title(text: str, f: Fonts, alpha: float) -> Image.Image:
    """人物身后的淡字：宋体细体、白色约 12%、字距拉开。下半截被耳朵、呆毛挡住。"""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    track = 26
    w = sum(d.textlength(c, font=f.ghost) for c in text) + track * (len(text) - 1)
    tracked(d, ((W - w) / 2, 70), text, f.ghost, FG + (int(GHOST_A * alpha),), track)
    return layer


def bottom_shade() -> Image.Image:
    y = np.linspace(0, 1, H)
    a = np.clip((y - 0.58) / 0.30, 0, 1) ** 1.3 * 235
    arr = np.zeros((H, W, 4), np.uint8)
    arr[..., :3] = SHADE
    arr[..., 3] = a[:, None].astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def track_lines(frame: Image.Image, lit: int, n=5):
    """顶部 5 段细线：已过的半透明白，当前段发色渐变。"""
    d = ImageDraw.Draw(frame)
    seg, gap = 34, 8
    x0 = (W - (seg * n + gap * (n - 1))) / 2
    for i in range(n):
        x = int(x0 + i * (seg + gap))
        if i == lit - 1:
            frame.paste(grad_bar(seg, 2), (x, 24))
        else:
            d.rectangle([x, 24, x + seg - 1, 25], fill=FG + (120 if i < lit - 1 else 45,))


def corner(frame: Image.Image, text: str, f: Fonts):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w = sum(d.textlength(c, font=f.mono) + 1.5 for c in text)
    tracked(d, (W - 28 - w, 46), text, f.mono, FG + (120,), 1.5)
    frame.alpha_composite(layer)


def caption(frame: Image.Image, f: Fonts, lit: int, title: str, num: str | None, unit: str,
            line: str, alpha: float):
    """左下编辑排版：编号＋细线＋英文 / 中文标题 / 细体数字＋渐变短线 / 一行说明。淡入时上浮。"""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = 40
    y0 = H - 262 + int(10 * (1 - alpha))
    kick = f"{lit:02d} / 05" if lit else "00"
    xe = tracked(d, (x, y0), kick, f.kick, FG + (150,), 2)
    d.line([(xe + 10, y0 + 8), (xe + 58, y0 + 8)], fill=FG + (90,), width=1)
    tracked(d, (xe + 68, y0), EN.get(lit, ""), f.kick, FG + (150,), 3)
    tracked(d, (x - 2, y0 + 24), title, f.title, FG + (255,), 4)
    yn = y0 + 86
    if num:
        d.text((x - 3, yn - 6), num, font=f.num, fill=FG + (255,))
        nw = d.textlength(num, font=f.num)
        d.text((x + nw + 8, yn + 34), unit, font=f.unit, fill=FG + (190,))
        layer.paste(grad_bar(44, 2).convert("RGBA"), (x, yn + 76))
    d.text((x, H - 74 + int(10 * (1 - alpha))), line, font=f.desc, fill=FG + (185,))
    if alpha < 1:
        a = np.array(layer)
        a[..., 3] = (a[..., 3] * alpha).astype(np.uint8)
        layer = Image.fromarray(a, "RGBA")
    frame.alpha_composite(layer)


# —— 封面（12-10 本人定：对照对标封面，满屏纸本，不放底部面板）——
COV_X0 = 250                 # 感知图竖条从画布这一列开始，到右边缘
COV_SW = (W - COV_X0) / len(PERC)
COV_ORDER = [0, 1, 2, 4, 3]  # 竖条次序：部件图换到第 4 条，落在头发和肩上；最右一条多是空白，放金属度


def layered_text(layer: Image.Image, xy, text: str, font, stack, gap: int):
    """错层字：stack 自下而上 [(偏移, 颜色)]；每层先画一圈纸色缝再画字。"""
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).text(xy, text, font=font, fill=255)
    halo = m.filter(ImageFilter.MaxFilter(gap * 2 + 1)) if gap else None
    for (dx, dy), col in stack:
        for mk, c in (((halo, SHADE),) if halo else ()) + ((m, col),):
            sh = Image.new("L", (W, H), 0)
            sh.paste(mk, (dx, dy))
            layer.paste(Image.new("RGBA", (W, H), tuple(c) + (255,)), (0, 0), sh)


def cover_overlay(frame: Image.Image, f: Fonts, a: float, cut: float, nl: int, qa: float):
    """竖条分隔线与标签（随擦除消失），左下大标题与前后对比（随 a 淡出）。"""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for k in range(len(PERC)):
        x = COV_X0 + k * COV_SW
        if x > cut:
            d.line([(x, 0), (x, H - 330)], fill=FG + (70,), width=1)
        if x + COV_SW - 14 > cut:
            en, zh = PERC[COV_ORDER[k]][1].split(" ")
            ly = H - 392 + (k % 2) * 28
            tw = d.textlength(en + " ", font=f.mono) + d.textlength(zh, font=f.cn_s)
            lx = min(max(x + 6, cut + 6), W - 8 - tw)
            d.rectangle([lx - 4, ly - 4, lx + tw + 3, ly + 15], fill=BG_TOP + (215,))
            mixed_text(d, lx, ly, PERC[COV_ORDER[k]][1], f, FG + (215,))
    frame.alpha_composite(layer)

    # 文字区再压一层纸色，大标题在手机缩略图里也读得清
    y = np.linspace(0, 1, H)
    sa = np.clip((y - 0.60) / 0.12, 0, 1) ** 1.2 * 225 * a
    sh = np.zeros((H, W, 4), np.uint8)
    sh[..., :3] = SHADE
    sh[..., 3] = sa[:, None].astype(np.uint8)
    frame.alpha_composite(Image.fromarray(sh, "RGBA"))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x = 40
    xe = tracked(d, (40, 44), "LIVE2D", f.kick, FG + (170,), 2)
    d.text((xe + 8, 42), "· 一张图到会动", font=f.cn_s, fill=FG + (170,))
    corner(layer, "OPEN SOURCE · MIT", f)
    y0 = H - 250
    xe = tracked(d, (x, y0), "NANO BANANA 3", f.kick, FG + (170,), 2)
    d.line([(xe + 10, y0 + 8), (xe + 50, y0 + 8)], fill=FG + (110,), width=1)
    d.text((xe + 60, y0 - 2), "单图转 Live2D", font=f.cn_s, fill=FG + (170,))
    # 大标题「一张图，直出 Live2D」：一层浅色纸影、错开 3 像素、无描缝（12-10 本人：两层太花→收敛；淡紫像重影→浅色纸影）；副标题纯字
    yt = y0 + 26
    layered_text(layer, (x - 3, yt), "一张图，直出 Live2D", f.cover_title,
                 [((3, 3), (214, 206, 228)), ((0, 0), FG)], gap=0)
    d.text((x, yt + 100), "一个 skill 全部搞定", font=f.cover_sub, fill=FG + (235,))
    if a < 1:
        arr = np.array(layer)
        arr[..., 3] = (arr[..., 3] * a).astype(np.uint8)
        layer = Image.fromarray(arr, "RGBA")
    frame.alpha_composite(layer)


def mixed_text(d: ImageDraw.ImageDraw, x: float, y: float, s: str, f: Fonts, fill):
    """ASCII 用 Menlo，其余用苹方。"""
    run, is_a = "", None
    for ch in s + "\0":
        a = ord(ch) < 128
        if ch == "\0" or (is_a is not None and a != is_a):
            if run:
                ft = f.mono if is_a else f.cn_s
                d.text((x, y + (0 if is_a else -2)), run, font=ft, fill=fill)
                x += d.textlength(run, font=ft)
            run = ""
        if ch != "\0":
            run += ch
            is_a = a


RIG_BEAM = [(96, 130, 255), (170, 120, 250), (236, 140, 230)]   # 扫描亮带：人物发色蓝→紫→粉
RIG_BONE = (236, 140, 230)


def skeleton_points(sk: dict):
    k = SQ / 2048
    hr = sk["headRig"]
    P = lambda v: (v[0] * k, v[1] * k)
    chain = [P(x) for x in reversed(sk["spine"][1:])] + [P(hr["collar"]), P(hr["chin"]), P(hr["center"]), P(hr["crown"])]
    side = [P(hr["sideL"]), P(hr["sideR"])]
    return chain, side, P(hr["center"])


def skeleton_glow(sk: dict, bu: float) -> Image.Image:
    """骨链自下而上逐节点亮：粗线带柔光，每个关节亮起时扩出一圈脉冲光环。"""
    chain, side, center = skeleton_points(sk)
    joints = chain + side
    n = len(joints)
    lit = [bu >= i / n for i in range(n)]
    layer = Image.new("RGBA", (SQ, SQ), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(1, len(chain)):
        if lit[i]:
            d.line([chain[i - 1], chain[i]], fill=RIG_BONE + (240,), width=4)
    for j, p in enumerate(side):
        if lit[len(chain) + j]:
            d.line([center, p], fill=RIG_BONE + (240,), width=3)
    glow = layer.filter(ImageFilter.GaussianBlur(6))
    out = Image.new("RGBA", (SQ, SQ), (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(glow)
    out.alpha_composite(layer)
    d = ImageDraw.Draw(out)
    for i, p in enumerate(joints):
        if not lit[i]:
            continue
        age = (bu - i / n) / 0.25
        if age < 1:
            r = 6 + 26 * age
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], outline=RIG_BONE + (int(220 * (1 - age)),), width=2)
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(255, 255, 255, 255), outline=RIG_BONE + (255,), width=2)
    return out


def ripple(img: Image.Image, center, ru: float, amp=10.0) -> Image.Image:
    """从 center 向外传一道波纹：只挪线框像素，表示网格能被拉动。"""
    if ru <= 0 or ru >= 1:
        return img
    a = np.array(img)
    yy, xx = np.mgrid[0:SQ, 0:SQ].astype(np.float32)
    dx, dy = xx - center[0], yy - center[1]
    r = np.hypot(dx, dy) + 1e-3
    R = ru * SQ * 0.9
    bump = np.exp(-((r - R) / 36) ** 2) * amp * (1 - 0.6 * ru)
    sx = np.clip((xx - dx / r * bump).round().astype(int), 0, SQ - 1)
    sy = np.clip((yy - dy / r * bump).round().astype(int), 0, SQ - 1)
    return Image.fromarray(a[sy, sx], "RGBA")


def draw_skeleton(img: Image.Image, sk: dict, u: float):
    k = SQ / 2048
    d = ImageDraw.Draw(img)
    col = GRAD[2] + (int(230 * u),)
    joint = SILVER + (int(255 * u),)
    sp = [(x * k, y * k) for x, y in sk["spine"]]
    hr = sk["headRig"]
    chain = [tuple(v * k for v in hr["crown"]), tuple(v * k for v in hr["center"]),
             tuple(v * k for v in hr["chin"]), tuple(v * k for v in hr["collar"])] + sp[1:]
    n = max(2, int(round(len(chain) * u)))
    d.line(chain[:n], fill=col, width=3)
    side = [tuple(v * k for v in hr["sideL"]), tuple(v * k for v in hr["center"]), tuple(v * k for v in hr["sideR"])]
    if u > 0.5:
        d.line(side, fill=col, width=2)
    for p in chain[:n] + (side if u > 0.5 else []):
        d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=joint, outline=GRAD[1] + (255,))


# —— 配乐（12-10 本人选：代码合成原创配乐，不下载素材）——
SR = 44100
BPM = 90
# 和弦每小节一个：Fmaj7 → Am7 → Dm7 → B♭maj7（MIDI 音高）
CHORDS = [[53, 57, 60, 64], [57, 60, 64, 67], [50, 53, 57, 60], [46, 50, 53, 57]]


def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _env(n, a, r):
    """线性起音 a 秒、指数释放到 n 结束。"""
    t = np.arange(n) / SR
    e = np.minimum(1.0, t / max(a, 1e-4))
    return e * np.exp(-np.maximum(0, t - a) / max(r, 1e-4))


def _bell(f, dur=1.6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t / 0.9) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / 0.25)
         + 0.12 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t / 0.08))
    return s * np.minimum(1, t / 0.003)


def _lp(x, k):
    """盒式滑动平均当低通，k 为采样点数。"""
    return np.convolve(x, np.ones(k) / k, mode="same") if k > 1 else x


def _add(buf, sig, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= buf.shape[1] or i + len(sig) <= 0:
        return
    sig = sig[max(0, -i):]
    i = max(0, i)
    sig = sig[: buf.shape[1] - i]
    buf[0, i:i + len(sig)] += sig * gain * (1 - pan) * 0.5 * 2 ** 0.5
    buf[1, i:i + len(sig)] += sig * gain * (1 + pan) * 0.5 * 2 ** 0.5


def make_music(path: Path, mk: dict):
    """轻电子氛围：和弦垫底＋钟琴点缀；封面擦除扫音、换节轻敲、扫描上升音、关节叮声、「动起来」进鼓，片尾渐弱。"""
    import wave
    rng = np.random.default_rng(3)
    T = mk["total"]
    n = int(T * SR) + SR // 10   # 尾部多 0.1 秒静音，免得 -shortest 截掉最后几帧画面
    buf = np.zeros((2, n))
    beat = 60 / BPM
    bar = beat * 4
    # 和弦垫：每小节一个和弦，正弦＋弱二三次谐波，慢起慢落，左右略错音高做宽度
    for b in range(int(T / bar) + 2):
        notes = CHORDS[b % 4]
        L = int((bar + 1.2) * SR)
        t = np.arange(L) / SR
        e = np.minimum(1, t / 0.9) * np.clip((bar + 1.2 - t) / 1.2, 0, 1)
        for j, m in enumerate(notes):
            for side, det in ((-0.6, 0.998), (0.6, 1.002)):
                f = _hz(m + 12) * det
                s = np.sin(2 * np.pi * f * t) + 0.18 * np.sin(4 * np.pi * f * t) + 0.06 * np.sin(6 * np.pi * f * t)
                _add(buf, s * e, b * bar, 0.035, side)
    # 钟琴：每拍半拍取和弦音往上一个八度，稀疏、左右交替
    pat = [0, 2, 1, 3, 2, 1, 3, 0]
    k = 0
    tt = 0.0
    while tt < T - 1.0:
        b = int(tt / bar)
        if rng.random() < 0.7:
            m = CHORDS[b % 4][pat[k % 8]] + 24
            _add(buf, _bell(_hz(m)), tt, 0.05, -0.5 if k % 2 else 0.5)
        k += 1
        tt += beat / 2 if tt >= mk["live"][0] else beat
    # 封面擦除：带通噪声扫音，随擦除由暗到亮
    w0, w1 = mk["wipe"]
    L = int((w1 - w0 + 0.4) * SR)
    nz = rng.standard_normal(L)
    sw = _lp(nz, 6) - _lp(nz, 40)
    t = np.arange(L) / SR
    _add(buf, sw * np.sin(np.pi * np.clip(t / (w1 - w0 + 0.4), 0, 1)) ** 2, w0, 0.22)
    # 每次换节：短促轻敲（滤过的噪声＋高音叮）
    for c in mk["cuts"]:
        L = int(0.25 * SR)
        nz = rng.standard_normal(L)
        _add(buf, (_lp(nz, 3) - _lp(nz, 20)) * _env(L, 0.001, 0.03), c, 0.18)
        _add(buf, _bell(_hz(84), 0.8), c, 0.03)
    # 绑上段扫描：上升扫频
    s0, s1 = mk["scan"]
    L = int((s1 - s0) * SR)
    t = np.arange(L) / SR
    f = 220 * (1200 / 220) ** (t / t[-1])
    ph = 2 * np.pi * np.cumsum(f) / SR
    _add(buf, (np.sin(ph) + 0.3 * np.sin(2 * ph)) * np.sin(np.pi * t / t[-1]) ** 1.5, s0, 0.06)
    # 关节点亮：一声一个叮，音高逐级上行
    for i, tj in enumerate(mk["joints"]):
        _add(buf, _bell(_hz(72 + [0, 2, 4, 7, 9, 12, 14, 16, 19][i % 9]), 0.9), tj, 0.07, (i % 3 - 1) * 0.4)
    # 「动起来」：底鼓每拍、踩镲反拍、低音跟和弦根音
    l0, l1 = mk["live"]
    tt = l0
    while tt < min(l1 + 0.01, T - 0.6):
        L = int(0.35 * SR)
        t = np.arange(L) / SR
        kick = np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-t / 0.04)) / SR) * np.exp(-t / 0.12)
        _add(buf, kick, tt, 0.32)
        Lh = int(0.06 * SR)
        nz = rng.standard_normal(Lh)
        _add(buf, (nz - _lp(nz, 4)) * _env(Lh, 0.001, 0.015), tt + beat / 2, 0.07, 0.3)
        root = CHORDS[int(tt / bar) % 4][0] - 12
        Lb = int(beat * SR)
        t = np.arange(Lb) / SR
        _add(buf, np.sin(2 * np.pi * _hz(root) * t) * _env(Lb, 0.01, 0.3), tt, 0.12)
        tt += beat
    # 简单混响：几路衰减延迟
    wet = np.zeros_like(buf)
    for d, g in ((0.043, 0.35), (0.071, 0.28), (0.113, 0.22), (0.167, 0.16), (0.241, 0.1)):
        s = int(d * SR)
        wet[0, s:] += buf[1, :-s] * g
        wet[1, s:] += buf[0, :-s] * g
    out = buf + wet
    # 片尾渐弱、开头 0.05 秒淡入防爆音，峰值压到 -3 dB 并软限幅
    t = np.arange(n) / SR
    out *= np.clip((T - t) / max(0.1, T - mk["end"]), 0, 1) ** 1.5 * np.minimum(1, t / 0.05)
    out = np.tanh(out / np.abs(out).max() * 1.1) * 0.7
    pcm = (out.T * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


# —— 分镜 ——
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", action="store_true", help="只渲染每节检查图，不出视频")
    ap.add_argument("--theme", default="midnight", choices=list(THEMES))
    ap.add_argument("--swatch", action="store_true", help="每套配色各出几帧，拼成对比图")
    ap.add_argument("--music", action="store_true", help="只重新生成配乐并混进现有成片，不重画画面")
    ap.add_argument("--frames", default="", help="逗号分隔的秒数，只出这些时刻的检查图 frame_<秒>.png")
    a = ap.parse_args()
    apply_theme(a.theme)
    out = Path(a.out)
    A = Assets(out)
    f = Fonts()
    bg = make_bg()
    shade = bottom_shade()
    NL, NO, NP = len(A.layer_names), len(A.order), len(A.parts)
    nv = A.sk["nv"]
    clumps = A.sk["sk"].get("clumpCount", 0)
    n_live = len(A.live)

    def live_sq(fi):
        fr = Image.open(A.live[max(0, min(n_live - 1, fi))]).convert("RGBA")
        k, ox, oy = A.live_fit
        fr = fr.resize((int(fr.width * k), int(fr.height * k)), Image.LANCZOS)
        sq = Image.new("RGBA", (SQ, SQ), (0, 0, 0, 0))
        sq.alpha_composite(fr.crop((max(0, -int(ox)), max(0, -int(oy)), fr.width, fr.height)),
                          (max(0, int(ox)), max(0, int(oy))))
        return sq

    def dimmed(img, k):
        arr = np.array(img).astype(np.float32)
        arr[..., :3] *= k
        return Image.fromarray(arr.astype(np.uint8), "RGBA")

    # 每节返回：(角色方图, 大标题, 进度星, 数字, 单位, 说明, 角标列表)
    def cover(u, t):
        """封面：右侧 5 条感知图竖条；0.55 后竖条从左往右擦掉、文字淡出，露出原画接成品。"""
        img = A.portrait.copy()
        cut = COV_X0 + ease((u - 0.55) / 0.45) * (W - COV_X0 + 4)
        for k, pi in enumerate(COV_ORDER):
            pm = A.perc[pi]
            x0 = max(COV_X0 + k * COV_SW, cut) - CX
            x1 = COV_X0 + (k + 1) * COV_SW - CX
            if x1 - x0 >= 1:
                img.paste(pm.crop((int(x0), 0, int(x1), SQ)), (int(x0), 0))
        return (img, "__cover__", 0, None, "", "", [("cover", 1 - ease((u - 0.5) / 0.35), cut)])

    def hook(u, t):
        return (live_sq(int(45 + t * FPS)), "一张图，会动了", 0, None, "", "单图转 Live2D：拆层、绑定、实时驱动，全程走 API", [("corner", "ONE IMAGE → LIVE2D")])

    def see(u, t):
        if u < 0.55:
            v = u / 0.55
            img = A.portrait.copy()
            sweep = ease(v / 0.9) * SQ * 1.02
            bw = SQ / 5
            shown, labels = 0, []
            for i, pm in enumerate(A.perc):
                x0, x1 = int(i * bw), int((i + 1) * bw)
                xe = int(min(x1, sweep))
                if xe <= x0:
                    continue
                shown += xe >= x1 - 1
                img.alpha_composite(pm.crop((x0, 0, xe, SQ)), (x0, 0))
                labels.append((max(14, CX + x0 + 8), H - 300, PERC[i][1]))
            d = ImageDraw.Draw(img)
            if sweep < SQ:
                for w_, al in ((6, 40), (2, 200)):
                    d.line([(sweep, 0), (sweep, SQ)], fill=GRAD[2] + (al,), width=w_)
            return (img, "看懂", 1, str(shown), "张感知图",
                    "Nano Banana 3 先读懂原画：泥塑、深度、法线、金属度、部件", labels)
        v = (u - 0.55) / 0.45
        img = dimmed(A.portrait, 0.32)
        k = min(NP, int(ease(v / 0.85) * NP + 0.0001))
        for name, col, m in A.parts[:k]:
            over = Image.new("RGBA", (SQ, SQ), col + (0,))
            over.putalpha(m.point(lambda x: int(x * 0.82)))
            img.alpha_composite(over)
        return (img, "看懂", 1, str(k), "类部件", "每个像素归谁：眼睛、手这些小地方再单独放大拆", [])

    def split(u, t):
        k = max(1, min(NL, int(ease(u / 0.85) * NL + 0.5)))
        return (A.stack[A.shown_index(k) - 1], "拆开", 2, str(k), "层",
                "每个部件只从原画拆一次，被挡住的地方由模型补画", [])

    def order(u, t):
        if u < 0.45:
            k = min(NO, int(ease(u / 0.45 / 0.85) * NO + 0.5))
            return (A.stack[-1], "排好", 3, str(k), "对前后关系",
                    "两层重叠时看颜色和深度自动判，不用手排", [])
        v = (u - 0.45) / 0.55
        sp = int(SQ * (0.15 + 0.7 * ease(v / 0.7)))
        img = A.portrait.copy()
        img.paste(A.stack[-1].crop((sp, 0, SQ, SQ)), (sp, 0))
        ImageDraw.Draw(img).line([(sp, 0), (sp, SQ)], fill=SILVER + (230,), width=2)
        labs = [(max(12, CX + sp - 52), CY + 300, "原画"), (min(W - 44, CX + sp + 12), CY + 300, "叠回")]
        return (img, "排好", 3, f"{A.qa}", "平均色差", f"{NL} 层按次序叠回去，和原画几乎重合", labs)

    ys_ = np.nonzero(A.alpha > 40)[0]
    RIG_Y0, RIG_Y1 = float(ys_.min()) - 10, float(ys_.max()) + 10
    wire_glow = A.wire.filter(ImageFilter.GaussianBlur(3))
    _, _, head_c = skeleton_points(A.sk["sk"])
    # 扫描亮带：横向发色渐变，2 像素实芯＋上下指数衰减的柔光
    _xs = np.linspace(0, 1, SQ)
    _dist = np.abs(np.arange(60) - 30)
    _al = np.where(_dist <= 1, 255, 150 * np.exp(-_dist / 7)).astype(np.uint8)
    _b = np.empty((60, SQ, 4), np.uint8)
    for ci in range(3):
        _b[..., ci] = np.interp(_xs, [0, 0.5, 1], [c[ci] for c in RIG_BEAM])[None, :]
    _b[..., 3] = _al[:, None]
    beam = Image.fromarray(_b, "RGBA")

    def rig(u, t):
        """12-10 本人要酷一点：扫描成网（0–55%）→ 骨链点亮（55–85%）→ 波纹试变形（85–100%）。"""
        img = dimmed(A.portrait, 0.5 + 0.5 * (1 - ease(u / 0.2)))
        s = ease(u / 0.55)
        sy = RIG_Y0 + s * (RIG_Y1 - RIG_Y0)
        rows = int(max(0, min(SQ, sy)))
        wire = A.wire
        if u > 0.85:
            wire = ripple(wire, head_c, (u - 0.85) / 0.15)
        if rows > 0:
            img.alpha_composite(wire.crop((0, 0, SQ, rows)), (0, 0))
        if 0 < s < 1:
            # 亮带上方 40 像素的线框加亮，像刚打印出来
            g0 = max(0, rows - 40)
            if rows > g0:
                img.alpha_composite(wire_glow.crop((0, g0, SQ, rows)), (0, g0))
                img.alpha_composite(wire.crop((0, g0, SQ, rows)), (0, g0))
            # 亮带附近的顶点：小光点，越往上越暗（余辉）
            dv = A.dots
            sel = (dv[:, 1] <= sy) & (dv[:, 1] > sy - 70)
            if sel.any():
                acc = np.zeros((SQ, SQ), np.float32)
                p = dv[sel]
                w8 = np.exp(-(sy - p[:, 1]) / 22)
                np.add.at(acc, (p[:, 1].astype(int).clip(0, SQ - 1), p[:, 0].astype(int).clip(0, SQ - 1)), w8)
                acc = np.clip(acc, 0, 1)
                al = Image.fromarray((acc * 255).astype(np.uint8), "L")
                al = Image.fromarray(np.maximum(np.array(al.filter(ImageFilter.MaxFilter(3))),
                                                np.array(al.filter(ImageFilter.GaussianBlur(2))) * 2).clip(0, 255).astype(np.uint8), "L")
                dl = Image.new("RGBA", (SQ, SQ), (255, 236, 252, 0))
                dl.putalpha(al)
                img.alpha_composite(dl)
            img.alpha_composite(beam, (0, int(sy) - 30))
        bu = (u - 0.55) / 0.30
        if bu > 0:
            img.alpha_composite(skeleton_glow(A.sk["sk"], min(1.0, bu)))
        cnt = nv if s >= 1 else int(np.searchsorted(A.vy_all, sy))
        return (img, "绑上", 4, f"{cnt:,}", "个网格顶点",
                f"每层铺上可变形网格，脊柱、头部和 {clumps} 束头发挂上骨链", [])

    def live(u, t):
        fi = min(n_live - 1, int(t * FPS))
        tm = A.tel[fi]
        return (live_sq(fi), "动起来", 5, f"{tm['yaw']:+.1f}°", "头部偏航",
                "转头、甩头发：浏览器里实时算，这段是舞台逐帧录制", [])

    def end(u, t):
        return (live_sq(n_live - 1), "单图转 Live2D", 5, None, "",
                "全程走 API，不用本地显卡", [("credit",), ("corner", "WEBGPU · 30 FPS")])

    segs = [(1.0, cover), (2.0, hook), (3.6, see), (3.0, split), (3.2, order), (2.8, rig), (n_live / FPS, live), (1.8, end)]
    total = sum(s_ for s_, _ in segs)
    nframes = int(round(total * FPS))
    vdir = out / "video" / "成片"
    vdir.mkdir(parents=True, exist_ok=True)
    mp4 = vdir / "live2d_process.mp4"
    XF = 0.25

    def at(t):
        acc = 0.0
        for i, (sec, fn) in enumerate(segs):
            if t < acc + sec or i == len(segs) - 1:
                return i, t - acc
            acc += sec

    def compose(fi):
        t = fi / FPS
        i, t_in = at(t)
        sec, fn = segs[i]
        u = min(1.0, t_in / sec)
        sq, title, lit, num, unit, line, labels = fn(u, t_in)
        frame = Image.new("RGBA", (W, H), BG_TOP + (255,))
        frame.alpha_composite(bg)
        prev = segs[i - 1][1](1.0, segs[i - 1][0]) if i > 0 and t_in < XF else None
        # 身后大字已按本人要求去掉（12-10）
        # 每节缓慢推近 3%
        def push(img, z):
            if z <= 1.0:
                return img
            w2, h2 = int(W * z), int(H * z)
            big = img.resize((w2, h2), Image.BICUBIC)
            ox, oy = (w2 - W) // 2, int((h2 - H) * 0.35)
            return big.crop((ox, oy, ox + W, oy + H))
        pic = place(sq)  # 镜头固定，不推近
        if prev:
            pic = Image.blend(place(prev[0]), pic, ease(t_in / XF))
        frame.alpha_composite(pic)
        frame.alpha_composite(shade)
        if title == "__cover__":
            cover_overlay(frame, f, labels[0][1], labels[0][2], NL, A.qa)
            return frame.convert("RGB")
        track_lines(frame, lit)
        d = ImageDraw.Draw(frame)
        corner_txt = CORNER.get(lit, "")
        for lb in labels:
            if lb[0] == "credit":
                d.text((40, H - 40), "舞台引擎基于开源 live2d-forge（MIT）", font=f.small, fill=FG + (130,))
            elif lb[0] == "corner":
                corner_txt = lb[1]
            else:
                mixed_text(d, lb[0], lb[1], lb[2], f, FG + (210,))
        if corner_txt:
            corner(frame, corner_txt, f)
        changed = prev and (prev[1] != title or prev[5] != line)
        cap_a = ease(t_in / 0.35) if changed else 1.0
        caption(frame, f, lit, title, num, unit, line, cap_a)
        return frame.convert("RGB")

    if a.swatch:
        picks = [(0, 0.3), (2, 0.8), (3, 0.8), (4, 0.8)]
        starts = [sum(x for x, _ in segs[:i]) for i in range(len(segs))]
        rows = []
        for key in ["graphite", "ink_pearl", "plum_gold", "paper", "midnight"]:
            apply_theme(key)
            bg, shade = make_bg(), bottom_shade()
            tiles = [compose(int((starts[i] + segs[i][0] * fr) * FPS)).resize((W // 2, H // 2), Image.LANCZOS)
                     for i, fr in picks]
            row = Image.new("RGB", (W // 2 * 4 + 160, H // 2), (250, 250, 250))
            ImageDraw.Draw(row).text((16, H // 4 - 14), THEMES[key]["name"], font=F("PingFang SC:medium", 22), fill=(30, 30, 30))
            for j, tl in enumerate(tiles):
                row.paste(tl, (160 + j * W // 2, 0))
            rows.append(row)
        sheet = Image.new("RGB", (rows[0].width, sum(r.height + 8 for r in rows)), (250, 250, 250))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y)); y += r.height + 8
        sheet.save(vdir / "配色对比.png")
        print(f"配色对比：{vdir / '配色对比.png'}")
        return

    if a.frames:
        for sec_ in a.frames.split(","):
            compose(int(float(sec_) * FPS)).save(vdir / f"frame_{sec_}.png")
        print(f"检查帧已写入 {vdir}")
        return

    if a.preview:
        acc = 0.0
        for p_ in vdir.glob("preview_*.png"):
            p_.unlink()
        for i, (sec, _) in enumerate(segs):
            for frac in (0.3, 0.8):
                compose(int((acc + sec * frac) * FPS)).save(vdir / f"preview_{i}_{int(frac*100)}.png")
            acc += sec
        print(f"预览图已写入 {vdir}，总长 {total:.1f}s")
        return

    # 配乐踩点：各节起点、封面擦除、绑上段扫描与关节点亮（与画面同一套时间）
    starts = [sum(x for x, _ in segs[:i]) for i in range(len(segs))]
    ri = [fn for _, fn in segs].index(rig)
    li = [fn for _, fn in segs].index(live)
    ch_, sd_, _ = skeleton_points(A.sk["sk"])
    nj = len(ch_) + len(sd_)
    marks = dict(total=total, cuts=starts[1:], wipe=(0.55 * segs[0][0], segs[0][0]),
                 scan=(starts[ri], starts[ri] + 0.55 * segs[ri][0]),
                 joints=[starts[ri] + (0.55 + 0.30 * i / nj) * segs[ri][0] for i in range(nj)],
                 live=(starts[li], starts[li] + segs[li][0]), end=starts[-1])
    wav = vdir / "配乐.wav"
    make_music(wav, marks)
    print(f"配乐：{wav}")
    if a.music:  # 只换配乐：沿用现有成片的画面流
        tmp = vdir / "_remux.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-i", str(wav), "-map", "0:v",
                        "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                        "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(mp4)
        print(f"成片（换配乐）：{mp4}")
        return

    compose(int(0.3 * FPS)).save(vdir / "cover.png")  # 封面图：封面段竖条未擦时的一帧
    print(f"封面：{vdir / 'cover.png'}")
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
                           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "slow",
                           "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
                           "-movflags", "+faststart", str(mp4)],
                          stdin=subprocess.PIPE)
    for fi in range(nframes):
        ff.stdin.write(compose(fi).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"成片：{mp4}  {total:.1f}s  {nframes} 帧")


if __name__ == "__main__":
    main()
