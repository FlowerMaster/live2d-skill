# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10"]
# ///
# Copyright (c) 2026 live2d-skill contributors
# SPDX-License-Identifier: MIT
"""Check still and posed stage renders in local Chrome."""

import argparse
import base64
import io
import json
import math
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rig2 import components, expand, is_hair

ROOT = Path(__file__).resolve().parent.parent
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
ALPHA_TOLERANCE = 8
REFERENCE_ALPHA = 128
MAX_MEAN_DIFFERENCE = 2
MAX_EDGE_HOLES = 50
POSES = (
    ("left", "yaw", 0), ("right", "yaw", 1),
    ("up", "pitch", 1), ("down", "pitch", 0),
    ("tilt_left", "roll", 0), ("tilt_right", "roll", 1),
)
REGIONS = ("faceFeatures", "headOutline", "longHairUpper", "longHairLower", "topwear", "lowerGarment", "sleeve")
CLOTHING_REGIONS = {"topwear": "topwear", "lower_garment": "lowerGarment", "sleeve": "sleeve"}
OUTLINE_ROLES = {"ear", "earring", "headwear", "bangs", "ahoge", "back_head", "bun"}
FACE_DEFAULTS = {"blink": 0, "eyeOpenL": 1, "eyeOpenR": 1, "gazeX": 0, "gazeY": 0,
                 "mouthOpen": 0, "brow": 0, "breath": 0}
# Name, parameters, pose axis endpoints. Pose endpoints index the rig limits.
FACE_STATES = (
    ("rest", {}, {}),
    ("closed", {"blink": 1}, {}),
    ("half", {"blink": 0.5}, {}),
    ("wink", {"eyeOpenR": 0}, {}),
    ("look_up_left", {"gazeX": -1, "gazeY": 1}, {}),
    ("look_up_right", {"gazeX": 1, "gazeY": 1}, {}),
    ("look_down_left", {"gazeX": -1, "gazeY": -1}, {}),
    ("look_down_right", {"gazeX": 1, "gazeY": -1}, {}),
    ("mouth_slight", {"mouthOpen": 0.15}, {}),
    ("mouth_half", {"mouthOpen": 0.5}, {}),
    ("mouth_open", {"mouthOpen": 1}, {}),
    ("brow_up", {"brow": 1}, {}),
    ("brow_down", {"brow": -1}, {}),
    ("breath", {"breath": 1}, {}),
    ("turned_closed_open", {"blink": 1, "mouthOpen": 1, "gazeX": 1}, {"yaw": 0, "roll": 1}),
    ("down_half_look", {"blink": 0.4, "mouthOpen": 0.6, "gazeX": -1, "gazeY": -1}, {"pitch": 0, "yaw": 1}),
)
MAX_CLOSED_EYE_FRACTION = 0.005

# Chrome uses fd 3 for commands and fd 4 for responses. Duplicate first so
# neither pipe is overwritten while the descriptors are being remapped.
PIPE_LAUNCHER = """
import fcntl, os, sys
read, write = map(int, sys.argv[1:3])
source = fcntl.fcntl(read, fcntl.F_DUPFD_CLOEXEC, 5)
sink = fcntl.fcntl(write, fcntl.F_DUPFD_CLOEXEC, 5)
for fd in (read, write):
    os.close(fd)
os.dup2(source, 3)
os.dup2(sink, 4)
os.execv(sys.argv[3], sys.argv[3:])
"""


class QuietHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format, *args):
        pass


class CheckServer(ThreadingHTTPServer):
    request_queue_size = 64


@contextmanager
def serve(site):
    handler = partial(QuietHandler, directory=site)
    with CheckServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


class DevToolsPipe:
    def __init__(self, write, read):
        self.write = write
        self.read = read
        self.buffer = bytearray()
        self.next_id = 1

    def receive(self, deadline):
        end = self.buffer.find(0)
        while end < 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.read], [], [], remaining)[0]:
                raise TimeoutError("Chrome did not answer over its DevTools pipe.")
            data = os.read(self.read, 65536)
            if not data:
                raise RuntimeError("Chrome closed its DevTools pipe.")
            end = len(self.buffer) + data.index(0) if 0 in data else -1
            self.buffer.extend(data)
        message = json.loads(self.buffer[:end])
        del self.buffer[:end + 1]
        return message

    def call(self, method, params=None, session=None, timeout=45):
        msg = {"id": self.next_id, "method": method, "params": params or {}}
        self.next_id += 1
        if session:
            msg["sessionId"] = session
        remaining = memoryview(json.dumps(msg).encode("utf-8") + b"\0")
        while remaining:
            remaining = remaining[os.write(self.write, remaining):]
        deadline = time.monotonic() + timeout
        while True:
            reply = self.receive(deadline)
            if reply.get("id") == msg["id"]:
                if "error" in reply:
                    raise RuntimeError(f"{method} failed: {reply['error']['message']}")
                return reply["result"]

    def evaluate(self, session, expression, *, timeout=45):
        result = self.call("Runtime.evaluate", {
            "expression": expression, "awaitPromise": True, "returnByValue": True,
        }, session, timeout=timeout)
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            raise RuntimeError(details.get("exception", {}).get("description", details["text"]))
        return result["result"].get("value")


def stop_chrome(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            process.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
    process.wait(timeout=3)


@contextmanager
def open_chrome(tmp):
    if not CHROME.is_file():
        raise FileNotFoundError(f"Local Chrome not found: {CHROME}")
    child_read, write = os.pipe()
    read, child_write = os.pipe()
    log_path = tmp / "chrome.log"
    process = None
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen([
                sys.executable, "-c", PIPE_LAUNCHER, str(child_read), str(child_write), str(CHROME),
                "--headless=new", "--remote-debugging-pipe", f"--user-data-dir={tmp / 'profile'}",
                "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
                "--disable-component-update", "--disable-sync", "--disable-extensions",
                "--no-proxy-server", "--host-resolver-rules=EXCLUDE 127.0.0.1, EXCLUDE localhost, MAP * ~NOTFOUND",
                "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "about:blank",
            ], pass_fds=(child_read, child_write), start_new_session=True,
                stdout=log, stderr=subprocess.STDOUT)
    finally:
        os.close(child_read)
        os.close(child_write)
        if process is None:
            os.close(write)
            os.close(read)
    try:
        yield DevToolsPipe(write, read)
    except (OSError, RuntimeError) as error:
        log_tail = log_path.read_bytes()[-2600:].decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{error}\n{log_tail}".rstrip()) from error
    finally:
        os.close(write)
        os.close(read)
        stop_chrome(process)


def open_stage(chrome, url, width, height):
    target = chrome.call("Target.createTarget", {"url": "about:blank"})["targetId"]
    session = chrome.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
    chrome.call("Emulation.setDeviceMetricsOverride", {
        "width": width, "height": height, "deviceScaleFactor": 1, "mobile": False,
    }, session)
    navigation = chrome.call("Page.navigate", {"url": url}, session)
    if navigation.get("errorText"):
        raise RuntimeError(navigation["errorText"])
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        available = chrome.evaluate(session, "Boolean(window.__stage)", timeout=5)
        if available:
            return session
        time.sleep(0.05)
    raise TimeoutError("The engine did not initialize window.__stage.")


@contextmanager
def browser_stage(rig_dir, width, height):
    with tempfile.TemporaryDirectory(prefix="live2d-engine-check-") as directory:
        tmp = Path(directory)
        web_root = tmp / "www"
        web_root.mkdir()
        (web_root / "engine").symlink_to(ROOT / "engine", target_is_directory=True)
        (web_root / "rig").symlink_to(rig_dir.resolve(), target_is_directory=True)
        with serve(web_root) as origin, open_chrome(tmp) as chrome:
            version = chrome.call("Browser.getVersion")["product"]
            url = f"{origin}/engine/index.html?rig=/rig/rig.json&bg=transparent&view=canvas&idle=0"
            session = open_stage(chrome, url, width, height)
            yield chrome, session, version


def png_bytes(data):
    prefix = "data:image/png;base64,"
    if not data.startswith(prefix):
        raise ValueError("The stage did not return a PNG data URL.")
    return base64.b64decode(data[len(prefix):], validate=True)


def read_capture(data, size):
    with Image.open(io.BytesIO(data)) as image:
        if image.size != size:
            raise ValueError(f"Capture size {image.size} does not match rig canvas {size}.")
        return np.array(image.convert("RGBA"))


def capture_frame(chrome, session, angles, samples=None, posed=False, regions=None):
    return chrome.evaluate(session, f"""(async () => {{
        await window.__stage.ready;
        window.__stage.setPose({json.dumps(angles)});
        const png = await window.__stage.capturePNG();
        const {{ stageReady }} = await import('/engine/stage.js');
        const renderer = await stageReady;
        const samples = {json.dumps(samples)};
        const regions = {json.dumps(regions)};
        const posed = {json.dumps(posed)};
        const clipping = posed ? null : renderer.measureClipping({ALPHA_TOLERANCE});
        const shadows = posed
            ? renderer.measureClipping({ALPHA_TOLERANCE}, ["bangs_shadow", "chin_shadow"], false).after
            : null;
        return {{ png, clipping, shadows, ...(samples && {{
            joint: renderer.captureJointCoverage(), ...renderer.measurePose(samples, regions ?? {{}}),
        }}) }};
    }})()""")


def enclosed_holes(solid):
    """Flood background from the padded canvas border using 8-connectivity."""
    labels = components(np.pad(~solid, 1, constant_values=True))
    interior = labels[1:-1, 1:-1]
    return (interior != 0) & (interior != labels[0, 0])


def rest_openings(alpha):
    solid = alpha >= ALPHA_TOLERANCE
    enclosed = enclosed_holes(solid)
    # A one-texel change at the mouth of an existing gap can enclose it after
    # rasterization. Use its neutral transparent pixels as matching candidates.
    narrow = expand(enclosed_holes(expand(solid, 1)), 1) & ~solid
    return components(enclosed | narrow), int(enclosed.sum())


def smoothstep(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def breath_displacement(rest_xy, source_y, field, radius, center):
    """The engine's breathing field in head radii, as published by measurePose."""
    rise = smoothstep((source_y - field["low"]) / (field["collar"] - field["low"]))
    chest = rise * smoothstep((source_y - field["collar"] + field["neck"]) / field["neck"])
    source_x = rest_xy[:, 0] * radius + center[0]
    return np.column_stack((field["widen"] * chest * (source_x - field["cx"]), -field["lift"] * rise)) / radius


def hair_displacement(source_y, field, radius):
    """The engine's shared long-hair swing in head radii, as published by measurePose."""
    table = np.asarray(field["table"]).reshape(-1, 2)
    s = np.clip((source_y - field["start"]) / field["length"], 0, 1) * field["samples"]
    levels = np.arange(len(table))
    moved = np.column_stack((np.interp(s, levels, table[:, 0]), np.interp(s, levels, table[:, 1])))
    return np.where((source_y > field["start"])[:, None], moved, 0) / radius


def unswing(x, y, swing):
    """Undo one small part's published rotation about its posed pivot."""
    px, py = swing["pivot"]
    dx, dy = x + 0.5 - px, y + 0.5 - py
    ux, uy = swing["direction"]
    along = np.clip((dx * ux + dy * uy) / swing["length"], 0, 1)
    n = len(swing["angles"])
    bend = sum(a * smoothstep(n * along - k) for k, a in enumerate(swing["angles"]))
    c, s = np.cos(-bend), np.sin(-bend)
    return np.floor(px + c * dx - s * dy).astype(int), np.floor(py + s * dx + c * dy).astype(int)


def rest_indices(x, y, rig, torso, head=None, band=0, head_weight=1, breath=None, hair=None):
    """Transport screen pixels back through an estimated motion of empty space."""
    radius = rig["head"]["headR"]
    center = np.asarray(rig["head"]["center"])
    pose_xy = (np.column_stack((x, y)) + 0.5 - center) / radius
    t = np.asarray(torso)
    if t.size == 8:
        offset = t[6:] + t[[2, 5]] * rig["motion"]["torsoDepth"]
        t = np.array([t[0], t[1], offset[0], t[3], t[4], offset[1], 0, 0, 1])
    t = t.reshape(3, 3)
    start = rig["motion"]["bottomStartY"]
    if head is not None:
        head = np.asarray(head)
        head_axes = np.array([head[:2], head[3:5]])
        head_depth = head[[2, 5]]
        surface = rig["headSurface"]
        widths = surface["halfWidths"]
        levels = np.linspace(0, 1, len(widths))
        top, chin = rig["head"]["topY"], rig["head"]["chinY"]
    rest_xy = pose_xy
    for _ in range(10):
        source_y = rest_xy[:, 1] * radius + center[1]
        body = rest_xy @ t[:, :2].T + t[:, 2]
        projected = body[:, :2] / np.maximum(0.5, body[:, 2:3])
        if head is not None:
            v = (source_y - top) / (chin - top)
            w = np.interp(v, levels, widths)
            u = rest_xy[:, 0] / (surface["widthFloor"] + (1 - surface["widthFloor"]) * w)
            rim = surface.get("rimDepth", 0)
            rim_band = surface.get("rimBand")
            depth_band = band
            if rim_band:
                interval = rim_band["end"] - rim_band["start"]
                depth_band += smoothstep((abs(rest_xy[:, 0]) - rim_band["start"]) / interval) * (rim_band["depth"] - band)
            z = rim + depth_band + (surface["relief"] - rim) * np.exp(
                -u*u - surface["latitudeFalloff"] * (2*v - 1)**2
            )
            on_head = rest_xy @ head_axes.T + head[6:] + z[:, None] * head_depth
            weight = head_weight
            if isinstance(weight, dict):
                height = (source_y - chin) / radius
                weight = (1 - smoothstep((height - weight["headUntil"]) /
                                         (weight["torsoFrom"] - weight["headUntil"])))[:, None]
            projected += weight * (on_head - projected)
        displacement = projected - rest_xy
        if breath:
            displacement = displacement + breath_displacement(rest_xy, source_y, breath, radius, center)
        if hair:
            displacement = displacement + hair_displacement(source_y, hair, radius)
        if start is not None:
            displacement *= (1 - smoothstep((source_y - start) / (rig["canvas"][1] - start)))[:, None]
        rest_xy = pose_xy - displacement
    return np.floor(rest_xy * radius + center).astype(int).T


def exclude_rest_holes(holes, rest_labels, rig, frame):
    if rest_labels.any() and holes.any():
        # The authored openings can move by more than their own width. Match whole
        # openings against the neutral silhouette transported by the adjacent surfaces.
        labels = components(holes)
        y, x = np.nonzero(holes)
        ids = labels[y, x]
        sizes = np.bincount(ids)
        rest_sizes = np.bincount(rest_labels.ravel())
        matched = np.zeros(len(sizes), dtype=bool)
        bands = sorted({layer["depthBand"] for layer in rig["layers"]
                        if layer["role"] in {"face_skin", "back_hair", "back_head", "bangs"}
                        and "depthBand" in layer})
        paths = [(None, 0, 0), *((frame["headProjection"], band, 1) for band in bands)]
        blend = rig["motion"].get("hairBlend")
        if blend:
            hair_bands = {layer["depthBand"] for layer in rig["layers"] if layer.get("skinProfile") == "hair"}
            paths.extend((frame["headProjection"], band, blend) for band in sorted(hair_bands))
            if frame.get("hairField"):
                paths.extend((frame["headProjection"], band, (blend, "swing")) for band in sorted(hair_bands))
        elif bands:
            paths.extend((frame["headProjection"], bands[0], weight) for weight in (0.25, 0.5, 0.75))
        torso = frame.get("torsoHomography", frame["torsoProjection"])
        swings = frame.get("partSwings") or []
        sources = [(x, y)] + [unswing(x, y, part) for part in swings]
        for (head, band, weight), (sx, sy) in ((p, src) for p in paths for src in sources):
            swing = None
            if isinstance(weight, tuple):
                weight, swing = weight[0], frame["hairField"]
            rx, ry = rest_indices(sx, sy, rig, torso, head, band, weight, frame.get("breathField"), swing)
            valid = (0 <= rx) & (rx < holes.shape[1]) & (0 <= ry) & (ry < holes.shape[0])
            source = rest_labels[ry[valid], rx[valid]]
            hits = ids[valid][source != 0]
            overlaps = np.bincount(hits, minlength=len(sizes))
            matched |= overlaps >= 0.60 * sizes
            # An opening can also stretch as two of its borders move apart.
            pairs, shared = np.unique(hits.astype(np.int64) * len(rest_sizes) + source[source != 0],
                                      return_counts=True)
            posed, original = np.divmod(pairs, len(rest_sizes))
            expanded = (shared >= 0.60 * rest_sizes[original]) & (shared >= 0.24 * sizes[posed])
            matched[posed[expanded]] = True
        holes[y[matched[ids]], x[matched[ids]]] = False
    return holes


def hole_counts(alpha, rest_labels, rig, frame):
    holes = enclosed_holes(alpha >= ALPHA_TOLERANCE)
    raw = int(holes.sum())
    holes = exclude_rest_holes(holes, rest_labels, rig, frame)
    labels = components(holes)
    sizes = np.bincount(labels.ravel())
    fringe = expand((alpha > 0) & (alpha < 255), 1)
    edge = np.bincount(labels[holes & fringe], minlength=len(sizes))
    edge_labels = (sizes <= 4) & (edge == sizes)
    edge_labels[0] = False
    return int(holes.sum()), int(sizes[edge_labels].sum()), raw


def joint_region(alpha, joint, radius):
    neck = joint[..., 0] >= ALPHA_TOLERANCE
    clothes = joint[..., 1] >= ALPHA_TOLERANCE
    width = max(1, math.ceil(0.065 * radius))
    return expand(neck, width) & expand(clothes, width) & (alpha < ALPHA_TOLERANCE)


def rest_constraints(alpha, joint):
    # Count only gaps where the neutral seam had material. Ignore its one-texel soft fringe.
    covered = ~expand(alpha < ALPHA_TOLERANCE, 1)
    neck = joint[..., 0] >= ALPHA_TOLERANCE
    clothes = joint[..., 1] >= ALPHA_TOLERANCE
    contact = (neck & expand(clothes, 1)) | (clothes & expand(neck, 1))
    return expand(contact, 1) & (neck | clothes) & covered


def seam_pixels(alpha, joint, rest_seam, rig, projection):
    radius = rig["head"]["headR"]
    y, x = np.nonzero(joint_region(alpha, joint, radius))
    if not x.size:
        return 0
    rx, ry = rest_indices(x, y, rig, projection)
    valid = (0 <= rx) & (rx < alpha.shape[1]) & (0 <= ry) & (ry < alpha.shape[0])
    return int(rest_seam[ry[valid], rx[valid]].sum())


def pose_samples(rig_dir, rig):
    layers = [layer for layer in rig["layers"] if layer["visible"] and (rig_dir / layer["src"]).is_file()]
    features = rig["features"]
    samples = {}
    for feature, roles, side in (("nose", ("nose",), None), ("eyeR", ("iris", "sclera"), "r"),
                                 ("eyeL", ("iris", "sclera"), "l")):
        if feature not in features:
            continue
        layer = next((p for role in roles for p in layers if p["role"] == role and p["side"] == side), None)
        if layer:
            samples[feature] = {"layer": layer["id"], "at": features[feature]["center"]}
    face = next((p for p in layers if p["role"] == "face_skin"), None)
    if face is None:
        return samples
    with Image.open(rig_dir / face["src"]) as image:
        face_alpha = np.array(image.getchannel("A"))
    _, head_y = rig["head"]["center"]
    sample_y = samples["nose"]["at"][1] if "nose" in samples else head_y
    row = math.floor(sample_y - face["y"])
    if 0 <= row < face["h"]:
        cols = np.flatnonzero(face_alpha[row] >= 128)
        if cols.size:
            for label, col in (("faceLeft", int(cols[0])), ("faceRight", int(cols[-1]))):
                samples[label] = {"layer": face["id"], "at": [face["x"] + col + 0.5, sample_y]}

    cx, _ = rig["head"]["center"]
    top, chin = rig["head"]["topY"], rig["head"]["chinY"]
    target_y = top + 0.35 * (chin - top)
    for label, roles in (("frontHair", {"bangs"}), ("backHair", {"back_hair", "back_head"})):
        cost = float("inf")
        for part in (p for p in layers if p["role"] in roles):
            l, t = max(face["x"], part["x"]), max(face["y"], part["y"])
            r = min(face["x"] + face["w"], part["x"] + part["w"])
            b = min(face["y"] + face["h"], part["y"] + part["h"], math.ceil(head_y))
            if l >= r or t >= b:
                continue
            with Image.open(rig_dir / part["src"]) as image:
                alpha = np.asarray(image.getchannel("A"))
                inside = (alpha[t-part["y"]:b-part["y"], l-part["x"]:r-part["x"]] >= 128) & (
                    face_alpha[t-face["y"]:b-face["y"], l-face["x"]:r-face["x"]] >= 128
                )
            rows, cols = np.where(inside)
            if not rows.size:
                continue
            x, y = cols + l + 0.5, rows + t + 0.5
            distances = (x - cx)**2 + (y - target_y)**2
            i = distances.argmin()
            if distances[i] < cost:
                at, cost = [float(x[i]), float(y[i])], distances[i]
                samples[label] = {"layer": part["id"], "at": at}
                samples[label + "Skin"] = {"layer": face["id"], "at": at}
    return samples


def region_samples(rig_dir, rig, landmarks):
    """Select rest-space material points from the visible portion of each semantic layer."""
    width, height = rig["canvas"]
    head, motion = rig["head"], rig["motion"]
    radius, top, chin = head["headR"], head["topY"], head["chinY"]
    step = max(1, radius / 14)
    xs, ys = np.arange(step / 2, width, step), np.arange(step / 2, height, step)
    transmission = np.ones((len(ys), len(xs)))
    regions = {name: [] for name in REGIONS}
    features = regions["faceFeatures"]
    features.extend([sample["layer"], *sample["at"], 1] for name, sample in landmarks.items()
                    if name in {"eyeR", "eyeL", "nose"})
    layers = sorted(rig["layers"], key=lambda part: part["zOrder"], reverse=True)
    if "mouth" in rig["features"]:
        mouth = next((part for part in layers if part["role"] == "mouth_closed" and part["visible"]
                      and part["opacity"] and (rig_dir / part["src"]).is_file()), None)
        if mouth:
            at = rig["features"]["mouth"]["center"]
            if mouth["x"] <= at[0] <= mouth["x"] + mouth["w"] and mouth["y"] <= at[1] <= mouth["y"] + mouth["h"]:
                features.append([mouth["id"], *at, 1])
    has_landmarks = bool(features)
    upper_end = top + 0.75 * (chin - top)
    crown_end = top + 0.30 * (chin - top)

    for part in layers:
        path = rig_dir / part["src"]
        if not part["visible"] or not part["opacity"] or not path.is_file() or part["clipBy"]:
            continue
        x, y = part["x"], part["y"]
        right, tip = x + part["w"], y + part["h"]
        l, r = np.searchsorted(xs, (x, right))
        t, b = np.searchsorted(ys, (y, tip))
        if l == r or t == b:
            continue
        with Image.open(path) as image:
            alpha = np.asarray(image.getchannel("A"))
        alpha = (part["opacity"] / 255) * alpha[np.ix_((ys[t:b] - y).astype(int), (xs[l:r] - x).astype(int))]
        visible = transmission[t:b, l:r]
        weights = alpha * visible
        visible *= 1 - alpha
        rows, cols = np.where(weights >= 0.20)
        role = part["role"]
        hair = is_hair(role, part["group"])
        long_hair = part.get("skinProfile") == "hair" or ("hairBlend" not in motion and hair and tip > chin)
        lower_start = min(motion["collarY"], (chin + tip) / 2)
        clothing = CLOTHING_REGIONS.get(role)
        for row, col in zip(rows, cols):
            sx, sy = float(xs[l + col]), float(ys[t + row])
            point = [part["id"], round(sx, 4), round(sy, 4), round(float(weights[row, col]), 4)]
            if clothing:
                regions[clothing].append(point)
            if ((role in OUTLINE_ROLES and (not long_hair or sy <= chin)) or (hair and sy <= crown_end)):
                regions["headOutline"].append(point)
            if long_hair:
                if sy <= upper_end:
                    regions["longHairUpper"].append(point)
                if sy >= lower_start and sy > chin:
                    regions["longHairLower"].append(point)
            if not has_landmarks and role in {"sclera", "iris", "nose", "mouth_closed", "upper_lash"}:
                features.append(point)
    return regions


def motion_checks(axis, angle, displacements):
    checks = {}
    if not angle:
        return checks
    upper, outline = (displacements.get(key) for key in ("longHairUpper", "headOutline"))
    if upper is not None and outline is not None:
        aligned = upper[0] * outline[0] + upper[1] * outline[1] > 0
        checks["longHairUpper"] = aligned and math.hypot(*upper) >= 0.70 * math.hypot(*outline)
    if axis == "roll":
        return checks
    horizontal = axis == "yaw"
    direction = math.copysign(1, angle if horizontal else -angle)
    shifts = {region: point[0 if horizontal else 1] * direction
              for region, point in displacements.items() if point is not None}
    face, outline = shifts.get("faceFeatures"), shifts.get("headOutline")
    if face is not None and outline is not None:
        minimum = 0.50 * face if horizontal else 0
        checks["headOutline"] = face > 0 and outline > 0 and outline >= minimum
    lower, topwear = shifts.get("longHairLower"), shifts.get("topwear")
    if lower is not None and outline is not None and topwear is not None:
        checks["longHairLower"] = 0 < topwear <= lower <= outline
    if horizontal:
        for key, minimum in (("topwear", 0.10), ("lowerGarment", 0), ("sleeve", 0)):
            if key in shifts:
                checks[key] = shifts[key] > 0 and shifts[key] >= minimum
    return checks


def rounded_displacements(values):
    return {name: [round(v, 5) or 0.0 for v in point] if point is not None else None
            for name, point in values.items()}


def perspective_metrics(points, rest):
    values = {}
    for key in ("frontHair", "backHair"):
        if points.get(key) and points.get(key + "Skin"):
            values[key + "RelativeToFaceX"] = points[key][0] - points[key + "Skin"][0]
    if all(points.get(k) for k in ("nose", "faceLeft", "faceRight")):
        offset = points["nose"][0] - (points["faceLeft"][0] + points["faceRight"][0]) / 2
        neutral = rest["nose"][0] - (rest["faceLeft"][0] + rest["faceRight"][0]) / 2
        values["noseFromFaceCenterDeltaX"] = offset - neutral
    if all(points.get(k) for k in ("nose", "eyeR", "eyeL")):
        values["imageLeftEyeToNoseX"] = abs(points["nose"][0] - points["eyeR"][0])
        values["imageRightEyeToNoseX"] = abs(points["eyeL"][0] - points["nose"][0])
    return {key: round(value, 3) for key, value in values.items()}


def capture_face(chrome, session, values, angles, samples, regions):
    return chrome.evaluate(session, f"""(async () => {{
        await window.__stage.ready;
        const stage = window.__stage;
        for (const [key, value] of Object.entries({json.dumps(values)})) stage.setParam(key, value);
        stage.setPose({json.dumps(angles)});
        const png = await stage.capturePNG();
        const renderer = await (await import('/engine/stage.js')).stageReady;
        const face = renderer.measureFace({ALPHA_TOLERANCE});
        const again = await stage.capturePNG();
        return {{ png, repeatable: png === again, face, ...renderer.measurePose({json.dumps(samples)},
            {json.dumps(regions)}) }};
    }})()""")


# Deterministic head shake at 60 frames per second: (frames, yaw end, roll end) per leg,
# with the endpoints as fractions of the rig limits, then a long hold at rest.
SHAKE_LEGS = ((10, 1, 0), (12, -1, 0), (12, 1, 0.6), (12, -1, -0.6), (10, 0, 0))
SHAKE_HOLD = 360
SHAKE_FRAMES = (5, 10, 16, 22, 28, 34, 40, 46, 52, 60)
MAX_EYE_COVER_GAIN = 0.01


def shake_pose(rig, frame):
    yaw_limits, roll_limits = rig["motion"]["limits"]["yaw"], rig["motion"]["limits"]["roll"]
    scale = lambda value, limits: value * abs(limits[0 if value < 0 else 1])
    start, yaw0, roll0 = 0, 0, 0
    for count, yaw1, roll1 in SHAKE_LEGS:
        if frame < start + count:
            t = (frame - start + 1) / count
            t = t * t * (3 - 2 * t)
            return {"yaw": scale(yaw0 + t * (yaw1 - yaw0), yaw_limits), "pitch": 0,
                    "roll": scale(roll0 + t * (roll1 - roll0), roll_limits)}
        start, yaw0, roll0 = start + count, yaw1, roll1
    return {"yaw": 0, "pitch": 0, "roll": 0}


def shake_frame(chrome, session, angles, capture, samples, regions):
    return chrome.evaluate(session, f"""(async () => {{
        const stage = window.__stage;
        stage.setPose({json.dumps(angles)});
        const ms = stage.step(1000 / 60);
        if (!{json.dumps(capture)}) return {{ ms }};
        const renderer = await (await import('/engine/stage.js')).stageReady;
        const png = await stage.capturePNG();
        const eyes = renderer.measureHairOverEyes({ALPHA_TOLERANCE});
        stage.setParam("physics", 0);
        const still = renderer.measureHairOverEyes({ALPHA_TOLERANCE});
        stage.setParam("physics", 1);
        return {{ ms, png, eyes, still, tips: renderer.physics.tips(), joint: renderer.captureJointCoverage(),
            ...renderer.measurePose({json.dumps(samples)}, {json.dumps(regions)}) }};
    }})()""")


def check_shake(chrome, session, rig_dir, rig, samples, regions, rest_rgba, rest_joint_png):
    size = tuple(rig["canvas"])
    rest_alpha = rest_rgba[..., 3]
    rest_labels, _ = rest_openings(rest_alpha)
    rest_seam = rest_constraints(rest_alpha, read_capture(png_bytes(rest_joint_png), size))
    chrome.evaluate(session, """(() => { const s = window.__stage;
        for (const [k, v] of Object.entries(%s)) s.setParam(k, v); s.setParam("physics", 1);
        s.setPose({}); s.resetPhysics(); })()""" % json.dumps(FACE_DEFAULTS))
    total = sum(leg[0] for leg in SHAKE_LEGS) + SHAKE_HOLD
    timings, results, captures, peak = [], [], [], {}
    crop = None
    for frame in range(total):
        angles = shake_pose(rig, frame)
        capture = frame in SHAKE_FRAMES
        data = shake_frame(chrome, session, angles, capture, samples, regions)
        timings.append(data["ms"])
        if not capture:
            continue
        rgba = read_capture(png_bytes(data["png"]), size)
        joint = read_capture(png_bytes(data["joint"]), size)
        holes, edge_holes, raw = hole_counts(rgba[..., 3], rest_labels, rig, data)
        tears = seam_pixels(rgba[..., 3], joint, rest_seam, rig, data["torsoHomography"])
        aperture = max(1, data["still"]["aperture"])
        cover_gain = (data["eyes"]["covered"] - data["still"]["covered"]) / aperture
        for chain in data["tips"]:
            peak[chain["kind"]] = max(peak.get(chain["kind"], 0), math.hypot(*chain["tip"]))
        checks = {"holes": holes == edge_holes <= MAX_EDGE_HOLES, "flipped": data["flippedTriangles"] == 0,
                  "tears": tears == 0, "eyesClear": cover_gain <= MAX_EYE_COVER_GAIN}
        results.append({
            "frame": frame, "pose": angles, "effectivePose": data["effectivePose"], "holePixels": holes,
            "antialiasHolePixels": edge_holes, "rawEnclosedHolePixels": raw,
            "flippedTriangles": data["flippedTriangles"], "tearPixels": tears,
            "hairOverEyes": data["eyes"], "hairOverEyesWithoutPhysics": data["still"],
            "eyeCoverGain": round(cover_gain, 5), "tipsHeadR": data["tips"],
            "checks": checks, "passed": all(checks.values()),
        })
        label = f"frame {frame}  yaw {angles['yaw']:+.1f} roll {angles['roll']:+.1f}"
        captures.append((label, Image.fromarray(rgba)))
    settled = chrome.evaluate(session, """(async () => ({ png: await window.__stage.capturePNG(),
        resting: (await (await import('/engine/stage.js')).stageReady).physics.resting }))()""")
    final = read_capture(png_bytes(settled["png"]), size)
    difference = float(np.abs(final.astype(np.int16) - rest_rgba.astype(np.int16)).mean())
    swing_kinds = {"hair", "earring", "sash", "ahoge"} & set(peak)
    report = {
        "canvas": rig["canvas"], "headR": rig["head"]["headR"], "framesPerSecond": 60,
        "legs": SHAKE_LEGS, "holdFrames": SHAKE_HOLD, "capturedFrames": list(SHAKE_FRAMES),
        "stepMs": {"mean": round(float(np.mean(timings)), 3), "max": round(float(np.max(timings)), 3),
                   "p95": round(float(np.percentile(timings, 95)), 3)},
        "peakTipHeadR": {k: round(v, 4) for k, v in peak.items()},
        "settledResting": settled["resting"], "settledMeanDifference": difference,
        "settledIdentical": bool(np.array_equal(final, rest_rgba)),
        "frames": results,
    }
    report["passed"] = (report["settledIdentical"] and all(r["passed"] for r in results)
                        and all(peak[k] >= 0.1 for k in swing_kinds if k == "hair"))
    save_contact_sheet(rig_dir / "shake.png", captures[:8], columns=4)
    (rig_dir / "shake.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def face_crop(rig):
    head = rig["head"]
    radius, (cx, _) = head["headR"], head["center"]
    width, height = rig["canvas"]
    box = (cx - 1.45 * radius, head["topY"] - 0.15 * radius, cx + 1.45 * radius, head["chinY"] + 0.35 * radius)
    return tuple(int(round(v)) for v in (max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])))


def face_checks(name, face, rest_face, has_cavity, holes, edge_holes, flipped):
    checks = {"holes": holes == edge_holes <= MAX_EDGE_HOLES, "flipped": flipped == 0}
    if name in {"closed", "turned_closed_open"}:
        checks["eyeContentClosed"] = face["eyeContent"] <= MAX_CLOSED_EYE_FRACTION * rest_face["eyeContent"]
    if name.startswith("look_") or name == "down_half_look":
        checks["irisInsideMask"] = face["irisOutsideMask"] == 0
    if name.startswith("look_"):
        checks["maskNotGrown"] = face["eyeMask"] <= rest_face["eyeMask"]
        checks["irisVisible"] = face["iris"] >= 0.5 * rest_face["iris"]
    if name == "half":
        checks["irisRound"] = all(abs(r - 1) <= 0.01 for r in face["irisAspectRatio"].values())
        checks["halfOpen"] = 0.2 * rest_face["eyeContent"] <= face["eyeContent"] <= 0.85 * rest_face["eyeContent"]
    if name.startswith("mouth_") or name in {"turned_closed_open", "down_half_look"}:
        if has_cavity:
            checks["noDoubleLips"] = face["mouthClosed"] == 0
            checks["cavityVisible"] = face["mouthCavity"] > 0
    return checks


def check_face(chrome, session, rig_dir, rig, samples, regions, rest_rgba):
    size = tuple(rig["canvas"])
    rest_alpha = rest_rgba[..., 3]
    rest_labels, _ = rest_openings(rest_alpha)
    has_cavity = any(layer["role"] == "mouth_cavity" and (rig_dir / layer["src"]).is_file() for layer in rig["layers"])
    crop = face_crop(rig)
    results, captures, rest_face = [], [], None
    for name, values, axes in FACE_STATES:
        angles = {"yaw": 0, "pitch": 0, "roll": 0}
        for axis, endpoint in axes.items():
            angles[axis] = rig["motion"]["limits"][axis][endpoint]
        frame = capture_face(chrome, session, FACE_DEFAULTS | values, angles, samples, regions)
        rgba = read_capture(png_bytes(frame["png"]), size)
        face = frame["face"]
        if rest_face is None:
            rest_face = face
        holes, edge_holes, raw = hole_counts(rgba[..., 3], rest_labels, rig, frame)
        checks = face_checks(name, face, rest_face, has_cavity, holes, edge_holes, frame["flippedTriangles"])
        checks["repeatable"] = frame["repeatable"]
        if name == "rest":
            checks["matchesStill"] = bool(np.array_equal(rgba, rest_rgba))
        results.append({
            "name": name, "params": values, "pose": angles, "effectivePose": frame["effectivePose"],
            "face": face, "holePixels": holes, "antialiasHolePixels": edge_holes, "rawEnclosedHolePixels": raw,
            "displacementsHeadR": rounded_displacements(frame["regions"]),
            "checks": checks, "passed": all(checks.values()),
        })
        label = name.replace("_", " ")
        if any(angles.values()):
            label += "  " + " ".join(f"{k} {v:+g}" for k, v in angles.items() if v)
        # Keep the head in frame for posed states by following the nose landmark.
        shift = (0, 0)
        moved, still = frame["points"].get("nose"), (samples.get("nose") or {}).get("at")
        if moved and still:
            shift = (round(moved[0] - still[0]), round(moved[1] - still[1]))
        box = (crop[0] + shift[0], crop[1] + shift[1], crop[2] + shift[0], crop[3] + shift[1])
        captures.append((label, Image.fromarray(rgba).crop(box)))
    final = capture_face(chrome, session, FACE_DEFAULTS, {}, samples, regions)
    reset = bool(np.array_equal(read_capture(png_bytes(final["png"]), size), rest_rgba))
    report = {
        "canvas": rig["canvas"], "headR": rig["head"]["headR"], "alphaTolerance": ALPHA_TOLERANCE,
        "crop": crop, "hasMouthCavity": has_cavity, "resetMatchesStill": reset,
        "states": results, "passed": reset and all(state["passed"] for state in results),
    }
    save_face_sheet(rig_dir / "face.png", captures)
    (rig_dir / "face.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def save_face_sheet(path, captures, columns=4):
    width, height = captures[0][1].size
    scale = 320 / width
    w, h = round(width * scale), round(height * scale)
    gap, text_height = 10, 20
    rows = math.ceil(len(captures) / columns)
    sheet = Image.new("RGB", (columns * (w + gap) + gap, rows * (h + text_height + gap) + gap), "#e7e9ee")
    draw = ImageDraw.Draw(sheet)
    for i, (label, capture) in enumerate(captures):
        x, y = gap + (i % columns) * (w + gap), gap + (i // columns) * (h + text_height + gap)
        tile = Image.new("RGBA", (w, h), "white")
        tile.alpha_composite(capture.resize((w, h), Image.Resampling.LANCZOS))
        sheet.paste(tile.convert("RGB"), (x, y))
        draw.text((x + 4, y + h + 3), label, fill="#192034")
    sheet.save(path)


def save_contact_sheet(path, captures, columns=4):
    width, height = captures[0][1].size
    scale = min(1, 510 / max(width, height))
    w, h = round(width * scale), round(height * scale)
    gap, text_height = 12, 22
    pitch_x, pitch_y = w + gap, h + text_height + gap
    rows = math.ceil(len(captures) / columns)
    sheet = Image.new("RGB", (columns * pitch_x + gap, rows * pitch_y + gap), "#e7e9ee")
    draw = ImageDraw.Draw(sheet)
    for i, (label, capture) in enumerate(captures):
        x, y = gap + (i % columns) * pitch_x, gap + (i // columns) * pitch_y
        tile = Image.new("RGBA", (w, h), "white")
        tile.alpha_composite(capture.resize((w, h), Image.Resampling.LANCZOS))
        sheet.paste(tile.convert("RGB"), (x, y))
        draw.text((x + 4, y + h + 4), label, fill="#192034")
    sheet.save(path)


def check_poses(chrome, session, version, rig_dir, rig, samples, regions, rest, neutral):
    size = tuple(rig["canvas"])
    rest_alpha = rest[..., 3]
    rest_labels, rest_holes = rest_openings(rest_alpha)
    rest_joint = read_capture(png_bytes(neutral["joint"]), size)
    rest_seam = rest_constraints(rest_alpha, rest_joint)
    captures = [("Rest", Image.fromarray(rest))]
    results = []
    for name, axis, endpoint in POSES:
        angles = {"yaw": 0, "pitch": 0, "roll": 0}
        angles[axis] = rig["motion"]["limits"][axis][endpoint]
        frame = capture_frame(chrome, session, angles, samples, posed=True, regions=regions)
        rgba = read_capture(png_bytes(frame["png"]), size)
        alpha = rgba[..., 3]
        joint = read_capture(png_bytes(frame["joint"]), size)
        holes, edge_holes, raw_holes = hole_counts(alpha, rest_labels, rig, frame)
        tears = seam_pixels(alpha, joint, rest_seam, rig, frame["torsoHomography"])
        follow = motion_checks(axis, angles[axis], frame["regions"])
        passed = (holes == edge_holes <= MAX_EDGE_HOLES and tears == frame["flippedTriangles"] == 0
                  and not any(frame["shadows"].values()) and frame["effectivePose"] == angles
                  and all(follow.values()))
        results.append({
            "name": name, "pose": angles, "effectivePose": frame["effectivePose"],
            "rawEnclosedHolePixels": raw_holes, "holePixels": holes, "antialiasHolePixels": edge_holes,
            "flippedTriangles": frame["flippedTriangles"], "headTriangles": frame["headTriangles"],
            "triangles": frame["triangles"], "tearPixels": tears, "shadowOutsideMaskPixels": frame["shadows"],
            "displacementsHeadR": rounded_displacements(frame["regions"]), "followChecks": follow,
            "measurementsPx": perspective_metrics(frame["points"], neutral["points"]), "passed": passed,
        })
        captures.append((f"{name.replace('_', ' ').title()}  {axis} {angles[axis]:+g} deg", Image.fromarray(rgba)))
    report = {
        "canvas": rig["canvas"], "chrome": version, "alphaTolerance": ALPHA_TOLERANCE,
        "headR": rig["head"]["headR"], "displacementAxes": ["right", "down"],
        "regionSampleCounts": {name: len(points) for name, points in regions.items()},
        "restDisplacementsHeadR": rounded_displacements(neutral["regions"]),
        "restHolePixels": rest_holes, "restNarrowOpeningPixels": int((rest_labels > 0).sum()) - rest_holes,
        "restSeamRegionPixels": int(rest_seam.sum()),
        "restMeasurementsPx": perspective_metrics(neutral["points"], neutral["points"]),
        "samplePoints": samples, "poses": results, "passed": all(pose["passed"] for pose in results),
    }
    save_contact_sheet(rig_dir / "poses.png", captures)
    (rig_dir / "poses.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def check(out, poses=False, face=False, shake=False):
    rig_dir = out / "rig"
    rig = json.loads((rig_dir / "rig.json").read_text(encoding="utf-8"))
    width, height = rig["canvas"]
    with Image.open(out / "qa_recomposite.png") as qa:
        if qa.size != (width, height):
            raise ValueError(f"QA image size {qa.size} does not match rig canvas {(width, height)}.")
        reference = np.array(qa.convert("RGBA"))
    character = reference[..., 3] > REFERENCE_ALPHA
    if not character.any():
        raise ValueError("The QA image has no pixels in the character region.")

    with browser_stage(rig_dir, width, height) as (browser, session, chrome):
        dynamic = poses or face or shake
        if dynamic and "motion" not in rig:
            raise ValueError("Regenerate rig.json with rig2.py before checking poses.")
        samples = pose_samples(rig_dir, rig) if dynamic else None
        regions = region_samples(rig_dir, rig, samples) if dynamic else None
        rest = capture_frame(browser, session, {}, samples, regions=regions)
        png, clipping = png_bytes(rest["png"]), rest["clipping"]
        rendered = read_capture(png, (width, height))
        pose_report = (check_poses(browser, session, chrome, rig_dir, rig, samples, regions, rendered, rest)
                       if poses else None)
        face_report = check_face(browser, session, rig_dir, rig, samples, regions, rendered) if face else None
        shake_report = (check_shake(browser, session, rig_dir, rig, samples, regions, rendered, rest["joint"])
                        if shake else None)
    difference = np.abs(rendered[character, :3].astype(np.int16) - reference[character, :3].astype(np.int16))
    mean = float(difference.mean())
    after = clipping["after"]
    passed = mean <= MAX_MEAN_DIFFERENCE and after["blush"] == 0 and after["iris"] == 0
    report = {
        "canvas": [width, height], "chrome": chrome, "reference": "../qa_recomposite.png",
        "referenceAlphaGreaterThan": REFERENCE_ALPHA, "characterPixels": int(character.sum()),
        "meanColorDifference": mean, "maxMeanColorDifference": MAX_MEAN_DIFFERENCE,
        "alphaTolerance": ALPHA_TOLERANCE,
        "blushOutsideFacePixels": after["blush"], "irisOutsideEyePixels": after["iris"],
        "beforeClip": {"blushOutsideFacePixels": clipping["before"]["blush"],
                       "irisOutsideEyePixels": clipping["before"]["iris"]},
        "passed": passed,
    }
    (rig_dir / "check.png").write_bytes(png)
    (rig_dir / "check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if pose_report is not None:
        report["poses"] = pose_report
    if face_report is not None:
        report["face"] = face_report
    if shake_report is not None:
        report["shake"] = shake_report
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--poses", action="store_true",
                        help="also capture and measure the six rig pose limits and the facial states")
    parser.add_argument("--face", action="store_true", help="capture and measure the facial states")
    parser.add_argument("--shake", action="store_true", help="step a deterministic head shake and measure it")
    args = parser.parse_args()
    face = args.face or args.poses
    shake = args.shake or args.poses
    report = check(args.out, args.poses, face, shake)
    status = "PASS" if report["passed"] else "FAIL"
    print(f"{status} {args.out}: mean color difference {report['meanColorDifference']:.6f}, "
          f"blush outside B {report['blushOutsideFacePixels']}, iris outside R {report['irisOutsideEyePixels']}")
    if args.poses:
        poses = report["poses"]
        for pose in poses["poses"]:
            status = "PASS" if pose["passed"] else "FAIL"
            print(f"{status} {pose['name']}: holes {pose['holePixels']}, flipped {pose['flippedTriangles']}, "
                  f"tears {pose['tearPixels']}")
            formatted = "  ".join(f"{region}=({delta[0]:+.5f},{delta[1]:+.5f})" if delta else f"{region}=n/a"
                                  for region, delta in pose["displacementsHeadR"].items())
            print(f"  headR (dx,dy)  {formatted}")
            if failures := [name for name, passed in pose["followChecks"].items() if not passed]:
                print(f"  Follow checks failed: {', '.join(failures)}")
        print(f"{args.out / 'rig' / 'poses.json'} and {args.out / 'rig' / 'poses.png'}")
    if face:
        for state in report["face"]["states"]:
            status = "PASS" if state["passed"] else "FAIL"
            f = state["face"]
            print(f"{status} face {state['name']}: eye {f['eyeContent']}, iris {f['iris']} "
                  f"(outside {f['irisOutsideMask']}), mask {f['eyeMask']}, closed mouth {f['mouthClosed']}, "
                  f"cavity {f['mouthCavity']}, holes {state['holePixels']}")
            if failures := [name for name, passed in state["checks"].items() if not passed]:
                print(f"  Face checks failed: {', '.join(failures)}")
        print(f"reset matches still: {report['face']['resetMatchesStill']}; "
              f"{args.out / 'rig' / 'face.json'} and {args.out / 'rig' / 'face.png'}")
    if shake:
        sh = report["shake"]
        for frame in sh["frames"]:
            status = "PASS" if frame["passed"] else "FAIL"
            print(f"{status} shake frame {frame['frame']}: holes {frame['holePixels']}, flipped "
                  f"{frame['flippedTriangles']}, tears {frame['tearPixels']}, eye cover gain {frame['eyeCoverGain']}")
        print(f"shake: peak tips {sh['peakTipHeadR']} headR, step ms {sh['stepMs']}, settled identical "
              f"{sh['settledIdentical']} (mean diff {sh['settledMeanDifference']:.4f}); {args.out / 'rig' / 'shake.png'}")
    passed = report["passed"] and (not args.poses or report["poses"]["passed"])
    passed = passed and (not face or report["face"]["passed"])
    return 0 if passed and (not shake or report["shake"]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
