// Copyright (c) 2026 live2d-skill contributors
// SPDX-License-Identifier: MIT

import { StageRenderer } from "./renderer.js";
import { AXES } from "./motion.js";
import { IdleAnimator } from "./idle.js";

const query = new URLSearchParams(location.search);
const canvas = document.getElementById("stage");
const limits = {
  browShow: [0, 1], blink: [0, 1], eyeOpenL: [0, 1], eyeOpenR: [0, 1], gazeX: [-1, 1], gazeY: [-1, 1],
  mouthOpen: [0, 1], brow: [-1, 1], breath: [0, 1], idle: [0, 1], physics: [0, 1],
};
// `idle` scales the autonomous motion. Zero turns it off for repeatable captures.
const params = {
  blink: 0, eyeOpenL: 1, eyeOpenR: 1, gazeX: 0, gazeY: 0, mouthOpen: 0, brow: 0, breath: 0,
  idle: query.get("idle") === "0" ? 0 : 1, physics: 1,
};
const neutral = { yaw: 0, pitch: 0, roll: 0 };
const POINTER_GAZE = 0.5;
const BREATH_PITCH = 0.6;
const idle = new IdleAnimator();
let renderer;
let scheduled = false;
let basePose = neutral;
let targetPose = null;
let aim = [0, 0];
let lastFrame;
let current = null;
let swinging = false;

function clamp(value, low, high) {
  return Math.max(low, Math.min(high, value));
}

// Combine the requested parameters, the pointer and the autonomous motion
// into one pose and one facial state, and push both to the renderer.
function compose(now) {
  if (!renderer) return;
  const auto = params.idle > 0 ? idle.update(now, [params.gazeX + POINTER_GAZE * aim[0], params.gazeY + POINTER_GAZE * aim[1]]) : null;
  const shut = Math.max(params.blink, auto?.blink ?? 0);
  const gaze = [0, 1].map((i) => clamp([params.gazeX, params.gazeY][i] + POINTER_GAZE * aim[i] + (auto?.gaze[i] ?? 0), -1, 1));
  const breath = clamp(params.breath + (auto?.breath ?? 0), 0, 1);
  const breathHead = clamp(params.breath + (auto?.breathHead ?? 0), 0, 1);
  const pose = Object.fromEntries(AXES.map((axis) => [axis, basePose[axis] + params.idle * (auto?.sway[axis] ?? 0)]));
  if (breathHead) pose.pitch += BREATH_PITCH * breathHead;
  const face = {
    openR: params.eyeOpenR * (1 - shut), openL: params.eyeOpenL * (1 - shut),
    gazeX: gaze[0], gazeY: gaze[1], glintX: auto?.glint[0] ?? 0, glintY: auto?.glint[1] ?? 0,
    mouthOpen: params.mouthOpen, brow: params.brow, breath,
  };
  current = { pose, face };
  renderer.physics.gain = params.physics;
  renderer.update(pose, face);
}

function invalidate() {
  if (!renderer || scheduled) return;
  scheduled = true;
  requestAnimationFrame((now) => {
    scheduled = false;
    // Secondary motion runs on the display clock only while something is live:
    // pointer follow, the idle layer, or a swing those left behind. A pose set
    // directly with setPose is a jump, not a motion, and stays repeatable.
    const live = Boolean(targetPose) || params.idle > 0 || swinging;
    advance(now - (lastFrame ?? now - 16), now, live);
    swinging = live && params.physics > 0 && !renderer.physics.resting;
    renderer.render();
    const animating = targetPose || params.idle > 0 || swinging;
    lastFrame = animating ? now : undefined;
    if (animating) invalidate();
  });
}

// One frame: ease toward the pointer target, integrate the secondary motion
// against the last observed pose, then compose the new pose.
function advance(elapsed, now, physics = true) {
  if (targetPose) {
    const step = 1 - Math.exp(-Math.min(50, elapsed) / 85);
    const next = Object.fromEntries(AXES.map((axis) => {
      const delta = targetPose[axis] - basePose[axis];
      return [axis, Math.abs(delta) < 0.02 ? targetPose[axis] : basePose[axis] + step * delta];
    }));
    basePose = next;
    if (AXES.every((axis) => next[axis] === targetPose[axis])) targetPose = null;
  }
  if (physics && params.physics > 0) renderer.stepPhysics(Math.max(1, elapsed) / 1000);
  compose(now);
}

// Deterministic frame stepping for captures and checks; it does not wait for the display.
let clock = 0;
function step(ms = 1000 / 60) {
  if (!renderer) throw new Error("The stage is not ready.");
  if (!Number.isFinite(ms) || ms <= 0) throw new TypeError("Provide a positive step in milliseconds.");
  const start = performance.now();
  clock += ms;
  advance(ms, clock);
  return performance.now() - start;
}

function setParam(key, value) {
  if (!Object.hasOwn(limits, key) || !Number.isFinite(value)) {
    throw new TypeError(`Invalid stage parameter: ${key}`);
  }
  const [min, max] = limits[key];
  const was = params.idle;
  params[key] = Math.max(min, Math.min(max, value));
  if (key === "idle" && !was && params.idle) idle.reset(performance.now());
  compose(performance.now());
  invalidate();
}

function setPose(angles) {
  if (!angles || typeof angles !== "object") throw new TypeError("Provide stage pose angles in degrees.");
  basePose = Object.fromEntries(AXES.map((axis) => {
    const value = Object.hasOwn(angles, axis) ? angles[axis] : 0;
    if (!Number.isFinite(value)) throw new TypeError(`Invalid stage angle: ${axis}`);
    return [axis, value];
  }));
  targetPose = null;
  lastFrame = undefined;
  compose(performance.now());
  invalidate();
}

function followPointer(event) {
  if (!event.isPrimary) return;
  const box = canvas.getBoundingClientRect();
  if (!box.width || !box.height) return;
  const horizontal = Math.max(-1, Math.min(1, 2 * (event.clientX - box.left) / box.width - 1));
  const vertical = Math.max(-1, Math.min(1, 1 - 2 * (event.clientY - box.top) / box.height));
  const toward = { yaw: horizontal, pitch: vertical, roll: horizontal * 0.35 };
  targetPose = Object.fromEntries(AXES.map((axis) => [
    axis, toward[axis] * Math.abs(renderer.motion.limits[axis][toward[axis] < 0 ? 0 : 1]),
  ]));
  aim = [horizontal, vertical];
  invalidate();
}

function returnToCenter(event) {
  if (event.isPrimary === false) return;
  targetPose = neutral;
  aim = [0, 0];
  invalidate();
}

async function load() {
  const url = query.get("rig");
  if (!url) throw new Error("Provide a rig.json URL with ?rig=.");
  const rigURL = new URL(url, location.href);
  const response = await fetch(rigURL);
  if (!response.ok) throw new Error(`Could not load rig.json (${response.status}).`);
  const rig = await response.json();
  if (rig.format !== "live2d-skill-rig/1") throw new Error("Unsupported rig.json format.");
  for (const [key, value] of Object.entries(rig.defaults ?? {})) {
    if (Object.hasOwn(limits, key) && !Object.hasOwn(params, key)) setParam(key, value);
  }
  if (!Object.hasOwn(params, "browShow")) setParam("browShow", 0.45);
  const background = query.get("bg") === "transparent" ? "transparent" : "white";
  const fullCanvas = query.get("view") === "canvas";
  const stage = new StageRenderer(canvas, rig, params, { background, fullCanvas });
  await stage.loadParts(new URL(response.url || rigURL));
  renderer = stage;
  compose(performance.now());
  stage.render();
  invalidate();
  addEventListener("resize", invalidate);
  if (stage.motion) {
    canvas.addEventListener("pointermove", followPointer);
    canvas.addEventListener("pointerdown", followPointer);
    canvas.addEventListener("pointerleave", returnToCenter);
    canvas.addEventListener("pointercancel", returnToCenter);
    canvas.addEventListener("pointerup", (event) => {
      if (event.pointerType !== "mouse") returnToCenter(event);
    });
    addEventListener("blur", returnToCenter);
  }
  return stage;
}

export const stageReady = load();
const ready = stageReady.then(() => undefined);
window.__stage = {
  ready,
  async capturePNG() {
    const stage = await stageReady;
    stage.render();
    return canvas.toDataURL("image/png");
  },
  setParam,
  setPose,
  step,
  resetPhysics() {
    renderer?.physics.reset();
    compose(performance.now());
  },
  state: () => structuredClone({ params, ...current }),
};

ready.catch((error) => {
  const alert = document.getElementById("error");
  alert.textContent = error.message;
  alert.hidden = false;
});
