// Copyright (c) 2026 live2d-skill contributors
// SPDX-License-Identifier: MIT

// Facial expression layer. It runs after the head and body deformation and
// before the vertex upload. Every operation is defined on the authored (rest)
// canvas and mapped to the current pose by a local frame per feature, which
// keeps the eyes and the mouth free of the shear that the head surface adds.

const EYE_KINDS = {
  sclera: "sclera", iris: "iris", pupil: "pupil", eye_highlight: "glint",
  upper_lash: "upperLash", lower_lash: "lowerLash",
};
const GAZE_GAIN = { iris: 1, pupil: 1.12, glint: 0.65 };

export const FACE_NEUTRAL = Object.freeze({
  openR: 1, openL: 1, gazeX: 0, gazeY: 0, glintX: 0, glintY: 0, mouthOpen: 0, brow: 0, breath: 0,
});

// Proportions of the eye, mouth, brow and breathing motions. Lengths are in
// fractions of the feature's own size or of the head radius.
const SHAPE = {
  closeUpper: 0.20,      // closing line between the lids, weight of the upper lid
  lookDownLid: 0.12,     // upper lid lowers by this part of the opening at full down gaze
  minAperture: 0.03,     // geometric opening kept to avoid degenerate triangles
  irisSink: 0.12,        // iris drops by this part of the eye height when closed
  gazeReach: [0.15, 0.12],
  wing: 0.35,            // lash ends beyond the eye corners follow with this falloff (eye widths)
  mouthClosedFade: 0.12, mouthCavityIn: [0.02, 0.14],
  cavityHeight: [0.08, 1], cavityWidth: [0.82, 1], closedWiden: 0.06,
  browLift: 0.10, browGaze: 0.25,
  breathLift: 0.03, breathWiden: 0.008, breathNeck: 0.30,
};

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function smoothstep(edge0, edge1, value) {
  const t = clamp((value - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function sampler(start, values) {
  const last = values.length - 1;
  return (x) => {
    const index = clamp(x - start, 0, last);
    const left = Math.floor(index);
    return values[left] + (values[Math.min(last, left + 1)] - values[left]) * (index - left);
  };
}

function boxWeight(region, x, y) {
  const d = Math.max(Math.abs(x - region.cx) / region.hx, Math.abs(y - region.cy) / region.hy);
  return 1 - smoothstep(1, 1.5, d);
}

function layerBox(layers) {
  if (!layers.length) return null;
  return layers.reduce((box, { part }) => [
    Math.min(box[0], part.x), Math.min(box[1], part.y),
    Math.max(box[2], part.x + part.w), Math.max(box[3], part.y + part.h),
  ], [Infinity, Infinity, -Infinity, -Infinity]);
}

function buildEye(key, side, curve, sclera) {
  let start, upper, lower, center;
  if (curve?.U?.length > 1 && curve.L?.length === curve.U.length) {
    start = curve.xa;
    upper = curve.U;
    lower = curve.L;
    center = curve.iris;
  } else if (sclera) {
    // Without measured lids, use an ellipse inscribed in the white of the eye.
    const { x, y, w, h } = sclera.part;
    const count = Math.max(2, Math.round(w) + 1);
    start = x;
    upper = [];
    lower = [];
    for (let i = 0; i < count; i++) {
      const t = 2 * i / (count - 1) - 1;
      const half = 0.5 * h * Math.sqrt(Math.max(0, 1 - t * t));
      upper.push(y + h / 2 - half);
      lower.push(y + h / 2 + half);
    }
  } else {
    return null;
  }
  const end = start + upper.length - 1;
  const height = Math.max(1, ...upper.map((u, i) => lower[i] - u));
  const width = Math.max(1, end - start);
  if (!center) {
    const middle = Math.round((upper.length - 1) / 2);
    center = [(start + end) / 2, (upper[middle] + lower[middle]) / 2];
  }
  return {
    key, side, start, end, width, height, center,
    upper: sampler(start, upper), lower: sampler(start, lower),
    region: { cx: center[0], cy: center[1], hx: 0.95 * width, hy: 1.3 * height },
  };
}

export class FaceRig {
  constructor(rig) {
    this.rig = rig;
    this.radius = rig.head.headR;
    this.center = rig.head.center;
  }

  bind(layers) {
    const { curves = {}, features = {} } = this.rig;
    const radius = this.radius;
    const byRole = (role, side) => layers.filter(({ part }) => part.role === role && (side === undefined || part.side === side));
    this.eyes = [];
    for (const [key, side] of [["eyeR", "r"], ["eyeL", "l"]]) {
      const eye = buildEye(key, side, curves[key], byRole("sclera", side)[0]);
      if (eye) this.eyes.push(eye);
    }
    // A shared lid layer can hold both eyes. Assign its vertices to the nearer eye.
    const nearestEye = (part, x) => {
      const own = this.eyes.findIndex((eye) => eye.side === part.side);
      if (own >= 0) return own;
      let best = 0;
      this.eyes.forEach((eye, i) => {
        if (Math.abs(x - eye.center[0]) < Math.abs(x - this.eyes[best].center[0])) best = i;
      });
      return best;
    };

    const cavity = byRole("mouth_cavity");
    const mouthCurve = curves.mouth?.Y?.length ? curves.mouth : null;
    const cavityBox = layerBox(cavity);
    this.mouth = null;
    if (mouthCurve || cavityBox) {
      const line = mouthCurve ? mouthCurve.Y.reduce((a, b) => a + b, 0) / mouthCurve.Y.length : null;
      const box = cavityBox ?? [mouthCurve.xa, line, mouthCurve.xb + 1, line];
      const left = Math.min(box[0], mouthCurve?.xa ?? box[0]);
      const right = Math.max(box[2], (mouthCurve?.xb ?? box[2] - 1) + 1);
      const top = Math.min(box[1], line ?? box[1]);
      const bottom = Math.max(box[3], line ?? box[3]);
      const cx = mouthCurve ? (mouthCurve.xa + mouthCurve.xb + 1) / 2 : (left + right) / 2;
      let pivotY = line ?? box[1] + 0.22 * (box[3] - box[1]);
      if (cavityBox) {
        const h = cavityBox[3] - cavityBox[1];
        // Use the measured lip line when it lies in the upper part of the authored
        // cavity. Otherwise open from the upper fifth of the cavity.
        if (!(line >= cavityBox[1] + 0.1 * h && line <= cavityBox[1] + 0.6 * h)) pivotY = cavityBox[1] + 0.22 * h;
      }
      this.mouth = {
        pivot: [cx, pivotY], center: [cx, line ?? (top + bottom) / 2], hasCavity: cavity.length > 0,
        region: {
          cx, cy: (top + bottom) / 2,
          hx: Math.max(0.6 * (right - left), 0.08 * radius),
          hy: Math.max(0.75 * (bottom - top), 0.06 * radius),
        },
      };
    }

    this.brows = [];
    for (const [key, side] of [["browR", "r"], ["browL", "l"]]) {
      const at = Array.isArray(curves[key]) ? curves[key] : features[key]?.center;
      if (at) this.brows.push({ side, region: { cx: at[0], cy: at[1], hx: 0.32 * radius, hy: 0.14 * radius } });
    }

    const motion = this.rig.motion ?? {};
    const collar = motion.collarY ?? this.rig.head.chinY + 0.3 * radius;
    const waist = Math.min(this.rig.skeleton?.torso?.pivot?.[1] ?? this.rig.canvas[1], this.rig.canvas[1]);
    this.breath = { collar, low: Math.max(waist, collar + 0.5 * radius) };

    this.bound = [];
    this.maskLayers = [];
    for (const layer of layers) {
      const { part, rest } = layer;
      const count = rest.length / 2;
      const eyeKind = EYE_KINDS[part.role];
      if (eyeKind && this.eyes.length) {
        const eyeIndex = new Uint8Array(count);
        const upper = new Float32Array(count);
        const lower = new Float32Array(count);
        const wing = new Float32Array(count);
        const weight = new Float32Array(count);
        for (let i = 0; i < count; i++) {
          const x = rest[2 * i], y = rest[2 * i + 1];
          const index = nearestEye(part, x);
          const eye = this.eyes[index];
          eyeIndex[i] = index;
          upper[i] = eye.upper(x);
          lower[i] = eye.lower(x);
          const outside = Math.max(eye.start - x, x - eye.end, 0) / (SHAPE.wing * eye.width);
          wing[i] = Math.exp(-outside * outside);
          weight[i] = boxWeight(eye.region, x, y);
        }
        const entry = { layer, kind: eyeKind, eyeIndex, upper, lower, wing, weight };
        if (eyeKind === "iris" && part.maskWrite.length) {
          // The aperture mask follows the lids but not the gaze.
          layer.maskPositions = layer.rest.slice();
          this.maskLayers.push(layer);
          entry.mask = true;
        }
        this.bound.push(entry);
      } else if ((part.role === "mouth_closed" || part.role === "mouth_cavity") && this.mouth) {
        const weight = Float32Array.from({ length: count }, (_, i) => boxWeight(this.mouth.region, rest[2 * i], rest[2 * i + 1]));
        this.bound.push({ layer, kind: part.role === "mouth_cavity" ? "cavity" : "closed", weight });
      } else if (part.role === "brow" && this.brows.length) {
        const weight = Float32Array.from({ length: count }, (_, i) => Math.max(
          ...this.brows.map((brow) => boxWeight(brow.region, rest[2 * i], rest[2 * i + 1]))));
        this.bound.push({ layer, kind: "brow", weight });
      }
    }
    return this.maskLayers;
  }

  // Local frame of a feature in the current pose: its centre follows the head
  // surface, and its axes take the head roll and the cosine foreshortening of
  // the turn, without the shear the curved surface would add.
  frame(point, band, motion) {
    const rest = { origin: point, at: point, matrix: [1, 0, 0, 1] };
    if (!motion?.headProjection || !motion.headRotation) return rest;
    const pose = motion.effective;
    if (!pose.yaw && !pose.pitch && !pose.roll) return rest;
    const p = motion.headProjection;
    const m = motion.headRotation;
    const [cx, cy] = this.center;
    const x = (point[0] - cx) / this.radius;
    const y = (point[1] - cy) / this.radius;
    const z = motion.surfaceDepth(x, point[1]) + band;
    const at = [
      cx + this.radius * (p[0] * x + p[1] * y + p[2] * z + p[6]),
      cy + this.radius * (p[3] * x + p[4] * y + p[5] * z + p[7]),
    ];
    const angle = Math.atan2(p[3] - p[1], p[0] + p[4]);
    const magnification = Math.sqrt(Math.abs(p[0] * p[4] - p[1] * p[3]) / Math.max(1e-6, Math.abs(m[8])));
    const sx = magnification * Math.sqrt(Math.max(0, 1 - m[6] * m[6]));
    const sy = magnification * Math.sqrt(Math.max(0, 1 - m[7] * m[7]));
    const c = Math.cos(angle), s = Math.sin(angle);
    return { origin: point, at, matrix: [c * sx, -s * sy, s * sx, c * sy] };
  }

  static neutral(state) {
    return Object.keys(FACE_NEUTRAL).every((key) => (state[key] ?? FACE_NEUTRAL[key]) === FACE_NEUTRAL[key]);
  }

  apply(layers, input, motion) {
    const state = { ...FACE_NEUTRAL, ...input };
    const pose = motion?.effective;
    const posed = Boolean(pose && (pose.yaw || pose.pitch || pose.roll));
    for (const { layer } of this.bound) {
      layer.faceOpacity = 1;
      layer.reveal = false;
      layer.maskActive = false;
    }
    this.breathField = null;
    if (!posed && FaceRig.neutral(state)) return;

    const eyeStates = this.eyes.map((eye) => {
      const open = clamp(eye.side === "r" ? state.openR : state.openL, 0, 1);
      const down = Math.max(0, -state.gazeY);
      const [gx, gy] = [state.gazeX, state.gazeY];
      const length = Math.hypot(gx, gy);
      const scale = length > 1 ? 1 / length : 1;
      return {
        open,
        upperOpen: Math.max(SHAPE.minAperture, open * (1 - SHAPE.lookDownLid * down)),
        lowerOpen: Math.max(SHAPE.minAperture, open),
        gaze: [gx * scale * SHAPE.gazeReach[0] * eye.width, -gy * scale * SHAPE.gazeReach[1] * eye.height],
        glint: [state.glintX * SHAPE.gazeReach[0] * eye.width, -state.glintY * SHAPE.gazeReach[1] * eye.height],
        sink: SHAPE.irisSink * (1 - open) * eye.height,
      };
    });
    const eyeFrames = new Map();
    const eyeFrame = (index, band) => {
      const key = `${index}:${band}`;
      if (!eyeFrames.has(key)) eyeFrames.set(key, this.frame(this.eyes[index].center, band, motion));
      return eyeFrames.get(key);
    };

    for (const entry of this.bound) {
      const { layer, kind, weight } = entry;
      const { positions, part } = layer;
      const band = part.depthBand ?? 0;
      if (EYE_KINDS[part.role]) {
        this.applyEye(entry, eyeStates, eyeFrame, band);
      } else if (kind === "closed" || kind === "cavity") {
        this.applyMouth(entry, clamp(state.mouthOpen, 0, 1), this.frame(this.mouth.center, band, motion));
      } else if (kind === "brow") {
        const lift = -(clamp(state.brow, -1, 1) + SHAPE.browGaze * clamp(state.gazeY, -1, 1)) * SHAPE.browLift * this.radius;
        if (!lift) continue;
        const brow = this.brows.find((b) => b.side === part.side) ?? this.brows[0];
        const { matrix } = this.frame([brow.region.cx, brow.region.cy], band, motion);
        for (let i = 0; i < weight.length; i++) {
          if (!weight[i]) continue;
          positions[2 * i] += weight[i] * matrix[1] * lift;
          positions[2 * i + 1] += weight[i] * matrix[3] * lift;
        }
      }
    }

    const opening = (side) => {
      const values = eyeStates.filter((_, i) => !side || this.eyes[i].side === side).map((e) => e.open);
      return values.length ? Math.min(...values) : 1;
    };
    for (const { layer, kind } of this.bound) {
      if (kind === "sclera") layer.faceOpacity = smoothstep(0, 0.08, opening(layer.part.side));
      if (kind === "iris" || kind === "pupil" || kind === "glint") {
        const shut = 1 - opening(layer.part.side);
        layer.faceOpacity = 1 - smoothstep(0.92, 1, shut);
        if (layer.maskPositions) layer.maskActive = true;
      }
    }
    if (this.mouth) {
      const open = clamp(state.mouthOpen, 0, 1);
      for (const { layer, kind } of this.bound) {
        if (kind === "closed" && this.mouth.hasCavity) layer.faceOpacity = 1 - smoothstep(0, SHAPE.mouthClosedFade, open);
        if (kind === "cavity") {
          layer.faceOpacity = smoothstep(...SHAPE.mouthCavityIn, open);
          layer.reveal = layer.faceOpacity > 0;
        }
      }
    }
    if (state.breath) this.applyBreath(layers, clamp(state.breath, 0, 1));
  }

  applyEye(entry, eyeStates, eyeFrame, band) {
    const { layer, kind, eyeIndex, upper, lower, wing, weight, mask } = entry;
    const { rest, positions, maskPositions } = layer;
    const gain = GAZE_GAIN[kind] ?? 0;
    for (let i = 0; i < weight.length; i++) {
      const w = weight[i];
      const st = eyeStates[eyeIndex[i]];
      const { origin, at, matrix } = eyeFrame(eyeIndex[i], band);
      const x = rest[2 * i], y = rest[2 * i + 1];
      const u = upper[i], l = lower[i];
      const close = SHAPE.closeUpper * u + (1 - SHAPE.closeUpper) * l;
      const squash = (value) => close + (value < close ? st.upperOpen : st.lowerOpen) * (value - close);
      let rx = x, ry = y;
      if (kind === "sclera") {
        ry = squash(y);
      } else if (kind === "upperLash") {
        ry = y + wing[i] * (squash(u) - u);
      } else if (kind === "lowerLash") {
        ry = y + wing[i] * (squash(l) - l);
      } else {
        rx = x + gain * st.gaze[0] + (kind === "glint" ? st.glint[0] : 0);
        ry = y + gain * st.gaze[1] + (kind === "glint" ? st.glint[1] : 0) + st.sink;
      }
      const place = (px, py, target) => {
        const dx = px - origin[0], dy = py - origin[1];
        const sx = at[0] + matrix[0] * dx + matrix[1] * dy;
        const sy = at[1] + matrix[2] * dx + matrix[3] * dy;
        target[2 * i] += w * (sx - target[2 * i]);
        target[2 * i + 1] += w * (sy - target[2 * i + 1]);
      };
      if (mask) {
        maskPositions[2 * i] = positions[2 * i];
        maskPositions[2 * i + 1] = positions[2 * i + 1];
        place(x, squash(y), maskPositions);
      }
      place(rx, ry, positions);
    }
  }

  applyMouth(entry, open, frame) {
    const { layer, kind, weight } = entry;
    const { rest, positions } = layer;
    const [px, py] = this.mouth.pivot;
    let sx = 1, sy = 1;
    if (kind === "cavity") {
      sx = SHAPE.cavityWidth[0] + (SHAPE.cavityWidth[1] - SHAPE.cavityWidth[0]) * open;
      sy = SHAPE.cavityHeight[0] + (SHAPE.cavityHeight[1] - SHAPE.cavityHeight[0]) * open;
    } else if (this.mouth.hasCavity) {
      sx = 1 + SHAPE.closedWiden * smoothstep(0, SHAPE.mouthClosedFade, open);
    }
    const { origin, at, matrix } = frame;
    for (let i = 0; i < weight.length; i++) {
      const w = weight[i];
      if (!w) continue;
      const dx = px + sx * (rest[2 * i] - px) - origin[0];
      const dy = py + sy * (rest[2 * i + 1] - py) - origin[1];
      const x = at[0] + matrix[0] * dx + matrix[1] * dy;
      const y = at[1] + matrix[2] * dx + matrix[3] * dy;
      positions[2 * i] += w * (x - positions[2 * i]);
      positions[2 * i + 1] += w * (y - positions[2 * i + 1]);
    }
  }

  // One continuous displacement field over the authored canvas, so adjoining
  // layers move together: the body rises from the waist to the collar, the
  // chest widens slightly, and everything above the collar rides along.
  applyBreath(layers, amount) {
    const { collar, low } = this.breath;
    const radius = this.radius;
    const cx = this.center[0];
    const lift = SHAPE.breathLift * radius * amount;
    const widen = SHAPE.breathWiden * amount;
    // Published for the hole and seam checks, which transport pixels back through it.
    this.breathField = { lift, widen, collar, low, cx, neck: SHAPE.breathNeck * radius };
    for (const layer of layers) {
      const { rest, binding } = layer;
      const bottom = binding?.bottom;
      const targets = layer.maskActive ? [layer.positions, layer.maskPositions] : [layer.positions];
      for (let i = 0; i < rest.length / 2; i++) {
        const x = rest[2 * i], y = rest[2 * i + 1];
        const rise = smoothstep(low, collar, y);
        const chest = rise * smoothstep(collar - SHAPE.breathNeck * radius, collar, y);
        const anchor = bottom ? bottom[i] : 1;
        for (const target of targets) {
          target[2 * i] += anchor * widen * chest * (x - cx);
          target[2 * i + 1] -= anchor * lift * rise;
        }
      }
    }
  }
}
