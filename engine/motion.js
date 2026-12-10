// Copyright (c) 2026 live2d-skill contributors
// SPDX-License-Identifier: MIT

export const AXES = ["yaw", "pitch", "roll"];
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const REST_FRAME = { rotation: IDENTITY, shift: [0, 0, 0] };
const RADIANS = Math.PI / 180;
const REST_POSE = { yaw: 0, pitch: 0, roll: 0 };

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function smoothstep(value) {
  const t = clamp(value, 0, 1);
  return t * t * (3 - 2 * t);
}

function rotation({ yaw, pitch, roll }, weights) {
  const [y, p, r] = [yaw * weights.yaw, pitch * weights.pitch, roll * weights.roll]
    .map((angle) => angle * RADIANS);
  const cy = Math.cos(y), sy = Math.sin(y);
  const cp = Math.cos(p), sp = Math.sin(p);
  const cr = Math.cos(r), sr = Math.sin(r);
  // Positive yaw points right, positive pitch looks up, positive roll turns clockwise.
  return [
    cr * cy - sr * sp * sy, -sr * cp, cr * sy + sr * sp * cy,
    sr * cy + cr * sp * sy, cr * cp, sr * sy - cr * sp * cy,
    -cp * sy, sp, cp * cy,
  ];
}

function rotate(matrix, [x, y, z]) {
  return [
    matrix[0] * x + matrix[1] * y + matrix[2] * z,
    matrix[3] * x + matrix[4] * y + matrix[5] * z,
    matrix[6] * x + matrix[7] * y + matrix[8] * z,
  ];
}

// lift moves the pivot of the node's own pitch forward by that many head radii.
// Only the vertical row changes, so turns and tilts keep their authored pivot.
function childFrame(parent, basis, pivot, focalLength, lift = 0) {
  const matrix = parent.rotation;
  const composed = new Array(9);
  // Compute parent * basis; the rows of the parent multiply the columns of the basis.
  for (let row = 0; row < 9; row += 3) {
    for (let col = 0; col < 3; col++) {
      composed[row + col] = matrix[row] * basis[col] + matrix[row + 1] * basis[col + 3] +
        matrix[row + 2] * basis[col + 6];
    }
  }
  const center = rotate(matrix, pivot).map((value, i) => value + parent.shift[i]);
  const turnedPivot = rotate(composed, pivot);
  const shift = center.map((value, i) => value - turnedPivot[i]);
  const magnification = focalLength / Math.max(focalLength / 2, focalLength - center[2] + pivot[2]);
  // Weak perspective uses a common scale for each node, evaluated at its pivot.
  const projection = composed.slice(0, 6).map((value) => value * magnification);
  projection[6] = center[0] - magnification * turnedPivot[0];
  projection[7] = center[1] - magnification * turnedPivot[1];
  if (lift) {
    const dy = (matrix[5] - composed[5]) * lift;
    shift[1] += dy;
    projection[7] += magnification * dy;
  }
  return { rotation: composed, shift, projection };
}

function torsoPlane(frame, pivot, depth, focalLength) {
  const p = frame.projection;
  if (!focalLength) {
    return [p[0], p[1], p[2] * depth + p[6], p[3], p[4], p[5] * depth + p[7], 0, 0, 1];
  }
  const { rotation: m, shift } = frame;
  const [cx, cy] = pivot;
  // Project the rotated torso plane around the waist. Its camera distance was
  // calibrated at the neutral plane, so its authored size is preserved at rest.
  const wx = -m[6] / focalLength, wy = -m[7] / focalLength;
  const w0 = 1 + (depth - m[8] * depth - shift[2]) / focalLength;
  return [
    m[0] + cx * wx, m[1] + cx * wy, m[2] * depth + shift[0] + cx * (w0 - 1),
    m[3] + cy * wx, m[4] + cy * wy, m[5] * depth + shift[1] + cy * (w0 - 1),
    wx, wy, w0,
  ];
}

export function flippedTriangles(positions, indices) {
  let count = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const a = 2 * indices[i], b = 2 * indices[i + 1], c = 2 * indices[i + 2];
    const area = (positions[b] - positions[a]) * (positions[c + 1] - positions[a + 1]) -
      (positions[b + 1] - positions[a + 1]) * (positions[c] - positions[a]);
    if (!(area < 0)) count++;
  }
  return count;
}

export class StageMotion {
  constructor(rig) {
    const { head, headSurface, motion, skeleton } = rig;
    this.config = motion;
    this.radius = head.headR;
    this.center = head.center;
    this.top = head.topY;
    this.chin = head.chinY;
    this.bottom = rig.canvas[1];
    this.profile = headSurface;
    this.skeleton = skeleton;
    this.limits = motion.limits;
    this.joints = ["torso", "neck", "head"];
    this.pivots = Object.fromEntries(this.joints.map((node) => [node, [
      (skeleton[node].pivot[0] - this.center[0]) / this.radius,
      (skeleton[node].pivot[1] - this.center[1]) / this.radius,
      skeleton[node].pivotZ ?? 0,
    ]]));
    this.follow = {
      torso: motion.torsoFollow,
      neck: motion.neckFollow,
      head: Object.fromEntries(AXES.map((axis) => [axis, 1 - motion.torsoFollow[axis] - motion.neckFollow[axis]])),
    };
    // A nod turns about a point nearer the face than a turn does, so looking up
    // or down moves the features within the outline instead of lengthening the neck.
    this.lift = Object.fromEntries(this.joints.map((node) => [node,
      skeleton[node].pitchPivotZ === undefined ? 0 : skeleton[node].pitchPivotZ - this.pivots[node][2]]));
    this.nod = 1;
    this.requested = REST_POSE;
    this.effective = REST_POSE;
  }

  surfaceDepth(x, y) {
    const { halfWidths, relief, rimDepth = 0, widthFloor, latitudeFalloff } = this.profile;
    const v = (y - this.top) / (this.chin - this.top);
    const index = clamp(v, 0, 1) * (halfWidths.length - 1);
    const left = Math.floor(index);
    const width = halfWidths[left] + (halfWidths[Math.ceil(index)] - halfWidths[left]) * (index - left);
    const u = x / (widthFloor + (1 - widthFloor) * width);
    const latitude = 2 * v - 1;
    // A Gaussian cap keeps the heightfield tangent bounded through the rim and jaw.
    return rimDepth + (relief - rimDepth) * Math.exp(-u * u - latitudeFalloff * latitude * latitude);
  }

  bind(part, rest) {
    let node = part.parent;
    while (this.skeleton[node]?.parent && !this.joints.includes(node)) node = this.skeleton[node].parent;
    const count = rest.length / 2;
    const xyz = new Float32Array(3 * count);
    const bottom = new Float32Array(count);
    const neckX = node === "neck" ? new Float32Array(count) : null;
    const hair = part.skinProfile === "hair" ? this.config.hairBlend : null;
    const headWeights = neckX || hair ? new Float32Array(count) : null;
    const [cx, cy] = this.center;
    const span = this.config.neckSpan;
    const rim = node === "head" ? this.profile.rimBand : null;
    const neckStart = this.chin + (this.config.neckHeadUntil ?? 0) * this.radius;
    const neckLength = Math.max(this.config.collarY - neckStart, Number.EPSILON);
    const bottomStart = this.config.bottomStartY;
    for (let i = 0; i < count; i++) {
      const x = (rest[2 * i] - cx) / this.radius;
      const y = rest[2 * i + 1];
      const bridgeX = neckX && span ? (clamp(rest[2 * i], ...span) - cx) / this.radius : x;
      const surface = node === "head" || neckX ? this.surfaceDepth(bridgeX, y) : this.config.torsoDepth;
      let band = (part.depthBand ?? 0) + (part.mesh.depthResiduals?.[i] ?? 0);
      // Co-locate head layers outside the cheek, where adjoining locks can share
      // the same silhouette even though they separate in depth over the face.
      if (rim) band += smoothstep((Math.abs(x) - rim.start) / (rim.end - rim.start)) * (rim.depth - band);
      xyz[3 * i] = x;
      xyz[3 * i + 1] = (y - cy) / this.radius;
      xyz[3 * i + 2] = surface + band;
      bottom[i] = bottomStart == null ? 1 : 1 - smoothstep((y - bottomStart) / (this.bottom - bottomStart));
      if (neckX) {
        neckX[i] = bridgeX;
        headWeights[i] = 1 - smoothstep((y - neckStart) / neckLength);
      } else if (hair) {
        const height = (y - this.chin) / this.radius;
        headWeights[i] = 1 - smoothstep((height - hair.headUntil) / (hair.torsoFrom - hair.headUntil));
      }
    }
    return { node, xyz, bottom, neckX, headWeights };
  }

  deform(layer, frames, torso, atRest) {
    const { binding, rest, positions, clipWeights } = layer;
    const { node, xyz, bottom, neckX, headWeights } = binding;
    const p = (headWeights ? frames.head : frames[node])?.projection;
    if (!p || atRest) {
      positions.set(rest);
      clipWeights?.fill(1);
      return;
    }
    const [cx, cy] = this.center;
    const hang = headWeights && !neckX && this.nod !== 1 ? (this.chin - cy) / this.radius : null;
    const nod = this.nod;
    for (let i = 0; i < bottom.length; i++) {
      const x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
      const bridgeX = neckX?.[i] ?? x;
      let px = p[0] * bridgeX + p[1] * y + p[2] * z + p[6];
      let py = p[3] * bridgeX + p[4] * y + p[5] * z + p[7];
      if (hang !== null && y > hang) {
        // Hair below its hanging line keeps its length on a nod instead of
        // foreshortening with the skull, so the locks' ends do not rise.
        py = p[3] * bridgeX + p[4] * hang + p[5] * z + p[7] + (y - hang) * p[4] * nod;
      }
      let clipWeight = 1;
      if (headWeights || node === "torso") {
        const t = torso;
        const w = Math.max(0.5, t[6] * x + t[7] * y + t[8]);
        const tx = (t[0] * x + t[1] * y + t[2]) / w;
        const ty = (t[3] * x + t[4] * y + t[5]) / w;
        if (neckX && bridgeX !== x) {
          // Keep the shoulders on the torso plane while extending the throat's
          // displacement out to the edge of transparent mesh cells.
          const bw = Math.max(0.5, t[6] * bridgeX + t[7] * y + t[8]);
          px += tx - (t[0] * bridgeX + t[1] * y + t[2]) / bw;
          py += ty - (t[3] * bridgeX + t[4] * y + t[5]) / bw;
        }
        const influence = headWeights?.[i] ?? 0;
        px = tx + influence * (px - tx);
        py = ty + influence * (py - ty);
        // Use projective UV interpolation on the torso plane and ease it out
        // through the skinning and bottom-anchor transitions.
        clipWeight += bottom[i] * (1 - influence) * (w - 1);
      }
      if (clipWeights) clipWeights[i] = clipWeight;
      positions[2 * i] = rest[2 * i] + bottom[i] * (cx + this.radius * px - rest[2 * i]);
      positions[2 * i + 1] = rest[2 * i + 1] + bottom[i] * (cy + this.radius * py - rest[2 * i + 1]);
    }
  }

  apply(layers, values) {
    this.requested = Object.fromEntries(AXES.map((axis) => [axis, clamp(values[axis], ...this.limits[axis])]));
    // A heightfield under weak perspective projects as an affine map plus displacement
    // along one direction. Preserve its orientation along that direction on every cell.
    // Large custom limits can exceed that envelope. Reduce the entire chain together.
    for (let step = 0; step <= 10; step++) {
      const gain = step === 10 ? 0 : 0.8 ** step;
      const pose = Object.fromEntries(AXES.map((axis) => [axis, this.requested[axis] * gain]));
      const atRest = AXES.every((axis) => pose[axis] === 0);
      const frames = { root: REST_FRAME };
      this.nod = this.lift.head ? 1 / Math.cos(pose.pitch * RADIANS) : 1;
      for (const node of this.joints) {
        frames[node] = childFrame(frames[this.skeleton[node].parent], rotation(pose, this.follow[node]),
          this.pivots[node], this.profile.focalLength, this.lift[node] ?? 0);
      }
      const torso = torsoPlane(frames.torso, this.pivots.torso, this.config.torsoDepth,
        this.config.torsoPerspective ? this.profile.focalLength : null);
      for (const layer of layers) this.deform(layer, frames, torso, atRest);
      if (atRest || layers.every(({ positions, indices }) => flippedTriangles(positions, indices) === 0)) {
        this.effective = pose;
        this.torsoProjection = frames.torso.projection;
        this.torsoHomography = torso;
        this.headProjection = frames.head.projection;
        this.headRotation = frames.head.rotation;
        return;
      }
    }
  }
}

export function sampleMesh({ part, indices, rest, positions, clipWeights }, [x, y]) {
  const { cols, rows } = part.mesh;
  const u = (x - part.x) / part.w * cols;
  if (u < 0 || u > cols || y < part.y || y > part.y + part.h) return null;
  const col = Math.min(cols - 1, Math.floor(u));
  const stride = cols + 1;
  let row = 0;
  while (row < rows - 1 && y > rest[2 * (row + 1) * stride + 1]) row++;
  const top = rest[2 * row * stride + 1];
  const bottom = rest[2 * (row + 1) * stride + 1];
  const s = u - col, t = (y - top) / (bottom - top);
  const first = s + t <= 1;
  const start = 6 * (row * cols + col) + (first ? 0 : 3);
  const weights = first ? [1 - s - t, t, s] : [1 - t, 1 - s, s + t - 1];
  let px = 0, py = 0, sum = 0;
  for (let i = 0; i < 3; i++) {
    const vertex = indices[start + i];
    const weight = weights[i] * (clipWeights?.[vertex] ?? 1);
    px += weight * positions[2 * vertex];
    py += weight * positions[2 * vertex + 1];
    sum += weight;
  }
  return [px / sum, py / sum];
}
