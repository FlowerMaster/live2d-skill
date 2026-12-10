// Copyright (c) 2026 live2d-skill contributors
// SPDX-License-Identifier: MIT

import { sampleMesh } from "./motion.js";

// Secondary motion. Each chain is a few angular segments that store only their
// deviation from the authored drawing, so with no input the drawing is exact.
// Chains are driven by the acceleration and turn of their root, which the
// head and body deformation produce, and integrate at a fixed step.

const STEP = 1 / 120;
const MAX_FRAME = 0.05;
const REST_ANGLE = 1e-4;
const REST_SPIN = 1e-3;

// Lengths are in head radii and accelerations in head radii per second squared.
// stiffness and damping are per segment; gain scales the inertial input.
const KINDS = {
  hair: { segments: 3, stiffness: [40, 30, 24], damping: [5.5, 4.5, 4], gain: [0.7, 1, 1.25],
    gravity: 14, spin: 0.5, limit: 0.45, saturate: 260 },
  ahoge: { segments: 2, stiffness: [110, 80], damping: [4.6, 4.2], gain: [0.9, 1.1],
    gravity: 0, spin: 0.7, limit: 0.35, saturate: 260 },
  ear: { segments: 1, stiffness: [240], damping: [13], gain: [0.6], gravity: 0, spin: 0.4, limit: 0.09, saturate: 200 },
  earring: { segments: 2, stiffness: [26, 22], damping: [3.2, 2.8], gain: [1, 1.2],
    gravity: 30, spin: 0.6, limit: 0.6, saturate: 260 },
  sash: { segments: 2, stiffness: [36, 30], damping: [5, 4.4], gain: [0.6, 0.8],
    gravity: 18, spin: 0.4, limit: 0.25, saturate: 160 },
};
const ROLE_KIND = {
  back_hair: "hair", side_hair: "hair", ahoge: "ahoge", ear: "ear", bun: "ear", earring: "earring",
  sash_tails: "sash",
};

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function smoothstep(t) {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function rotate([x, y], angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  return [c * x - s * y, s * x + c * y];
}

class Chain {
  constructor(kind, root, direction, length, radius) {
    this.kind = kind;
    this.config = KINDS[kind];
    this.root = root;
    this.direction = direction;
    this.length = Math.max(length, 0.05 * radius);
    this.radius = radius;
    this.angle = new Float64Array(this.config.segments);
    this.spin = new Float64Array(this.config.segments);
    this.layers = [];
    this.reset();
  }

  reset() {
    this.angle.fill(0);
    this.spin.fill(0);
    this.position = null;
    this.velocity = [0, 0];
    this.turn = null;
    this.turnRate = 0;
    this.carry = 0;
  }

  get resting() {
    return this.angle.every((a) => a === 0) && this.spin.every((w) => w === 0);
  }

  // Cumulative bend at a fraction t of the chain, smooth across segment joints.
  bend(t) {
    const n = this.angle.length;
    let total = 0;
    for (let k = 0; k < n; k++) total += this.angle[k] * smoothstep(n * t - k);
    return total;
  }

  integrate(dt, observed) {
    if (!observed) return;
    const { position, turn } = observed;
    const radius = this.radius;
    if (!this.position) {
      this.position = position;
      this.turn = turn;
    }
    const velocity = [(position[0] - this.position[0]) / dt, (position[1] - this.position[1]) / dt];
    const accel = [(velocity[0] - this.velocity[0]) / dt, (velocity[1] - this.velocity[1]) / dt];
    const turnRate = (turn - this.turn) / dt;
    const turnAccel = (turnRate - this.turnRate) / dt;
    this.position = position;
    this.velocity = velocity;
    this.turn = turn;
    this.turnRate = turnRate;

    const cfg = this.config;
    const span = this.length / radius;
    const limit = cfg.saturate;
    const a = accel.map((v) => limit * Math.tanh(v / radius / limit));
    const spinIn = 30 * Math.tanh(turnAccel / 30);
    this.carry = Math.min(this.carry + Math.min(dt, MAX_FRAME), 6 * STEP);
    while (this.carry >= STEP) {
      this.carry -= STEP;
      let world = turn;
      for (let k = 0; k < this.angle.length; k++) {
        world += this.angle[k];
        // Perpendicular to the segment, in the direction of increasing angle.
        const normal = rotate(rotate(this.direction, world), Math.PI / 2);
        const restNormal = rotate(this.direction, Math.PI / 2);
        const inertial = -(a[0] * normal[0] + a[1] * normal[1]) * cfg.gain[k] / span;
        // Gravity only acts on the change from the authored drawing.
        const gravity = cfg.gravity * (normal[1] - restNormal[1]) / span;
        const torque = inertial + gravity - cfg.spin * spinIn - cfg.stiffness[k] * this.angle[k] -
          cfg.damping[k] * this.spin[k];
        this.spin[k] = clamp(this.spin[k] + torque * STEP, -40, 40);
        this.angle[k] += this.spin[k] * STEP;
        if (Math.abs(this.angle[k]) > cfg.limit) {
          this.angle[k] = Math.sign(this.angle[k]) * cfg.limit;
          this.spin[k] *= -0.15;
        }
      }
    }
    const settled = this.angle.every((v) => Math.abs(v) < REST_ANGLE) && this.spin.every((w) => Math.abs(w) < REST_SPIN);
    if (settled && Math.hypot(...a) < 1e-3 && Math.abs(spinIn) < 1e-3) {
      this.angle.fill(0);
      this.spin.fill(0);
    }
  }
}

export class StagePhysics {
  constructor(rig) {
    this.rig = rig;
    this.radius = rig.head.headR;
    this.gain = 1;
  }

  bind(layers) {
    const radius = this.radius;
    const [cx, cy] = this.rig.head.center;
    this.chains = [];
    const hair = layers.filter(({ part }) => ROLE_KIND[part.role] === "hair" && part.visible);
    if (hair.length) {
      // One chain for all long hair: equal height moves equally, so adjoining locks stay together.
      const top = cy;
      const tip = Math.max(...hair.map(({ part }) => part.y + part.h));
      if (tip > top + 0.5 * radius) {
        const anchor = hair.reduce((best, layer) => (layer.part.w * layer.part.h > best.part.w * best.part.h ? layer : best));
        const chain = new Chain("hair", [cx, top], [0, 1], tip - top, radius);
        chain.anchor = anchor;
        const { x, y, w, h } = anchor.part;
        chain.probe = [clamp(cx, x + 0.5, x + w - 0.5), clamp(top, y + 0.5, y + h - 0.5)];
        chain.layers = hair;
        chain.shear = true;
        this.chains.push(chain);
      }
    }
    for (const layer of layers) {
      const kind = ROLE_KIND[layer.part.role];
      if (!kind || kind === "hair" || !layer.part.visible) continue;
      const { x, y, w, h } = layer.part;
      let root, tipPoint;
      if (kind === "earring" || kind === "sash") {
        root = [x + w / 2, y];
        tipPoint = [x + w / 2, y + h];
      } else if (layer.part.role === "bun") {
        root = [clamp(cx, x, x + w), clamp(cy, y, y + h)];
        tipPoint = [x + w / 2, y + h / 2];
        if (Math.hypot(tipPoint[0] - root[0], tipPoint[1] - root[1]) < 1) tipPoint = [x + w / 2, y];
      } else {
        root = [x + w / 2, y + h];
        tipPoint = [x + w / 2, y];
      }
      const length = Math.hypot(tipPoint[0] - root[0], tipPoint[1] - root[1]);
      const direction = [(tipPoint[0] - root[0]) / length, (tipPoint[1] - root[1]) / length];
      // Keep the root inside the mesh so its motion can be read from the deformed layer.
      const inset = [root[0] + direction[0] * 0.02 * length, root[1] + direction[1] * 0.02 * length];
      const chain = new Chain(kind, inset, direction, length, radius);
      chain.anchor = layer;
      chain.probe = inset;
      chain.layers = [layer];
      this.chains.push(chain);
    }
  }

  reset() {
    for (const chain of this.chains ?? []) chain.reset();
  }

  get resting() {
    return (this.chains ?? []).every((chain) => chain.resting);
  }

  // Read each chain root and its turn from the deformed, physics-free mesh.
  observe() {
    this.observed = new Map();
    for (const chain of this.chains ?? []) {
      const layer = chain.anchor;
      const p = sampleMesh(layer, chain.probe);
      const ahead = [chain.probe[0] + chain.direction[0] * 0.25 * chain.length,
        chain.probe[1] + chain.direction[1] * 0.25 * chain.length];
      const q = sampleMesh(layer, ahead);
      if (!p) continue;
      let turn = 0;
      if (q) {
        const now = Math.atan2(q[1] - p[1], q[0] - p[0]);
        const rest = Math.atan2(ahead[1] - chain.probe[1], ahead[0] - chain.probe[0]);
        turn = Math.atan2(Math.sin(now - rest), Math.cos(now - rest));
      }
      this.observed.set(chain, { position: p, turn });
    }
  }

  step(dt) {
    const seconds = Math.min(MAX_FRAME, Math.max(1e-4, dt));
    for (const chain of this.chains ?? []) chain.integrate(seconds, this.observed?.get(chain));
  }

  // Shared hair displacement as a function of authored height, in pixels.
  hairField(chain, samples = 64) {
    const table = new Float64Array(2 * (samples + 1));
    const ds = chain.length / samples;
    let x = 0, y = 0;
    for (let i = 1; i <= samples; i++) {
      const bend = this.gain * chain.bend((i - 0.5) / samples);
      const [dx, dy] = rotate(chain.direction, bend);
      x += (dx - chain.direction[0]) * ds;
      y += (dy - chain.direction[1]) * ds;
      table[2 * i] = x;
      table[2 * i + 1] = y;
    }
    return { start: chain.root[1], length: chain.length, samples, table };
  }

  apply() {
    this.field = null;
    if (!this.chains || !this.gain) return;
    for (const chain of this.chains) {
      if (chain.resting) continue;
      if (chain.shear) {
        const field = this.hairField(chain);
        this.field = { start: field.start, length: field.length, samples: field.samples, table: Array.from(field.table) };
        for (const layer of chain.layers) {
          const { rest, positions, binding } = layer;
          for (let i = 0; i < rest.length / 2; i++) {
            const s = (rest[2 * i + 1] - field.start) / field.length;
            if (s <= 0) continue;
            const at = Math.min(1, s) * field.samples;
            const k = Math.min(field.samples - 1, Math.floor(at));
            const f = at - k;
            const anchor = binding?.bottom?.[i] ?? 1;
            positions[2 * i] += anchor * (field.table[2 * k] + f * (field.table[2 * k + 2] - field.table[2 * k]));
            positions[2 * i + 1] += anchor * (field.table[2 * k + 1] + f * (field.table[2 * k + 3] - field.table[2 * k + 1]));
          }
        }
        continue;
      }
      const observed = this.observed?.get(chain);
      if (!observed) continue;
      const pivot = observed.position;
      for (const layer of chain.layers) {
        const { rest, positions, binding } = layer;
        for (let i = 0; i < rest.length / 2; i++) {
          const along = ((rest[2 * i] - chain.root[0]) * chain.direction[0] +
            (rest[2 * i + 1] - chain.root[1]) * chain.direction[1]) / chain.length;
          const bend = this.gain * chain.bend(clamp(along, 0, 1));
          if (!bend) continue;
          const anchor = binding?.bottom?.[i] ?? 1;
          const offset = [positions[2 * i] - pivot[0], positions[2 * i + 1] - pivot[1]];
          const turned = rotate(offset, anchor * bend);
          positions[2 * i] = pivot[0] + turned[0];
          positions[2 * i + 1] = pivot[1] + turned[1];
        }
      }
    }
  }

  // Current rotations of the small parts, for the hole check to transport pixels back.
  swings() {
    const result = [];
    for (const chain of this.chains ?? []) {
      const observed = this.observed?.get(chain);
      if (chain.shear || chain.resting || !observed || !this.gain) continue;
      result.push({ pivot: observed.position, direction: chain.direction, length: chain.length,
        angles: Array.from(chain.angle, (a) => a * this.gain) });
    }
    return result;
  }

  // Tip displacement of every chain in head radii, for reports.
  tips() {
    return (this.chains ?? []).map((chain) => {
      const end = rotate(chain.direction, this.gain * chain.bend(1));
      const chord = chain.shear ? this.hairField(chain) : null;
      const dx = chord ? chord.table[2 * chord.samples] : chain.length * (end[0] - chain.direction[0]);
      const dy = chord ? chord.table[2 * chord.samples + 1] : chain.length * (end[1] - chain.direction[1]);
      return { kind: chain.kind, layers: chain.layers.map(({ part }) => part.id),
        tip: [dx / this.radius, dy / this.radius], angles: Array.from(chain.angle) };
    });
  }
}
