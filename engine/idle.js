// Copyright (c) 2026 live2d-skill contributors
// SPDX-License-Identifier: MIT

// Autonomous motion: blinking, breathing, a slow sway, small gaze saccades and
// a damped spring on the eye highlights. Times are in milliseconds.

const BLINK = { gap: [2500, 6000], close: 70, hold: 30, open: 140, double: 0.15, doubleGap: [90, 160] };
const BREATH = { period: 3800, inhale: 0.42, headLag: 0.075 };
const SWAY = [
  // [axis, amplitude in degrees, period in ms, phase]
  ["yaw", 1.4, 7300, 0.0], ["yaw", 0.6, 3100, 1.7],
  ["pitch", 0.9, 5300, 0.9], ["pitch", 0.35, 2300, 2.2],
  ["roll", 1.1, 6100, 2.6], ["roll", 0.4, 2900, 0.4],
];
const SACCADE = { gap: [1200, 3600], reach: 0.35, settle: 45 };
const GLINT = { stiffness: 260, damping: 11, scale: 0.65 };

function between([low, high], random) {
  return low + (high - low) * random();
}

function ease(t) {
  return t * t * (3 - 2 * t);
}

export class IdleAnimator {
  constructor(random = Math.random) {
    this.random = random;
    this.start = null;
  }

  reset(now) {
    this.start = now;
    this.last = now;
    this.blinkAt = now + between(BLINK.gap, this.random);
    this.blinkQueue = [];
    this.gaze = [0, 0];
    this.gazeTarget = [0, 0];
    this.saccadeAt = now + between(SACCADE.gap, this.random);
    this.glint = [0, 0];
    this.glintVelocity = [0, 0];
  }

  blinkAmount(now) {
    if (now >= this.blinkAt && !this.blinkQueue.length) {
      this.blinkQueue.push(this.blinkAt);
      if (this.random() < BLINK.double) {
        this.blinkQueue.push(this.blinkAt + BLINK.close + BLINK.hold + BLINK.open + between(BLINK.doubleGap, this.random));
      }
    }
    let shut = 0;
    const span = BLINK.close + BLINK.hold + BLINK.open;
    for (const begin of this.blinkQueue) {
      const t = now - begin;
      if (t < 0 || t > span) continue;
      if (t < BLINK.close) shut = Math.max(shut, ease(t / BLINK.close));
      else if (t < BLINK.close + BLINK.hold) shut = 1;
      else shut = Math.max(shut, 1 - ease((t - BLINK.close - BLINK.hold) / BLINK.open));
    }
    const last = this.blinkQueue.at(-1);
    if (last !== undefined && now > last + span) {
      this.blinkQueue = [];
      this.blinkAt = now + between(BLINK.gap, this.random);
    }
    return shut;
  }

  breathAt(phase) {
    const p = ((phase % 1) + 1) % 1;
    return p < BREATH.inhale ? ease(p / BREATH.inhale) : 1 - ease((p - BREATH.inhale) / (1 - BREATH.inhale));
  }

  // Returns additive offsets. `gazeBase` is the gaze the stage already aims at,
  // which drives the highlight spring together with the saccades.
  update(now, gazeBase = [0, 0]) {
    if (this.start === null) this.reset(now);
    const dt = Math.min(0.05, Math.max(0, (now - this.last) / 1000));
    this.last = now;
    const t = now - this.start;

    const sway = { yaw: 0, pitch: 0, roll: 0 };
    for (const [axis, amplitude, period, phase] of SWAY) sway[axis] += amplitude * Math.sin(2 * Math.PI * t / period + phase);

    if (now >= this.saccadeAt) {
      const angle = 2 * Math.PI * this.random();
      const reach = SACCADE.reach * Math.sqrt(this.random());
      this.gazeTarget = this.random() < 0.3 ? [0, 0] : [reach * Math.cos(angle), 0.6 * reach * Math.sin(angle)];
      this.saccadeAt = now + between(SACCADE.gap, this.random);
    }
    const follow = 1 - Math.exp(-dt * 1000 / SACCADE.settle);
    this.gaze = this.gaze.map((value, i) => value + follow * (this.gazeTarget[i] - value));

    // The highlight lags the iris on a spring and overshoots a little.
    const target = [GLINT.scale * (gazeBase[0] + this.gaze[0]), GLINT.scale * (gazeBase[1] + this.gaze[1])];
    const steps = Math.max(1, Math.ceil(dt / 0.004));
    for (let s = 0; s < steps; s++) {
      const h = dt / steps;
      for (let i = 0; i < 2; i++) {
        const accel = GLINT.stiffness * (target[i] - this.glint[i]) - GLINT.damping * this.glintVelocity[i];
        this.glintVelocity[i] += accel * h;
        this.glint[i] += this.glintVelocity[i] * h;
      }
    }

    const phase = t / BREATH.period;
    return {
      blink: this.blinkAmount(now),
      breath: this.breathAt(phase),
      breathHead: this.breathAt(phase - BREATH.headLag),
      sway,
      gaze: this.gaze.slice(),
      // The spring's offset from the rigid highlight position, in gaze units.
      glint: [this.glint[0] - target[0], this.glint[1] - target[1]],
    };
  }
}
