// Copyright (c) 2026 live2d-skill contributors
// SPDX-License-Identifier: MIT

import { StageMotion, flippedTriangles, sampleMesh } from "./motion.js";
import { FaceRig, FACE_NEUTRAL } from "./face.js";
import { StagePhysics } from "./physics.js";

const CHANNELS = { R: 0, G: 1, B: 2, A: 3 };

const MESH_VERTEX = `#version 300 es
layout(location = 0) in vec2 aPosition;
layout(location = 1) in vec2 aUV;
layout(location = 2) in float aClipWeight;
uniform vec2 uCenter;
uniform vec2 uHalfSize;
out vec2 vUV;
void main() {
  vec2 position = (aPosition - uCenter) / uHalfSize;
  gl_Position = vec4(position.x, -position.y, 0.0, 1.0) * aClipWeight;
  vUV = aUV;
}`;

const MASK_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uPart;
uniform float uOpacity;
in vec2 vUV;
out vec4 outMask;
void main() {
  outMask = vec4(texture(uPart, vUV).a * uOpacity);
}`;

const LAYER_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uPart;
uniform sampler2D uMask;
uniform sampler2D uBackdrop;
uniform float uOpacity;
uniform int uClip;
uniform bool uMultiply;
uniform bool uCoverage;
in vec2 vUV;
out vec4 outColor;
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  vec4 src = texture(uPart, vUV) * uOpacity;
  if (uClip >= 0) src *= texelFetch(uMask, pixel, 0)[uClip];
  if (uCoverage) {
    outColor = vec4(src.a);
  } else if (uMultiply) {
    vec4 dst = texelFetch(uBackdrop, pixel, 0);
    vec3 rgb = src.rgb * dst.rgb + src.rgb * (1.0 - dst.a) + dst.rgb * (1.0 - src.a);
    outColor = vec4(rgb, src.a + dst.a * (1.0 - src.a));
  } else {
    outColor = src;
  }
}`;

const SCREEN_VERTEX = `#version 300 es
void main() {
  vec2 xy = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(xy, 0.0, 1.0);
}`;

const SCREEN_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uScene;
uniform float uWhite;
out vec4 outColor;
void main() {
  vec4 scene = texelFetch(uScene, ivec2(gl_FragCoord.xy), 0);
  outColor = scene + vec4(uWhite * (1.0 - scene.a));
}`;

function makeProgram(gl, vertexSource, fragmentSource, uniforms) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  return { program, u: Object.fromEntries(uniforms.map((name) => [name, gl.getUniformLocation(program, name)])) };
}

export function makeGrid(part) {
  const { cols, rows } = part.mesh;
  const stride = cols + 1;
  const positions = new Float32Array(2 * stride * (rows + 1));
  const uv = new Float32Array(positions.length);
  const indices = new Uint16Array(6 * cols * rows);
  for (let row = 0; row <= rows; row++) {
    const y = part.mesh.y?.[row] ?? (part.y + part.h * row / rows);
    for (let col = 0; col <= cols; col++) {
      const vertex = 2 * (row * stride + col);
      const u = col / cols;
      positions[vertex] = part.x + part.w * u;
      positions[vertex + 1] = y;
      uv[vertex] = u;
      uv[vertex + 1] = (y - part.y) / part.h;
    }
  }
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const topLeft = row * stride + col;
      const bottomLeft = topLeft + stride;
      const offset = 6 * (row * cols + col);
      indices.set([topLeft, bottomLeft, topLeft + 1, topLeft + 1, bottomLeft, bottomLeft + 1], offset);
    }
  }
  return { positions, uv, indices };
}

function meshBuffers(gl, part) {
  const { positions, uv, indices } = makeGrid(part);
  const clipWeights = new Float32Array(positions.length / 2).fill(1);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buffers = [gl.createBuffer(), gl.createBuffer(), gl.createBuffer()];
  const attributes = [
    [0, positions, 2, gl.DYNAMIC_DRAW], [1, uv, 2, gl.STATIC_DRAW], [2, clipWeights, 1, gl.DYNAMIC_DRAW],
  ];
  for (const [location, data, size, usage] of attributes) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers[location]);
    gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
  }
  const indexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return {
    vao, positionBuffer: buffers[0], uvBuffer: buffers[1], weightBuffer: buffers[2], indexBuffer,
    rest: positions, positions: positions.slice(), clipWeights, indices,
  };
}

// A second position stream for mask writes that must not follow the colour pass.
function maskGeometry(gl, layer) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const positionBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, layer.maskPositions, gl.DYNAMIC_DRAW);
  for (const [location, buffer, size] of [[0, positionBuffer, 2], [1, layer.uvBuffer, 2], [2, layer.weightBuffer, 1]]) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, layer.indexBuffer);
  gl.bindVertexArray(null);
  layer.maskVao = vao;
  layer.maskPositionBuffer = positionBuffer;
}

function texture(gl, filter) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

function targetTexture(gl, width, height) {
  const tex = texture(gl, gl.NEAREST);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, height);
  return tex;
}

function makeTarget(gl, width, height) {
  const tex = targetTexture(gl, width, height);
  const framebuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error(`Could not allocate a ${width} by ${height} RGBA8 framebuffer.`);
  }
  return { framebuffer, tex };
}

function selectChannel(gl, index) {
  gl.colorMask(index === 0, index === 1, index === 2, index === 3);
}

export class StageRenderer {
  constructor(canvas, rig, params, { background, fullCanvas }) {
    this.canvas = canvas;
    this.rig = rig;
    this.params = params;
    this.background = background;
    this.fullCanvas = fullCanvas;
    this.motion = rig.motion && rig.headSurface ? new StageMotion(rig) : null;
    this.face = new FaceRig(rig);
    this.physics = new StagePhysics(rig);
    this.pose = { yaw: 0, pitch: 0, roll: 0 };
    this.faceState = { ...FACE_NEUTRAL };
    const gl = canvas.getContext("webgl2", {
      alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false,
    });
    if (!gl) throw new Error("WebGL2 is unavailable.");
    this.gl = gl;
    gl.disable(gl.DITHER);
    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.maxViewport = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    this.maskProgram = makeProgram(gl, MESH_VERTEX, MASK_FRAGMENT,
      ["uCenter", "uHalfSize", "uPart", "uOpacity"]);
    this.layerProgram = makeProgram(gl, MESH_VERTEX, LAYER_FRAGMENT,
      ["uCenter", "uHalfSize", "uPart", "uMask", "uBackdrop", "uOpacity", "uClip", "uMultiply", "uCoverage"]);
    this.screenProgram = makeProgram(gl, SCREEN_VERTEX, SCREEN_FRAGMENT, ["uScene", "uWhite"]);
  }

  async loadParts(rigURL) {
    const gl = this.gl;
    const ordered = this.rig.layers.slice().sort((a, b) => a.zOrder - b.zOrder);
    const loadPart = async (part) => {
      const response = await fetch(new URL(part.src, rigURL));
      if (response.status === 404 || response.status === 410) return null;
      if (!response.ok) throw new Error(`Could not load part ${part.id} (${response.status}).`);
      const bitmap = await createImageBitmap(await response.blob(), {
        premultiplyAlpha: "premultiply", colorSpaceConversion: "none",
      });
      try {
        if (bitmap.width !== part.w || bitmap.height !== part.h) {
          throw new Error(`Part dimensions do not match rig.json: ${part.id}`);
        }
        if (Math.max(bitmap.width, bitmap.height) > this.maxTextureSize) {
          throw new Error(`Part exceeds the WebGL texture size limit: ${part.id}`);
        }
        gl.activeTexture(gl.TEXTURE0);
        const tex = texture(gl, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
        const mesh = meshBuffers(gl, part);
        return { part, tex, ...mesh, binding: this.motion?.bind(part, mesh.rest) };
      } finally {
        bitmap.close();
      }
    };
    const parts = [];
    const batchSize = 4;
    for (let start = 0; start < ordered.length; start += batchSize) {
      parts.push(...await Promise.all(ordered.slice(start, start + batchSize).map(loadPart)));
    }
    this.layers = parts.filter(Boolean);
    this.byId = new Map(this.layers.map((layer) => [layer.part.id, layer]));
    this.maskParts = this.layers.filter(({ part }) => part.visible && part.maskWrite.length);
    this.overHairParts = this.layers.filter(({ part }) => part.visible && part.overHairPass);
    this.overHairAfter = this.maskParts.filter(({ part }) => part.maskWrite.includes("G")).at(-1);
    this.hasMultiply = this.layers.some(({ part }) => part.visible && part.blend === "multiply");
    for (const layer of this.face.bind(this.layers)) maskGeometry(gl, layer);
    this.physics.bind(this.layers);
  }

  updatePositions(id, positions) {
    const layer = this.byId.get(id);
    if (!layer || !(positions instanceof Float32Array) || positions.length !== layer.positions.length) {
      throw new TypeError(`Invalid mesh positions for ${id}`);
    }
    layer.positions.set(positions);
    this.uploadPositions(layer);
  }

  uploadPositions(layer) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, layer.positionBuffer);
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, layer.positions);
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, layer.weightBuffer);
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, layer.clipWeights);
    if (layer.maskActive) {
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, layer.maskPositionBuffer);
      this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, layer.maskPositions);
    }
  }

  // Head and body deformation first, then the facial layer, then one upload.
  update(pose = this.pose, faceState = this.faceState) {
    this.pose = pose;
    this.faceState = faceState;
    if (!this.layers) return;
    if (this.motion) {
      this.motion.apply(this.layers, pose);
    } else {
      for (const layer of this.layers) layer.positions.set(layer.rest);
    }
    this.physics.observe();
    this.physics.apply();
    this.face.apply(this.layers, faceState, this.motion);
    for (const layer of this.layers) this.uploadPositions(layer);
  }

  setPose(angles) {
    this.update(angles, this.faceState);
  }

  // Advance the secondary motion by dt seconds against the last observed pose.
  stepPhysics(dt) {
    this.physics.step(dt);
  }

  setFace(state) {
    this.update(this.pose, state);
  }

  measureRegions(regions) {
    const radius = this.rig.head.headR;
    return Object.fromEntries(Object.entries(regions).map(([name, samples]) => {
      let dx = 0, dy = 0, weight = 0;
      for (const [id, x, y, alpha] of samples) {
        const layer = this.byId.get(id);
        const point = layer && sampleMesh(layer, [x, y]);
        if (!point) continue;
        dx += (point[0] - x) * alpha;
        dy += (point[1] - y) * alpha;
        weight += alpha;
      }
      return [name, weight ? [dx / (weight * radius), dy / (weight * radius)] : null];
    }));
  }

  measurePose(samples = {}, regions = {}) {
    const head = this.layers.filter(({ binding }) => binding?.node === "head");
    const flipped = this.layers.reduce((total, { positions, indices }) =>
      total + flippedTriangles(positions, indices), 0);
    const points = Object.fromEntries(Object.entries(samples).map(([name, { layer, at }]) => [
      name, this.byId.has(layer) ? sampleMesh(this.byId.get(layer), at) : null,
    ]));
    return {
      effectivePose: this.motion?.effective, flippedTriangles: flipped,
      headTriangles: head.reduce((total, { indices }) => total + indices.length / 3, 0),
      triangles: this.layers.reduce((total, { indices }) => total + indices.length / 3, 0),
      points, regions: this.measureRegions(regions), torsoProjection: this.motion?.torsoProjection,
      torsoHomography: this.motion?.torsoHomography, headProjection: this.motion?.headProjection,
      breathField: this.face.breathField ?? null, hairField: this.physics.field ?? null,
      partSwings: this.physics.swings(),
    };
  }

  prepareFrame() {
    const { canvas, gl } = this;
    const dpr = devicePixelRatio || 1;
    const wantedW = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const wantedH = Math.max(1, Math.round(canvas.clientHeight * dpr));
    const downscale = Math.min(1, this.maxTextureSize / Math.max(wantedW, wantedH),
      this.maxViewport[0] / wantedW, this.maxViewport[1] / wantedH);
    const width = Math.max(1, Math.floor(wantedW * downscale));
    const height = Math.max(1, Math.floor(wantedH * downscale));
    if (!this.mask || canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      gl.activeTexture(gl.TEXTURE0);
      for (const target of [this.mask, this.scene]) {
        if (target) {
          gl.deleteFramebuffer(target.framebuffer);
          gl.deleteTexture(target.tex);
        }
      }
      this.mask = makeTarget(gl, width, height);
      this.scene = makeTarget(gl, width, height);
      if (this.hasMultiply) {
        if (this.backdrop) gl.deleteTexture(this.backdrop);
        this.backdrop = targetTexture(gl, width, height);
      }
    }
    gl.viewport(0, 0, width, height);
    const [modelW, modelH] = this.rig.canvas;
    const view = this.fullCanvas
      ? { cx: modelW / 2, cy: modelH / 2, halfW: modelW / 2, halfH: modelH / 2 }
      : this.rig.view;
    const scale = Math.min(width / (2 * view.halfW), height / (2 * view.halfH));
    this.camera = { cx: view.cx, cy: view.cy, halfW: width / (2 * scale), halfH: height / (2 * scale) };
  }

  meshProgram({ program, u }) {
    const { gl, camera } = this;
    gl.useProgram(program);
    gl.uniform2f(u.uCenter, camera.cx, camera.cy);
    gl.uniform2f(u.uHalfSize, camera.halfW, camera.halfH);
    gl.uniform1i(u.uPart, 0);
  }

  drawMesh(layer, vao = layer.vao) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, layer.tex);
    gl.bindVertexArray(vao);
    gl.drawElements(gl.TRIANGLES, layer.indices.length, gl.UNSIGNED_SHORT, 0);
  }

  clearTarget(target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.colorMask(true, true, true, true);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  drawMasks() {
    const gl = this.gl;
    this.clearTarget(this.mask);
    this.meshProgram(this.maskProgram);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    for (const layer of this.maskParts) {
      const { part } = layer;
      const opacity = part.opacity * (layer.faceOpacity ?? 1);
      if (opacity <= 0) continue;
      gl.uniform1f(this.maskProgram.u.uOpacity, opacity);
      for (const channel of part.maskWrite) {
        selectChannel(gl, CHANNELS[channel]);
        this.drawMesh(layer, layer.maskActive ? layer.maskVao : layer.vao);
      }
    }
    gl.colorMask(true, true, true, true);
  }

  useLayerProgram(coverage) {
    const gl = this.gl;
    const { u } = this.layerProgram;
    this.meshProgram(this.layerProgram);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.mask.tex);
    gl.uniform1i(u.uMask, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.backdrop ?? this.mask.tex);
    gl.uniform1i(u.uBackdrop, 2);
    gl.uniform1i(u.uCoverage, coverage);
    gl.uniform1i(u.uMultiply, false);
  }

  drawLayer(layer, opacity, clip) {
    const { gl } = this;
    const { u } = this.layerProgram;
    gl.uniform1f(u.uOpacity, opacity);
    gl.uniform1i(u.uClip, CHANNELS[clip] ?? -1);
    this.drawMesh(layer);
  }

  compositeLayer(layer, strength = 1, clip = layer.part.clipBy, blend = layer.part.blend) {
    const gl = this.gl;
    const opacity = layer.part.opacity * strength * (layer.faceOpacity ?? 1);
    if (!(layer.part.visible || layer.reveal) || opacity <= 0) return;
    const multiply = blend === "multiply";
    gl.uniform1i(this.layerProgram.u.uMultiply, multiply);
    if (multiply) {
      gl.disable(gl.BLEND);
      gl.activeTexture(gl.TEXTURE2);
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, this.canvas.width, this.canvas.height);
    } else {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, blend === "add" ? gl.ONE : gl.ONE_MINUS_SRC_ALPHA);
    }
    this.drawLayer(layer, opacity, clip);
  }

  render() {
    const { gl } = this;
    this.prepareFrame();
    this.drawMasks();
    this.clearTarget(this.scene);
    this.useLayerProgram(false);
    for (const layer of this.layers) {
      this.compositeLayer(layer);
      if (layer === this.overHairAfter && this.params.browShow > 0) {
        for (const brow of this.overHairParts) this.compositeLayer(brow, this.params.browShow, "G", "normal");
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.BLEND);
    gl.useProgram(this.screenProgram.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.scene.tex);
    gl.uniform1i(this.screenProgram.u.uScene, 0);
    gl.uniform1f(this.screenProgram.u.uWhite, this.background === "white" ? 1 : 0);
    gl.bindVertexArray(null);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  readTarget(target) {
    const { gl, canvas } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    const values = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, values);
    return values;
  }

  measureClipping(tolerance, roles = ["blush", "iris"], measureBefore = true) {
    const gl = this.gl;
    this.prepareFrame();
    this.drawMasks();
    const mask = this.readTarget(this.mask);
    const channels = { iris: CHANNELS.R, blush: CHANNELS.B, bangs_shadow: CHANNELS.B, chin_shadow: CHANNELS.A };
    const effects = Object.fromEntries(roles.map((role) => [role, channels[role]]));
    const measure = (clipped) => {
      // Use the scene target as scratch. MAX counts distinct pixels across parts of the same role.
      this.clearTarget(this.scene);
      this.useLayerProgram(true);
      gl.enable(gl.BLEND);
      gl.blendEquation(gl.MAX);
      gl.blendFunc(gl.ONE, gl.ONE);
      for (const layer of this.layers) {
        const { part } = layer;
        if (!part.visible || !Object.hasOwn(effects, part.role)) continue;
        selectChannel(gl, effects[part.role]);
        this.drawLayer(layer, part.opacity * (layer.faceOpacity ?? 1), clipped ? part.clipBy : null);
      }
      gl.colorMask(true, true, true, true);
      gl.blendEquation(gl.FUNC_ADD);
      const coverage = this.readTarget(this.scene);
      return Object.fromEntries(Object.entries(effects).map(([role, channel]) => {
        let count = 0;
        for (let i = channel; i < coverage.length; i += 4) {
          if (coverage[i] >= tolerance && mask[i] < tolerance) count++;
        }
        return [role, count];
      }));
    };
    return { before: measureBefore ? measure(false) : null, after: measure(true) };
  }

  // Pixel counts for the facial checks. Coverage is drawn with the colour
  // geometry, opacity and clipping of the current state; R holds the eye aperture mask.
  measureFace(tolerance) {
    const gl = this.gl;
    this.prepareFrame();
    this.drawMasks();
    const mask = this.readTarget(this.mask);
    const groups = [
      [CHANNELS.R, new Set(["sclera", "iris", "pupil", "eye_highlight"]), true],
      [CHANNELS.G, new Set(["iris", "pupil", "eye_highlight"]), true],
      [CHANNELS.B, new Set(["mouth_closed"]), false],
      [CHANNELS.A, new Set(["mouth_cavity"]), false],
    ];
    this.clearTarget(this.scene);
    this.useLayerProgram(true);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.blendFunc(gl.ONE, gl.ONE);
    for (const [channel, roles, clipped] of groups) {
      selectChannel(gl, channel);
      for (const layer of this.layers) {
        const { part } = layer;
        const opacity = part.opacity * (layer.faceOpacity ?? 1);
        if (!(part.visible || layer.reveal) || opacity <= 0 || !roles.has(part.role)) continue;
        this.drawLayer(layer, opacity, clipped ? part.clipBy : null);
      }
    }
    gl.colorMask(true, true, true, true);
    gl.blendEquation(gl.FUNC_ADD);
    const coverage = this.readTarget(this.scene);
    const counts = { eyeContent: 0, iris: 0, irisOutsideMask: 0, eyeMask: 0, mouthClosed: 0, mouthCavity: 0, lipOverlap: 0 };
    for (let i = 0; i < coverage.length; i += 4) {
      const inMask = mask[i] >= tolerance;
      if (inMask) counts.eyeMask++;
      if (coverage[i] >= tolerance) counts.eyeContent++;
      if (coverage[i + 1] >= tolerance) {
        counts.iris++;
        if (!inMask) counts.irisOutsideMask++;
      }
      const closed = coverage[i + 2] >= tolerance, cavity = coverage[i + 3] >= tolerance;
      if (closed) counts.mouthClosed++;
      if (cavity) counts.mouthCavity++;
      if (closed && cavity) counts.lipOverlap++;
    }
    const meshes = Object.fromEntries(this.layers.filter(({ part }) => part.role === "iris").map((layer) => {
      const { positions, rest } = layer;
      const extent = (values) => {
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        for (let i = 0; i < values.length; i += 2) {
          x0 = Math.min(x0, values[i]); x1 = Math.max(x1, values[i]);
          y0 = Math.min(y0, values[i + 1]); y1 = Math.max(y1, values[i + 1]);
        }
        return (x1 - x0) / (y1 - y0);
      };
      return [layer.part.id, extent(positions) / extent(rest)];
    }));
    const flipped = this.layers.reduce((total, { positions, indices }) => total + flippedTriangles(positions, indices), 0);
    return { ...counts, irisAspectRatio: meshes, flippedTriangles: flipped };
  }

  // Hair pixels (alpha >= 1/2) inside the eye aperture mask.
  measureHairOverEyes(tolerance) {
    const gl = this.gl;
    this.prepareFrame();
    this.drawMasks();
    const mask = this.readTarget(this.mask);
    const hair = new Set(["back_hair", "side_hair", "bangs", "ahoge", "back_head", "bun"]);
    this.clearTarget(this.scene);
    this.useLayerProgram(true);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.blendFunc(gl.ONE, gl.ONE);
    selectChannel(gl, CHANNELS.R);
    for (const layer of this.layers) {
      if (layer.part.visible && hair.has(layer.part.role)) this.drawLayer(layer, layer.part.opacity, null);
    }
    gl.colorMask(true, true, true, true);
    gl.blendEquation(gl.FUNC_ADD);
    const coverage = this.readTarget(this.scene);
    let covered = 0, aperture = 0;
    for (let i = 0; i < coverage.length; i += 4) {
      if (mask[i] < tolerance) continue;
      aperture++;
      if (coverage[i] >= 128) covered++;
    }
    return { covered, aperture };
  }

  captureJointCoverage() {
    const { canvas, gl } = this;
    this.prepareFrame();
    this.clearTarget(this.scene);
    this.meshProgram(this.maskProgram);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    for (const layer of this.layers) {
      const { part, binding } = layer;
      if (!part.visible || (part.role !== "neck_chest" && binding?.node !== "torso")) continue;
      selectChannel(gl, part.role === "neck_chest" ? CHANNELS.R : CHANNELS.G);
      gl.uniform1f(this.maskProgram.u.uOpacity, part.opacity);
      this.drawMesh(layer);
    }
    gl.colorMask(true, true, true, true);
    const values = this.readTarget(this.scene);
    // Preserve both channels when Canvas2D writes the diagnostic PNG.
    const image = new ImageData(canvas.width, canvas.height);
    const stride = 4 * canvas.width;
    for (let y = 0; y < canvas.height; y++) {
      const start = (canvas.height - 1 - y) * stride;
      image.data.set(values.subarray(start, start + stride), y * stride);
    }
    for (let i = 3; i < image.data.length; i += 4) image.data[i] = 255;
    const output = document.createElement("canvas");
    output.width = image.width;
    output.height = image.height;
    output.getContext("2d").putImageData(image, 0, 0);
    return output.toDataURL("image/png");
  }
}
