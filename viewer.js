// Small WebGL2 viewer: points, surface, orbit, and picking for measurements.
const POINT_VERT = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uMvp;
uniform mat4 uView;
uniform float uScale;
out vec3 vColor;
out float vFade;
void main() {
  vec4 view = uView * vec4(aPos, 1.0);
  gl_Position = uMvp * vec4(aPos, 1.0);
  float depth = max(-view.z, 0.001);
  gl_PointSize = clamp(uScale / depth, 1.0, 6.0);
  vColor = aColor;
  vFade = clamp(1.15 - depth / (uScale * 900.0), 0.25, 1.0);
}`;

const POINT_FRAG = `#version 300 es
precision mediump float;
in vec3 vColor;
in float vFade;
out vec4 outColor;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  if (dot(d, d) > 0.25) discard;
  outColor = vec4(vColor * vFade, 1.0);
}`;

const MESH_VERT = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
uniform mat4 uMvp;
uniform mat4 uModel;
out vec3 vNormal;
out vec3 vWorld;
void main() {
  vec4 world = uModel * vec4(aPos, 1.0);
  vWorld = world.xyz;
  vNormal = mat3(uModel) * aNormal;
  gl_Position = uMvp * vec4(aPos, 1.0);
}`;

const MESH_FRAG = `#version 300 es
precision mediump float;
in vec3 vNormal;
in vec3 vWorld;
uniform vec3 uEye;
uniform vec3 uLight;
out vec4 outColor;
void main() {
  vec3 n = normalize(vNormal);
  vec3 v = normalize(uEye - vWorld);
  if (dot(n, v) < 0.0) n = -n;
  float key = max(dot(n, normalize(uLight)), 0.0);
  float fill = max(dot(n, normalize(vec3(-uLight.x, 0.35, -uLight.z))), 0.0) * 0.35;
  float rim = pow(1.0 - max(dot(n, v), 0.0), 2.5) * 0.35;
  vec3 base = vec3(0.72, 0.74, 0.78);
  vec3 color = base * (0.28 + 0.72 * key) + base * fill + vec3(0.35, 0.62, 0.72) * rim;
  outColor = vec4(color, 1.0);
}`;

const LINE_VERT = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uMvp;
void main() { gl_Position = uMvp * vec4(aPos, 1.0); }`;

const LINE_FRAG = `#version 300 es
precision mediump float;
uniform vec3 uColor;
out vec4 outColor;
void main() { outColor = vec4(uColor, 1.0); }`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) || 'shader');
  return shader;
}

function program(gl, vert, frag) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vert));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, frag));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'program');
  return p;
}

const norm = v => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

function lookAt(eye, center, up) {
  const z = norm(sub(eye, center)), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]),
    -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]),
    -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1,
  ]);
}

const multiply = (a, b) => {
  const out = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += a[k * 4 + j] * b[i * 4 + k];
    out[i * 4 + j] = sum;
  }
  return out;
};

export function createViewer(canvas) {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error('WebGL2 غير مدعوم على المتصفح ده');
  const points = program(gl, POINT_VERT, POINT_FRAG);
  const mesh = program(gl, MESH_VERT, MESH_FRAG);
  const lines = program(gl, LINE_VERT, LINE_FRAG);
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  const cloud = { vao: null, count: 0, positions: null };
  const surface = { vao: null, indexCount: 0 };
  const marker = { vao: null, buffer: null, count: 0 };

  const state = { target: [0, 0, 0], distance: 4, yaw: 0.6, pitch: 0.25, radius: 1, dirty: true, showMesh: true, showPoints: true, frame: null };
  let drawing = false;

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth * dpr), height = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    state.dirty = true;
  }

  const eye = () => {
    const cp = Math.cos(state.pitch);
    return [
      state.target[0] + state.distance * cp * Math.sin(state.yaw),
      state.target[1] + state.distance * Math.sin(state.pitch),
      state.target[2] + state.distance * cp * Math.cos(state.yaw),
    ];
  };

  function matrices() {
    const view = lookAt(eye(), state.target, [0, 1, 0]);
    const proj = perspective(0.9, canvas.width / Math.max(canvas.height, 1), state.radius * 0.002, state.radius * 40);
    return { view, proj, mvp: multiply(proj, view) };
  }

  function draw() {
    if (!state.dirty || drawing) return;
    drawing = true;
    state.dirty = false;
    resize();
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.043, 0.05, 0.058, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    const { view, proj, mvp } = matrices();
    if (surface.vao && state.showMesh) {
      gl.useProgram(mesh);
      gl.uniformMatrix4fv(gl.getUniformLocation(mesh, 'uMvp'), false, mvp);
      gl.uniformMatrix4fv(gl.getUniformLocation(mesh, 'uModel'), false, identity);
      gl.uniform3fv(gl.getUniformLocation(mesh, 'uEye'), new Float32Array(eye()));
      gl.uniform3fv(gl.getUniformLocation(mesh, 'uLight'), new Float32Array([0.5, 0.8, 0.35]));
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1.0, 1.0);
      gl.bindVertexArray(surface.vao);
      gl.drawElements(gl.TRIANGLES, surface.indexCount, gl.UNSIGNED_INT, 0);
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }
    if (cloud.vao && state.showPoints) {
      gl.useProgram(points);
      gl.uniformMatrix4fv(gl.getUniformLocation(points, 'uMvp'), false, mvp);
      gl.uniformMatrix4fv(gl.getUniformLocation(points, 'uView'), false, view);
      gl.uniform1f(gl.getUniformLocation(points, 'uScale'), canvas.height * 0.006 * (state.radius / Math.max(state.distance, 1e-6)));
      gl.bindVertexArray(cloud.vao);
      gl.drawArrays(gl.POINTS, 0, cloud.count);
    }
    if (marker.count) {
      gl.useProgram(lines);
      gl.uniformMatrix4fv(gl.getUniformLocation(lines, 'uMvp'), false, mvp);
      gl.uniform3fv(gl.getUniformLocation(lines, 'uColor'), new Float32Array([1.0, 0.72, 0.32]));
      gl.bindVertexArray(marker.vao);
      gl.drawArrays(gl.LINES, 0, marker.count);
    }
    gl.bindVertexArray(null);
    drawing = false;
  }

  function loop() { draw(); requestAnimationFrame(loop); }
  requestAnimationFrame(loop);

  function setCloud({ positions, colors }) {
    cloud.positions = positions;
    cloud.count = positions.length / 3;
    if (cloud.vao) gl.deleteVertexArray(cloud.vao);
    cloud.vao = gl.createVertexArray();
    gl.bindVertexArray(cloud.vao);
    const posBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const colorBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(colors), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindVertexArray(null);
    state.dirty = true;
  }

  function setMesh({ positions, normals, indices }) {
    if (surface.vao) gl.deleteVertexArray(surface.vao);
    surface.vao = gl.createVertexArray();
    gl.bindVertexArray(surface.vao);
    const posBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const normalBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    const indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    surface.indexCount = indices.length;
    state.dirty = true;
  }

  function frameAll() {
    if (!cloud.count && !surface.indexCount) return;
    const positions = cloud.positions;
    if (!positions) return;
    let cx = 0, cy = 0, cz = 0;
    const step = Math.max(1, Math.floor(cloud.count / 4000));
    let n = 0;
    for (let i = 0; i < cloud.count; i += step) { cx += positions[i * 3]; cy += positions[i * 3 + 1]; cz += positions[i * 3 + 2]; n++; }
    state.target = [cx / n, cy / n, cz / n];
    let maxDistance = 0;
    for (let i = 0; i < cloud.count; i += step) {
      const d = Math.hypot(positions[i * 3] - state.target[0], positions[i * 3 + 1] - state.target[1], positions[i * 3 + 2] - state.target[2]);
      if (d > maxDistance) maxDistance = d;
    }
    state.radius = maxDistance || 1;
    state.distance = state.radius * 2.4;
    state.dirty = true;
  }

  // Nearest cloud point to a tap, within a few pixels of it.
  function pick(clientX, clientY) {
    if (!cloud.positions) return null;
    const rect = canvas.getBoundingClientRect();
    const x = (clientX - rect.left) / rect.width * canvas.width;
    const y = (clientY - rect.top) / rect.height * canvas.height;
    const { mvp } = matrices();
    let best = null, bestScore = Infinity;
    const positions = cloud.positions, count = cloud.count;
    const step = count > 200000 ? 1 : 1;
    for (let i = 0; i < count; i += step) {
      const px = positions[i * 3], py = positions[i * 3 + 1], pz = positions[i * 3 + 2];
      const w = mvp[3] * px + mvp[7] * py + mvp[11] * pz + mvp[15];
      if (w <= 0) continue;
      const sx = (mvp[0] * px + mvp[4] * py + mvp[8] * pz + mvp[12]) / w;
      const sy = (mvp[1] * px + mvp[5] * py + mvp[9] * pz + mvp[13]) / w;
      const dx = (sx * 0.5 + 0.5) * canvas.width - x;
      const dy = (sy * 0.5 + 0.5) * canvas.height - y;
      const score = dx * dx + dy * dy;
      if (score < bestScore) { bestScore = score; best = [px, py, pz]; }
    }
    const limit = (canvas.width * 0.06) ** 2;
    return bestScore <= limit ? best : null;
  }

  function setMeasure(points) {
    if (!marker.vao) {
      marker.vao = gl.createVertexArray();
      gl.bindVertexArray(marker.vao);
      marker.buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, marker.buffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
    }
    const data = [];
    if (points.length >= 1) data.push(...points[0]);
    if (points.length >= 2) data.push(...points[0], ...points[1]);
    marker.count = data.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, marker.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    state.dirty = true;
  }

  function setDisplay({ showMesh, showPoints }) {
    if (showMesh !== undefined) state.showMesh = showMesh;
    if (showPoints !== undefined) state.showPoints = showPoints;
    state.dirty = true;
  }

  // Orbit / pinch / pan.
  const pointers = new Map();
  let pinchStart = 0, pinchDistance = 0, panStart = null;
  canvas.addEventListener('pointerdown', event => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinchDistance = Math.hypot(a.x - b.x, a.y - b.y);
      pinchStart = state.distance;
      panStart = [(a.x + b.x) / 2, (a.y + b.y) / 2];
    }
    canvas.dataset.dragged = '0';
  });
  canvas.addEventListener('pointermove', event => {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (Math.abs(dx) + Math.abs(dy) > 2) canvas.dataset.dragged = '1';
    if (pointers.size === 1) {
      state.yaw -= dx * 0.006;
      state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.006));
      state.dirty = true;
    } else if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const distance = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchDistance > 0) state.distance = Math.max(state.radius * 0.08, Math.min(state.radius * 12, pinchStart * pinchDistance / Math.max(distance, 1)));
      if (panStart) {
        const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        const scale = state.distance / canvas.clientHeight * 1.2;
        const right = norm(cross([0, 1, 0], norm(sub(eye(), state.target))));
        const up = cross(norm(sub(eye(), state.target)), right);
        state.target = [
          state.target[0] - right[0] * (mx - panStart[0]) * scale + up[0] * (my - panStart[1]) * scale,
          state.target[1] - right[1] * (mx - panStart[0]) * scale + up[1] * (my - panStart[1]) * scale,
          state.target[2] - right[2] * (mx - panStart[0]) * scale + up[2] * (my - panStart[1]) * scale,
        ];
        panStart = [mx, my];
      }
      state.dirty = true;
    }
  });
  const release = event => {
    pointers.delete(event.pointerId);
    if (pointers.size < 2) panStart = null;
  };
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    state.distance = Math.max(state.radius * 0.08, Math.min(state.radius * 12, state.distance * (1 + Math.sign(event.deltaY) * 0.12)));
    state.dirty = true;
  }, { passive: false });

  return { setCloud, setMesh, frameAll, pick, setMeasure, setDisplay, resize, invalidate: () => { state.dirty = true; }, get radius() { return state.radius; } };
}
