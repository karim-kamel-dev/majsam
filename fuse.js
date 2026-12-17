// Turns the recovered cameras plus a monocular depth map per frame into one 3D
// model: a coloured point cloud, and a surface extracted from a fused distance
// field. No training loop, no per-scene optimisation.
import { cameraPoint, project } from './geometry.js';

const worldPoint = ({ R, t }, cam) => {
  const v = [cam[0] - t[0], cam[1] - t[1], cam[2] - t[2]];
  return [
    R[0] * v[0] + R[3] * v[1] + R[6] * v[2],
    R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
    R[2] * v[0] + R[5] * v[1] + R[8] * v[2],
  ];
};

const median = values => {
  if (!values.length) return 0;
  const sorted = Float64Array.from(values).sort();
  return sorted[Math.floor(sorted.length / 2)];
};

// Fit inverse depth = a * disparity + b against the sparse points the SfM saw in
// this frame, so every frame's depth lands on the same world scale.
export function alignDepth({ depth, width, height, camera, pose, points }) {
  const samples = [];
  for (const point of points) {
    const q = project(pose, point.xyz, camera);
    if (!q) continue;
    const x = Math.round(q[0]), y = Math.round(q[1]);
    if (x < 2 || y < 2 || x >= width - 2 || y >= height - 2) continue;
    const d = depth[y * width + x];
    const z = cameraPoint(pose, point.xyz)[2];
    if (!(d > 0) || !(z > 1e-6)) continue;
    samples.push([d, 1 / z]);
  }
  if (samples.length < 12) return null;
  const fit = list => {
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const [x, y] of list) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
    const n = list.length, denominator = n * sxx - sx * sx;
    if (Math.abs(denominator) < 1e-9) return null;
    const a = (n * sxy - sx * sy) / denominator;
    return { a, b: (sy - a * sx) / n };
  };
  let model = fit(samples);
  if (!model) return null;
  const residuals = samples.map(([x, y]) => Math.abs(model.a * x + model.b - y));
  const sorted = Float64Array.from(residuals).sort();
  const cutoff = sorted[Math.floor(sorted.length * 0.75)];
  const kept = samples.filter((_, i) => residuals[i] <= cutoff);
  if (kept.length >= 12) model = fit(kept) || model;
  if (!(model.a > 1e-9) || !Number.isFinite(model.b)) return null;
  return model;
}

// One point per voxel cell, colour averaged: dense enough to look like a scan,
// small enough to orbit on a phone.
export function fusePoints({ frames, camera, width, height, stride = 3 }) {
  const raw = [];
  let aligned = 0;
  for (const frame of frames) {
    const model = alignDepth({ depth: frame.depth, width, height, camera, pose: frame.pose, points: frame.points });
    frame.alignment = model;
    if (!model) continue;
    aligned++;
    const { f } = camera;
    for (let y = 1; y < height - 1; y += stride) {
      for (let x = 1; x < width - 1; x += stride) {
        const d = frame.depth[y * width + x];
        if (!(d > 0)) continue;
        const inverse = model.a * d + model.b;
        if (!(inverse > 1e-6)) continue;
        const z = 1 / inverse;
        if (z > 80) continue;
        const cam = [(x - width / 2) / f * z, (y - height / 2) / f * z, z];
        const world = worldPoint(frame.pose, cam);
        const i = (y * width + x) * 4;
        raw.push(world[0], world[1], world[2], frame.pixels[i], frame.pixels[i + 1], frame.pixels[i + 2]);
      }
    }
  }
  if (!raw.length) return { positions: new Float32Array(0), colors: new Float32Array(0), count: 0, aligned, total: frames.length };

  const count = raw.length / 6;
  const extent = [0, 1, 2].map(axis => {
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) values[i] = raw[i * 6 + axis];
    return median(values);
  });
  const spread = [0, 1, 2].map(axis => {
    const distances = new Float32Array(count);
    for (let i = 0; i < count; i++) distances[i] = Math.abs(raw[i * 6 + axis] - extent[axis]);
    return median(distances) * 6;
  });
  const size = Math.max(spread[0], spread[1], spread[2], 1e-6) / 180;
  const cells = new Map();
  for (let i = 0; i < count; i++) {
    const x = raw[i * 6], y = raw[i * 6 + 1], z = raw[i * 6 + 2];
    const key = (Math.round(x / size) + 2048) + (Math.round(y / size) + 2048) * 4096 + (Math.round(z / size) + 2048) * 16777216;
    const cell = cells.get(key);
    if (cell) {
      cell[0] += x; cell[1] += y; cell[2] += z;
      cell[3] += raw[i * 6 + 3]; cell[4] += raw[i * 6 + 4]; cell[5] += raw[i * 6 + 5];
      cell[6]++;
    } else cells.set(key, [x, y, z, raw[i * 6 + 3], raw[i * 6 + 4], raw[i * 6 + 5], 1]);
  }
  const positions = new Float32Array(cells.size * 3), colors = new Float32Array(cells.size * 3);
  let out = 0;
  for (const cell of cells.values()) {
    const n = cell[6];
    positions[out * 3] = cell[0] / n; positions[out * 3 + 1] = cell[1] / n; positions[out * 3 + 2] = cell[2] / n;
    colors[out * 3] = cell[3] / n; colors[out * 3 + 1] = cell[4] / n; colors[out * 3 + 2] = cell[5] / n;
    out++;
  }
  return { positions, colors, count: cells.size, aligned, total: frames.length, voxel: size };
}

function bounds(points) {
  const count = points.length / 3;
  const axes = [0, 1, 2].map(axis => {
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) values[i] = points[i * 3 + axis];
    return values;
  });
  const low = axes.map(values => { const s = Float64Array.from(values).sort(); return s[Math.floor(s.length * 0.02)]; });
  const high = axes.map(values => { const s = Float64Array.from(values).sort(); return s[Math.floor(s.length * 0.98)]; });
  const pad = [0, 1, 2].map(axis => Math.max((high[axis] - low[axis]) * 0.04, 1e-4));
  return { min: low.map((v, i) => v - pad[i]), max: high.map((v, i) => v + pad[i]) };
}

// Voxel-carving style fusion: each voxel gets the average signed distance to the
// observed surfaces, then the zero crossing becomes a surface.
export function buildMesh({ points, frames, camera, width, height, maxRes = 96 }) {
  if (!points.length) return null;
  const box = bounds(points);
  const extent = [0, 1, 2].map(i => box.max[i] - box.min[i]);
  const longest = Math.max(...extent);
  if (!(longest > 1e-6)) return null;
  const voxel = longest / maxRes;
  const nx = Math.max(2, Math.ceil(extent[0] / voxel) + 1);
  const ny = Math.max(2, Math.ceil(extent[1] / voxel) + 1);
  const nz = Math.max(2, Math.ceil(extent[2] / voxel) + 1);
  const total = nx * ny * nz;
  if (total > 4000000) return null;
  const sdf = new Float32Array(total), weight = new Float32Array(total);
  const truncation = voxel * 4;
  const usable = frames.filter(frame => frame.alignment && frame.depth);
  if (!usable.length) return null;
  const { f } = camera;
  for (const frame of usable) {
    const { R, t } = frame.pose;
    for (let k = 0; k < nz; k++) {
      const wz = box.min[2] + k * voxel;
      for (let j = 0; j < ny; j++) {
        const wy = box.min[1] + j * voxel;
        let index = k * nx * ny + j * nx;
        for (let i = 0; i < nx; i++, index++) {
          const wx = box.min[0] + i * voxel;
          const x = wx - t[0], y = wy - t[1], z = wz - t[2];
          const cz = R[6] * x + R[7] * y + R[8] * z;
          if (cz < 0.02) continue;
          const cx = R[0] * x + R[1] * y + R[2] * z;
          const cy = R[3] * x + R[4] * y + R[5] * z;
          const px = Math.round(cx / cz * f + width / 2), py = Math.round(cy / cz * f + height / 2);
          if (px < 1 || py < 1 || px >= width - 1 || py >= height - 1) continue;
          const d = frame.depth[py * width + px];
          if (!(d > 0)) continue;
          const inverse = frame.alignment.a * d + frame.alignment.b;
          if (!(inverse > 1e-6)) continue;
          const observed = 1 / inverse;
          let distance = observed - cz;
          if (distance > truncation) distance = truncation;
          if (distance < -truncation) distance = -truncation;
          sdf[index] += distance; weight[index] += 1;
        }
      }
    }
  }
  for (let i = 0; i < total; i++) sdf[i] = weight[i] ? sdf[i] / weight[i] : -truncation;
  return surfaceNets(sdf, nx, ny, nz, box.min, voxel, truncation);
}

function surfaceNets(sdf, nx, ny, nz, origin, voxel, truncation) {
  const at = (i, j, k) => sdf[k * nx * ny + j * nx + i];
  const cellIndex = new Int32Array(nx * ny * nz).fill(-1);
  const verts = [];
  const corners = new Float32Array(8);
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < nz - 1; k++) {
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        let mask = 0;
        for (let c = 0; c < 8; c++) {
          const value = at(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1));
          corners[c] = value;
          if (value < 0) mask |= 1 << c;
        }
        if (mask === 0 || mask === 255) continue;
        let sx = 0, sy = 0, sz = 0, n = 0;
        for (const [a, b] of edges) {
          if ((corners[a] < 0) === (corners[b] < 0)) continue;
          const t = corners[a] / (corners[a] - corners[b]);
          sx += (a & 1) + t * ((b & 1) - (a & 1));
          sy += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1));
          sz += ((a >> 2) & 1) + t * (((b >> 2) & 1) - ((a >> 2) & 1));
          n++;
        }
        if (!n) continue;
        cellIndex[k * nx * ny + j * nx + i] = verts.length / 3;
        verts.push(
          origin[0] + (i + sx / n) * voxel,
          origin[1] + (j + sy / n) * voxel,
          origin[2] + (k + sz / n) * voxel,
        );
      }
    }
  }
  const indices = [];
  const cell = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx - 1 || j >= ny - 1 || k >= nz - 1) ? -1 : cellIndex[k * nx * ny + j * nx + i];
  for (let k = 1; k < nz - 1; k++) {
    for (let j = 1; j < ny - 1; j++) {
      for (let i = 1; i < nx - 1; i++) {
        const inside = at(i, j, k) < 0;
        if (inside !== (at(i + 1, j, k) < 0)) {
          const a = cell(i, j - 1, k - 1), b = cell(i, j, k - 1), c = cell(i, j, k), d = cell(i, j - 1, k);
          if (a >= 0 && b >= 0 && c >= 0 && d >= 0) inside ? indices.push(a, b, c, a, c, d) : indices.push(a, c, b, a, d, c);
        }
        if (inside !== (at(i, j + 1, k) < 0)) {
          const a = cell(i - 1, j, k - 1), b = cell(i, j, k - 1), c = cell(i, j, k), d = cell(i - 1, j, k);
          if (a >= 0 && b >= 0 && c >= 0 && d >= 0) inside ? indices.push(a, b, c, a, c, d) : indices.push(a, c, b, a, d, c);
        }
        if (inside !== (at(i, j, k + 1) < 0)) {
          const a = cell(i - 1, j - 1, k), b = cell(i, j - 1, k), c = cell(i, j, k), d = cell(i - 1, j, k);
          if (a >= 0 && b >= 0 && c >= 0 && d >= 0) inside ? indices.push(a, b, c, a, c, d) : indices.push(a, c, b, a, d, c);
        }
      }
    }
  }
  const positions = new Float32Array(verts);
  const normals = new Float32Array(verts.length);
  for (let v = 0; v < verts.length / 3; v++) {
    const x = (positions[v * 3] - origin[0]) / voxel, y = (positions[v * 3 + 1] - origin[1]) / voxel, z = (positions[v * 3 + 2] - origin[2]) / voxel;
    const sample = (i, j, k) => at(
      Math.min(nx - 1, Math.max(0, Math.round(i))),
      Math.min(ny - 1, Math.max(0, Math.round(j))),
      Math.min(nz - 1, Math.max(0, Math.round(k))),
    );
    const gx = sample(x + 1, y, z) - sample(x - 1, y, z);
    const gy = sample(x, y + 1, z) - sample(x, y - 1, z);
    const gz = sample(x, y, z + 1) - sample(x, y, z - 1);
    const length = Math.hypot(gx, gy, gz) || 1;
    normals[v * 3] = gx / length; normals[v * 3 + 1] = gy / length; normals[v * 3 + 2] = gz / length;
  }
  // Point every triangle the same way as the surface normal, so lighting is even.
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t], b = indices[t + 1], c = indices[t + 2];
    const ux = positions[b * 3] - positions[a * 3], uy = positions[b * 3 + 1] - positions[a * 3 + 1], uz = positions[b * 3 + 2] - positions[a * 3 + 2];
    const vx = positions[c * 3] - positions[a * 3], vy = positions[c * 3 + 1] - positions[a * 3 + 1], vz = positions[c * 3 + 2] - positions[a * 3 + 2];
    const nx2 = uy * vz - uz * vy, ny2 = uz * vx - ux * vz, nz2 = ux * vy - uy * vx;
    const dot = nx2 * (normals[a * 3] + normals[b * 3] + normals[c * 3]) + ny2 * (normals[a * 3 + 1] + normals[b * 3 + 1] + normals[c * 3 + 1]) + nz2 * (normals[a * 3 + 2] + normals[b * 3 + 2] + normals[c * 3 + 2]);
    if (dot < 0) { indices[t + 1] = c; indices[t + 2] = b; }
  }
  return { positions, normals, indices: new Uint32Array(indices), triangles: indices.length / 3, voxel, truncation };
}

export { worldPoint };
