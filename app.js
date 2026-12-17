import { extractFrames } from './frames.js';
import { reconstruct } from './sfm.js';
import { fusePoints, buildMesh } from './fuse.js';
import { createViewer } from './viewer.js';
import { cvReady } from './cv.js';

const $ = id => document.getElementById(id);
const quality = {
  fast: { frames: 12, maxSize: 560, depth: 322, note: '١٢ إطار · أسرع حاجة تنفع' },
  balanced: { frames: 16, maxSize: 640, depth: 350, note: '١٦ إطار · أسرع حاجة تنفع' },
  fine: { frames: 24, maxSize: 720, depth: 392, note: '٢٤ إطار · أبطأ وأدق' },
};

const params = new URLSearchParams(location.search);
if (params.get('frames')) {
  quality.balanced = { ...quality.balanced, frames: Number(params.get('frames')), maxSize: Number(params.get('size') || 640), depth: Number(params.get('depth') || 350), note: 'وضع تجربة' };
}
let file = null, settings = quality.balanced, fov = 70;
let aborter = null, viewer = null, engineReady = false;
let result = null;          // { cloud, mesh, scene, camera, frames }
let scale = 1;              // world units -> metres
let picks = [];

const arabic = value => value.toLocaleString('ar-EG');
const log = text => {
  const line = document.createElement('div');
  line.textContent = text;
  $('log').appendChild(line);
  $('log').scrollTop = $('log').scrollHeight;
};
const setStage = index => {
  document.querySelectorAll('#stages div').forEach((item, i) => {
    item.dataset.state = i < index ? 'done' : i === index ? 'active' : '';
  });
  $('bar').style.width = `${(index / 4) * 100}%`;
};
const progress = (text, fraction = 0, stage = 0) => {
  $('status').textContent = text;
  $('bar').style.width = `${Math.min(100, ((stage + fraction) / 4) * 100)}%`;
};
const fail = message => {
  $('status').textContent = message;
  $('status').classList.add('error');
  log(message);
};

// ---------- picking a video ----------
$('video').onchange = event => {
  const chosen = event.target.files && event.target.files[0];
  file = chosen || null;
  $('drop').classList.toggle('has', !!file);
  $('preview').hidden = !file;
  $('preview').removeAttribute('src');
  if (file) {
    $('preview').src = URL.createObjectURL(file);
    $('drop-title').textContent = file.name;
    $('drop-note').textContent = `${(file.size / 1048576).toFixed(1)} ميجا · دوس تغيّره`;
  } else {
    $('drop-title').textContent = 'اختار فيديو من التليفون';
    $('drop-note').textContent = '٥ لـ ٣٠ ثانية · بتمشي ببطء حوالين المكان';
  }
  refreshStart();
};

function refreshStart() {
  $('start').disabled = !file || !engineReady;
}

$('quality').onclick = event => {
  const button = event.target.closest('button');
  if (!button) return;
  [...$('quality').children].forEach(item => item.classList.toggle('on', item === button));
  settings = quality[button.dataset.value];
  $('quality-note').textContent = settings.note;
};
$('fov').onclick = event => {
  const button = event.target.closest('button');
  if (!button) return;
  [...$('fov').children].forEach(item => item.classList.toggle('on', item === button));
  fov = Number(button.dataset.value);
};

// ---------- the pipeline ----------
function depthWorker() {
  const worker = new Worker(new URL('./depth-worker.js', import.meta.url), { type: 'module' });
  const pending = new Map();
  let nextId = 1;
  worker.onmessage = ({ data }) => {
    if (data.type === 'ready') { pending.get('ready')?.resolve(); pending.delete('ready'); return; }
    const entry = pending.get(data.id ?? 'ready');
    if (!entry) return;
    pending.delete(data.id ?? 'ready');
    if (data.type === 'error') entry.reject(new Error(data.error));
    else entry.resolve(data.depth);
  };
  worker.onerror = event => {
    for (const entry of pending.values()) entry.reject(new Error(event.message || 'تعذّر تشغيل موديل العمق'));
    pending.clear();
  };
  return {
    ready() {
      return new Promise((resolve, reject) => { pending.set('ready', { resolve, reject }); worker.postMessage({ type: 'load' }); });
    },
    depth(pixels, width, height, size) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        worker.postMessage({ type: 'depth', id, width, height, size, pixels }, [pixels.buffer]);
      });
    },
    close: () => worker.terminate(),
  };
}

async function run() {
  if (!file || aborter) return;
  aborter = new AbortController();
  const { signal } = aborter;
  const started = performance.now();
  let worker = null;
  $('pick').hidden = true;
  $('result').hidden = true;
  $('run').hidden = false;
  $('status').classList.remove('error');
  $('log').textContent = '';
  $('cancel').disabled = false;
  $('elapsed').textContent = '';
  setStage(0);
  const timer = setInterval(() => {
    $('elapsed').textContent = `${Math.round((performance.now() - started) / 1000)} ثانية · سيب الشاشة مفتوحة`;
  }, 1000);
  let wakeLock = null;
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch { /* optional */ }

  try {
    const frames = await extractFrames(file, {
      count: settings.frames, maxSize: settings.maxSize, selectSharp: true, signal,
      progress: (text, fraction) => progress(text, fraction, 0),
    });
    signal.throwIfAborted();
    const { width, height } = frames[0].image;
    const camera = { width, height, f: width / (2 * Math.tan(fov * Math.PI / 360)) };
    log(`اختارنا ${frames.length} إطار بمقاس ${width}×${height}`);

    setStage(1);
    progress('بندوّر على مكان الكاميرا في كل إطار…', 0, 1);
    const scene = await reconstruct(frames.map(frame => frame.image), camera, text => {
      $('status').textContent = text;
      if (!/^(Features|Camera|Testing|Lens|Refining|Final|Estimating)/.test(text)) return;
    });
    signal.throwIfAborted();
    log(`كاميرات: ${scene.report.registered}/${scene.report.total} · عدسة ${scene.report.fov.toFixed(0)}° · خطأ ${scene.report.medianError.toFixed(2)} بكسل`);

    setStage(2);
    worker = depthWorker();
    await worker.ready();
    const registered = scene.frames.map(frame => ({
      index: frame.index,
      pose: frame.pose,
      points: scene.points,
      pixels: new Uint8ClampedArray(frames[frame.index].image.data),
      depth: null,
    }));
    for (let i = 0; i < registered.length; i++) {
      signal.throwIfAborted();
      progress(`بنقرا العمق ${i + 1}/${registered.length}`, i / registered.length, 2);
      registered[i].depth = await worker.depth(registered[i].pixels, width, height, settings.depth);
    }
    signal.throwIfAborted();

    setStage(3);
    progress('بندمج الإطارات في مجسّم واحد…', 0.2, 3);
    await new Promise(resolve => setTimeout(resolve, 30));
    const cloud = fusePoints({ frames: registered, camera, width, height, stride: 3 });
    if (!cloud.count) throw new Error('مفيش نقاط اتجمّعت — جرّب فيديو فيه تفاصيل أكتر وحركة أبطأ');
    log(`نقاط: ${arabic(cloud.count)} · اتظبط العمق في ${cloud.aligned}/${cloud.total} إطار`);

    progress('بنطلّع السطح…', 0.7, 3);
    await new Promise(resolve => setTimeout(resolve, 30));
    const mesh = buildMesh({ points: cloud.positions, frames: registered, camera, width, height, maxRes: 96 });
    log(mesh ? `سطح: ${arabic(mesh.triangles)} مثلث` : 'السطح مش طالع نضيف، النقاط لوحدها');

    result = { cloud, mesh, scene, camera, frames: registered };
    showResult();
  } catch (error) {
    if (error?.name === 'AbortError') { log('اتلغى.'); $('pick').hidden = false; $('run').hidden = true; }
    else fail(error?.message || String(error));
  } finally {
    clearInterval(timer);
    worker?.close();
    try { await wakeLock?.release(); } catch { /* optional */ }
    aborter = null;
  }
}

function showResult() {
  $('run').hidden = true;
  $('result').hidden = false;
  viewer ??= createViewer($('scene'));
  viewer.resize();
  viewer.setCloud(result.cloud);
  if (result.mesh) viewer.setMesh(result.mesh); else $('mode-surface').classList.add('on');
  viewer.frameAll();
  const { report } = result.scene;
  $('stats').textContent = `${arabic(result.cloud.count)} نقطة · ${result.mesh ? arabic(result.mesh.triangles) + ' مثلث · ' : ''}${report.registered}/${report.total} كاميرا`;
  $('exports').hidden = false;
  $('scale-row').hidden = true;
  $('measure-readout').hidden = true;
  picks = [];
  viewer.setMeasure([]);
  prepareExports();
}

// ---------- measuring ----------
let measuring = false;
$('measure').onclick = () => {
  measuring = !measuring;
  $('measure').classList.toggle('on', measuring);
  if (!measuring) { picks = []; viewer.setMeasure([]); $('measure-readout').hidden = true; $('scale-row').hidden = true; }
  else $('measure-readout').hidden = false, $('measure-readout').textContent = 'دوس على نقطة أولى في المجسّم';
};
$('scene').addEventListener('click', event => {
  if (!measuring || !viewer) return;
  if ($('scene').dataset.dragged === '1') return;
  const point = viewer.pick(event.clientX, event.clientY);
  if (!point) return;
  if (picks.length >= 2) picks = [];
  picks.push(point);
  viewer.setMeasure(picks);
  if (picks.length === 1) $('measure-readout').textContent = 'دوس على النقطة التانية';
  if (picks.length === 2) {
    const distance = Math.hypot(...[0, 1, 2].map(i => picks[1][i] - picks[0][i]));
    $('measure-readout').textContent = `المسافة: ${(distance * scale).toFixed(2)} م`;
    $('scale-row').hidden = false;
    $('scale-input').value = '';
  }
});
$('scale-apply').onclick = () => {
  const centimetres = Number($('scale-input').value);
  if (!(centimetres > 0) || picks.length < 2) return;
  const distance = Math.hypot(...[0, 1, 2].map(i => picks[1][i] - picks[0][i]));
  scale = centimetres / 100 / distance;
  $('measure-readout').textContent = `المسافة: ${(distance * scale).toFixed(2)} م · المقاس اتظبط`;
  prepareExports();
};

$('mode-surface').onclick = () => {
  $('mode-surface').classList.add('on');
  $('mode-points').classList.remove('on');
  viewer.setDisplay({ showMesh: true, showPoints: true });
};
$('mode-points').onclick = () => {
  $('mode-points').classList.add('on');
  $('mode-surface').classList.remove('on');
  viewer.setDisplay({ showMesh: false, showPoints: true });
};
$('reset').onclick = () => viewer?.frameAll();
$('again').onclick = () => {
  $('result').hidden = true;
  $('pick').hidden = false;
  $('video').value = '';
  file = null;
  refreshStart();
  $('drop-title').textContent = 'اختار فيديو من التليفون';
  $('drop-note').textContent = '٥ لـ ٣٠ ثانية · بتمشي ببطء حوالين المكان';
  $('drop').classList.remove('has');
  $('preview').hidden = true;
};
$('cancel').onclick = () => { $('cancel').disabled = true; aborter?.abort(); };
$('start').onclick = run;

cvReady.then(() => {
  engineReady = true;
  $('engine').classList.remove('loading');
  $('engine').textContent = 'المحرّك جاهز';
  setTimeout(() => { $('engine').hidden = true; }, 1500);
  refreshStart();
}).catch(() => {
  $('engine').classList.remove('loading');
  $('engine').textContent = 'محرّك الرؤية مش راضي يحمّل — افتح الصفحة تاني أو جرّب شبكة تانية';
  $('engine').classList.add('error');
});

// ---------- export ----------
function plyBlob({ positions, colors }) {
  const count = positions.length / 3;
  const header = `ply\nformat binary_little_endian 1.0\nelement vertex ${count}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`;
  const body = new Uint8Array(count * 15);
  const view = new DataView(body.buffer);
  for (let i = 0; i < count; i++) {
    view.setFloat32(i * 15, positions[i * 3] * scale, true);
    view.setFloat32(i * 15 + 4, positions[i * 3 + 1] * scale, true);
    view.setFloat32(i * 15 + 8, positions[i * 3 + 2] * scale, true);
    body[i * 15 + 12] = colors[i * 3];
    body[i * 15 + 13] = colors[i * 3 + 1];
    body[i * 15 + 14] = colors[i * 3 + 2];
  }
  return new Blob([header, body], { type: 'application/octet-stream' });
}

function stlBlob({ positions, indices }) {
  const triangles = indices.length / 3;
  const buffer = new ArrayBuffer(84 + triangles * 50);
  const view = new DataView(buffer);
  view.setUint32(80, triangles, true);
  let offset = 84;
  for (let t = 0; t < triangles; t++) {
    const a = indices[t * 3], b = indices[t * 3 + 1], c = indices[t * 3 + 2];
    const p = i => [positions[i * 3] * scale, positions[i * 3 + 1] * scale, positions[i * 3 + 2] * scale];
    const [ax, ay, az] = p(a), [bx, by, bz] = p(b), [cx, cy, cz] = p(c);
    const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const length = Math.hypot(nx, ny, nz) || 1;
    nx /= length; ny /= length; nz /= length;
    for (const value of [nx, ny, nz, ax, ay, az, bx, by, bz, cx, cy, cz]) {
      view.setFloat32(offset, value, true);
      offset += 4;
    }
    view.setUint16(offset, 0, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'model/stl' });
}

function glbBlob({ positions, normals, indices }) {
  const count = positions.length / 3;
  const scaled = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i++) scaled[i] = positions[i] * scale;
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < count; i++) for (let axis = 0; axis < 3; axis++) {
    const value = scaled[i * 3 + axis];
    if (value < min[axis]) min[axis] = value;
    if (value > max[axis]) max[axis] = value;
  }
  const positionBytes = scaled.byteLength, normalBytes = normals.byteLength, indexBytes = indices.byteLength;
  const total = positionBytes + normalBytes + indexBytes;
  const json = {
    asset: { version: '2.0', generator: 'majsam' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: 'majsam' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, mode: 4 }] }],
    accessors: [
      { bufferView: 0, componentType: 5126, count, type: 'VEC3', min, max },
      { bufferView: 1, componentType: 5126, count, type: 'VEC3' },
      { bufferView: 2, componentType: 5125, count: indices.length, type: 'SCALAR' },
    ],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positionBytes, target: 34962 },
      { buffer: 0, byteOffset: positionBytes, byteLength: normalBytes, target: 34962 },
      { buffer: 0, byteOffset: positionBytes + normalBytes, byteLength: indexBytes, target: 34963 },
    ],
    buffers: [{ byteLength: total }],
  };
  let jsonText = JSON.stringify(json);
  while (jsonText.length % 4 !== 0) jsonText += ' ';
  const jsonBytes = new TextEncoder().encode(jsonText);
  const binPadding = (4 - (total % 4)) % 4;
  const length = 12 + 8 + jsonBytes.byteLength + 8 + total + binPadding;
  const out = new Uint8Array(length);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, length, true);
  view.setUint32(12, jsonBytes.byteLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  out.set(jsonBytes, 20);
  let offset = 20 + jsonBytes.byteLength;
  view.setUint32(offset, total + binPadding, true);
  view.setUint32(offset + 4, 0x004e4942, true);
  offset += 8;
  out.set(new Uint8Array(scaled.buffer), offset);
  out.set(new Uint8Array(normals.buffer), offset + positionBytes);
  out.set(new Uint8Array(indices.buffer), offset + positionBytes + normalBytes);
  return new Blob([out], { type: 'model/gltf-binary' });
}

function prepareExports() {
  if (!result) return;
  const suffix = scale === 1 ? '' : '-metres';
  if (result.mesh) {
    $('dl-glb').href = URL.createObjectURL(glbBlob(result.mesh));
    $('dl-glb').download = `majsam${suffix}.glb`;
    $('dl-stl').href = URL.createObjectURL(stlBlob(result.mesh));
    $('dl-stl').download = `majsam${suffix}.stl`;
  } else {
    $('dl-glb').hidden = true;
    $('dl-stl').hidden = true;
  }
  $('dl-ply').href = URL.createObjectURL(plyBlob(result.cloud));
  $('dl-ply').download = `majsam${suffix}.ply`;
}

window.addEventListener('resize', () => viewer?.resize());
window.addEventListener('beforeunload', event => { if (aborter) { event.preventDefault(); event.returnValue = ''; } });
$('quality-note').textContent = settings.note;
