// Monocular depth, one frame at a time, off the main thread.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/ort.wasm.min.mjs';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/';
ort.env.wasm.numThreads = 1;
ort.env.logLevel = 'error';

const MODEL_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_uint8.onnx';
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
let sessionPromise = null;

const session = () => sessionPromise ?? (sessionPromise = ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }));

function fitSize(width, height, target) {
  const scale = target / Math.max(width, height);
  const round = value => Math.max(14, Math.round(value / 14) * 14);
  return { w: round(width * scale), h: round(height * scale) };
}

function preprocess(pixels, width, height, w, h) {
  const out = new Float32Array(3 * w * h), plane = w * h;
  for (let y = 0; y < h; y++) {
    const sy = Math.min(height - 1, Math.max(0, (y + 0.5) * height / h - 0.5));
    const y0 = Math.floor(sy), y1 = Math.min(height - 1, y0 + 1), fy = sy - y0;
    for (let x = 0; x < w; x++) {
      const sx = Math.min(width - 1, Math.max(0, (x + 0.5) * width / w - 0.5));
      const x0 = Math.floor(sx), x1 = Math.min(width - 1, x0 + 1), fx = sx - x0;
      const a = (y0 * width + x0) * 4, b = (y0 * width + x1) * 4, c = (y1 * width + x0) * 4, d = (y1 * width + x1) * 4;
      for (let ch = 0; ch < 3; ch++) {
        const top = pixels[a + ch] * (1 - fx) + pixels[b + ch] * fx;
        const bottom = pixels[c + ch] * (1 - fx) + pixels[d + ch] * fx;
        out[ch * plane + y * w + x] = ((top * (1 - fy) + bottom * fy) / 255 - MEAN[ch]) / STD[ch];
      }
    }
  }
  return out;
}

function resize(data, w, h, width, height) {
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const sy = Math.min(h - 1, Math.max(0, (y + 0.5) * h / height - 0.5));
    const y0 = Math.floor(sy), y1 = Math.min(h - 1, y0 + 1), fy = sy - y0;
    for (let x = 0; x < width; x++) {
      const sx = Math.min(w - 1, Math.max(0, (x + 0.5) * w / width - 0.5));
      const x0 = Math.floor(sx), x1 = Math.min(w - 1, x0 + 1), fx = sx - x0;
      const top = data[y0 * w + x0] * (1 - fx) + data[y0 * w + x1] * fx;
      const bottom = data[y1 * w + x0] * (1 - fx) + data[y1 * w + x1] * fx;
      out[y * width + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      await session();
      self.postMessage({ type: 'ready' });
      return;
    }
    if (data.type === 'depth') {
      const { id, width, height, size, pixels } = data;
      const net = await session();
      const { w, h } = fitSize(width, height, size);
      const input = preprocess(pixels, width, height, w, h);
      const feeds = { pixel_values: new ort.Tensor('float32', input, [1, 3, h, w]) };
      const result = await net.run(feeds);
      const tensor = result.predicted_depth ?? result[Object.keys(result)[0]];
      const depth = resize(tensor.data, tensor.dims[2], tensor.dims[1], width, height);
      self.postMessage({ type: 'depth', id, depth }, [depth.buffer]);
    }
  } catch (error) {
    self.postMessage({ type: 'error', id: data && data.id, error: (error && error.message) || String(error) });
  }
};
