# مجسّم — video to a 3D model on the phone

Take a short walkthrough video, get a 3D model of the place you can orbit, measure and export.

## Why this shape

The full 3D-Gaussian-splat pipeline (splat-local's browser path) does not fit Karim's phone: its own published numbers on an M-series Mac are 19 s for 24 frames at 768 px and 2,000 training steps, and the author calls the result "recognizable but visibly blurry/streaky". An Arm Mali-G57 MC2 is 30-60x slower than that Mac, and Brush's WASM trainer also needs WebGPU subgroups. PURE is CUDA-only with ~1B-parameter feed-forward models. So the trainer is out; the pose solver plus depth is in.

## Pipeline

1. `src/frames.js`, `src/quality.js` — decode the video, survey it, keep the sharpest frames spread along the camera's movement.
2. `src/sfm.js`, `src/geometry.js`, `src/refine.js` — OpenCV.js AKAZE features, incremental SfM, robust bundle adjustment. Unmodified from splat-local except the OpenCV import.
3. `src/depth-worker.js` — Depth Anything V2 Small (uint8 ONNX, 27 MB) through onnxruntime-web in a worker, one frame at a time.
4. `src/fuse.js` — per-frame affine alignment of the monocular depth to the SfM points, back-projection, voxel dedupe, then a truncated signed distance field and a surface-nets mesh.
5. `src/viewer.js` — WebGL2 points/surface viewer with orbit, pinch and pan; picking for measurements.

## Limits

- 5-30 second clips, slow sideways or arcing movement, textured scene, no moving subjects.
- Reconstruction is scale-free until the user measures one real distance; exports are then in metres.
- Monocular depth is a guess: walls smear, thin objects vanish, and the mesh is coarse (96 cells on the longest axis).
- First open downloads ~40 MB (OpenCV 11 MB, onnxruntime 12 MB, depth model 27 MB) from public CDNs, then it is cached. A shipped app would bundle them.

## What was tried on real footage (18 Dec 2026)

A 21-second interior walkthrough, 12 frames, real camera poses from SfM, depth from Depth Anything V2
Small, fused as described above. The camera solver worked (12/12 frames, 486 points). The fused result
was a coloured smear with no walls — 103,736 points, a surface of only 2,878 triangles, and a depth axis
stretched to 5.9x the width. **The tool does not produce a usable model on real footage.** The cause and
the three things worth trying next are written up in `experiments/real-footage.md`.

## Credits

- SfM, geometry, refinement, frame selection: splat-local (MIT), github.com/michael-L-i/splat-local.
- Depth: Depth Anything V2 Small, onnx-community/depth-anything-v2-small.
- OpenCV.js (@techstark/opencv-js), onnxruntime-web, ml-matrix (vendored bundle).
