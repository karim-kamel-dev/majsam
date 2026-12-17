# Real footage, 18 Dec 2026 — what was measured

Clip: Pexels #7578547, 21.2 s interior walkthrough, free licence (the same clip splat-local's README uses).
12 frames at 640x360, camera f = 457 px.

Camera poses: SIFT + essential-matrix bootstrap + PnP + triangulation, 12/12 frames registered, 486 sparse points.

Depth: Depth Anything V2 Small (onnx-community, uint8 ONNX), 350 px input per frame.

Fusion: `src/fuse.js` — per-frame affine fit of inverse depth to the SfM points, back-projection,
voxel dedupe, TSDF, surface nets.

Result: 103,736 points, 12/12 frames aligned, surface extraction gave 1,457 vertices / 2,878 triangles.
Extent 12.7 x 6.0 x 35.2 in arbitrary units (the depth axis stretched).

`real-footage-cloud.png` is the point cloud rendered from those numbers. It is a coloured smear with
no walls: the reconstruction is not usable.

## Diagnosis

The per-frame alignment fits one global scale and offset from ~40 sparse points per frame. Monocular
depth does not fail globally, it fails regionally — one wall at the wrong distance, one table smeared
into the floor. A single scale and offset per frame cannot correct that, so each frame lands at a
different wrong shape and the fusion averages them into mush.

Earlier synthetic check (ground-truth poses, known room 4.4 x 2.7 x 5.6): 60,628 points, 22,992
triangles, reconstructed 4.86 x 3.10 x 1.77 — width and height within ~12%, depth axis at a third.
That is the same failure seen from the other side.

## If this is picked up again

1. Stereo between the frames we already have: we have the poses, so dense-match each frame against two
   or three neighbours and use the model depth only as a prior for the search range. Measured depth
   instead of guessed depth.
2. A metric depth model (Depth Pro and similar) instead of a relative one — much heavier download and compute.
3. Otherwise: video-to-3D does not belong on a phone without a real GPU.

## What is reusable

`src/sfm.js`, `src/geometry.js`, `src/refine.js` (splat-local, MIT) — the camera solver works.
`src/viewer.js` — WebGL2 points/surface viewer with orbit, pinch, pan and picking.
`src/app.js` — measurement with real-scale setting, and GLB / STL / PLY export.
