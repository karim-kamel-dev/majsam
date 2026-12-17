// opencv.js arrives as a global script tag and exposes a thenable `cv` object.
// Wait until its runtime is up, then hand the same object to the SfM code.
let ready = null;

export const cvReady = new Promise((resolve, reject) => {
  const started = Date.now();
  const tick = () => {
    const cv = globalThis.cv;
    if (cv && cv.Mat) { ready = cv; return resolve(cv); }
    if (cv && !cv.__roomHooked) {
      cv.__roomHooked = true;
      const previous = cv.onRuntimeInitialized;
      cv.onRuntimeInitialized = () => {
        if (previous) previous();
        if (cv.Mat) { ready = cv; resolve(cv); }
      };
    }
    if (Date.now() - started > 180000) return reject(new Error('OpenCV did not finish loading'));
    setTimeout(tick, 100);
  };
  tick();
});

export const getCv = () => ready;
