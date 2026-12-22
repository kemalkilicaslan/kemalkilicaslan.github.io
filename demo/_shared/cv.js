// OpenCV.js (about 10 MB) is downloaded once, the first time a demo needs it.
// The build reads a global `Module` before it starts, so the ready callback is set there.
let loading = null;

export function loadCV() {
  loading ??= new Promise((resolve, reject) => {
    const mod = (window.Module = {
      onRuntimeInitialized() {
        const cv = mod.Mat ? mod : window.cv;
        if (!cv || !cv.Mat) return reject(new Error("OpenCV.js started without its functions"));
        if (Object.prototype.hasOwnProperty.call(cv, "then")) delete cv.then; // not a promise any more
        window.cv = cv;
        resolve(cv);
      },
    });
    const s = document.createElement("script");
    s.src = new URL("./opencv/opencv.js", import.meta.url).href;
    s.async = true;
    s.onerror = () => {
      loading = null;
      reject(new Error("could not download OpenCV.js"));
    };
    document.head.appendChild(s);
  });
  return loading;
}
