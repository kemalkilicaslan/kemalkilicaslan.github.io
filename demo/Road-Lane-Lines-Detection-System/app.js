// detect_lane_lines() of Road-Lane-Lines-Detection-System.py, with OpenCV.js, on every frame of a video or on a photo:
// grayscale -> Canny -> triangular ROI mask -> bitwise_and -> HoughLinesP -> green lines on the frame.
// Frames keep their own size (as cv2.VideoCapture gives them to the script), so the pixel settings mean the same.
import { Stage } from "../_shared/vision/stage.js";
import { loadCV } from "../_shared/cv.js";
import { copyButton } from "../_shared/vision/ui.js";

// config.py of the project; ROI_VERTICES_RATIO is placed by the user on each video or photo
const CONFIG = { low: 100, high: 200, thr: 50, minlen: 50, gap: 100, thick: 5 };
const $ = (s) => document.querySelector(s);
const p = { ...structuredClone(CONFIG), roi: [] };
const placed = () => p.roi.length >= 3;

let cv = null;
let mats = null;
let segments = [];
let ms = 0;
let viewMode = "lines";

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  maxWidth: 3840,
  placeholder: [1920, 1080],
  emptyText: "Open a road video or photo",
  draw: true,
  waitFor: () => (placed() ? null : "Click at least 3 corners of the road area on the picture. Only edges inside it are searched for lines."),
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek, restart }) => {
    // a new video or photo: its ROI is placed on it from the start
    if (!seek && !restart) p.roi = [];
    showShape();
  },
  // a corner was placed, dragged or removed: back to ratios of the frame, as ROI_VERTICES_RATIO holds them
  onShapes: (shape) => {
    p.roi = shape.points.map(([x, y]) => [ratio(x, stage.width), ratio(y, stage.height)]);
    showConfig();
  },
  onFrame: ({ frame }) => {
    if (!cv) return stage.vctx.drawImage(frame, 0, 0);
    detect(frame);
    render(frame);
  },
});
// the stage keeps a dragged corner inside the frame (0 .. size - 1); the last pixel counts as the edge (1.0)
const ratio = (v, size) => Math.round((v >= size - 1 ? 1 : v / size) * 100) / 100;
const showShape = () => {
  stage.setShapes([{ key: "roi", closed: true, label: "ROI", points: p.roi.map(([rx, ry]) => [Math.trunc(rx * stage.width), Math.trunc(ry * stage.height)]) }]);
  showConfig();
};

// ---- the pipeline ---------------------------------------------------------------------------------------------------
function ensureMats(w, h) {
  if (mats && mats.w === w && mats.h === h) return;
  if (mats) for (const k of ["src", "gray", "edges", "mask", "masked", "lines"]) mats[k].delete();
  mats = { w, h, src: new cv.Mat(h, w, cv.CV_8UC4), gray: new cv.Mat(), edges: new cv.Mat(), mask: new cv.Mat(h, w, cv.CV_8UC1), masked: new cv.Mat(), lines: new cv.Mat() };
}

function detect(frame) {
  const w = frame.width, h = frame.height;
  ensureMats(w, h);
  mats.src.data.set(stage.fctx.getImageData(0, 0, w, h).data);
  const start = performance.now();
  cv.cvtColor(mats.src, mats.gray, cv.COLOR_RGBA2GRAY);
  cv.Canny(mats.gray, mats.edges, p.low, p.high);
  mats.mask.setTo(new cv.Scalar(0));
  if (placed()) {
    // (int(rx * width), int(ry * height)) for each vertex
    const pts = cv.matFromArray(p.roi.length, 1, cv.CV_32SC2, p.roi.flatMap(([rx, ry]) => [Math.trunc(rx * w), Math.trunc(ry * h)]));
    const poly = new cv.MatVector();
    poly.push_back(pts);
    cv.fillPoly(mats.mask, poly, new cv.Scalar(255));
    pts.delete();
    poly.delete();
  }
  cv.bitwise_and(mats.edges, mats.mask, mats.masked);
  cv.HoughLinesP(mats.masked, mats.lines, 1, Math.PI / 180, p.thr, p.minlen, p.gap);
  ms = performance.now() - start;
  const d = mats.lines.data32S;
  segments = [];
  for (let i = 0; i < mats.lines.rows; i++) segments.push([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]);
}

function render(frame) {
  const c = stage.vctx;
  if (viewMode === "lines") c.drawImage(frame, 0, 0);
  else cv.imshow(stage.view, viewMode === "edges" ? mats.edges : mats.masked);
  if (viewMode !== "edges") {
    c.strokeStyle = "rgb(0,255,0)"; // LINE_COLOR (0, 255, 0)
    c.lineWidth = p.thick;
    c.lineCap = "round";
    c.beginPath();
    for (const [x1, y1, x2, y2] of segments) {
      c.moveTo(x1, y1);
      c.lineTo(x2, y2);
    }
    c.stroke();
  }
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Line segments</dt><dd>${segments.length}</dd>` +
    `<dt>Pipeline</dt><dd>${ms.toFixed(0)} ms per frame</dd>` +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>`;
}

// ---- controls -------------------------------------------------------------------------------------------------------
const SLIDERS = ["low", "high", "thr", "minlen", "gap", "thick"];
function showControls() {
  for (const k of SLIDERS) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = p[k];
  }
  showConfig();
}
function showConfig() {
  const num = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v)); // written as Python floats
  const roi = p.roi.length ? `[\n${p.roi.map(([a, b]) => `    [${num(a)}, ${num(b)}],`).join("\n")}\n]` : "[]";
  $("#config").textContent =
    `CANNY_LOW = ${p.low}\nCANNY_HIGH = ${p.high}\n\n${placed() ? "" : "# ROI_VERTICES_RATIO: click at least 3 corners on the picture\n"}ROI_VERTICES_RATIO = ${roi}\n\n` +
    `HOUGH_THRESHOLD = ${p.thr}\nHOUGH_MIN_LINE_LENGTH = ${p.minlen}\nHOUGH_MAX_LINE_GAP = ${p.gap}\n\n` +
    `LINE_COLOR = (0, 255, 0)\nLINE_THICKNESS = ${p.thick}`;
}
for (const k of SLIDERS)
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    $(`#o-${k}`).textContent = p[k];
    showConfig();
    stage.refresh();
  });
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  showControls();
  stage.refresh();
});
$("#del-point").addEventListener("click", () => stage.deletePoint());
$("#clear-roi").addEventListener("click", () => stage.clearShape("roi"));
copyButton($("#copy"), $("#config"));
document.querySelectorAll("[data-view]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x === b));
    viewMode = b.dataset.view;
    stage.refresh();
  }),
);

showControls();
showShape();
stage.setActive("roi");
try {
  cv = await loadCV();
  // a video or photo opened while OpenCV.js was loading is drawn now
  if (stage.kind) stage.refresh();
  $("#status").textContent = !stage.kind
    ? "Ready. Open a road video or photo, then click the corners of the road area on it."
    : placed()
      ? "Ready. Drag the ROI corners or change a setting."
      : stage.waitFor();
  window.demoReady = true;
} catch (err) {
  $("#status").textContent = `OpenCV.js could not be loaded: ${err.message}`;
}
