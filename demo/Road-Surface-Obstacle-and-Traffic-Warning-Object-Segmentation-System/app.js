// Road-Surface-Obstacle-and-Traffic-Warning-Object-Segmentation-System.py in the browser, frame by frame:
//   model(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD) at 1280 px -> classes, confidences and masks at the
//   frame's own size (Ultralytics' default retina_masks)
//   -> render_masks(): each mask painted in its class colour, the largest first, then blended with the frame:
//      painted x (1 - MASK_ALPHA) + frame x MASK_ALPHA
//   -> render_contours_and_labels(): the outer outlines of each mask (cv2.findContours) and "class 0.87" at the top
//      left of its largest outline, in black or white text by the brightness of the colour
import { Stage } from "../_shared/vision/stage.js";
import { decodeMasks } from "../_shared/vision/yolo.js";
import { loadModel, copyButton } from "../_shared/vision/ui.js";
import { loadCV } from "../_shared/cv.js";

const $ = (s) => document.querySelector(s);
const NAMES = ["pothole", "traffic-cone", "road-barrier", "patch", "crack"];
const GROUPS = [
  ["Road surface obstacles", [0, 4, 3]],
  ["Traffic warning objects", [1, 2]],
];
// config.py, CLASS_COLORS in BGR
const CONFIG = {
  conf: 0.6, iou: 0.9, alpha: 0.4, thick: 2, lscale: 0.6, lthick: 1, lpad: 4,
  colors: [[50, 50, 240], [220, 230, 20], [235, 235, 235], [170, 235, 35], [10, 35, 10]],
};

const p = structuredClone(CONFIG);
let model = null, cv = null, size = 1280;
let last = { items: [], ms: 0, drawMs: 0 };
// the settings the model's result depends on; the others only change the drawing
const runKey = () => `${p.conf}|${p.iou}|${size}`;
let running = false, again = false;

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  maxWidth: 3840, // frames keep their own size, as in the project
  emptyText: "Open a road video or photo",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: () => (last = { items: [], ms: 0, drawMs: 0 }),
  onFrame: async ({ frame, refresh }) => {
    if (!model || !cv) return stage.vctx.drawImage(frame, 0, 0);
    // a setting changed on a paused frame: draw again, and run the model again only if its result changes
    if (refresh && last.key === runKey()) return render(frame);
    // while the model runs, later changes are gathered into one more run
    if (refresh && running) return void (again = true);
    running = true;
    try {
      do {
        again = false;
        await step(frame);
      } while (again && last.key !== runKey());
    } finally {
      running = false;
    }
    render(frame);
  },
});

async function step(frame) {
  const key = runKey();
  const r = await model.run(frame, { conf: p.conf, iou: p.iou, maxDet: 300 });
  const masks = decodeMasks(r.raw, r.boxes, frame.width, frame.height);
  // detections whose mask is empty are dropped, as Ultralytics does
  last = { key, items: r.boxes.flatMap((b, i) => (masks[i] ? [{ cls: b.cls, score: b.score, mask: masks[i] }] : [])), ms: r.ms, drawMs: 0 };
}

const rgbOf = ([b, g, r]) => [r, g, b];
const css = (bgr) => `rgb(${rgbOf(bgr).join(",")})`;
// get_text_color_for_background()
const textColor = ([b, g, r]) => (0.114 * b + 0.587 * g + 0.299 * r > 160 ? "#000" : "#fff");

function render(frame) {
  const t0 = performance.now();
  const W = frame.width, H = frame.height, c = stage.vctx, items = last.items;
  c.drawImage(frame, 0, 0);
  if (items.length) {
    // largest masks first, so that smaller ones end up on top
    const order = items.map((_, i) => i).sort((a, b) => items[b].mask.area - items[a].mask.area);
    // render_masks(): the colour of the last mask painted on each pixel, then cv2.addWeighted()
    const owner = new Uint8Array(W * H);
    let top = H, bottom = 0;
    for (const i of order) {
      const { x, y, w, h, data } = items[i].mask, v = items[i].cls + 1;
      for (let r = 0; r < h; r++)
        for (let k = 0, o = (y + r) * W + x, s = r * w; k < w; k++) if (data[s + k]) owner[o + k] = v;
      top = Math.min(top, y);
      bottom = Math.max(bottom, y + h);
    }
    const img = stage.fctx.getImageData(0, top, W, bottom - top), d = img.data;
    const a = p.alpha, b = 1 - a, rgb = p.colors.map(rgbOf);
    for (let i = 0, o = top * W; i < d.length; i += 4, o++) {
      const v = owner[o];
      if (!v) continue;
      const col = rgb[v - 1];
      d[i] = Math.round(col[0] * b + d[i] * a);
      d[i + 1] = Math.round(col[1] * b + d[i + 1] * a);
      d[i + 2] = Math.round(col[2] * b + d[i + 2] * a);
    }
    c.putImageData(img, 0, top);
    // render_contours_and_labels()
    for (const i of order) outlineAndLabel(c, items[i]);
  }
  last.drawMs = performance.now() - t0;
  showStats(frame);
}

function outlineAndLabel(c, { cls, score, mask }) {
  const { x, y, w, h, data } = mask;
  // cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE) on the box, with a zero border so that edge pixels count
  const m = cv.Mat.zeros(h + 2, w + 2, cv.CV_8UC1);
  for (let r = 0; r < h; r++) m.data.set(data.subarray(r * w, r * w + w), (r + 1) * (w + 2) + 1);
  const contours = new cv.MatVector(), hierarchy = new cv.Mat();
  cv.findContours(m, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE, new cv.Point(x - 1, y - 1));
  const polys = [];
  let anchor = null, best = -1;
  for (let k = 0; k < contours.size(); k++) {
    const ct = contours.get(k);
    polys.push(ct.data32S.slice());
    const area = cv.contourArea(ct);
    if (area > best) [best, anchor] = [area, cv.boundingRect(ct)];
    ct.delete();
  }
  m.delete();
  contours.delete();
  hierarchy.delete();
  if (!polys.length) return;
  const color = p.colors[cls];
  // cv2.drawContours(..., CONTOUR_THICKNESS, LINE_AA), through the pixel centres
  c.strokeStyle = css(color);
  c.lineWidth = p.thick;
  c.lineJoin = "round";
  c.beginPath();
  for (const pts of polys) {
    for (let k = 0; k < pts.length; k += 2) (k ? c.lineTo : c.moveTo).call(c, pts[k] + 0.5, pts[k + 1] + 0.5);
    c.closePath();
  }
  c.stroke();
  // the label at the top left of the largest outline, on a filled box of the class colour
  const label = `${NAMES[cls]} ${score.toFixed(2)}`;
  const th = Math.round(27 * p.lscale + 0.01); // cv2.getTextSize() height of FONT_HERSHEY_DUPLEX
  c.font = `${[500, 700, 800][p.lthick - 1]} ${Math.round(th * 1.05)}px system-ui, sans-serif`;
  const tw = Math.round(c.measureText(label).width);
  const lx = Math.max(anchor.x, 0), ly = Math.max(anchor.y - 6, th + p.lpad);
  c.fillStyle = css(color);
  c.fillRect(lx - 2, ly - th - p.lpad, tw + p.lpad + 3, th + p.lpad + 3);
  c.fillStyle = textColor(color);
  c.textBaseline = "alphabetic";
  c.fillText(label, lx + 1, ly - 2);
}

function showStats(frame) {
  const items = last.items, W = frame.width, H = frame.height;
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${W} &times; ${H} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Inference</dt><dd>${last.ms.toFixed(0)} ms at ${size} px, ${model.backendName}</dd>` +
    `<dt>Masks and drawing</dt><dd>${last.drawMs.toFixed(0)} ms</dd>` +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>`;
  showClasses(items);
  $("#inst-title").textContent = `Instances (${items.length})`;
  $("#instances").innerHTML = items.length
    ? `<tr><th>Class</th><th>Confidence</th><th>Area</th></tr>` +
      items.map((it) => `<tr data-cls="${it.cls}" data-conf="${it.score.toFixed(4)}" data-area="${it.mask.area}"><td><span class="dot" style="background:${css(p.colors[it.cls])}"></span>${NAMES[it.cls]}</td><td>${it.score.toFixed(2)}</td><td>${((100 * it.mask.area) / (W * H)).toFixed(2)} %</td></tr>`).join("")
    : `<tr><td class="hint">${stage.kind ? "Nothing found in this frame." : "Open a video or photo."}</td></tr>`;
}

// ---- the class table, with a colour picker for each class -------------------------------------------------------------
const hex = (bgr) => "#" + rgbOf(bgr).map((v) => v.toString(16).padStart(2, "0")).join("");
$("#classes").innerHTML = GROUPS.map(([title, ids]) =>
  `<tr class="group"><td colspan="2">${title}</td><td></td></tr>` +
  ids.map((i) => `<tr><td><input type="color" data-color="${i}" aria-label="Colour of ${NAMES[i]}" /></td><td>${NAMES[i]}</td><td class="n" id="n-${i}">0</td></tr>`).join(""),
).join("");
function showClasses(items = last.items) {
  NAMES.forEach((_, i) => ($(`#n-${i}`).textContent = items.filter((it) => it.cls === i).length));
}
document.querySelectorAll("[data-color]").forEach((inp) =>
  inp.addEventListener("input", () => {
    const v = inp.value;
    p.colors[inp.dataset.color] = [5, 3, 1].map((k) => parseInt(v.slice(k, k + 2), 16));
    showConfig();
    stage.refresh();
  }),
);

// ---- settings and config.py ------------------------------------------------------------------------------------------
const SLIDERS = { conf: 2, iou: 2, alpha: 2, thick: 0, lscale: 1, lthick: 0, lpad: 0 };
const py = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v)); // a Python float
function showConfig() {
  for (const [key, d] of Object.entries(SLIDERS)) {
    $(`#${key}`).value = p[key];
    $(`#o-${key}`).textContent = Number(p[key]).toFixed(d);
  }
  document.querySelectorAll("[data-color]").forEach((inp) => (inp.value = hex(p.colors[inp.dataset.color])));
  $("#config").textContent = `# Road Surface Obstacle and Traffic Warning Object Segmentation System — Configuration

# Model and inference constraints
MODEL_PATH           = "road-surface-obstacle-and-traffic-warning-object-segmentation.pt"
CONFIDENCE_THRESHOLD = ${py(p.conf)}
IOU_THRESHOLD        = ${py(p.iou)}
MASK_ALPHA           = ${py(p.alpha)}

# Class metadata (must match the dataset's training-time class indices)
CLASS_NAMES = {
${NAMES.map((n, i) => `    ${i}: "${n}",`).join("\n")}
}

# Colors (BGR) — matched to the dataset's platform visualization
CLASS_COLORS = {
${p.colors.map((c, i) => `    ${i}: ${`(${c.join(", ")}),`.padEnd(18)}# ${NAMES[i]}`).join("\n")}
}

# Visualization parameters
CONTOUR_THICKNESS = ${p.thick}
LABEL_SCALE       = ${py(p.lscale)}
LABEL_THICKNESS   = ${p.lthick}
LABEL_PADDING     = ${p.lpad}

# Video files
INPUT_VIDEO  = "Road-Surface-Obstacle-and-Traffic-Warning-Object.mp4"                # input video file name
OUTPUT_VIDEO = "Road-Surface-Obstacle-and-Traffic-Warning-Object-Segmentation.mp4"   # output video file name`;
}
for (const key of Object.keys(SLIDERS))
  $(`#${key}`).addEventListener("input", (e) => {
    p[key] = Number(e.target.value);
    showConfig();
    stage.refresh();
  });
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  showConfig();
  stage.refresh();
});
document.querySelectorAll("[data-size]").forEach((b) =>
  b.addEventListener("click", async () => {
    if (!model) return;
    document.querySelectorAll("[data-size]").forEach((x) => x.classList.toggle("on", x === b));
    await model.busy;
    size = Number(b.dataset.size);
    model.resize(size);
    stage.refresh();
  }),
);
copyButton($("#copy"), $("#config"));

showConfig();
showClasses([]);
$("#instances").innerHTML = `<tr><td class="hint">Open a video or photo.</td></tr>`;
try {
  const cvReady = loadCV();
  model = await loadModel("road-surface-obstacle-and-traffic-warning-object-segmentation-yolo26n-seg.onnx", { status: $("#status"), bar: $("#bar"), label: "the segmentation model", kind: "segment", size, rect: true, linear: true });
  $("#status").textContent = "Loading OpenCV.js…";
  cv = await cvReady;
  $("#status").textContent = `Ready (${model.backendName}). Open a road video or photo.`;
  window.demoReady = true;
  stage.refresh();
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
