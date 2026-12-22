// Vehicle-Speed-Estimation-System.py in the browser, step by step:
//   detections of the vehicle classes above CONFIDENCE_THRESHOLD
//   -> only those whose bottom centre is inside the ROI polygon (supervision PolygonZone)
//   -> ByteTrack -> NMS (NMS_THRESHOLD) -> DetectionsSmoother (mean of the last 5 boxes)
//   -> box centres mapped to metres with cv2.getPerspectiveTransform(ROI -> TARGET_WIDTH x TARGET_HEIGHT)
//   -> speed = |y_last - y_first| / (number of points / fps) * 3.6 over the last second of positions
import { COCO, nms } from "../_shared/vision/yolo.js";
import { ByteTrack } from "../_shared/vision/track.js";
import { Stage } from "../_shared/vision/stage.js";
import { inPolygon, perspectiveTransform, applyPerspective, tracePath } from "../_shared/vision/geom.js";
import { loadModel, label, copyButton, pyPoints } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
// config.py of the project; ROI_COORDINATES is placed by the user on each video
const BASE = [1920, 1080];
const CONFIG = { tw: 12, th: 50, classes: [2, 3, 5, 7], conf: 0.5, nms: 0.7 };
const NAMES = { 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck" };
const GREEN = "rgb(0,150,0)"; // sv.Color.from_bgr_tuple((0, 150, 0))

const p = { ...structuredClone(CONFIG), roi: [] };
let model = null;
const tracker = new ByteTrack();
let coords = new Map(); // tracker id -> [{ y, t }] within the last second
let history = new Map(); // tracker id -> last boxes for the smoother, and the trace
let measured = new Map(); // tracker id -> { cls, speeds: [] }
let last = { tracks: [], speeds: new Map(), ms: 0 };

// the ROI is source -> target of the perspective transform, so its corners go in this order
const CORNERS = ["the far left corner of the road section", "the far right corner", "the near right corner", "the near left corner"];
const shapes = () => [{ key: "roi", points: p.roi, closed: true, label: "ROI", max: 4, numbered: true, prompts: CORNERS }];
const placed = () => p.roi.length === 4;

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  placeholder: BASE,
  emptyText: "Open a traffic video",
  draw: true,
  waitFor: () => (placed() ? null : "Click the 4 corners of a stretch of road on the video: far left, far right, near right, near left."),
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek, restart }) => {
    if (!seek && !restart) {
      // a new video: its ROI is placed on it from the start
      p.roi = [];
      stage.setShapes(shapes());
    }
    if (!seek) measured = new Map();
    tracker.reset();
    coords = new Map();
    history = new Map();
    last = { tracks: [], speeds: new Map(), ms: 0 };
    showConfig();
  },
  onShapes: (sh) => {
    p.roi = sh.points;
    coords = new Map();
    showConfig();
  },
  onFrame: async ({ frame, t, refresh, fps, kind }) => {
    if (!model) return;
    if (!placed()) {
      // no ROI yet: the frame alone
      last = { tracks: [], speeds: new Map(), ms: 0 };
      return render(frame);
    }
    if (!refresh) await step(frame, t, fps, kind);
    render(frame);
  },
});
stage.setShapes(shapes());
stage.setActive("roi");

async function step(frame, t, fps, kind) {
  const res = await model.run(frame, { conf: p.conf, classes: p.classes });
  // PolygonZone.trigger: the bottom centre of the box must be inside the ROI
  const inRoi = res.boxes.filter((b) => inPolygon([(b.x1 + b.x2) / 2, b.y2], p.roi));
  let tracks = tracker.update(inRoi, t);
  tracks = nms(tracks, p.nms);
  const H = perspectiveTransform(p.roi, [[0, 0], [p.tw - 1, 0], [p.tw - 1, p.th - 1], [0, p.th - 1]]);
  const span = Math.max(2, Math.round(fps));
  const speeds = new Map();
  for (const tr of tracks) {
    // DetectionsSmoother: mean of the last 5 boxes of the track
    const h = history.get(tr.id) || { boxes: [], trace: [] };
    h.boxes.push([tr.x1, tr.y1, tr.x2, tr.y2]);
    if (h.boxes.length > 5) h.boxes.shift();
    const m = [0, 1, 2, 3].map((i) => h.boxes.reduce((s, b) => s + b[i], 0) / h.boxes.length);
    Object.assign(tr, { x1: m[0], y1: m[1], x2: m[2], y2: m[3] });
    const c = [(tr.x1 + tr.x2) / 2, (tr.y1 + tr.y2) / 2];
    h.trace.push(c);
    if (h.trace.length > 10) h.trace.shift();
    h.seen = t;
    history.set(tr.id, h);
    if (!H) continue;
    const [, my] = applyPerspective(H, c);
    const list = coords.get(tr.id) || [];
    list.push({ y: Math.trunc(my), t });
    while (list.length > span) list.shift();
    coords.set(tr.id, list);
    // len(coordinates) / fps, written with the frame times so that skipped frames do not change the result
    const time = kind === "image" ? 1 : list[list.length - 1].t - list[0].t + 1 / fps;
    const speed = (Math.abs(list[list.length - 1].y - list[0].y) / time) * 3.6;
    speeds.set(tr.id, speed);
    if (list.length >= span / 2) {
      const rec = measured.get(tr.id) || { cls: tr.cls, speeds: [] };
      rec.speeds.push(speed);
      measured.set(tr.id, rec);
    }
  }
  for (const [id, h] of history) if (t - h.seen > 2) history.delete(id);
  for (const id of coords.keys()) if (!history.has(id)) coords.delete(id);
  last = { tracks, speeds, ms: res.ms };
}

function render(frame) {
  const c = stage.vctx, k = frame.width / 1920;
  c.drawImage(frame, 0, 0);
  // TraceAnnotator: the last 10 centre points of each vehicle
  c.strokeStyle = GREEN;
  c.lineWidth = Math.max(1.5, 2 * k);
  c.lineJoin = c.lineCap = "round";
  for (const tr of last.tracks) {
    const h = history.get(tr.id);
    if (!h || h.trace.length < 2) continue;
    tracePath(c, h.trace, false);
    c.stroke();
  }
  // LabelAnnotator at TOP_CENTER: "N km/h"
  for (const tr of last.tracks) {
    const s = last.speeds.get(tr.id);
    label(c, `${Math.trunc(s ?? 0)} km/h`, (tr.x1 + tr.x2) / 2, tr.y1, { size: Math.max(12, 24 * k), pad: Math.max(3, 7 * k) });
  }
  showStats(frame);
}

function showStats(frame) {
  const all = [...measured.values()].filter((r) => r.speeds.length);
  const avg = all.length ? all.reduce((s, r) => s + r.speeds.reduce((a, b) => a + b, 0) / r.speeds.length, 0) / all.length : null;
  $("#stats").innerHTML =
    `<dt>Video</dt><dd>${frame.width} &times; ${frame.height} px, ${stage.kind === "video" ? `${stage.fps.toFixed(0)} fps` : stage.kind || "none"}</dd>` +
    `<dt>Detection</dt><dd>${last.ms.toFixed(0)} ms per frame, ${model.backendName}</dd>` +
    `<dt>Processing</dt><dd>${stage.rate ? stage.rate.toFixed(1) : "-"} frames/s</dd>` +
    `<dt>Vehicles measured</dt><dd>${all.length}${avg != null ? `, mean ${avg.toFixed(0)} km/h` : ""}</dd>`;
  const rows = [...last.tracks].sort((a, b) => (last.speeds.get(b.id) ?? 0) - (last.speeds.get(a.id) ?? 0));
  $("#speeds").innerHTML = rows.length
    ? `<tr><th>ID</th><th>Class</th><th class="n">km/h</th></tr>` +
      rows.map((tr) => `<tr><td>#${tr.id}</td><td>${NAMES[tr.cls] || COCO[tr.cls]}</td><td class="n">${Math.trunc(last.speeds.get(tr.id) ?? 0)}</td></tr>`).join("")
    : `<tr><td class="hint">No vehicle in the ROI in this frame.</td></tr>`;
}

// ---- settings and config.py ------------------------------------------------------------------------------------------
$("#classes").innerHTML = Object.entries(NAMES)
  .map(([id, n]) => `<label class="check"><input type="checkbox" data-cls="${id}" /> ${n} (${id})</label>`)
  .join("");
function showConfig() {
  for (const k of ["conf", "nms"]) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = p[k].toFixed(2);
  }
  $("#tw").value = p.tw;
  $("#th").value = p.th;
  document.querySelectorAll("[data-cls]").forEach((b) => (b.checked = p.classes.includes(Number(b.dataset.cls))));
  $("#config").textContent =
    `# for a ${stage.width} x ${stage.height} video\n` +
    (placed() ? "" : "# ROI_COORDINATES: click its 4 corners on the video\n") +
    `ROI_COORDINATES = ${pyPoints(p.roi)}\n\nTARGET_WIDTH = ${p.tw}\nTARGET_HEIGHT = ${p.th}\n\n` +
    `TARGET_CLASSES = [${p.classes.join(", ")}]\n\nCONFIDENCE_THRESHOLD = ${p.conf}\nNMS_THRESHOLD = ${p.nms}`;
}
for (const k of ["conf", "nms"])
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    showConfig();
  });
for (const k of ["tw", "th"])
  $(`#${k}`).addEventListener("change", (e) => {
    const v = Number(e.target.value);
    if (v > 0) p[k] = v;
    coords = new Map();
    showConfig();
    stage.refresh();
  });
$("#classes").addEventListener("change", () => {
  p.classes = [...document.querySelectorAll("[data-cls]:checked")].map((b) => Number(b.dataset.cls));
  showConfig();
});
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  coords = new Map();
  showConfig();
  stage.refresh();
});
$("#del-point").addEventListener("click", () => stage.deletePoint());
$("#clear-roi").addEventListener("click", () => stage.clearShape("roi"));
copyButton($("#copy"), $("#config"));

showConfig();
try {
  model = await loadModel("yolo26n.onnx", { status: $("#status"), bar: $("#bar"), label: "the YOLO26n model" });
  $("#status").textContent = stage.kind && !placed() ? stage.waitFor() : `Ready (${model.backendName}). Open a traffic video, then click the 4 corners of a stretch of road on it.`;
  window.demoReady = true;
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
