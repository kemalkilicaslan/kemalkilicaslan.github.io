// Safety-Lane-Violation-Detection-System.py in the browser:
//   model.track() -> vehicles of VEHICLE_CLASSES whose centre is inside the ROI are counted (all_objects_in_roi)
//   -> the last TRACK_HISTORY_LENGTH centres are kept per vehicle
//   -> when the step from the previous to the current centre crosses the counting line, the vehicle is a violation
//   -> drawing as in the script: darkened frame, green ROI, red line, blue boxes, red filled boxes after a violation,
//      and the "TRAFFIC FLOW ANALYSIS" dashboard
import { ByteTrack } from "../_shared/vision/track.js";
import { Stage } from "../_shared/vision/stage.js";
import { inPolygon, segmentIntersection, tracePath } from "../_shared/vision/geom.js";
import { loadModel, copyButton, pyPoints, fmtTime } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
const BASE = [1920, 1080];
// config.py of the project; ROI_COORDINATES and LINE_COORDINATES are placed by the user on each video
const CONFIG = {
  classes: [2, 3, 5, 7],
  hist: 30,
  conf: 0.1,
};
const TYPES = { 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck" };

const p = { ...structuredClone(CONFIG), roi: [], line: [] };
let model = null;
const tracker = new ByteTrack();
let state;
function resetCounts() {
  state = { history: new Map(), counts: {}, crossed: new Set(), inRoi: new Set(), events: [], boxes: [], ms: 0 };
}
resetCounts();

const shapes = () => [
  { key: "roi", points: p.roi, closed: true, label: "ROI", color: "#22c55e" },
  { key: "line", points: p.line, closed: false, label: "Line", color: "#ef4444", max: 2, prompts: ["one end of the counting line", "the other end of the counting line"] },
];
const placed = () => p.roi.length >= 3 && p.line.length === 2;
function waitFor() {
  if (p.roi.length < 3) return "Click at least 3 corners of the region of interest (ROI) on the video.";
  if (p.line.length < 2) return "Pick Line in the panel, then click the two ends of the counting line on the video.";
  return null;
}
// the shape a click on the video adds a point to
function editShape(key) {
  stage.setActive(key);
  document.querySelectorAll("[data-shape]").forEach((b) => b.classList.toggle("on", b.dataset.shape === key));
}

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  placeholder: BASE,
  emptyText: "Open a traffic video",
  draw: true,
  waitFor,
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek, restart }) => {
    if (seek) state.history = new Map();
    else {
      if (!restart) {
        // a new video: its region and line are placed on it from the start
        p.roi = [];
        p.line = [];
        stage.setShapes(shapes());
        editShape("roi");
      }
      resetCounts();
    }
    tracker.reset();
    showConfig();
  },
  onShapes: (sh) => {
    p[sh.key] = sh.points;
    // the line is full: back to the region when it still needs corners
    if (sh.key === "line" && sh.points.length === 2 && p.roi.length < 3) editShape("roi");
    showConfig();
  },
  onActive: (key) => editShape(key),
  onFrame: async ({ frame, t, refresh }) => {
    if (!model) return;
    if (!placed()) {
      // the region or the line is not placed yet: the frame alone
      stage.vctx.drawImage(frame, 0, 0);
      return showStats(frame);
    }
    if (!refresh) await step(frame, t);
    render(frame);
  },
});
stage.setShapes(shapes());
editShape("roi");

// counting_line(): the step from the previous centre to the current one crosses the line
function crossing(id, cur) {
  const h = state.history.get(id);
  if (!h || h.length < 2) return null;
  const prev = h[h.length - 2];
  const hit = segmentIntersection([prev, cur], p.line);
  if (!hit) return null;
  const lx = p.line[1][0] - p.line[0][0], ly = p.line[1][1] - p.line[0][1];
  const cross = lx * (cur[1] - prev[1]) - ly * (cur[0] - prev[0]);
  return { direction: cross > 0 ? "right" : "left", point: hit };
}

async function step(frame, t) {
  const res = await model.run(frame, { conf: p.conf });
  const tracks = tracker.update(res.boxes, t);
  const vehicles = new Set(p.classes);
  const boxes = [];
  for (const tr of tracks) {
    if (!vehicles.has(tr.cls)) continue;
    const x1 = Math.trunc(tr.x1), y1 = Math.trunc(tr.y1), x2 = Math.trunc(tr.x2), y2 = Math.trunc(tr.y2);
    const center = [Math.trunc((x1 + x2) / 2), Math.trunc((y1 + y2) / 2)];
    if (!inPolygon(center, p.roi)) continue;
    state.inRoi.add(tr.id);
    const h = state.history.get(tr.id) || [];
    h.push(center);
    while (h.length > p.hist) h.shift();
    state.history.set(tr.id, h);
    const c = crossing(tr.id, center);
    if (c && !state.crossed.has(tr.id)) {
      state.crossed.add(tr.id);
      const name = TYPES[tr.cls];
      state.counts[name] = (state.counts[name] || 0) + 1;
      state.events.unshift({ t, id: tr.id, name, direction: c.direction });
    }
    boxes.push({ x1, y1, x2, y2, id: tr.id, crossed: state.crossed.has(tr.id) });
  }
  state.boxes = boxes;
  state.ms = res.ms;
}

function render(frame) {
  const c = stage.vctx, W = frame.width, H = frame.height, k = W / 1920;
  c.drawImage(frame, 0, 0);
  // cv2.addWeighted(roi_overlay, 0.15, frame, 0.5, 0): the frame at 65 %, the ROI at 50 % plus 15 % green
  c.fillStyle = "rgba(0,0,0,0.35)";
  c.fillRect(0, 0, W, H);
  c.save();
  tracePath(c, p.roi);
  c.clip();
  c.fillStyle = `rgba(0,0,0,${1 - 0.5 / 0.65})`;
  c.fillRect(0, 0, W, H);
  c.globalCompositeOperation = "lighter";
  c.fillStyle = "rgb(0,38,0)";
  c.fillRect(0, 0, W, H);
  c.restore();
  c.strokeStyle = "rgb(0,255,0)";
  c.lineWidth = Math.max(1, k);
  tracePath(c, p.roi);
  c.stroke();
  // counting line, red, 5 px
  c.strokeStyle = "rgb(255,0,0)";
  c.lineWidth = Math.max(2, 5 * k);
  tracePath(c, p.line, false);
  c.stroke();
  for (const b of state.boxes) {
    if (b.crossed) {
      c.fillStyle = "rgba(255,0,0,0.7)";
      c.fillRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    }
    c.strokeStyle = b.crossed ? "rgb(255,0,0)" : "rgb(0,0,255)";
    c.lineWidth = Math.max(2, 5 * k);
    c.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
  }
  if ($("#panel").checked) dashboard(c, k);
  showStats(frame);
}

// dashboard() of the script, scaled to the frame
function dashboard(c, k) {
  const total = state.inRoi.size, crossed = state.crossed.size;
  const px = 35 * k, py = 35 * k, pw = 430 * k, ph = 390 * k;
  const font = (scale, weight = 400, duplex = false) => `${weight} ${Math.round(scale * 30 * k)}px system-ui, sans-serif`;
  const text = (s, x, y, f) => {
    c.font = f;
    c.fillStyle = "#fff";
    c.fillText(s, px + x * k, py + y * k);
  };
  c.fillStyle = "rgba(0,0,0,0.7)";
  c.fillRect(px, py, pw, ph);
  c.strokeStyle = "#fff";
  c.lineWidth = Math.max(1, 2 * k);
  c.strokeRect(px, py, pw, ph);
  text("TRAFFIC FLOW ANALYSIS", 20, 30, font(0.9, 600, true));
  c.fillRect(px + 10 * k, py + 45 * k, pw - 20 * k, Math.max(1, k));
  const ratio = total ? (crossed / total) * 100 : 0;
  text(`Total Vehicles: ${total}`, 30, 70, font(0.6));
  text(`Violations: ${crossed}`, 30, 100, font(0.6));
  if (total > 0) {
    const cx = px + pw - 80 * k, cy = py + 100 * k, r = 35 * k;
    const a = (2 * Math.PI * crossed) / total;
    if (crossed > 0) {
      c.fillStyle = "rgb(255,0,0)";
      c.beginPath();
      c.moveTo(cx, cy);
      c.arc(cx, cy, r, 0, a);
      c.fill();
    }
    if (crossed < total) {
      c.fillStyle = "rgb(50,50,255)";
      c.beginPath();
      c.moveTo(cx, cy);
      c.arc(cx, cy, r, a, 2 * Math.PI);
      c.fill();
    }
    c.strokeStyle = "#fff";
    c.lineWidth = Math.max(1, k);
    c.beginPath();
    c.arc(cx, cy, r, 0, 2 * Math.PI);
    c.stroke();
    c.fillStyle = "rgb(255,0,0)";
    c.fillRect(px + 30 * k, py + 120 * k, 15 * k, 10 * k);
    text("Violations", 50, 130, font(0.4));
    c.fillStyle = "rgb(50,50,255)";
    c.fillRect(px + 30 * k, py + 140 * k, 15 * k, 10 * k);
    text("No Violations", 50, 150, font(0.4));
  }
  text(`Violation Ratio: ${ratio.toFixed(1)}%`, 30, 190, font(0.7, 600));
  c.fillStyle = "#fff";
  c.fillRect(px + 10 * k, py + 210 * k, pw - 20 * k, Math.max(1, k));
  text("Safety Lane Violation Detection", 20, 240, font(0.8, 600));
  let y = 270, sum = 0;
  for (const id of [...p.classes].sort((a, b) => a - b)) {
    const name = TYPES[id], n = state.counts[name] || 0;
    sum += n;
    text(`${name}:`, 30, y, font(0.5));
    text(`${n}`, 430 - 50, y, font(0.6, 600));
    y += 22;
  }
  text("Total Violations:", 30, y + 15, font(0.7, 600));
  text(`${sum}`, 430 - 50, y + 15, font(0.7, 600));
}

function showStats(frame) {
  $("#stats").innerHTML =
    `<dt>Video</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Detection</dt><dd>${state.ms.toFixed(0)} ms per frame, ${model.backendName}</dd>` +
    `<dt>Processing</dt><dd>${stage.rate ? stage.rate.toFixed(1) : "-"} frames/s</dd>`;
  showCounts();
}
function showCounts() {
  const total = state.inRoi.size, crossed = state.crossed.size;
  $("#ratio").innerHTML = `${total ? ((crossed / total) * 100).toFixed(1) : "0.0"} %<small> violation ratio</small>`;
  $("#counts").innerHTML =
    `<tr><th>Vehicles in the ROI</th><td class="n">${total}</td></tr><tr><th>Violations</th><td class="n">${crossed}</td></tr>` +
    p.classes.map((id) => `<tr><td>&nbsp;&nbsp;${TYPES[id]}</td><td class="n">${state.counts[TYPES[id]] || 0}</td></tr>`).join("");
  $("#events").innerHTML = state.events.length
    ? `<tr><th>Time</th><th>Vehicle</th><th>Type</th><th>Towards</th></tr>` +
      state.events.map((e) => `<tr><td>${fmtTime(e.t)}</td><td>#${e.id}</td><td>${e.name}</td><td>${e.direction}</td></tr>`).join("")
    : `<tr><td class="hint">None yet.</td></tr>`;
}

// ---- settings and config.py ------------------------------------------------------------------------------------------
$("#classes").innerHTML = Object.entries(TYPES)
  .map(([id, n]) => `<label class="check"><input type="checkbox" data-cls="${id}" /> ${n} (${id})</label>`)
  .join("");
function showConfig() {
  $("#hist").value = p.hist;
  $("#o-hist").textContent = p.hist;
  $("#conf").value = p.conf;
  $("#o-conf").textContent = p.conf.toFixed(2);
  document.querySelectorAll("[data-cls]").forEach((b) => (b.checked = p.classes.includes(Number(b.dataset.cls))));
  const types = p.classes.map((id) => `${id}: "${TYPES[id]}"`).join(", ");
  $("#config").textContent =
    `# for a ${stage.width} x ${stage.height} video\n` +
    (placed() ? "" : "# ROI_COORDINATES and LINE_COORDINATES: click them on the video\n") +
    `ROI_COORDINATES = ${pyPoints(p.roi)}\n\nLINE_COORDINATES = ${pyPoints(p.line)}\n\n` +
    `VEHICLE_CLASSES = [${p.classes.join(", ")}]\nVEHICLE_TYPES = {${types}}\n\nTRACK_HISTORY_LENGTH = ${p.hist}`;
}
$("#hist").addEventListener("input", (e) => {
  p.hist = Number(e.target.value);
  showConfig();
});
$("#conf").addEventListener("input", (e) => {
  p.conf = Number(e.target.value);
  showConfig();
});
$("#classes").addEventListener("change", () => {
  p.classes = [...document.querySelectorAll("[data-cls]:checked")].map((b) => Number(b.dataset.cls));
  showConfig();
  stage.refresh();
});
$("#panel").addEventListener("change", () => stage.refresh());
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  showConfig();
  stage.refresh();
});
document.querySelectorAll("[data-shape]").forEach((b) => b.addEventListener("click", () => editShape(b.dataset.shape)));
$("#del-point").addEventListener("click", () => stage.deletePoint());
$("#clear-shape").addEventListener("click", () => stage.clearShape());
copyButton($("#copy"), $("#config"));

showConfig();
showCounts();
try {
  model = await loadModel("yolo26n.onnx", { status: $("#status"), bar: $("#bar"), label: "the YOLO26n model" });
  $("#status").textContent = stage.kind && !placed() ? waitFor() : `Ready (${model.backendName}). Open a traffic video, then click the region and the line on it.`;
  window.demoReady = true;
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
