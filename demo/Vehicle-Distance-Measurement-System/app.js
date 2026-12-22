// Vehicle-Distance-Measurement-System.py in the browser:
//   vehicles (COCO car, motorcycle, bus, truck) -> plates blurred inside every vehicle box (optional here)
//   -> the zone (LEFT, MAIN, RIGHT) that contains the box centre -> vehicles above CONFIDENCE_THRESHOLD only
//   -> distance = REAL_VEHICLE_HEIGHTS[class] * FOCAL_LENGTH / box height * (1 + displacement * 0.0001),
//      displacement = pixels between the box centre and the zone's optical centre
//   -> labels below the boxes, green or red, and "WARNING: VEHICLE VERY CLOSE!" when a vehicle is inside its
//      zone's warning distance
import { Stage } from "../_shared/vision/stage.js";
import { inPolygon, scalePoints, tracePath } from "../_shared/vision/geom.js";
import { loadModel, label, copyButton, pyPoints } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
// config.py of the project, for its 2042 x 1148 dashcam video
const BASE = [2042, 1148];
const ZONES = ["LEFT", "MAIN", "RIGHT"];
const CONFIG = {
  zones: {
    LEFT: [[240, 600], [925, 550], [312, 1100], [100, 1100]],
    MAIN: [[925, 550], [1025, 550], [1712, 1100], [312, 1100]],
    RIGHT: [[1025, 550], [1802, 600], [1942, 1100], [1712, 1100]],
  },
  focal: 500,
  centers: { LEFT: [156, 1050], MAIN: [1000, 1020], RIGHT: [1868, 1050] },
  classes: [2, 3, 5, 7],
  heights: { 2: 1.55, 3: 1.2, 5: 3.0, 7: 2.5 },
  conf: 0.7,
  pconf: 0.475,
  maxd: 15,
  warn: { LEFT: 1, MAIN: 2, RIGHT: 1 },
  display: { LEFT: 5, RIGHT: 5 },
  mainw: 5.0,
};
const NAMES = { 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck" };
const RED = "rgb(255,0,0)", GREEN = "rgb(0,255,0)";

const p = structuredClone(CONFIG);
let model = null, plates = null, platesLoading = null;
let last = { boxes: [], plates: [], ms: 0, pms: 0 };

// ---- geometry for a video of another size --------------------------------------------------------------------------
function fitTo(width, height) {
  const sx = width / BASE[0], sy = height / BASE[1];
  for (const z of ZONES) {
    p.zones[z] = scalePoints(CONFIG.zones[z], sx, sy);
    p.centers[z] = scalePoints([CONFIG.centers[z]], sx, sy)[0];
  }
  p.focal = Math.round(CONFIG.focal * sx);
}
let prev = null;
function shapes() {
  prev = JSON.parse(JSON.stringify(p.zones));
  return [
    ...ZONES.map((z) => ({ key: z, points: p.zones[z], closed: true, label: z, color: "#3b82f6" })),
    ...ZONES.map((z) => ({ key: `c-${z}`, points: [p.centers[z]], closed: false, label: "", color: "#111827" })),
  ];
}

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  placeholder: BASE,
  maxWidth: BASE[0], // keep the 2042 px frame of config.py as it is
  emptyText: "Open a dashcam video or photo",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ width, height, seek, restart }) => {
    if (!seek && !restart) {
      fitTo(width, height);
      stage.setShapes(shapes());
    }
    last = { boxes: [], plates: [], ms: 0, pms: 0 };
    showConfig();
  },
  onShapes: (sh) => {
    if (sh.key.startsWith("c-")) {
      p.centers[sh.key.slice(2)] = sh.points[0];
    } else {
      // zones share corners: move the same corner of the other zones too
      const old = prev[sh.key], moved = sh.points.findIndex((pt, i) => pt[0] !== old[i][0] || pt[1] !== old[i][1]);
      if (moved >= 0)
        for (const z of ZONES)
          if (z !== sh.key) p.zones[z].forEach((pt, i) => {
            if (pt[0] === old[moved][0] && pt[1] === old[moved][1]) p.zones[z][i] = [...sh.points[moved]];
          });
      p.zones[sh.key] = sh.points;
      prev = JSON.parse(JSON.stringify(p.zones));
      stage.shapes.forEach((s) => ZONES.includes(s.key) && (s.points = p.zones[s.key]));
      stage.drawOverlay();
    }
    showConfig();
  },
  onFrame: async ({ frame, refresh }) => {
    if (!model) return;
    if (!refresh) await detect(frame);
    render(frame);
  },
});
stage.setShapes(shapes());

async function detect(frame) {
  const res = await model.run(frame, { conf: 0.25, classes: p.classes });
  const found = [];
  let pms = 0;
  if ($("#blur").checked && plates) {
    // blur_vehicle_plates_in_vehicle(): the plate model on every vehicle crop
    for (const b of res.boxes) {
      const x = Math.max(0, Math.floor(b.x1)), y = Math.max(0, Math.floor(b.y1));
      const w = Math.min(frame.width, Math.ceil(b.x2)) - x, h = Math.min(frame.height, Math.ceil(b.y2)) - y;
      if (w < 8 || h < 8) continue;
      const r = await plates.run(frame, { conf: p.pconf, crop: [x, y, w, h] });
      pms += r.ms;
      found.push(...r.boxes);
    }
  }
  last = { boxes: res.boxes, plates: found, ms: res.ms, pms };
}

const zoneOf = (pt) => ZONES.find((z) => inPolygon(pt, p.zones[z])) || null;
function distance(b, zone) {
  const h = b.y2 - b.y1;
  if (!(b.cls in p.heights) || h <= 0) return 0;
  const [ox, oy] = p.centers[zone];
  const disp = Math.hypot((b.x1 + b.x2) / 2 - ox, (b.y1 + b.y2) / 2 - oy);
  return ((p.heights[b.cls] * p.focal) / h) * (1 + disp * 0.0001);
}
const shown = (d, zone) => d <= (p.display[zone] ?? 999);
const color = (d, zone) => ((zone === "MAIN" && d < p.mainw) || d < (p.warn[zone] ?? 2) ? RED : GREEN);

function render(frame) {
  const c = stage.vctx, W = frame.width, H = frame.height, k = W / BASE[0];
  c.drawImage(frame, 0, 0);
  // GaussianBlur((51, 51), 30) on each plate
  for (const pl of last.plates) {
    const x = Math.floor(pl.x1), y = Math.floor(pl.y1), w = Math.ceil(pl.x2) - x, h = Math.ceil(pl.y2) - y;
    if (w < 2 || h < 2) continue;
    c.save();
    c.beginPath();
    c.rect(x, y, w, h);
    c.clip();
    c.filter = `blur(${Math.max(4, 15 * k)}px)`;
    c.drawImage(frame, x - 30, y - 30, w + 60, h + 60, x - 30, y - 30, w + 60, h + 60);
    c.restore();
  }
  if ($("#zones").checked) {
    c.save();
    for (const z of ZONES) {
      tracePath(c, p.zones[z]);
      c.fillStyle = "rgba(40,60,255,0.22)";
      c.fill();
      c.strokeStyle = "rgb(40,60,255)";
      c.lineWidth = Math.max(1.5, 3 * k);
      c.stroke();
      const [ox, oy] = p.centers[z];
      c.fillStyle = "#000";
      c.beginPath();
      c.arc(ox, oy, Math.max(3, 6 * k), 0, Math.PI * 2);
      c.fill();
    }
    c.restore();
  }
  const rows = [];
  let warning = false;
  for (const b of last.boxes) {
    const center = [Math.trunc((b.x1 + b.x2) / 2), Math.trunc((b.y1 + b.y2) / 2)];
    const zone = zoneOf(center);
    if (!zone || b.score <= p.conf) continue;
    const d = distance(b, zone);
    const wd = p.warn[zone] ?? 2;
    if (d < wd) warning = true;
    const visible = shown(d, zone) && d <= p.maxd;
    rows.push({ zone, b, d, warn: d < wd, visible });
    if (!visible) continue;
    if (d < wd) {
      c.fillStyle = "rgba(255,0,0,0.5)";
      c.fillRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
      c.strokeStyle = RED;
      c.lineWidth = Math.max(2, 3 * k);
      c.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    }
    const size = Math.max(12, 34 * k);
    label(c, `${d.toFixed(1)}m`, (b.x1 + b.x2) / 2, Math.min(H - 35 * k - size - 20 * k, b.y2 + 10 * k), {
      anchor: "below", bg: color(d, zone), alpha: 0.8, border: "#fff", size, pad: 10 * k, outline: "#000",
    });
  }
  if (warning)
    label(c, "WARNING: VEHICLE VERY CLOSE!", W / 2, 80 * k, { bg: RED, alpha: 0.7, border: "#fff", size: Math.max(12, 30 * k), pad: 15 * k, outline: "#000", anchor: "top-center" });
  showStats(frame, rows, warning);
}

function showStats(frame, rows, warning) {
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Detection</dt><dd>${last.ms.toFixed(0)} ms, ${model.backendName}</dd>` +
    ($("#blur").checked ? `<dt>Plates</dt><dd>${last.plates.length} blurred, ${last.pms.toFixed(0)} ms</dd>` : "") +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>` +
    `<dt>Warning</dt><dd>${warning ? '<span class="warn">vehicle very close</span>' : "none"}</dd>`;
  rows.sort((a, b) => a.d - b.d);
  $("#vehicles").innerHTML = rows.length
    ? `<tr><th>Zone</th><th>Class</th><th class="n">Conf.</th><th class="n">Distance</th></tr>` +
      rows.map((r) => `<tr><td>${r.zone}</td><td>${NAMES[r.b.cls]}</td><td class="n">${r.b.score.toFixed(2)}</td>` +
        `<td class="n${r.warn ? " warn" : ""}">${r.d.toFixed(1)} m${r.visible ? "" : " (hidden)"}</td></tr>`).join("")
    : `<tr><td class="hint">No vehicle above the confidence threshold in a zone.</td></tr>`;
}

// ---- settings and config.py ------------------------------------------------------------------------------------------
$("#heights").innerHTML = Object.entries(NAMES)
  .map(([id, n]) => `<label>${n}<input type="number" min="0.3" max="6" step="0.05" data-h="${id}" /></label>`)
  .join("");
$("#perzone").innerHTML =
  `<span></span>${ZONES.map((z) => `<span>${z}</span>`).join("")}` +
  `<span>Warning, m</span>${ZONES.map((z) => `<input type="number" min="0" max="50" step="0.5" data-warn="${z}" />`).join("")}` +
  `<span>Hide beyond, m</span>${ZONES.map((z) => `<input type="number" min="0" max="100" step="0.5" data-disp="${z}" placeholder="none" />`).join("")}`;
const SLIDERS = { focal: 0, conf: 3, pconf: 3, maxd: 0, mainw: 1 };
function showConfig() {
  for (const [k, d] of Object.entries(SLIDERS)) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = Number(p[k]).toFixed(d);
  }
  document.querySelectorAll("[data-h]").forEach((el) => (el.value = p.heights[el.dataset.h]));
  document.querySelectorAll("[data-warn]").forEach((el) => (el.value = p.warn[el.dataset.warn]));
  document.querySelectorAll("[data-disp]").forEach((el) => (el.value = p.display[el.dataset.disp] ?? ""));
  const zones = ZONES.map((z) => `    "${z}": ${" ".repeat(5 - z.length)}${pyPoints(p.zones[z])},`).join("\n");
  const centers = ZONES.map((z) => `"${z}": (${p.centers[z].join(", ")})`).join(", ");
  const disp = Object.entries(p.display).map(([z, v]) => `    "${z}": ${v},`).join("\n");
  $("#config").textContent =
    `# for a ${stage.width} x ${stage.height} video\nROI_ZONES = {\n${zones}\n}\n\n` +
    `FOCAL_LENGTH = ${p.focal}\nOPTICAL_CENTERS = {${centers}}\n\n` +
    `TARGET_CLASSES = [${p.classes.join(", ")}]\n\n` +
    `REAL_VEHICLE_HEIGHTS = {${Object.entries(p.heights).map(([k, v]) => `${k}: ${v}`).join(", ")}}\n\n` +
    `CONFIDENCE_THRESHOLD = ${p.conf}\nVEHICLE_PLATE_CONFIDENCE = ${p.pconf}\n\n` +
    `MAX_DISPLAY_DISTANCE = ${p.maxd}\nWARNING_DISTANCES = {${ZONES.map((z) => `"${z}": ${p.warn[z]}`).join(", ")}}\n\n` +
    `DISTANCE_DISPLAY_THRESHOLDS = {\n${disp}\n}\n\nMAIN_ROI_WARNING_THRESHOLD = ${p.mainw}`;
}
for (const k of Object.keys(SLIDERS))
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    showConfig();
    stage.refresh();
  });
$("#heights").addEventListener("change", (e) => {
  const v = Number(e.target.value);
  if (v > 0) p.heights[e.target.dataset.h] = v;
  showConfig();
  stage.refresh();
});
$("#perzone").addEventListener("change", (e) => {
  const el = e.target, v = el.value === "" ? null : Number(el.value);
  if (el.dataset.warn && v != null) p.warn[el.dataset.warn] = v;
  if (el.dataset.disp) {
    if (v == null) delete p.display[el.dataset.disp];
    else p.display[el.dataset.disp] = v;
  }
  showConfig();
  stage.refresh();
});
$("#zones").addEventListener("change", () => stage.refresh());
$("#blur").addEventListener("change", async (e) => {
  if (e.target.checked && !plates) {
    $("#bar").parentElement.hidden = false;
    platesLoading ??= loadModel("vehicle-plate.onnxq", { status: $("#status"), bar: $("#bar"), label: "the plate model", size: 320 });
    try {
      plates = await platesLoading;
      $("#status").textContent = `Plate model ready (${plates.backendName}). Plates are blurred from the next frame.`;
    } catch (err) {
      platesLoading = null;
      e.target.checked = false;
      $("#status").textContent = `The plate model could not be loaded: ${err.message}`;
      return;
    }
  }
  if (!stage.playing && stage.kind) {
    // run the frame on screen again so that its plates are blurred now
    await detect(stage.frame);
    render(stage.frame);
  }
});
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  fitTo(stage.width, stage.height);
  stage.setShapes(shapes());
  showConfig();
  stage.refresh();
});
copyButton($("#copy"), $("#config"));

showConfig();
try {
  model = await loadModel("yolo26n.onnx", { status: $("#status"), bar: $("#bar"), label: "the YOLO26n model" });
  $("#status").textContent = `Ready (${model.backendName}). Open a dashcam video or photo, then fit the zones to the lanes.`;
  window.demoReady = true;
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
