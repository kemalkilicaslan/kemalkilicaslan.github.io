// Traffic-Signs-Recognition-Vehicle-Plate-and-Person-Blurring-System.py in the browser, frame by frame:
//   1. the traffic sign model (TRAFFIC_SIGN_CONFIDENCE): a white box and a "name 0.91" label, centred above the box
//   2. people and vehicles (DETECTION_CONFIDENCE): every person is blurred as a whole (PERSON_BLUR_SIGMA)
//   3. the plate model (PLATE_CONFIDENCE) runs on the crop of every car, motorcycle, bus and truck, and each plate it
//      finds is blurred (PLATE_BLUR_SIGMA)
// The sign and plate models are YOLO11n-seg models in place of the project's YOLO11l weights; people and vehicles come from YOLO26n here, in
// place of the project's YOLO11l trained on COCO.
import { Stage } from "../_shared/vision/stage.js";
import { loadModel, label, copyButton } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
const SIGNS = ["30 speed limit", "50 speed limit", "70 speed limit", "90 speed limit", "bumpy road", "bus stop",
  "caution", "dangerous bend to the left", "dangerous bend to the right", "do not litter",
  "domesticated animals can pass", "electronic traffic enforcement", "fountain", "give way", "go from both sides",
  "go to the left", "go to the right", "green light", "it is forbidden to overtake the vehicle ahead",
  "lighted signal device", "loose surface", "low shoulder", "main road-side road intersection",
  "main road-side road intersection-left", "main road-side road intersection-right",
  "mandatory direction forward and to the left", "mandatory direction forward and to the right", "no left turn",
  "no right turn", "no u turn", "one-way left", "one-way right", "parking", "parking is forbidden",
  "pedestrian crossing", "red light", "risk of ice", "school crossing", "slippery road", "speed limit for buses 70",
  "speed limit for cars 82", "speed limit for trucks 70", "stop", "stopping and parking is forbidden",
  "the road with no entrance", "turn right onto the main road", "u turn", "yellow light"];
const PERSON = 0, VEHICLES = [2, 3, 5, 7]; // COCO person, car, motorcycle, bus, truck
const CONFIG = { sconf: 0.8, dconf: 0.55, pconf: 0.55, psig: 30, lsig: 30 };

const p = { ...CONFIG };
let coco = null, signs = null, plates = null;
let last = { signs: [], people: [], vehicles: [], plates: [], ms: {} };
let seen = new Set();
let dirty = false;
const snap = document.createElement("canvas");

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  placeholder: [1920, 1080],
  emptyText: "Open a traffic video or photo",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek }) => {
    if (!seek) seen = new Set();
    last = { signs: [], people: [], vehicles: [], plates: [], ms: {} };
    showKnown();
  },
  onFrame: async ({ frame, refresh }) => {
    if (!signs || !coco) return;
    if (!refresh || dirty) {
      dirty = false;
      await detect(frame);
    }
    render(frame);
  },
});

async function detect(frame) {
  const ms = {};
  const s = await signs.run(frame, { conf: p.sconf });
  ms.signs = s.ms;
  const d = await coco.run(frame, { conf: p.dconf, classes: [PERSON, ...VEHICLES] });
  ms.coco = d.ms;
  const people = d.boxes.filter((b) => b.cls === PERSON);
  const vehicles = d.boxes.filter((b) => b.cls !== PERSON);
  const found = [];
  if (plates && $("#do-plates").checked) {
    ms.plates = 0;
    for (const v of vehicles) {
      // frame[y1:y2, x1:x2] with the box coordinates cut to integers, as in the script
      const x = Math.trunc(v.x1), y = Math.trunc(v.y1), w = Math.trunc(v.x2) - x, h = Math.trunc(v.y2) - y;
      if (w < 8 || h < 8) continue;
      const r = await plates.run(frame, { conf: p.pconf, crop: [x, y, w, h] });
      ms.plates += r.ms;
      found.push(...r.boxes);
    }
  }
  for (const b of s.boxes) seen.add(b.cls);
  last = { signs: s.boxes, people, vehicles, plates: found, ms };
}

// cv2.GaussianBlur on a box: the box is drawn again from a copy of the frame with a blur filter, clipped to the box
function blur(c, b, sigma) {
  const x = Math.trunc(b.x1), y = Math.trunc(b.y1), w = Math.trunc(b.x2) - x, h = Math.trunc(b.y2) - y;
  if (w < 2 || h < 2) return;
  c.save();
  c.beginPath();
  c.rect(x, y, w, h);
  c.clip();
  c.filter = `blur(${sigma}px)`;
  c.drawImage(snap, 0, 0);
  c.restore();
}

function render(frame) {
  const c = stage.vctx, W = frame.width, k = W / 1920;
  c.drawImage(frame, 0, 0);
  // signs first, as in the script, so a blurred person also blurs a sign label drawn over it
  for (const b of last.signs) {
    const text = `${SIGNS[b.cls]} ${b.score.toFixed(2)}`;
    label(c, text, (b.x1 + b.x2) / 2, b.y1 - 10 * k, { bg: "#fff", fg: "#000", size: Math.max(12, 30 * k), pad: Math.max(2, 4 * k), weight: 700 });
    c.strokeStyle = "#fff";
    c.lineWidth = Math.max(2, 5 * k);
    c.strokeRect(Math.trunc(b.x1), Math.trunc(b.y1), Math.trunc(b.x2) - Math.trunc(b.x1), Math.trunc(b.y2) - Math.trunc(b.y1));
  }
  const people = $("#do-people").checked ? last.people : [];
  const plateBoxes = $("#do-plates").checked ? last.plates : [];
  if (people.length || plateBoxes.length) {
    snap.width = W;
    snap.height = frame.height;
    snap.getContext("2d").drawImage(c.canvas, 0, 0);
    for (const b of people) blur(c, b, p.psig * k);
    for (const b of plateBoxes) blur(c, b, p.lsig * k);
  }
  showStats(frame, people.length, plateBoxes.length);
}

function showStats(frame, nPeople, nPlates) {
  const ms = last.ms;
  const plateNote = !$("#do-plates").checked ? "off" : plates ? `${nPlates} blurred${ms.plates != null ? `, ${ms.plates.toFixed(0)} ms` : ""}` : "model loading";
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Signs</dt><dd>${last.signs.length}${ms.signs != null ? `, ${ms.signs.toFixed(0)} ms` : ""}</dd>` +
    `<dt>People</dt><dd>${$("#do-people").checked ? `${nPeople} blurred` : "off"}${ms.coco != null ? `, ${ms.coco.toFixed(0)} ms with vehicles` : ""}</dd>` +
    `<dt>Plates</dt><dd>${plateNote} (${last.vehicles.length} vehicles)</dd>` +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}, ${signs.backendName}</dd>`;
  $("#signs").innerHTML = last.signs.length
    ? `<tr><th>Sign</th><th class="n">Confidence</th></tr>` +
      [...last.signs].sort((a, b) => b.score - a.score).map((b) => `<tr><td>${SIGNS[b.cls]}</td><td class="n">${b.score.toFixed(2)}</td></tr>`).join("")
    : `<tr><td class="hint">No sign above the threshold.</td></tr>`;
  showKnown();
}

function showKnown() {
  $("#known").innerHTML = SIGNS.map((n, i) => `<li${seen.has(i) ? ' class="seen"' : ""}>${n}</li>`).join("");
}

// ---- settings and config.py ------------------------------------------------------------------------------------------
const SLIDERS = { sconf: 2, dconf: 2, pconf: 2, psig: 0, lsig: 0 };
function showConfig() {
  for (const [key, d] of Object.entries(SLIDERS)) {
    $(`#${key}`).value = p[key];
    $(`#o-${key}`).textContent = Number(p[key]).toFixed(d);
  }
  $("#config").textContent =
    `# Model weights file names\nYOLO_MODEL_PATH          = "yolo11l.pt"\nTRAFFIC_SIGNS_MODEL_PATH = "Traffic-Signs-Recognition.pt"\nVEHICLE_PLATE_MODEL_PATH = "Vehicle-Plates-in-Turkey.pt"\n\n` +
    `# Detection confidence thresholds\nTRAFFIC_SIGN_CONFIDENCE = ${p.sconf}\nDETECTION_CONFIDENCE    = ${p.dconf}\nPLATE_CONFIDENCE        = ${p.pconf}\n\n` +
    `PERSON_CLASS = "person"\nVEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]\n\n` +
    `# Gaussian blur settings\nPERSON_BLUR_KERNEL = (99, 99)\nPERSON_BLUR_SIGMA  = ${p.psig}\nPLATE_BLUR_KERNEL  = (255, 255)\nPLATE_BLUR_SIGMA   = ${p.lsig}`;
}
for (const key of Object.keys(SLIDERS))
  $(`#${key}`).addEventListener("input", (e) => {
    p[key] = Number(e.target.value);
    if (key.endsWith("conf")) dirty = true;
    showConfig();
    stage.refresh();
  });
for (const id of ["#do-people", "#do-plates"])
  $(id).addEventListener("change", () => {
    dirty = true;
    stage.refresh();
  });
$("#reset").addEventListener("click", () => {
  Object.assign(p, CONFIG);
  dirty = true;
  showConfig();
  stage.refresh();
});
copyButton($("#copy"), $("#config"));

showConfig();
showKnown();
$("#signs").innerHTML = `<tr><td class="hint">Open a video or photo.</td></tr>`;
const bar = $("#bar"), status = $("#status");
try {
  coco = await loadModel("yolo26n.onnx", { status, bar, label: "YOLO26n for people and vehicles" });
  bar.parentElement.hidden = false;
  bar.style.width = "0";
  signs = await loadModel("traffic-signs-recognition-yolo11n-seg.onnx", { status, bar, label: "the traffic sign model", kind: "segment" });
  status.textContent = `Ready (${signs.backendName}). Open a traffic video or photo. The plate model is still loading.`;
  window.demoReady = true;
  stage.refresh();
  bar.parentElement.hidden = false;
  bar.style.width = "0";
  plates = await loadModel("vehicle-plates-in-detection-yolo11n-seg.onnx", { status: null, bar, label: "the plate model", kind: "segment" });
  status.textContent = `Ready (${signs.backendName}). Open a traffic video or photo.`;
  dirty = true;
  stage.refresh();
} catch (e) {
  status.textContent = `A model could not be loaded: ${e.message}`;
}
