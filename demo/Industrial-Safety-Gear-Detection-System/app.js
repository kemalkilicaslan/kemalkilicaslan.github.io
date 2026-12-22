// Industrial-Safety-Gear-Detection-System.py in the browser, frame by frame:
//   model(frame, conf=CONF_THRESH) at 1280 px -> people and gear (helmet, safety-vest, gloves, face-mask)
//   -> assign_equipment_to_persons(): each piece of gear goes to the person whose box (5 % margin) holds its centre
//      (IoU + 1), else to the person it overlaps most; kept when the score reaches IOU_THRESH
//   -> update_tracker(): greedy centroid matching, cost = distance x (1 - 0.5 IoU), up to DIST_THRESH, MAX_LOST frames
//   -> draw_person_overlay(): green / yellow / red box, the gear list inside it, "EQUIPMENT: NONE" when nothing is worn
import { Stage } from "../_shared/vision/stage.js";
import { iou as iouBox } from "../_shared/vision/yolo.js";
import { loadModel, copyButton } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
const NAMES = ["person", "helmet", "safety-vest", "gloves", "face-mask"];
const GEAR = ["helmet", "safety-vest", "gloves", "face-mask"];
const CONFIG = { gear: [...GEAR], conf: 0.15, iou: 0.15, lost: 30, dist: 80 };
// config.py colours, BGR turned into RGB
const GREEN = "rgb(50,220,50)", RED = "rgb(220,40,40)", YELLOW = "rgb(245,205,0)";
const BASE_W = 1794; // width of the project's video, for the text and line sizes

const p = structuredClone(CONFIG);
let model = null, size = 1280;
let tracks = new Map(), nextId = 1;
let last = { persons: [], gear: [], ms: 0 };

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  emptyText: "Open a video or photo of workers",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: () => {
    tracks = new Map();
    nextId = 1;
    last = { persons: [], gear: [], ms: 0 };
  },
  onFrame: async ({ frame, refresh }) => {
    if (!model) return;
    await step(frame, refresh);
    render(frame);
  },
});

// box_center_in(small, large, margin) and assign_equipment_to_persons()
const centreIn = (s, l, m) => {
  const cx = (s.x1 + s.x2) / 2, cy = (s.y1 + s.y2) / 2, w = l.x2 - l.x1, h = l.y2 - l.y1;
  return l.x1 - m * w <= cx && cx <= l.x2 + m * w && l.y1 - m * h <= cy && cy <= l.y2 + m * h;
};
function assign(persons, gear) {
  const sets = persons.map(() => new Set());
  for (const g of gear) {
    let best = -1, score = -1;
    persons.forEach((q, i) => {
      const s = iouBox(g, q) + (centreIn(g, q, 0.05) ? 1 : 0);
      if (s > score) [score, best] = [s, i];
    });
    if (best >= 0 && score >= p.iou) sets[best].add(NAMES[g.cls]);
  }
  return sets;
}

// update_tracker(): ids for the people of this frame
function track(persons) {
  const centre = (b) => [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2];
  const ids = [...tracks.keys()], assigned = new Map(), used = new Set();
  if (persons.length && ids.length) {
    const pairs = [];
    persons.forEach((b, di) => {
      const c = centre(b);
      ids.forEach((id) => {
        const t = tracks.get(id);
        pairs.push({ di, id, cost: Math.hypot(c[0] - t.c[0], c[1] - t.c[1]) * (1 - 0.5 * iouBox(b, t.box)) });
      });
    });
    pairs.sort((a, b) => a.cost - b.cost);
    for (const q of pairs) {
      if (assigned.has(q.di) || used.has(q.id) || q.cost > p.dist) continue;
      assigned.set(q.di, q.id);
      used.add(q.id);
    }
  }
  persons.forEach((_, di) => assigned.has(di) || assigned.set(di, nextId++));
  const matched = new Set(assigned.values());
  for (const [id, t] of tracks) if (!matched.has(id) && ++t.lost > p.lost) tracks.delete(id);
  for (const [di, id] of assigned) tracks.set(id, { box: persons[di], c: centre(persons[di]), lost: 0 });
  return persons.map((_, di) => assigned.get(di));
}

async function step(frame, refresh) {
  const r = await model.run(frame, { conf: p.conf, maxDet: 300 });
  // results.boxes.xyxy ... astype(int)
  const boxes = r.boxes.map((b) => ({ ...b, x1: Math.trunc(b.x1), y1: Math.trunc(b.y1), x2: Math.trunc(b.x2), y2: Math.trunc(b.y2) }));
  const persons = boxes.filter((b) => b.cls === 0);
  const gear = boxes.filter((b) => b.cls !== 0 && p.gear.includes(NAMES[b.cls]));
  const sets = assign(persons, gear);
  // a setting changed on a paused frame: keep the ids the tracker gave this frame
  const ids = refresh && last.persons.length === persons.length ? last.persons.map((q) => q.id) : track(persons);
  last = { persons: persons.map((b, i) => ({ ...b, id: ids[i], gear: sets[i] })), gear, ms: r.ms };
}

function status(set) {
  const present = p.gear.filter((g) => set.has(g));
  return { color: present.length === p.gear.length ? GREEN : present.length ? YELLOW : RED, present };
}

function render(frame) {
  const c = stage.vctx, k = Math.max(0.6, frame.width / BASE_W);
  c.drawImage(frame, 0, 0);
  if ($("#gear").checked) {
    c.setLineDash([4 * k, 3 * k]);
    c.lineWidth = Math.max(1, k);
    c.strokeStyle = "rgba(255,255,255,0.85)";
    for (const g of last.gear) c.strokeRect(g.x1, g.y1, g.x2 - g.x1, g.y2 - g.y1);
    c.setLineDash([]);
  }
  for (const q of last.persons) {
    const { color, present } = status(q.gear);
    c.strokeStyle = color;
    c.lineWidth = Math.max(1.5, 2 * k);
    c.strokeRect(q.x1, q.y1, q.x2 - q.x1, q.y2 - q.y1);
    // the gear list inside the box: FONT_HERSHEY_SIMPLEX 0.38 on a (20, 20, 20) box, green when worn, red when not
    c.font = `${Math.round(11 * k)}px system-ui, sans-serif`;
    c.textBaseline = "alphabetic";
    let y = q.y1 + 18 * k;
    for (const g of [...p.gear].sort()) {
      if (y > q.y2 - 4 * k) break;
      const tw = c.measureText(g).width;
      c.fillStyle = "rgb(20,20,20)";
      c.fillRect(q.x1 + 2 * k, y - 11 * k, tw + 8 * k, 14 * k);
      c.fillStyle = present.includes(g) ? GREEN : RED;
      c.fillText(g, q.x1 + 5 * k, y);
      y += 17 * k;
    }
    if (!present.length) {
      c.font = `600 ${Math.round(14 * k)}px system-ui, sans-serif`;
      const text = "EQUIPMENT: NONE", tw = c.measureText(text).width;
      const wx = q.x1 + (q.x2 - q.x1 - tw) / 2, wy = q.y2 - 10 * k;
      c.fillStyle = "rgb(180,0,0)";
      c.fillRect(wx - 4 * k, wy - 14 * k, tw + 8 * k, 18 * k);
      c.fillStyle = "#fff";
      c.fillText(text, wx, wy);
    }
  }
  showStats(frame);
}

function showStats(frame) {
  const counts = { [GREEN]: 0, [YELLOW]: 0, [RED]: 0 };
  for (const q of last.persons) counts[status(q.gear).color]++;
  $("#n-all").textContent = counts[GREEN];
  $("#n-some").textContent = counts[YELLOW];
  $("#n-none").textContent = counts[RED];
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Inference</dt><dd>${last.ms.toFixed(0)} ms at ${size} px, ${model.backendName}</dd>` +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>` +
    `<dt>Detections</dt><dd>${last.persons.length} people, ${last.gear.length} pieces of gear</dd>`;
  const short = { helmet: "Helmet", "safety-vest": "Vest", gloves: "Gloves", "face-mask": "Mask" };
  $("#workers").innerHTML = last.persons.length
    ? `<tr><th>Worker</th>${p.gear.map((g) => `<th>${short[g]}</th>`).join("")}</tr>` +
      [...last.persons].sort((a, b) => a.id - b.id).map((q) => {
        const { color } = status(q.gear);
        return `<tr><td><span class="dot" style="background:${color}"></span>#${q.id}</td>` +
          p.gear.map((g) => (q.gear.has(g) ? `<td class="ok" title="worn">&#10003;</td>` : `<td class="no" title="missing">&#10007;</td>`)).join("") + "</tr>";
      }).join("")
    : `<tr><td class="hint">No worker in this frame.</td></tr>`;
}

// ---- settings and config.py ------------------------------------------------------------------------------------------
$("#classes").innerHTML = GEAR.map((g) => `<label class="check"><input type="checkbox" data-gear="${g}" /> ${g}</label>`).join("");
const SLIDERS = { conf: 2, iou: 2, lost: 0, dist: 0 };
function showConfig() {
  for (const [key, d] of Object.entries(SLIDERS)) {
    $(`#${key}`).value = p[key];
    $(`#o-${key}`).textContent = Number(p[key]).toFixed(d);
  }
  document.querySelectorAll("[data-gear]").forEach((b) => (b.checked = p.gear.includes(b.dataset.gear)));
  $("#config").textContent =
    `# Model and class configuration\nMODEL_PATH = "industrial-safety-gear-detection.pt"\n` +
    `EQUIPMENT_CLASSES = {${p.gear.map((g) => `"${g}"`).join(", ")}}\nPERSON_CLASS = "person"\n\n` +
    `# Detection and tracking constraints\nCONF_THRESH = ${p.conf}\nIOU_THRESH  = ${p.iou}\nMAX_LOST    = ${p.lost}\nDIST_THRESH = ${p.dist.toFixed(1)}`;
}
for (const key of Object.keys(SLIDERS))
  $(`#${key}`).addEventListener("input", (e) => {
    p[key] = Number(e.target.value);
    showConfig();
    stage.refresh();
  });
$("#classes").addEventListener("change", () => {
  p.gear = GEAR.filter((g) => document.querySelector(`[data-gear="${g}"]`).checked);
  showConfig();
  stage.refresh();
});
$("#gear").addEventListener("change", () => stage.refresh());
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  showConfig();
  stage.refresh();
});
document.querySelectorAll("[data-size]").forEach((b) =>
  b.addEventListener("click", async () => {
    if (!model) return;
    size = Number(b.dataset.size);
    document.querySelectorAll("[data-size]").forEach((x) => x.classList.toggle("on", x === b));
    await model.busy;
    model.resize(size);
    stage.refresh();
  }),
);
copyButton($("#copy"), $("#config"));

showConfig();
$("#workers").innerHTML = `<tr><td class="hint">Open a video or photo.</td></tr>`;
try {
  model = await loadModel("industrial-safety-gear-detection-yolo26n.onnx", { status: $("#status"), bar: $("#bar"), label: "the safety gear model", size, rect: true, linear: true });
  $("#status").textContent = `Ready (${model.backendName}). Open a video or photo of workers.`;
  window.demoReady = true;
  stage.refresh();
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
