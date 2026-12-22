// Parking-Lot-Occupancy-and-Vehicle-Trajectory-Prediction-System.py in the browser, frame by frame:
//   slots:   on the first frame (REF_FRAME 0) the VisDrone model at SLOT_CONF_THRESH, then the project's slot
//            extraction (deskew, painted dividers, lanes and pitch, checked slots) and its curb zones (parking.js)
//   frames:  the homography from the first frame (optical flow, ORB when it fails), the detections mapped back to it,
//            slot occupancy (overlap, smoothing, hysteresis), OC-SORT vehicle tracks and the predicted paths
//   drawing: draw_occupancy(), draw_motion() and draw_panel() of the project, on the frame
import { Stage } from "../_shared/vision/stage.js";
import { loadModel, copyButton } from "../_shared/vision/ui.js";
import { loadCV } from "../_shared/cv.js";
import { textSize, putText } from "../_shared/vision/hershey.js";
import { mp4FrameRate } from "../_shared/vision/mp4.js";
import { config, NAMES, extractSlots, Pipeline, ultralyticsBoxes, detectClasses, project, pyFixed, pyRound } from "./parking.js";

const $ = (s) => document.querySelector(s);
const DEFAULTS = structuredClone(config);
const css = ([b, g, r]) => `rgb(${r},${g},${b})`;
const WHITE = "rgb(255,255,255)";

let model = null, cv = null, run = null, last = null;

// ---- detection: one model run per frame, decoded as predict() returns it -----------------------------------------------
async function infer(frame) {
  const { raw, ms } = await model.run(frame, { decode: false });
  return { raw, ms };
}
const frameDetections = (raw, W, H) =>
  ultralyticsBoxes(raw, W, H, { conf: Math.min(config.CONF_THRESH, config.TRACK_LOW_THRESH), classes: detectClasses(), maxDet: config.MAX_DET });

// ---- one run: the slots of the first frame, then the main loop ----------------------------------------------------------------
async function setup(frame, img, raw, kind) {
  const W = frame.width, H = frame.height, t0 = performance.now();
  $("#status").textContent = "Extracting the parking slots from the first frame…";
  await new Promise((r) => setTimeout(r, 0));
  // detect(): every class at SLOT_CONF_THRESH, and which boxes are vehicles
  const d = ultralyticsBoxes(raw, W, H, { conf: config.SLOT_CONF_THRESH, maxDet: config.MAX_DET });
  const lot = extractSlots(cv, img, d.boxes, d.cls.map((c) => config.VEHICLE_CLASSES.includes(NAMES[c])));
  const fps = kind === "video" ? (await mp4FrameRate(stage.file)) || stage.fps : 30;
  const pipe = new Pipeline(cv, { ref: img, lot, fps });
  const ms = performance.now() - t0;
  $("#status").textContent = lot.slots.length
    ? `Found ${lot.slots.length} parking slots in ${lot.lanes} lanes (${(ms / 1000).toFixed(1)} s).`
    : "No parking slots were found in the first frame. The project looks for painted slot dividers seen from above, as in a drone video of a parking lot.";
  return { key: runKey(), lot, pipe, fps, busy: 0, pendingSeek: false, extractMs: ms };
}

const runKey = () => ["IMG_SIZE", "SLOT_CONF_THRESH", "CONF_THRESH", "OVERLAP_THRESH", "EMA_ALPHA", "ON_THRESH", "OFF_THRESH", "PREDICT_SECONDS", "PREDICT_TARGET_SLOT"].map((k) => config[k]).join("|");

async function step(frame, t, kind) {
  const W = frame.width, H = frame.height, start = performance.now();
  const img = stage.fctx.getImageData(0, 0, W, H);
  const { raw, ms } = await infer(frame);
  if (!run) run = await setup(frame, img, raw, kind);
  else if (run.pendingSeek) {
    run.pendingSeek = false;
    run.busy = 0;
    run.pipe.restart(Math.max(0, Math.round((t - stage.t0) / stage.step)));
  }
  const t0 = performance.now(), res = run.pipe.step(img, frameDetections(raw, W, H));
  last = { res, ms, stepMs: performance.now() - t0, frame: run.pipe.frameIdx - 1 };
  render(frame);
  run.busy += performance.now() - start;
}

// ---- drawing ------------------------------------------------------------------------------------------------------------------
const layer = document.createElement("canvas"), lctx = layer.getContext("2d");
function freshLayer(W, H) {
  if (layer.width !== W || layer.height !== H) Object.assign(layer, { width: W, height: H });
  lctx.clearRect(0, 0, W, H);
  return lctx;
}

// polygons in OpenCV pixel coordinates (pixel centres on whole numbers) as one canvas path
function polyPath(polys, closed = true) {
  const p = new Path2D();
  for (const q of polys) {
    q.forEach(([x, y], i) => (i ? p.lineTo(x + 0.5, y + 0.5) : p.moveTo(x + 0.5, y + 0.5)));
    if (closed) p.closePath();
  }
  return p;
}

// draw_center_text(): small white text centred on a point
function centerText(c, text, [cx, cy], scale = 0.3) {
  const { width: tw, height: th } = textSize(text, scale, 1);
  putText(c, text, Math.trunc(cx - tw / 2), Math.trunc(cy + th / 2), scale, WHITE);
}

// draw_occupancy(): occupied slots red, empty slots green, each fill blended once; thin borders; boxes; slot numbers
function drawOccupancy(c, slotsImg, state, ids, boxes) {
  const W = c.canvas.width, H = c.canvas.height;
  const occupied = slotsImg.filter((_, i) => state[i]), empty = slotsImg.filter((_, i) => !state[i]);
  c.save();
  c.globalAlpha = config.ALPHA_OCCUPIED;
  c.fillStyle = css(config.COLOR_OCCUPIED);
  c.fill(polyPath(occupied));
  c.globalAlpha = config.ALPHA_EMPTY;
  c.fillStyle = css(config.COLOR_EMPTY);
  c.fill(polyPath(empty));
  c.restore();
  if (config.SHOW_SLOT_BORDERS) {
    // 1 px lines on a copy, blended with BORDER_ALPHA
    const l = freshLayer(W, H);
    l.lineWidth = 1;
    l.strokeStyle = css(config.COLOR_EMPTY);
    l.stroke(polyPath(empty));
    l.strokeStyle = css(config.COLOR_OCCUPIED);
    l.stroke(polyPath(occupied));
    c.save();
    c.globalAlpha = config.BORDER_ALPHA;
    c.drawImage(layer, 0, 0);
    c.restore();
  }
  if (config.SHOW_BOXES) {
    c.save();
    c.lineWidth = 1;
    c.strokeStyle = css([255, 200, 0]);
    for (const [x1, y1, x2, y2] of boxes) {
      const a = Math.trunc(x1), b = Math.trunc(y1);
      c.strokeRect(a + 0.5, b + 0.5, Math.trunc(x2) - a, Math.trunc(y2) - b);
    }
    c.restore();
  }
  if (config.SHOW_SLOT_IDS)
    slotsImg.forEach((s, i) => centerText(c, String(ids[i]), [(((s[0][0] + s[1][0]) + s[2][0]) + s[3][0]) / 4, (((s[0][1] + s[1][1]) + s[2][1]) + s[3][1]) / 4]));
}

// resample(): points every `spacing` px along a polyline
function resample(path, spacing) {
  const s = [0];
  for (let i = 1; i < path.length; i++) s.push(s[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
  const total = s[s.length - 1];
  if (total < spacing) return path.slice(0, 1);
  const out = [];
  for (let k = 0, j = 1; k * spacing < total; k++) {
    const d = k * spacing;
    while (j < s.length - 1 && s[j] < d) j++;
    const a = s[j - 1], b = s[j], f = b > a ? (d - a) / (b - a) : 0;
    out.push([path[j - 1][0] + f * (path[j][0] - path[j - 1][0]), path[j - 1][1] + f * (path[j][1] - path[j - 1][1])]);
  }
  return out;
}

// draw_motion(): trail, dotted predicted path with an arrowhead, target slot and marker of each moving vehicle, on a
// copy blended at 0.92
function drawMotion(c, res, slotsImg) {
  if (!res.moving.length) return;
  const W = c.canvas.width, H = c.canvas.height, l = freshLayer(W, H), color = css(config.TRACK_COLOR), Hm = res.H;
  l.strokeStyle = l.fillStyle = color;
  const at = ([x, y]) => project(Hm, x, y);
  for (const t of res.moving) {
    const trail = t.history.slice(-config.TRAIL_LENGTH).map(at);
    if (trail.length >= 2) {
      l.lineWidth = 1;
      l.stroke(polyPath([trail], false));
    }
    const path = (res.paths.get(t.id) || []).map(at), dots = resample(path, config.DOT_SPACING).slice(1);
    dots.forEach(([x, y], k) => {
      const r = Math.trunc((3.2 - (1.8 * k) / Math.max(1, dots.length)) * 16) / 16;
      l.beginPath();
      l.arc(pyRound(x * 16) / 16 + 0.5, pyRound(y * 16) / 16 + 0.5, r, 0, 2 * Math.PI);
      l.fill();
    });
    if (path.length >= 2) {
      const tip = path[path.length - 1], back = path[path.length - 2], n = Math.hypot(tip[0] - back[0], tip[1] - back[1]);
      if (n > 1e-6) {
        const d = [(tip[0] - back[0]) / n, (tip[1] - back[1]) / n], p = [-d[1], d[0]];
        const tri = [[tip[0] + 6 * d[0], tip[1] + 6 * d[1]], [tip[0] - 6 * d[0] + 5 * p[0], tip[1] - 6 * d[1] + 5 * p[1]], [tip[0] - 6 * d[0] - 5 * p[0], tip[1] - 6 * d[1] - 5 * p[1]]];
        l.fill(polyPath([tri]));
      }
    }
    if (t.targetSlot !== null) {
      l.lineWidth = 2;
      l.stroke(polyPath([slotsImg[t.targetSlot]]));
    }
    const [mx, my] = at(t.pos);
    l.lineWidth = 2;
    l.beginPath();
    l.arc(pyRound(mx * 16) / 16 + 0.5, pyRound(my * 16) / 16 + 0.5, 4, 0, 2 * Math.PI);
    l.stroke();
  }
  c.save();
  c.globalAlpha = 0.92;
  c.drawImage(layer, 0, 0);
  c.restore();
}

// draw_panel(): the statistics panel in the top left corner
function drawPanel(c, total, occupied) {
  const empty = total - occupied, pct = (100 * occupied) / Math.max(1, total);
  const x0 = 16, y0 = 16, w = 270, h = 150;
  c.save();
  c.fillStyle = "rgba(20,20,20,0.65)";
  c.fillRect(x0, y0, w, h);
  putText(c, "PARKING OCCUPANCY", x0 + 14, y0 + 30, 0.6, WHITE, 1, "DUPLEX");
  for (const [y, col, text] of [[56, config.COLOR_OCCUPIED, `Occupied: ${occupied}`], [82, config.COLOR_EMPTY, `Empty: ${empty}`]]) {
    c.fillStyle = css(col);
    c.beginPath();
    c.arc(x0 + 22 + 0.5, y0 + y + 0.5, 6, 0, 2 * Math.PI);
    c.fill();
    putText(c, text, x0 + 36, y0 + y + 6, 0.55, WHITE);
  }
  putText(c, `Total: ${total}   Rate: ${pyFixed(pct, 1)}%`, x0 + 14, y0 + 114, 0.55, WHITE);
  const bx = x0 + 14, by = y0 + h - 22, bw = w - 28;
  c.fillStyle = css([70, 70, 70]);
  c.fillRect(bx, by, bw + 1, 9);
  c.fillStyle = css(config.COLOR_OCCUPIED);
  c.fillRect(bx, by, Math.trunc((bw * pct) / 100) + 1, 9);
  c.restore();
}

function render(frame) {
  const c = stage.vctx;
  c.drawImage(frame, 0, 0);
  if (last && run) {
    const { res } = last, slotsImg = run.pipe.slotsRef.map((poly) => poly.map(([x, y]) => project(res.H, x, y)));
    drawOccupancy(c, slotsImg, res.state, run.pipe.slotIds, res.boxes);
    drawMotion(c, res, slotsImg);
    drawPanel(c, res.state.length, res.occupied);
  }
  showStats();
}

// ---- the frame loop -------------------------------------------------------------------------------------------------------------
const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  maxWidth: 3840,
  emptyText: "Open a drone video of a parking lot",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek }) => {
    if (seek && run) run.pendingSeek = true;
    else {
      run?.pipe.dispose();
      run = null;
    }
    last = null;
    showStats();
  },
  onFrame: async ({ frame, t, kind, refresh }) => {
    if (!model || !cv) return stage.vctx.drawImage(frame, 0, 0);
    if (refresh) {
      // a photo is analysed again when a setting changed; a paused video frame is drawn again
      if (kind === "image" && run?.key !== runKey()) {
        run?.pipe.dispose();
        run = null;
        return step(frame, 0, kind);
      }
      return render(frame);
    }
    await step(frame, t, kind);
  },
});

// ---- side panel -----------------------------------------------------------------------------------------------------------------
function showStats() {
  const r = last?.res, p = run?.pipe, video = stage.kind === "video";
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${stage.width} &times; ${stage.height} px${video ? `, ${(run?.fps ?? stage.fps).toFixed(2)} fps` : ""}</dd>` +
    (last ? `<dt>Detection</dt><dd>${last.ms.toFixed(0)} ms at ${config.IMG_SIZE} px, ${model.backendName}</dd><dt>Stabilization, tracking</dt><dd>${last.stepMs.toFixed(0)} ms, ${p.stabilizer.inliers} points matched</dd>` : "") +
    `<dt>Processing</dt><dd>${video && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>`;
  $("#lot").innerHTML = run
    ? `<dt>Parking slots</dt><dd><b data-slots>${run.lot.slots.length}</b> in ${run.lot.lanes} lanes</dd>` +
      `<dt>Slot width</dt><dd>${run.lot.pitch_px} px (${pyFixed(config.SLOT_WIDTH_M / p.pitch, 4)} m per px)</dd>` +
      `<dt>Lot rotation</dt><dd>${run.lot.skew_deg}&deg;</dd>`
    : `<dt>Parking slots</dt><dd>found on the first frame</dd>`;
  const n = r ? r.state.length : 0, occ = r ? r.occupied : 0;
  $("#now").innerHTML =
    `<div><b data-occupied>${r ? occ : "-"}</b>occupied</div><div><b>${r ? n - occ : "-"}</b>empty</div><div><b>${r ? pyFixed((100 * occ) / Math.max(1, n), 1) + "%" : "-"}</b>occupancy</div>`;
  $("#vehicles").innerHTML = r ? `<dt>Vehicles</dt><dd>${r.boxes.length} detected, <b data-moving>${r.moving.length}</b> moving outside the slots</dd>` : "";
  const h = p?.history || [];
  $("#totals").innerHTML = p && h.length
    ? `<dt>Frames</dt><dd><b data-frames>${p.processed}</b>${p.frameIdx - p.processed ? ` (from frame ${p.frameIdx - p.processed})` : ""}</dd>` +
      `<dt>Occupied</dt><dd>${pyFixed(h.reduce((s, v) => s + v, 0) / h.length, 1)} on average, ${Math.min(...h)} to ${Math.max(...h)}</dd>` +
      `<dt>Predicted paths</dt><dd>${p.shown.size} vehicles</dd>`
    : `<dt>Frames</dt><dd>0</dd>`;
  for (const b of ["#ts", "#tracks", "#json"]) $(b).disabled = !(p && h.length && stage.kind === "video");
}

// ---- the project's output files -------------------------------------------------------------------------------------------------
function download(name, text, type) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("#ts").addEventListener("click", () => download(config.TIMESERIES_CSV, run.pipe.timeseriesCsv(), "text/csv"));
$("#tracks").addEventListener("click", () => download(config.TRACKS_CSV, run.pipe.tracksCsv(), "text/csv"));
$("#json").addEventListener("click", () =>
  download(config.SUMMARY_JSON, run.pipe.summaryJson({ video: config.INPUT_VIDEO, elapsed: run.busy / 1000 }), "application/json"),
);

// ---- settings and config.py ---------------------------------------------------------------------------------------------------
const CONFIG_PY = String.raw`# Parking Lot Occupancy and Vehicle Trajectory Prediction System — Configuration

import os

# Model and class configuration (VisDrone-trained YOLO detector)
MODEL_PATH = "visdrone.pt"
VEHICLE_CLASSES = ("car", "van", "truck")   # VisDrone classes counted as vehicles

# Detection parameters
IMG_SIZE = 1280              # inference size (aerial cars are ~58x26 px at 1080p)
CONF_THRESH = 0.30           # detection confidence threshold (occupancy)
SLOT_CONF_THRESH = 0.25      # detection confidence threshold (slot extraction)
MAX_DET = 2000               # a crowded lot exceeds the default limit of 300
DEVICE = None                # None = auto (cuda > mps > cpu), or "cpu", "mps", "cuda:0"

# Parking slot extraction (reference frame)
REF_FRAME = 0                # frame used for slot extraction and as stabilization reference
REBUILD_SLOTS = False        # True = always extract the slots again
TOPHAT_KERNEL = 9            # top-hat kernel, wider than the painted lines (px)
LINE_THRESH = 40             # top-hat threshold for painted line pixels
HOR_KERNEL = 15              # min. length of a horizontal divider segment (px)
VER_KERNEL = 31              # min. length of a vertical centre-line segment (px)
MAX_SKEW_DEG = 15.0          # max. lot rotation searched by the deskew step (degrees)
PEAK_HEIGHT = 0.06           # min. visible fraction of a divider across the lane width
GAP_TOL = 0.22               # tolerance of a divider gap to a multiple of the pitch
MAX_MISSING = 3              # max. consecutive dividers hidden by vehicles
MAX_MISSING_COVERED = 6      # max. hidden dividers under large vehicles (trucks, trailers)
COVERED_FRAC = 0.4           # vehicle-covered gap ratio that allows MAX_MISSING_COVERED
MIN_GROUP = 3                # min. dividers in a valid slot row
MIN_LINE_STRENGTH = 0.6      # min. median visibility of real dividers in a slot row
EXTRAPOLATE = 2              # max. slots added at each row end (next to islands)
CAR_COVER = 0.4              # vehicle overlap that marks a candidate slot as occupied
ISLAND_FRAC = 0.25           # island (bright concrete) ratio that rejects a slot
HATCH_FRAC = 0.12            # hatched (yellow striped) ratio that rejects a slot
PAINT_ROW_FRAC = 0.20        # yellow paint ratio that marks a lane row as no-parking
PAINT_SLOT_FRAC = 0.4        # painted row ratio that rejects a slot
IRREGULAR_MIN = 0.85         # min. length of a slot between painted zones (x pitch)
IRREGULAR_MAX = 1.45         # max. length of a slot between painted zones (x pitch)
EDGE_MIN_VISIBLE = 0.6       # min. visible part of a slot cut by the frame border

# Occupancy decision
OVERLAP_THRESH = 0.30        # vehicle area / slot area needed to call a slot occupied
EMA_ALPHA = 0.35             # temporal smoothing factor of the occupancy score
ON_THRESH = 0.60             # smoothed score above which a slot becomes occupied
OFF_THRESH = 0.35            # smoothed score below which a slot becomes empty
CROSSWISE_CLASSES = ("truck", "bus")   # large vehicles parked across the slots (trailers = "bus")
CROSSWISE_ASPECT = 1.5       # box height / width above which a vehicle lies across the slots
CROSSWISE_OVERLAP = 0.20     # overlap with a crosswise vehicle that marks a slot occupied

# Curb zones (islands, medians, loading bands and hatched blocks in the parking rows): never a vehicle
CURB_EXCLUDE = True          # drop every detection whose centre lies on a curb zone
CURB_LANE_GAP = 1.0          # lanes closer than this (x pitch) form one row, the gap is a median
CURB_ISLAND_FRAC = 0.3       # bright concrete ratio of a row that extends an island past the row end
CURB_ISLAND_GAP = 6          # weaker rows allowed inside an island (lamp posts, cracks)
CURB_ISLAND_START = 1.0      # weaker rows allowed before an island starts (x pitch, planters)
CURB_MAX_EXTENT = 5.0        # max. island length past the row end (x pitch)
CURB_MIN_WIDTH = 15          # thinner strips are not curbs (px), keeps row edges free

# Stabilization (drone drift + perspective change)
STAB_SCALE = 0.5             # image scale used for optical flow tracking
STAB_POINTS = 2000           # number of reference corner points tracked

# Vehicle tracking (OC-SORT + ByteTrack two-stage matching)
TRACK_HIGH_THRESH = 0.25     # min. confidence to start or first-stage match a track
TRACK_LOW_THRESH = 0.10      # min. confidence for the second matching stage
MATCH_IOU_HIGH = 0.20        # min. IoU for high-confidence matches and recovery
MATCH_IOU_LOW = 0.40         # min. IoU for low-confidence matches
OCM_WEIGHT = 0.20            # weight of the direction consistency cost
OCM_DELTA_T = 3              # frames between the observations used for the direction
NEW_TRACK_IOU = 0.50         # no new track from a box overlapping an existing track this much
BOX_SIZE_ALPHA = 0.5         # smoothing factor of the tracked box size
MAX_MISSED = 12              # frames a track survives without a detection
KF_PROCESS_NOISE = 0.05      # Kalman acceleration noise (px / frame^2)
KF_MEASURE_NOISE = 1.5       # Kalman measurement noise (px)

# Moving / parked decision
MIN_TRACK_AGE = 8            # frames before a track can be called moving
MOVE_ON_SPEED = 0.50         # px / frame above which a track becomes moving (~4 km/h)
MOVE_OFF_SPEED = 0.25        # px / frame below which a moving track becomes parked
MOVE_WINDOW = 15             # frames used for the displacement check
MOVE_MIN_DISPLACEMENT = 5.0  # px a car must travel within MOVE_WINDOW to count as moving

# Trajectory prediction (vehicles moving outside the slots)
PREDICT_SECONDS = 2.0        # how far ahead the dotted path is predicted
HEADING_WINDOW = 30          # past positions fitted for heading and turn rate
YAW_RATE_ALPHA = 0.3         # smoothing factor of the turn rate
YAW_DEADBAND_DEG = 10.0      # turn rates below this count as straight driving (deg / s)
MAX_YAW_RATE_DEG = 90.0      # max. turn rate used for prediction (deg / s)
YAW_DECAY = 0.97             # per-frame decay of the turn rate along the prediction
PREDICT_TARGET_SLOT = True   # outline the empty slot a predicted path drives into
TARGET_SLOT_DIST = 0.6       # max. distance path -> slot centre (x pitch)
SLOT_WIDTH_M = 2.5           # real width of one parking slot (m), used for km/h

# Visualization
COLOR_OCCUPIED = (40, 40, 235)   # BGR red
COLOR_EMPTY = (60, 220, 60)      # BGR green
ALPHA_OCCUPIED = 0.40            # transparency of the red fill
ALPHA_EMPTY = 0.22               # transparency of the green fill
SHOW_SLOT_BORDERS = True         # draw thin slot border lines
BORDER_ALPHA = 0.5               # opacity of the 1 px border lines
SHOW_SLOT_IDS = False            # draw slot numbers
SHOW_BOXES = False               # draw vehicle detection boxes
TRACK_COLOR = (255, 80, 0)       # BGR blue (trajectories)
TRAIL_LENGTH = 45                # past positions drawn as a solid trail (frames)
DOT_SPACING = 9.0                # distance between the dots of the predicted path (px)
SHOW_WINDOW = os.environ.get("SHOW_WINDOW", "1") == "1"   # live preview (press q to quit); 0 in Docker

# Video and output files
INPUT_VIDEO = "Aerial-Parking-Lot.mp4"                                        # input video file name
OUTPUT_VIDEO = "Parking-Lot-Occupancy-and-Vehicle-Trajectory-Prediction.mp4"  # output video file name
SLOTS_JSON = "Parking-Lot-Slots.json"                                         # parking slot polygons
SLOTS_PREVIEW = "Parking-Lot-Slots.png"                                       # numbered slot map image
TIMESERIES_CSV = "Parking-Lot-Occupancy-timeseries.csv"                       # per-frame occupancy statistics
TRACKS_CSV = "Parking-Lot-Vehicle-Tracks.csv"                                 # per-frame vehicle trajectories
SUMMARY_JSON = "Parking-Lot-Occupancy-summary.json"                           # overall, per-slot and per-vehicle summary`;
const SLIDERS = ["CONF_THRESH", "SLOT_CONF_THRESH", "OVERLAP_THRESH", "EMA_ALPHA", "ON_THRESH", "OFF_THRESH", "PREDICT_SECONDS", "ALPHA_OCCUPIED", "ALPHA_EMPTY"];
const CHECKS = ["PREDICT_TARGET_SLOT", "SHOW_SLOT_BORDERS", "SHOW_SLOT_IDS", "SHOW_BOXES"];
// decimals of each value as config.py writes it
const DECIMALS = Object.fromEntries(SLIDERS.map((k) => [k, (CONFIG_PY.match(new RegExp(`^${k} = ([0-9.]+)`, "m"))[1].split(".")[1] || "").length]));

// config.py with the page's values, the comments kept in their column
function configPy() {
  const values = {
    IMG_SIZE: String(config.IMG_SIZE),
    INPUT_VIDEO: JSON.stringify(config.INPUT_VIDEO),
    ...Object.fromEntries(SLIDERS.map((k) => [k, config[k].toFixed(DECIMALS[k])])),
    ...Object.fromEntries(CHECKS.map((k) => [k, config[k] ? "True" : "False"])),
  };
  return CONFIG_PY.replace(/^([A-Z_]+) = (\S+)( +)#/gm, (m, k, v, sp) => {
    if (!(k in values)) return m;
    return `${k} = ${values[k]}${" ".repeat(Math.max(1, v.length + sp.length - values[k].length))}#`;
  });
}

function showConfig() {
  for (const k of SLIDERS) {
    $(`#${k}`).value = config[k];
    $(`#o-${k}`).textContent = config[k].toFixed(DECIMALS[k]);
  }
  for (const k of CHECKS) $(`#${k}`).checked = config[k];
  document.querySelectorAll("[data-size]").forEach((x) => x.classList.toggle("on", Number(x.dataset.size) === config.IMG_SIZE));
  $("#config").textContent = configPy();
}

for (const k of SLIDERS)
  $(`#${k}`).addEventListener("input", (e) => {
    config[k] = Number(e.target.value);
    showConfig();
    stage.refresh();
  });
for (const k of CHECKS)
  $(`#${k}`).addEventListener("change", (e) => {
    config[k] = e.target.checked;
    showConfig();
    stage.refresh();
  });
document.querySelectorAll("[data-size]").forEach((b) =>
  b.addEventListener("click", async () => {
    if (!model) return;
    await model.busy;
    config.IMG_SIZE = Number(b.dataset.size);
    model.resize(config.IMG_SIZE);
    showConfig();
    stage.refresh();
  }),
);
$("#reset").addEventListener("click", async () => {
  const video = config.INPUT_VIDEO;
  Object.assign(config, structuredClone(DEFAULTS), { INPUT_VIDEO: video });
  if (model) {
    await model.busy;
    model.resize(config.IMG_SIZE);
  }
  showConfig();
  stage.refresh();
});
copyButton($("#copy"), $("#config"));
$("#file").addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) (config.INPUT_VIDEO = f.name), showConfig();
}, { capture: true });
$("#pane").addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f) (config.INPUT_VIDEO = f.name), showConfig();
}, { capture: true });

showConfig();
showStats();
try {
  const cvReady = loadCV();
  model = await loadModel("visdrone-yolo26n.onnx", { status: $("#status"), bar: $("#bar"), label: "the VisDrone model", size: config.IMG_SIZE, rect: true, linear: true });
  $("#status").textContent = "Loading OpenCV.js…";
  cv = await cvReady;
  $("#status").textContent = `Ready (${model.backendName}). Open a drone video of a parking lot, filmed from above.`;
  window.demoReady = true;
  // a video opened while the model was loading starts again from its first frame, the reference of the slots
  if (stage.kind === "video") $("#restart").click();
  else stage.refresh();
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
