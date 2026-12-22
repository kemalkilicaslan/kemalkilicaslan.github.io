// Vehicle-Plates-Detection-and-Reading-System.py in the browser, frame by frame:
//   run_rfdetr(): RF-DETR Large finds the plates (classes PLATE_CLASS_IDS, score above DETECTION_THRESHOLD)
//   -> each plate is matched to the best-overlapping plate track (PLATE_MATCH_IOU); a new plate opens a new track
//   -> plate_ocr(): Fast Plate OCR (cct-s-v2-global-model) reads the crop from the full-size frame until one reading
//      reaches OCR_CONFIDENCE_THRESHOLD and passes format_plate_text(); that text is then locked to the track
//   -> annotate_plate(): red box and a fixed-size white label, only for plates that have been read
//   -> tracks missed for more than PLATE_MAX_MISSES frames are dropped
import { Stage } from "../_shared/vision/stage.js";
import { ort, openSession, backendName } from "../_shared/vision/yolo.js";
import { RfDetr } from "../_shared/vision/rfdetr.js";
import { loadModel, copyButton } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
const CONFIG = { det: 0.3, ocr: 0.95, match: 0.2, misses: 60, lw: 180, lh: 40 };
const PLATE_CLASS_IDS = [1];
// Turkish plate character correction maps (config.py)
const CHAR_TO_INT = { O: "0", I: "1", J: "3", A: "4", G: "6", S: "5" };
const INT_TO_CHAR = { 0: "O", 1: "I", 3: "J", 4: "A", 6: "G", 5: "S" };

// ---- Fast Plate OCR ------------------------------------------------------------------------------------------------------
// cct-s-v2-global-model: RGB uint8 [N, 64, 128, 3], stretched to 128 x 64; output "plate" [N, 10, 37], one
// probability row per character slot over the alphabet below, "_" filling the unused slots.
const ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_", PAD = "_";
class PlateOcr {
  static async load(file, { onProgress } = {}) {
    const { session, backend } = await openSession(file, { onProgress });
    return new PlateOcr(session, backend);
  }
  constructor(session, backend) {
    Object.assign(this, { session, backend, input: session.inputNames[0] });
    this.output = session.outputNames.includes("plate") ? "plate" : session.outputNames[0];
    this.canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 64 });
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }
  get backendName() {
    return backendName(this.backend);
  }
  // boxes: [x1, y1, x2, y2] in source pixels; returns one { text, probs } per box, text with its "_" slots
  async read(source, boxes) {
    const n = boxes.length, one = 64 * 128 * 3, data = new Uint8Array(n * one), c = this.ctx;
    c.imageSmoothingQuality = "medium";
    boxes.forEach(([x1, y1, x2, y2], k) => {
      c.drawImage(source, x1, y1, x2 - x1, y2 - y1, 0, 0, 128, 64);
      const px = c.getImageData(0, 0, 128, 64).data;
      for (let i = 0, j = 0, o = k * one; i < 128 * 64; i++, j += 4, o += 3) {
        data[o] = px[j];
        data[o + 1] = px[j + 1];
        data[o + 2] = px[j + 2];
      }
    });
    const out = (await this.session.run({ [this.input]: new ort.Tensor("uint8", data, [n, 64, 128, 3]) }))[this.output];
    const [, slots, A] = out.dims, p = out.data;
    return boxes.map((_, k) => {
      let text = "";
      const probs = [];
      for (let s = 0; s < slots; s++) {
        let best = 0;
        for (let a = 1; a < A; a++) if (p[(k * slots + s) * A + a] > p[(k * slots + s) * A + best]) best = a;
        text += ALPHABET[best];
        probs.push(p[(k * slots + s) * A + best]);
      }
      return { text, probs };
    });
  }
}

// format_plate_text(): None (null) unless the reading fits the Turkish plate format
function formatPlate(text) {
  const cleaned = text.toUpperCase().replace(/[^A-Z0-9]/g, "").replace(/[XQW]/g, "");
  if (cleaned.length < 7 || cleaned.length > 10) return null;
  const part1 = [...cleaned.slice(0, 2)].map((c) => CHAR_TO_INT[c] ?? c).join("");
  if (!/^[0-9]+$/.test(part1)) return null;
  let part2 = "", part3 = "", found = false;
  for (const ch of cleaned.slice(2)) {
    if (/[A-Z]/.test(ch)) {
      if (found) return null;
      part2 += INT_TO_CHAR[ch] ?? ch;
    } else {
      if (!found && part2) found = true;
      part3 += CHAR_TO_INT[ch] ?? ch;
    }
  }
  if (part2.length >= 1 && part2.length <= 3 && part3.length >= 1 && part3.length <= 4 && /^[A-Z]+$/.test(part2) && /^[0-9]+$/.test(part3))
    return `${part1} ${part2} ${part3}`;
  return null;
}
// reading_confidence(): the lowest probability over the real (non-pad) characters
const readingConfidence = (text, probs) => {
  const real = [...text].map((ch, i) => (ch !== PAD ? probs[i] : null)).filter((v) => v !== null);
  return real.length ? Math.min(...real) : 0;
};

// box_iou() on integer (x1, y1, x2, y2)
function boxIou(a, b) {
  const inter = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  if (inter === 0) return 0;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

// ---- the demo -------------------------------------------------------------------------------------------------------------
const p = structuredClone(CONFIG);
let detector = null, ocr = null;
// tracks: { box, text, conf, misses }; reads: plates read so far, in the order they were read
let state = { tracks: [], reads: [] }, saved = structuredClone(state);
let last = { plates: [], detMs: 0, ocrMs: 0, ocrRuns: 0 };

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  maxWidth: 3840, // the plate is read from the frame at full size, up to 4K
  emptyText: "Open a video or photo of traffic",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: () => {
    state = { tracks: [], reads: [] };
    saved = structuredClone(state);
    last = { plates: [], detMs: 0, ocrMs: 0, ocrRuns: 0 };
    showReads();
  },
  onFrame: async ({ frame, refresh }) => {
    if (!detector || !ocr) return;
    // a setting changed on a paused frame: run this frame again from the tracks it started with
    if (refresh) state = structuredClone(saved);
    else saved = structuredClone(state);
    await step(frame);
    render(frame);
  },
});

async function step(frame) {
  const r = await detector.run(frame, { conf: p.det, classes: PLATE_CLASS_IDS });
  const tracks = state.tracks, used = tracks.map(() => false), plates = [], toRead = [];
  for (const b of r.boxes) {
    const box = [Math.trunc(b.x1), Math.trunc(b.y1), Math.trunc(b.x2), Math.trunc(b.y2)];
    if (box[0] >= box[2] || box[1] >= box[3]) continue;
    let best = 0, idx = -1;
    tracks.forEach((t, i) => {
      if (used[i]) return;
      const s = boxIou(box, t.box);
      if (s > best) [best, idx] = [s, i];
    });
    let track;
    if (idx !== -1 && best >= p.match) {
      track = tracks[idx];
      used[idx] = true;
      Object.assign(track, { box, misses: 0 });
    } else {
      track = { box, text: null, conf: 0, misses: 0 };
      tracks.push(track);
      used.push(true);
    }
    plates.push({ box, track, score: b.score });
    if (track.text === null) toRead.push({ box, track });
  }
  // OCR for every plate not read yet, in one batch
  let ocrMs = 0;
  if (toRead.length) {
    const t0 = performance.now();
    const preds = await ocr.read(frame, toRead.map((q) => q.box));
    ocrMs = performance.now() - t0;
    preds.forEach(({ text, probs }, k) => {
      const formatted = formatPlate(text.replaceAll(PAD, ""));
      const conf = readingConfidence(text, probs);
      const { track } = toRead[k];
      track.last = { raw: text.replaceAll(PAD, ""), conf, formatted };
      if (formatted && conf >= p.ocr) {
        Object.assign(track, { text: formatted, conf });
        if (!state.reads.some((x) => x.text === formatted))
          state.reads.push({ text: formatted, conf, at: stage.kind === "video" ? stage.video.currentTime : null });
      }
    });
  }
  // age out the tracks not seen in this frame
  state.tracks = tracks.filter((t, i) => used[i] || ++t.misses <= p.misses);
  last = { plates, detMs: r.ms, ocrMs, ocrRuns: toRead.length };
}

function drawLabel(c, x1, y1, x2, y2, text) {
  const W = c.canvas.width, H = c.canvas.height, bw = p.lw, bh = p.lh, pad = 6;
  // the largest font whose text fits inside the fixed block
  let size = 8, m;
  for (let s = Math.round(bh * 1.2); s >= 8; s--) {
    c.font = `500 ${s}px system-ui, sans-serif`;
    m = c.measureText(text);
    if (m.width <= bw - 2 * pad && s <= bh - 2 * pad) {
      size = s;
      break;
    }
  }
  c.font = `500 ${size}px system-ui, sans-serif`;
  m = c.measureText(text);
  const cx = Math.floor((x1 + x2) / 2);
  const bx = Math.min(Math.max(cx - Math.floor(bw / 2), 0), Math.max(0, W - bw));
  const by = Math.max(0, y1 - bh >= 0 ? y1 - bh : Math.min(y2, H - bh));
  c.fillStyle = "#fff";
  c.fillRect(bx, by, bw, bh);
  c.fillStyle = "#000";
  c.textBaseline = "alphabetic";
  c.fillText(text, bx + Math.floor((bw - m.width) / 2), by + Math.floor((bh + m.actualBoundingBoxAscent) / 2));
}

function render(frame) {
  const c = stage.vctx, k = Math.max(1, frame.width / 1920);
  c.drawImage(frame, 0, 0);
  for (const { box: [x1, y1, x2, y2], track } of last.plates) {
    if (track.text) {
      c.strokeStyle = "rgb(255,0,0)";
      c.lineWidth = 4;
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
      drawLabel(c, x1, y1, x2, y2, track.text);
    } else if ($("#unread").checked) {
      c.setLineDash([6 * k, 4 * k]);
      c.strokeStyle = "rgb(255,210,0)";
      c.lineWidth = 2 * k;
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
      c.setLineDash([]);
    }
  }
  showStats(frame);
  showReads();
}

function showStats(frame) {
  const read = last.plates.filter((q) => q.track.text).length;
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}</dd>` +
    `<dt>Detection</dt><dd>${last.detMs.toFixed(0)} ms, ${detector.backendName}</dd>` +
    `<dt>Reading</dt><dd>${last.ocrRuns ? `${last.ocrRuns} plate${last.ocrRuns > 1 ? "s" : ""} in ${last.ocrMs.toFixed(0)} ms` : "none needed"}, ${ocr.backendName}</dd>` +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>` +
    `<dt>Plates</dt><dd>${last.plates.length} in this frame, ${read} read</dd>`;
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function showReads() {
  const reads = state.reads;
  $("#reads-title").textContent = `Plates read (${reads.length})`;
  $("#reads").innerHTML = reads.length
    ? `<tr><th>Plate</th><th>Confidence</th><th>Seen at</th></tr>` +
      reads.map((x) => `<tr><td class="plate">${x.text}</td><td>${x.conf.toFixed(3)}</td><td>${x.at === null ? "-" : clock(x.at)}</td></tr>`).join("")
    : `<tr><td class="hint">${stage.kind ? "No plate read yet." : "Open a video or photo."}</td></tr>`;
}

// ---- settings and config.py ------------------------------------------------------------------------------------------
const SLIDERS = { det: 2, ocr: 2, match: 2, misses: 0, lw: 0, lh: 0 };
function showConfig() {
  for (const [key, d] of Object.entries(SLIDERS)) {
    $(`#${key}`).value = p[key];
    $(`#o-${key}`).textContent = Number(p[key]).toFixed(d);
  }
  $("#config").textContent = `# Vehicle Plates Detection and Reading System — Configuration

# Model weights and video file names
MODEL_WEIGHTS = "checkpoint_best_total.pth"   # RF-DETR weights
INPUT_VIDEO   = "Vehicle-Plates.mp4"          # input video file name
OUTPUT_VIDEO  = "Vehicle-Plates-Detection-and-Reading.mp4"  # output video file name

# Compute device for RF-DETR ("mps" = Apple Silicon GPU, "cuda" = NVIDIA GPU, "cpu" = fallback)
DEVICE = "mps"

# Fast Plate OCR settings (cct-s-v2-global-model = accurate, cct-xs-v2-global-model = fastest)
OCR_MODEL_NAME = "cct-s-v2-global-model"
OCR_PROVIDERS = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

# Minimum OCR confidence to accept a plate reading
OCR_CONFIDENCE_THRESHOLD = ${p.ocr}

# Frame size (width, height) each frame is resized to before RF-DETR detection
RFDETR_INPUT_SIZE = (1280, 720)

# Class ID(s) for plates and detection confidence threshold
PLATE_CLASS_IDS = [1]
DETECTION_THRESHOLD = ${p.det}

# Display window scale (1.0 = original, 0.5 = half size)
DISPLAY_SCALE = 0.5

# Fixed size (in pixels) of the white label block that shows the plate reading
LABEL_BOX_WIDTH = ${p.lw}
LABEL_BOX_HEIGHT = ${p.lh}

# Minimum box overlap (IoU) to treat a plate as the same one seen before
PLATE_MATCH_IOU = ${p.match}

# Frames a plate may stay undetected before its track (and locked text) is dropped
PLATE_MAX_MISSES = ${p.misses}

# Turkish plate character correction maps
CHAR_TO_INT = {"O": "0", "I": "1", "J": "3", "A": "4", "G": "6", "S": "5"}
INT_TO_CHAR = {"0": "O", "1": "I", "3": "J", "4": "A", "6": "G", "5": "S"}`;
}
for (const key of Object.keys(SLIDERS))
  $(`#${key}`).addEventListener("input", (e) => {
    p[key] = Number(e.target.value);
    showConfig();
    stage.refresh();
  });
$("#unread").addEventListener("change", () => stage.refresh());
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  showConfig();
  stage.refresh();
});
copyButton($("#copy"), $("#config"));

showConfig();
showReads();
try {
  const ui = { status: $("#status"), bar: $("#bar") };
  detector = await loadModel("vehicle-plates-rfdetr.onnxq", { ...ui, label: "the plate detector", loader: RfDetr });
  $("#bar").parentElement.hidden = false;
  ocr = await loadModel("plate-ocr-cct-s-v2.onnx", { ...ui, label: "the plate reader", loader: PlateOcr });
  $("#status").textContent = `Ready (${detector.backendName}). Open a video or photo of traffic.`;
  window.demoReady = true;
  stage.refresh();
} catch (e) {
  $("#status").textContent = `The models could not be loaded: ${e.message}`;
}
