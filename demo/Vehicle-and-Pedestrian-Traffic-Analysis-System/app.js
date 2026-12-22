// main.cpp of Vehicle-and-Pedestrian-Traffic-Analysis-System in the browser, frame by frame:
//   Detector: visdrone YOLO26n (in place of the project's YOLO26x) on a 1280 x 1280 letterbox, every box above CONF_THRESHOLD, class-wise NMS (IOU_THRESHOLD)
//   BotSort:  the project's BoT-SORT (botsort.js): Kalman filter, camera motion compensation, cascaded matching
//   zones:    each track's ground point (bottom centre) counts in the first zone that contains it; moving or stationary
//             from its box centre over MOTION_WINDOW frames; a crosswalk turns blue when pedestrians own it and red
//             when a motorized vehicle's box touches it
//   panel:    the dashboard stacked above the frame (crosswalk and sidewalk pedestrians by sub-zone, road vehicles by type)
import { Stage } from "../_shared/vision/stage.js";
import { loadModel, copyButton } from "../_shared/vision/ui.js";
import { loadCV } from "../_shared/cv.js";
import { textSize, putText } from "../_shared/vision/hershey.js";
import { BotSort, BOTSORT } from "./botsort.js";

const $ = (s) => document.querySelector(s);
const f = Math.fround;

// ---- main.cpp constants ------------------------------------------------------------------------------------------------
const ROI_REF = [
  ["CROSSWALK_S", "roi_1 - zebra-striped crosswalk", [[220, 713], [1528, 625], [1517, 759], [1532, 916], [20, 1070], [180, 897], [236, 798]]],
  ["CROSSWALK_NW", "roi_2 - zebra-striped crosswalk", [[212, 704], [1043, 257], [945, 193], [132, 560]]],
  ["CROSSWALK_NE", "roi_3 - zebra-striped crosswalk", [[1681, 410], [1751, 323], [1360, 168], [1252, 228]]],
  ["ROAD_MID", "roi_7 - open intersection surface, no crosswalk markings", [[222, 708], [1529, 618], [1576, 479], [1670, 414], [1251, 232], [1053, 267]]],
  ["ROAD_SW", "roi_8 - paved road surface, no crosswalk markings", [[45, 1080], [1531, 927], [1607, 1080]]],
  ["ROAD_E", "roi_9 - road surface with vehicles", [[1373, 166], [1752, 313], [1920, 73], [1920, 0], [1597, 0]]],
  ["ROAD_NW", "roi_10 - roundabout/road surface with vehicles", [[132, 551], [916, 192], [939, 116], [782, 0], [0, 0], [0, 343]]],
  ["SIDEWALK_E", "roi_4 - pedestrian-only area, no road markings", [[1620, 1080], [1583, 1011], [1548, 950], [1533, 909], [1530, 842], [1522, 759], [1531, 633], [1565, 537], [1589, 473], [1682, 411], [1752, 323], [1920, 85], [1920, 1080]]],
  ["SIDEWALK_W", "roi_5 - pedestrian-only area, no road markings", [[0, 1080], [96, 992], [149, 925], [188, 868], [222, 807], [227, 773], [215, 710], [119, 536], [0, 346]]],
  ["SIDEWALK_N", "roi_6 - pedestrian-only area, no road markings", [[791, 0], [945, 114], [922, 189], [943, 188], [1049, 257], [1177, 244], [1255, 225], [1590, 0]]],
];
const ZONE_COLORS = {
  CROSSWALK_S: [255, 255, 0], CROSSWALK_NW: [255, 0, 255], CROSSWALK_NE: [0, 220, 0], ROAD_MID: [0, 255, 0], ROAD_SW: [200, 0, 200],
  ROAD_E: [255, 144, 30], ROAD_NW: [0, 230, 255], SIDEWALK_E: [160, 80, 255], SIDEWALK_W: [200, 0, 120], SIDEWALK_N: [0, 210, 235],
};
const PERSON = { 0: "pedestrian", 1: "people" };
const VEHICLE = { 2: "bicycle", 3: "car", 4: "van", 5: "truck", 6: "tricycle", 7: "awning-tricycle", 8: "bus", 9: "motor" };
const TYPES = Object.values(VEHICLE);
const MOTORIZED = new Set(["car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]);
const TYPE_COLORS = {
  bicycle: [255, 255, 0], car: [255, 110, 60], van: [255, 200, 0], truck: [0, 100, 25], tricycle: [180, 90, 200],
  "awning-tricycle": [140, 140, 140], bus: [0, 210, 255], motor: [220, 120, 255],
};
const MOVING_COLOR = [0, 255, 0], STATIONARY_COLOR = [0, 0, 255], CW_PEDESTRIAN = [255, 0, 0], CW_VEHICLE = [0, 0, 255];
const CONFIG = { conf: 0, iou: 0.3, size: 1280, stride: 1, motionThresh: 1.5, motionWindow: 5, minMoving: 3, margin: 5, alpha: 0.25, boxes: false };

const css = ([b, g, r]) => `rgb(${r},${g},${b})`;
const p = structuredClone(CONFIG);
let model = null, cv = null, roi = [], S = null, last = null, showZones = true, showPanel = true, activeZone = ROI_REF[0][0];

// ---- the dashboard panel (drawPanel) -----------------------------------------------------------------------------------
const CATS = ["CROSSWALK", "SIDEWALK", "ROAD"];
const MARGIN = 24, ROW_H = 46, TITLE_Y = 34, Y0 = TITLE_Y + 32, HEADER_Y = Y0 + 78, GRID_Y = HEADER_Y + 130, BOTTOM_PAD = 56;
const PANEL_H = GRID_Y + ROW_H + BOTTOM_PAD;
const PIE_R = 65, PIE_GAP = 50, ZONE_LINE_H = 26, ROAD_LINE_H = 24;
const CAPTION_REACH = Math.max(PIE_R, Math.trunc(((3 - 1) * ZONE_LINE_H) / 2), Math.trunc(((TYPES.length - 1) * ROAD_LINE_H) / 2));
const ZONE_PIE_COLORS = [[219, 152, 52], [113, 204, 46], [182, 89, 155]];
const DIRECTIONS = { N: "North", S: "South", E: "East", W: "West", NE: "Northeast", NW: "Northwest", SE: "Southeast", SW: "Southwest" };
const TITLE = "VEHICLE AND PEDESTRIAN TRAFFIC ANALYSIS";
const WHITE = "#fff";
const textW = (t, s) => textSize(t, s, 1).width;

function pie(c, cx, cy, counts, order, colors) {
  const total = order.reduce((s, k) => s + (counts[k] || 0), 0);
  c.beginPath();
  c.arc(cx, cy, PIE_R, 0, Math.PI * 2);
  if (total <= 0) {
    c.fillStyle = "rgb(70,70,70)";
    c.fill();
  } else {
    let a0 = -90;
    for (const k of order) {
      if (!(counts[k] > 0)) continue;
      const a1 = a0 + (360 * counts[k]) / total;
      c.beginPath();
      c.moveTo(cx, cy);
      c.arc(cx, cy, PIE_R, (a0 * Math.PI) / 180, (a1 * Math.PI) / 180);
      c.closePath();
      c.fillStyle = css(colors[k]);
      c.fill();
      a0 = a1;
    }
  }
  c.beginPath();
  c.arc(cx, cy, PIE_R, 0, Math.PI * 2);
  c.strokeStyle = "rgb(20,20,20)";
  c.lineWidth = 1;
  c.stroke();
}

function caption(c, cx, cy, text) {
  putText(c, text, cx - Math.trunc(textW(text, 0.6) / 2), cy + CAPTION_REACH + 20, 0.6, WHITE);
}

function drawPanel(c, W, inst) {
  c.fillStyle = "rgb(15,15,15)";
  c.fillRect(0, 0, W, PANEL_H);
  const colW = Math.trunc((W - 2 * MARGIN) / CATS.length);
  putText(c, TITLE, Math.trunc((W - textW(TITLE, 0.9)) / 2), TITLE_Y, 0.9, WHITE, 2);
  // one line of every vehicle type, the colours of the ROAD pie
  let x = Math.max(MARGIN, Math.trunc((W - TYPES.reduce((s, t) => s + 60 + textW(t, 0.65), -30)) / 2));
  for (const t of TYPES) {
    c.fillStyle = css(TYPE_COLORS[t]);
    c.fillRect(x, Y0 + 4, 23, 25);
    putText(c, t, x + 30, Y0 + 26, 0.65, WHITE);
    x += 30 + textW(t, 0.65) + 30;
  }
  CATS.forEach((cat, col) => {
    const colX = MARGIN + col * colW, cx = colX + Math.trunc(colW / 2), cy = GRID_Y - 17;
    putText(c, cat, colX + Math.trunc((colW - textW(cat, 0.85)) / 2), HEADER_Y, 0.85, WHITE, 2);
    const names = placedRoi().map(([n]) => n).filter((n) => n.startsWith(cat)).sort();
    const lx = cx + PIE_R + PIE_GAP;
    if (cat === "ROAD") {
      const agg = Object.fromEntries(TYPES.map((t) => [t, names.reduce((s, n) => s + inst[n].types[t], 0)]));
      pie(c, cx, cy, agg, TYPES, TYPE_COLORS);
      const y0 = cy - Math.trunc(((TYPES.length - 1) * ROAD_LINE_H) / 2);
      TYPES.forEach((t, i) => {
        const y = y0 + i * ROAD_LINE_H;
        c.fillStyle = css(TYPE_COLORS[t]);
        c.fillRect(lx, y - 13, 17, 17);
        putText(c, `${t} ${agg[t]}`, lx + 24, y, 0.6, WHITE);
      });
      caption(c, cx, cy, "counts by vehicle type");
    } else {
      const counts = {}, colors = {};
      names.forEach((n, i) => ((counts[n] = inst[n].ped), (colors[n] = ZONE_PIE_COLORS[i % 3])));
      pie(c, cx, cy, counts, names, colors);
      const y0 = cy - Math.trunc(((names.length - 1) * ZONE_LINE_H) / 2);
      names.forEach((n, i) => {
        const y = y0 + i * ZONE_LINE_H;
        c.fillStyle = css(colors[n]);
        c.fillRect(lx, y - 13, 17, 17);
        putText(c, `${DIRECTIONS[n.slice(n.indexOf("_") + 1)] || n} ${counts[n]}`, lx + 24, y, 0.6, WHITE);
      });
      caption(c, cx, cy, `${cat.toLowerCase()} count of pedestrians`);
    }
  });
}

// ---- zone geometry -----------------------------------------------------------------------------------------------------
// cv::pointPolygonTest(poly, pt, false) >= 0
function inPolygon(poly, x, y) {
  let counter = 0, [vx, vy] = poly[poly.length - 1];
  for (const [nx, ny] of poly) {
    const [ux, uy] = [vx, vy];
    [vx, vy] = [nx, ny];
    if ((uy <= y && vy <= y) || (uy > y && vy > y) || (ux < x && vx < x)) {
      if (y === vy && (x === vx || (y === uy && ((ux <= x && x <= vx) || (vx <= x && x <= ux))))) return true;
      continue;
    }
    let d = (y - uy) * (vx - ux) - (x - ux) * (vy - uy);
    if (d === 0) return true;
    if (vy < uy) d = -d;
    counter += d > 0;
  }
  return counter % 2 === 1;
}

// the zones the user has placed: makeRoi() of the exported main.cpp holds these
const placedRoi = () => roi.filter(([, poly]) => poly.length >= 3);
const findZone = (x, y) => placedRoi().find(([, poly]) => inPolygon(poly, x, y))?.[0] ?? null;

function segmentsIntersect(p1, p2, p3, p4) {
  const orient = (a, b, c) => {
    const v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    return v === 0 ? 0 : v > 0 ? 1 : 2;
  };
  const on = (a, b, c) => Math.min(a[0], c[0]) <= b[0] && b[0] <= Math.max(a[0], c[0]) && Math.min(a[1], c[1]) <= b[1] && b[1] <= Math.max(a[1], c[1]);
  const o1 = orient(p1, p2, p3), o2 = orient(p1, p2, p4), o3 = orient(p3, p4, p1), o4 = orient(p3, p4, p2);
  if (o1 !== o2 && o3 !== o4) return true;
  return (o1 === 0 && on(p1, p3, p2)) || (o2 === 0 && on(p1, p4, p2)) || (o3 === 0 && on(p3, p1, p4)) || (o4 === 0 && on(p3, p2, p4));
}

// a box edge crosses a polygon edge, a polygon vertex lies in the box, or a box corner lies in the polygon
function boxIntersectsPolygon(x1, y1, x2, y2, poly) {
  const corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
  for (let i = 0; i < 4; i++)
    for (let j = 0; j < poly.length; j++) if (segmentsIntersect(corners[i], corners[(i + 1) % 4], poly[j], poly[(j + 1) % poly.length])) return true;
  if (poly.some(([x, y]) => x1 <= x && x <= x2 && y1 <= y && y <= y2)) return true;
  return corners.some(([x, y]) => inPolygon(poly, x, y));
}

// the zones of the project, without corners: the user places them on each video
const emptyRoi = () => ROI_REF.map(([n]) => [n, []]);

// ---- the analysis state of one run ---------------------------------------------------------------------------------------
function newState(W, H) {
  return {
    W, H, frameIdx: -1, processed: 0, fps: 30, lastLogSec: -1,
    tracker: cv ? new BotSort(cv) : null,
    unique: Object.fromEntries(ROI_REF.map(([n]) => [n, { ped: new Set(), veh: new Set() }])),
    peak: Object.fromEntries(ROI_REF.map(([n]) => [n, { ped: 0, veh: 0 }])),
    dwell: new Map(), framePed: new Set(), frameVeh: new Set(), personTypes: new Map(), vehicleTypes: new Map(),
    history: new Map(), moving: new Map(), csv: [], tracks: [],
  };
}

const zeroCounts = () => Object.fromEntries(roi.map(([n]) => [n, { ped: 0, veh: 0, types: Object.fromEntries(TYPES.map((t) => [t, 0])) }]));
const addTo = (map, key, id) => (map.get(key) || map.set(key, new Set()).get(key)).add(id);

// isMoving(): mean of the first half of the recent centres against the mean of the last half
function isMoving(tid, cx, cy) {
  const h = S.history.get(tid) || S.history.set(tid, []).get(tid);
  h.push([cx, cy]);
  if (h.length > p.motionWindow) h.splice(0, h.length - p.motionWindow);
  if (h.length < 2) return false;
  const half = Math.max(1, h.length >> 1);
  let ox = 0, oy = 0, nx = 0, ny = 0;
  for (let i = 0; i < half; i++) (ox = f(ox + h[i][0])), (oy = f(oy + h[i][1]));
  for (let i = h.length - half; i < h.length; i++) (nx = f(nx + h[i][0])), (ny = f(ny + h[i][1]));
  const dx = f(f(nx / half) - f(ox / half)), dy = f(f(ny / half) - f(oy / half));
  return Math.sqrt(dx * dx + dy * dy) >= p.motionThresh;
}

// one frame of the main loop; commit = false only re-evaluates the last frame (a zone was moved while paused)
function analyze(tracks, commit) {
  const inst = zeroCounts(), crosswalks = placedRoi().filter(([n]) => n.startsWith("CROSSWALK"));
  const hits = new Set(), movingPed = {}, boxes = [];
  let fp = 0, fv = 0;
  for (const { tid, cls, box } of tracks) {
    const [x1, y1, x2, y2] = box;
    const person = cls in PERSON, cat = person ? "ped" : "veh";
    if (person) {
      fp++;
      if (commit) (S.framePed.add(tid), addTo(S.personTypes, PERSON[cls], tid));
    } else {
      const t = VEHICLE[cls];
      fv++;
      if (commit) (S.frameVeh.add(tid), addTo(S.vehicleTypes, t, tid));
      if (MOTORIZED.has(t)) for (const [n, poly] of crosswalks) if (!hits.has(n) && boxIntersectsPolygon(x1, y1, x2, y2, poly)) hits.add(n);
    }
    const zone = findZone(f(f(x1 + x2) / 2), y2);
    if (zone) {
      inst[zone][cat]++;
      if (commit) {
        S.unique[zone][cat].add(tid);
        const k = `${zone}|${tid}|${cat}`;
        S.dwell.set(k, (S.dwell.get(k) || 0) + 1);
      }
      if (!person) inst[zone].types[VEHICLE[cls]]++;
    }
    const moving = commit ? isMoving(tid, f(f(x1 + x2) / 2), f(f(y1 + y2) / 2)) : !!S.moving.get(tid);
    if (commit) S.moving.set(tid, moving);
    if (zone && person && moving) movingPed[zone] = (movingPed[zone] || 0) + 1;
    boxes.push([Math.trunc(x1), Math.trunc(y1), Math.trunc(x2), Math.trunc(y2), moving]);
  }
  const colors = {};
  for (const [n] of crosswalks) {
    const motorized = [...MOTORIZED].reduce((s, t) => s + inst[n].types[t], 0);
    if (inst[n].ped - motorized >= p.margin) colors[n] = CW_PEDESTRIAN;
    else if (hits.has(n)) colors[n] = CW_VEHICLE;
    else if ((movingPed[n] || 0) >= p.minMoving) colors[n] = CW_PEDESTRIAN;
  }
  if (commit) {
    for (const [n] of roi) {
      S.peak[n].ped = Math.max(S.peak[n].ped, inst[n].ped);
      S.peak[n].veh = Math.max(S.peak[n].veh, inst[n].veh);
    }
    const t = S.frameIdx / S.fps, sec = Math.trunc(t);
    if (sec !== S.lastLogSec) {
      S.lastLogSec = sec;
      // written out with the zones placed when the file is downloaded
      S.csv.push({ frame: S.frameIdx, time: t.toFixed(2), zones: Object.fromEntries(roi.map(([n]) => [n, [inst[n].ped, inst[n].veh]])), fp, fv });
    }
  }
  return { inst, colors, boxes, fp, fv };
}

// ---- the detector (Detector::detect) -------------------------------------------------------------------------------------
async function detect(frame) {
  const W = frame.width, H = frame.height;
  const { raw, ms } = await model.run(frame, { decode: false });
  const { data, dims, lb } = raw, N = dims[2], nc = dims[1] - 4, gain = lb.r;
  // boxes at or below BoT-SORT's low threshold are never used, and in a greedy NMS they can only suppress boxes that
  // score lower still, so leaving them out changes nothing
  const thr = Math.max(p.conf, BOTSORT.trackLowThresh);
  const byCls = new Map();
  for (let n = 0; n < N; n++) {
    let best = -1, cls = -1;
    for (let c = 0; c < nc; c++) {
      const s = data[(4 + c) * N + n];
      if (s > best) [best, cls] = [s, c];
    }
    if (best <= thr) continue;
    const cx = data[n], cy = data[N + n], bw = data[2 * N + n], bh = data[3 * N + n];
    const x1 = Math.min(Math.max((cx - bw / 2 - lb.left) / gain, 0), W - 1), y1 = Math.min(Math.max((cy - bh / 2 - lb.top) / gain, 0), H - 1);
    const x2 = Math.min(Math.max((cx + bw / 2 - lb.left) / gain, 0), W - 1), y2 = Math.min(Math.max((cy + bh / 2 - lb.top) / gain, 0), H - 1);
    if (x2 <= x1 || y2 <= y1) continue;
    const X1 = Math.round(x1), Y1 = Math.round(y1), X2 = Math.round(x2), Y2 = Math.round(y2);
    (byCls.get(cls) || byCls.set(cls, []).get(cls)).push({ x: X1, y: Y1, w: X2 - X1, h: Y2 - Y1, score: best, cls });
  }
  // cv::dnn::NMSBoxes per class, classes in ascending order, on the integer boxes
  const t = f(p.iou), out = [];
  for (const cls of [...byCls.keys()].sort((a, b) => a - b)) {
    const kept = [];
    for (const b of byCls.get(cls).sort((a, b) => b.score - a.score)) {
      const ok = kept.every((k) => {
        const Aa = b.w * b.h, Ab = k.w * k.h;
        if (Aa + Ab <= 0) return false;
        const iw = Math.min(b.x + b.w, k.x + k.w) - Math.max(b.x, k.x), ih = Math.min(b.y + b.h, k.y + k.h) - Math.max(b.y, k.y);
        const I = iw > 0 && ih > 0 ? iw * ih : 0;
        return f(1 - f(1 - I / (Aa + Ab - I))) <= t;
      });
      if (ok) kept.push(b);
    }
    for (const b of kept) out.push({ tlwh: [b.x, b.y, b.w, b.h], score: b.score, cls: b.cls });
  }
  return { dets: out, ms };
}

// ---- the frame loop ----------------------------------------------------------------------------------------------------------
const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), restart: $("#restart") },
  maxWidth: 3840,
  emptyText: "Open a video of a crossing or a street",
  draw: true,
  waitFor: () => (placedRoi().length ? null : "Pick a zone in the Zones table, then click at least 3 of its corners on the video."),
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ width, height, seek, restart }) => {
    S?.tracker?.dispose();
    // a new video: its zones are placed on it from the start
    if (!seek && !restart) setRoi(emptyRoi());
    S = newState(width, height);
    last = null;
    emptyPanel(width);
    layout();
  },
  onShapes: (sh) => {
    const z = roi.find(([n]) => n === sh.key);
    if (z) z[1] = sh.points;
    showConfig();
    zoneTable();
  },
  onActive: (key) => pickZone(key),
  onFrame: async ({ frame, t, kind, refresh }) => {
    if (!model || !cv) return stage.vctx.drawImage(frame, 0, 0);
    if (!placedRoi().length) {
      // no zone placed yet: the frame alone
      last = null;
      return render(frame);
    }
    if (refresh) {
      // a setting or a zone changed on a paused frame: draw again; a photo is run again when the detection changed
      if (kind === "image" && last?.key !== runKey()) {
        S.tracker.dispose();
        S = newState(S.W, S.H);
        S.frameIdx = 0;
        return step(frame);
      }
      if (last) last.result = analyze(last.tracks, false);
      return render(frame);
    }
    if (kind === "image") {
      // a photo is analysed from zero each time, e.g. after a zone changed
      S.tracker.dispose();
      S = newState(S.W, S.H);
    }
    S.fps = kind === "video" ? stage.fps : 30;
    const idx = kind === "video" ? Math.round(t * S.fps) : 0;
    if (p.stride > 1 && idx % p.stride) {
      // frames between processed ones: the project leaves them out, the page shows them with the last result
      S.frameIdx = idx;
      return render(frame, true);
    }
    S.frameIdx = idx;
    await step(frame);
  },
});

const runKey = () => `${p.conf}|${p.iou}|${p.size}`;

async function step(frame) {
  const { dets, ms } = await detect(frame);
  const t0 = performance.now();
  const img = stage.fctx.getImageData(0, 0, frame.width, frame.height), mat = cv.matFromImageData(img);
  S.tracker.setFrameRate(S.fps);
  const tracks = S.tracker.update(dets, mat).map((t) => ({ tid: t.trackId, cls: t.cls, box: t.tlbr() }));
  mat.delete();
  const trackMs = performance.now() - t0;
  S.processed++;
  last = { key: runKey(), tracks, dets: dets.length, ms, trackMs };
  last.result = analyze(tracks, true);
  render(frame);
}

function render(frame, stale = false) {
  const c = stage.vctx, W = frame.width, H = frame.height;
  c.drawImage(frame, 0, 0);
  const r = last?.result;
  if (r) {
    // drawCrosswalkMasks(): the frame blended with the crosswalk colours
    c.save();
    c.globalAlpha = p.alpha;
    for (const [n, poly] of roi) {
      if (!r.colors[n]) continue;
      c.fillStyle = css(r.colors[n]);
      c.beginPath();
      poly.forEach(([x, y], i) => (i ? c.lineTo(x + 0.5, y + 0.5) : c.moveTo(x + 0.5, y + 0.5)));
      c.closePath();
      c.fill();
    }
    c.restore();
    if (p.boxes && !stale) {
      c.lineWidth = 2;
      for (const [x1, y1, x2, y2, moving] of r.boxes) {
        c.strokeStyle = css(moving ? MOVING_COLOR : STATIONARY_COLOR);
        c.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
    }
  }
  if (!stale) {
    if (showPanel) emptyPanel(W, r?.inst);
    showStats(frame);
  }
}

function emptyPanel(W, inst) {
  const pc = $("#panel");
  if (pc.width !== W || pc.height !== PANEL_H) Object.assign(pc, { width: W, height: PANEL_H });
  drawPanel(pc.getContext("2d"), W, inst || zeroCounts());
}

// ---- side panel ---------------------------------------------------------------------------------------------------------------
const avgDwell = (n, cat) => {
  const d = [];
  for (const [k, v] of S.dwell) {
    const [z, tid, c] = k.split("|");
    if (z === n && c === cat) d.push([Number(tid), (v * p.stride) / S.fps]);
  }
  // summed in the order of the project's std::map, by track ID
  d.sort((a, b) => a[0] - b[0]);
  return d.length ? Math.round((d.reduce((s, [, x]) => s + x, 0) / d.length) * 100) / 100 : 0;
};

function showStats(frame) {
  const r = last?.result;
  $("#stats").innerHTML =
    `<dt>Frame</dt><dd>${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(2)} fps` : ""}</dd>` +
    (last ? `<dt>Detection</dt><dd>${last.ms.toFixed(0)} ms at ${p.size} px, ${model.backendName}</dd><dt>Tracking</dt><dd>${last.trackMs.toFixed(0)} ms, ${last.tracks.length} tracks</dd>` : "") +
    `<dt>Processing</dt><dd>${stage.kind === "video" && stage.rate ? `${stage.rate.toFixed(1)} frames/s` : "-"}</dd>`;
  zoneTable();
  const dist = (m) => [...m.keys()].sort().map((k) => `${k} ${m.get(k).size}`).join(", ") || "none yet";
  $("#totals").innerHTML =
    `<dt>Pedestrians</dt><dd><b data-total="ped">${S.framePed.size}</b> (${dist(S.personTypes)})</dd>` +
    `<dt>Vehicles</dt><dd><b data-total="veh">${S.frameVeh.size}</b> (${dist(S.vehicleTypes)})</dd>`;
  $("#csv").disabled = $("#json").disabled = !S.processed;
}

// the zones: a click on a row picks the zone that a click on the video adds a corner to
function zoneTable() {
  const r = last?.result;
  $("#zones").innerHTML =
    `<tr><th>Zone</th><th title="Pedestrians in the zone now">Ped.</th><th title="Vehicles in the zone now">Veh.</th><th title="Different pedestrians seen in the zone">Ped. seen</th><th title="Different vehicles seen in the zone">Veh. seen</th></tr>` +
    roi.map(([n, poly]) => {
      const on = n === activeZone ? " on" : "", note = ROI_REF.find(([m]) => m === n)[1];
      if (poly.length < 3)
        return `<tr data-zone="${n}" class="todo${on}" title="${note}"><td><span class="dot" style="background:${css(ZONE_COLORS[n])}"></span>${n}</td><td colspan="4">${poly.length ? `${poly.length} of 3 or more corners` : "not placed"}</td></tr>`;
      return `<tr data-zone="${n}" class="${on.trim()}" title="${note}"><td><span class="dot" style="background:${css(ZONE_COLORS[n])}"></span>${n}</td><td>${r ? r.inst[n].ped : 0}</td><td>${r ? r.inst[n].veh : 0}</td><td>${S.unique[n].ped.size}</td><td>${S.unique[n].veh.size}</td></tr>`;
    }).join("");
}
function pickZone(n) {
  activeZone = n;
  stage.setActive(n);
  zoneTable();
}
$("#zones").addEventListener("click", (e) => {
  const row = e.target.closest("tr[data-zone]");
  if (!row) return;
  if (!showZones) {
    showZones = $("#show-zones").checked = true;
    showZoneShapes();
  }
  pickZone(row.dataset.zone);
});

// ---- the project's output files ---------------------------------------------------------------------------------------------
const stem = () => (stage.label || "video").replace(/\.[^.]+$/, "");
const cppNum = (v) => String(Number(Number(v).toPrecision(6)));
function summaryJson() {
  const z = placedRoi().map(([n]) =>
    `    "${n}": {\n      "unique_pedestrian": ${S.unique[n].ped.size},\n      "unique_vehicle": ${S.unique[n].veh.size},\n` +
    `      "peak_instant_pedestrian": ${S.peak[n].ped},\n      "peak_instant_vehicle": ${S.peak[n].veh},\n` +
    `      "avg_dwell_sec_pedestrian": ${avgDwell(n, "ped").toFixed(2)},\n      "avg_dwell_sec_vehicle": ${avgDwell(n, "veh").toFixed(2)}\n    }`);
  const dist = (m) => [...m.keys()].sort().map((k) => `"${k}": ${m.get(k).size}`).join(", ");
  return `{\n  "video": "${stage.label || ""}",\n  "resolution": "${S.W}x${S.H}",\n  "fps": ${S.fps.toFixed(2)},\n  "processed_frames": ${S.processed},\n` +
    `  "analysis_duration_sec": ${(Math.max(0, S.frameIdx) / S.fps).toFixed(2)},\n  "model": "visdrone.onnx",\n  "conf": ${cppNum(p.conf)},\n  "iou": ${cppNum(p.iou)},\n` +
    `  "motion_thresh": ${cppNum(p.motionThresh)},\n  "motion_window": ${p.motionWindow},\n  "zones": {\n${z.join(",\n")}\n  },\n` +
    `  "frame_overall": {\n    "unique_pedestrian": ${S.framePed.size},\n    "unique_vehicle": ${S.frameVeh.size},\n` +
    `    "person_type_distribution": {${dist(S.personTypes)}},\n    "vehicle_type_distribution": {${dist(S.vehicleTypes)}}\n  }\n}\n`;
}
function download(name, text, type) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("#csv").addEventListener("click", () => {
  const zones = placedRoi().map(([n]) => n);
  const head = ["frame", "time_sec", ...zones.flatMap((n) => [`${n}_pedestrian`, `${n}_vehicle`]), "frame_pedestrian_instant", "frame_vehicle_instant"].join(",");
  const rows = S.csv.map((r) => [r.frame, r.time, ...zones.flatMap((n) => r.zones[n]), r.fp, r.fv].join(","));
  download(`${stem()}-timeseries.csv`, [head, ...rows].join("\r\n") + "\r\n", "text/csv");
});
$("#json").addEventListener("click", () => download(`${stem()}-summary.json`, summaryJson(), "application/json"));

// ---- zones on the picture ---------------------------------------------------------------------------------------------------
function setRoi(r) {
  roi = r;
  showZoneShapes();
  showConfig();
  zoneTable();
}
function showZoneShapes() {
  stage.setShapes(showZones ? roi.map(([n, poly]) => ({ key: n, points: poly, closed: true, label: n, color: css(ZONE_COLORS[n]) })) : []);
  stage.setActive(showZones ? activeZone : null);
}

// ---- layout: the dashboard above the frame, the two scaled together like the project's output video ----------------------
const mobile = matchMedia("(max-width: 760px)");
function layout() {
  const wrap = $("#wrap"), W = stage.width, H = stage.height, P = showPanel ? PANEL_H : 0;
  wrap.style.height = mobile.matches ? `${(wrap.clientWidth * (H + P)) / W}px` : "";
  const k = Math.min(wrap.clientWidth / W, wrap.clientHeight / (H + P));
  Object.assign($("#out").style, { width: `${W * k}px`, height: `${(H + P) * k}px` });
  Object.assign($("#panel").style, { height: `${P * k}px`, display: P ? "block" : "none" });
  Object.assign($("#pane .stage").style, { top: `${P * k}px`, height: `${H * k}px` });
  stage.drawOverlay();
}
new ResizeObserver(layout).observe($("#wrap"));
mobile.addEventListener("change", layout);

// ---- settings and main.cpp ----------------------------------------------------------------------------------------------------
const SLIDERS = { conf: 2, iou: 2, stride: 0, motionThresh: 1, motionWindow: 0, minMoving: 0, margin: 0, alpha: 2 };
const cppF = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v)) + "f";
const cppD = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
function showConfig() {
  for (const [k, d] of Object.entries(SLIDERS)) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = Number(p[k]).toFixed(d);
  }
  $("#boxes").checked = p.boxes;
  const W = stage.width, H = stage.height;
  const zones = placedRoi().map(([n, poly]) => {
    const note = ROI_REF.find(([m]) => m === n)[1];
    const pts = poly.map(([x, y]) => `{${x}, ${y}}`);
    const lines = [];
    for (let i = 0; i < pts.length; i += 7) lines.push(`            ${pts.slice(i, i + 7).join(", ")},`);
    return `        {"${n}", {  // ${note}\n${lines.join("\n")}\n        }},`;
  });
  $("#config").textContent = `// ----------------------------- Configuration -----------------------------
static const std::string VIDEO_PATH = "Vehicle-and-Pedestrian-Traffic.mp4";
static const std::string MODEL_PATH = "visdrone.onnx"; // Ultralytics YOLO26x, 50 epochs on VisDrone, mAP50 61.8% (ONNX export of visdrone.pt, for OpenCV's DNN module)
static const float CONF_THRESHOLD = ${cppF(p.conf)};   // low value feeds BoT-SORT's low-score matching, a new track opens above ~0.25
static const float IOU_THRESHOLD = ${cppF(p.iou)};    // NMS IoU threshold; recommended for crowding with a fine-tuned model
static const int IMG_SIZE = ${p.size};           // the model was trained at imgsz=1280, keeping the same value is recommended
static const int STRIDE = ${p.stride};                // process every Nth frame (>1 speeds up but weakens ID continuity)
static const double MOTION_THRESH = ${cppD(p.motionThresh)};    // pixel displacement over the motion window above which an object is moving
static const size_t MOTION_WINDOW = ${p.motionWindow};      // number of recent processed frames used to judge motion (stationary = green)
static const int MIN_MOVING_PEDESTRIANS = ${p.minMoving}; // crosswalk mask triggers once this many moving pedestrians are inside it
static const int PEDESTRIAN_OVERRIDE_MARGIN = ${p.margin}; // crosswalk mask forces blue (never red) once pedestrian count
                                                  // exceeds motorized vehicle count by at least this many, in that zone

// Reference resolution used to scale the ROI polygons for non-standard video sizes
static const int REF_W = ${W}, REF_H = ${H};

static ROIMap makeRoi() {
    return {
${zones.length ? zones.join("\n") : "        // click the corners of the zones on the video"}
    };
}

static const double CROSSWALK_MASK_ALPHA = ${cppD(p.alpha)};               // opacity of the crosswalk fill
static const bool SHOW_BOXES = ${p.boxes}; // draw each tracked object's moving/stationary box`;
}
for (const k of Object.keys(SLIDERS))
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    showConfig();
    stage.refresh();
  });
$("#boxes").addEventListener("change", (e) => {
  p.boxes = e.target.checked;
  showConfig();
  stage.refresh();
});
$("#show-zones").addEventListener("change", (e) => {
  showZones = e.target.checked;
  showZoneShapes();
});
$("#show-panel").addEventListener("change", (e) => {
  showPanel = e.target.checked;
  layout();
  stage.refresh();
});
$("#del-point").addEventListener("click", () => stage.deletePoint());
$("#clear-zone").addEventListener("click", () => stage.clearShape(activeZone));
$("#clear-zones").addEventListener("click", () => {
  for (const [, poly] of roi) poly.length = 0;
  showConfig();
  zoneTable();
  stage.shapesChanged();
});
$("#reset").addEventListener("click", () => {
  Object.assign(p, structuredClone(CONFIG));
  document.querySelectorAll("[data-size]").forEach((x) => x.classList.toggle("on", Number(x.dataset.size) === p.size));
  model?.resize(p.size);
  showConfig();
  stage.refresh();
});
document.querySelectorAll("[data-size]").forEach((b) =>
  b.addEventListener("click", async () => {
    if (!model) return;
    document.querySelectorAll("[data-size]").forEach((x) => x.classList.toggle("on", x === b));
    await model.busy;
    p.size = Number(b.dataset.size);
    model.resize(p.size);
    showConfig();
    stage.refresh();
  }),
);
copyButton($("#copy"), $("#config"));

setRoi(emptyRoi());
S = newState(stage.width, stage.height);
emptyPanel(stage.width);
layout();
try {
  const cvReady = loadCV();
  model = await loadModel("visdrone-yolo26n.onnx", { status: $("#status"), bar: $("#bar"), label: "the VisDrone model", size: p.size, linear: true });
  $("#status").textContent = "Loading OpenCV.js…";
  cv = await cvReady;
  S = newState(stage.width, stage.height);
  $("#status").textContent = stage.kind && !placedRoi().length ? stage.waitFor() : `Ready (${model.backendName}). Open a video of a crossing or a street, then click its zones on it.`;
  window.demoReady = true;
  stage.refresh();
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
