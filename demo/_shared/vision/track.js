// A compact ByteTrack (Zhang et al., 2022) for the demos: two-stage IoU matching, first with confident detections,
// then with the low-confidence ones, so that a vehicle that is briefly hard to see keeps its ID.
// Motion: a constant-velocity alpha-beta filter on the box centre and size, stepped by the real time between frames,
// so frames that are skipped while a slow device catches up do not break the tracks.
import { iou } from "./yolo.js";

const STATE = { NEW: 0, TRACKED: 1, LOST: 2 };

class Track {
  constructor(det, t) {
    this.state = STATE.NEW;
    this.id = 0;
    this.hits = 1;
    this.lastSeen = t;
    this.cls = det.cls;
    this.score = det.score;
    this.det = det;
    const [cx, cy, w, h] = cxcywh(det);
    this.x = [cx, cy, w, h];
    this.v = [0, 0, 0, 0];
    this.pred = { ...det };
  }
  predict(dt) {
    const p = this.x.map((x, i) => x + this.v[i] * dt);
    p[2] = Math.max(1, p[2]);
    p[3] = Math.max(1, p[3]);
    this.pred = { x1: p[0] - p[2] / 2, y1: p[1] - p[3] / 2, x2: p[0] + p[2] / 2, y2: p[1] + p[3] / 2 };
    this._p = p;
  }
  update(det, t, dt) {
    const z = cxcywh(det);
    const a = 0.75, b = 0.25;
    for (let i = 0; i < 4; i++) {
      const r = z[i] - this._p[i];
      this.x[i] = this._p[i] + a * r;
      this.v[i] = 0.7 * this.v[i] + (b * r) / Math.max(dt, 1 / 120);
    }
    this.det = det;
    this.cls = det.cls;
    this.score = det.score;
    this.lastSeen = t;
    this.hits++;
  }
}

const cxcywh = (b) => [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, b.x2 - b.x1, b.y2 - b.y1];

// greedy matching on IoU, highest overlap first
function match(tracks, dets, minIou) {
  const pairs = [];
  tracks.forEach((tr, i) => dets.forEach((d, j) => {
    const o = iou(tr.pred, d);
    if (o > minIou) pairs.push([o, i, j]);
  }));
  pairs.sort((a, b) => b[0] - a[0]);
  const ti = new Set(), dj = new Set(), out = [];
  for (const [, i, j] of pairs) {
    if (ti.has(i) || dj.has(j)) continue;
    ti.add(i);
    dj.add(j);
    out.push([tracks[i], dets[j]]);
  }
  return { matches: out, tracks: tracks.filter((_, i) => !ti.has(i)), dets: dets.filter((_, j) => !dj.has(j)) };
}

export class ByteTrack {
  // defaults of Ultralytics' bytetrack.yaml: track_high_thresh 0.25, track_low_thresh 0.1, new_track_thresh 0.25,
  // match_thresh 0.8 (IoU above 0.2), track_buffer 30 frames (here 1 s)
  constructor({ high = 0.25, low = 0.1, newTrack = 0.25, matchIou = 0.2, lowIou = 0.5, newIou = 0.3, lostSeconds = 1 } = {}) {
    Object.assign(this, { high, low, newTrack, matchIou, lowIou, newIou, lostSeconds });
    this.reset();
  }
  reset() {
    this.tracks = [];
    this.nextId = 1;
    this.lastT = null;
    this.frames = 0;
  }
  // dets: [{x1, y1, x2, y2, score, cls}], t: time of the frame in seconds
  // returns the confirmed tracks seen in this frame: [{ id, x1, y1, x2, y2, score, cls, track }]
  update(dets, t) {
    const dt = this.lastT == null ? 1 / 30 : Math.max(1 / 240, Math.min(1, t - this.lastT));
    this.lastT = t;
    this.frames++;
    for (const tr of this.tracks) tr.predict(dt);
    const highs = dets.filter((d) => d.score >= this.high);
    const lows = dets.filter((d) => d.score >= this.low && d.score < this.high);
    const confirmed = this.tracks.filter((tr) => tr.state !== STATE.NEW);
    const fresh = this.tracks.filter((tr) => tr.state === STATE.NEW);
    const seen = new Set();

    // 1. confirmed tracks with confident detections
    const m1 = match(confirmed, highs, this.matchIou);
    for (const [tr, d] of m1.matches) {
      tr.update(d, t, dt);
      tr.state = STATE.TRACKED;
      seen.add(tr);
    }
    // 2. tracks still visible in the last frame with low-confidence detections
    const m2 = match(m1.tracks.filter((tr) => tr.state === STATE.TRACKED), lows, this.lowIou);
    for (const [tr, d] of m2.matches) {
      tr.update(d, t, dt);
      seen.add(tr);
    }
    for (const tr of confirmed) if (!seen.has(tr)) tr.state = STATE.LOST;
    // 3. tracks started in the last frame with the remaining confident detections
    const m3 = match(fresh, m1.dets, this.newIou);
    for (const [tr, d] of m3.matches) {
      tr.update(d, t, dt);
      tr.state = STATE.TRACKED;
      tr.id = this.nextId++;
      seen.add(tr);
    }
    const dropped = new Set(m3.tracks);
    // 4. new tracks; on the very first frame they are confirmed at once, as in ByteTrack
    for (const d of m3.dets) {
      if (d.score < this.newTrack) continue;
      const tr = new Track(d, t);
      tr.predict(0);
      if (this.frames === 1) {
        tr.state = STATE.TRACKED;
        tr.id = this.nextId++;
        seen.add(tr);
      }
      this.tracks.push(tr);
    }
    this.tracks = this.tracks.filter((tr) => !dropped.has(tr) && !(tr.state === STATE.LOST && t - tr.lastSeen > this.lostSeconds));
    return this.tracks
      .filter((tr) => seen.has(tr))
      .map((tr) => ({ id: tr.id, x1: tr.det.x1, y1: tr.det.y1, x2: tr.det.x2, y2: tr.det.y2, score: tr.score, cls: tr.cls, track: tr }));
  }
}
