// Parking-Lot-Occupancy-and-Vehicle-Trajectory-Prediction-System.py in the browser, function by function: slot
// extraction from the reference frame, curb zones, stabilization, slot occupancy, OC-SORT vehicle tracking and path
// prediction. OpenCV.js does the image work the project does with cv2; the numpy and scipy steps are written out with
// their own rounding, tie and summation rules (Python's round(), np.percentile, scipy's find_peaks and
// linear_sum_assignment), so the same frame and detections give the same slots, states and tracks.
// Images are { data: RGBA bytes, width, height }; masks are Uint8Array, row by row. cv is OpenCV.js.

export const config = {
  MODEL_PATH: "visdrone.pt",
  VEHICLE_CLASSES: ["car", "van", "truck"],
  IMG_SIZE: 1280,
  CONF_THRESH: 0.3,
  SLOT_CONF_THRESH: 0.25,
  MAX_DET: 2000,
  REF_FRAME: 0,
  TOPHAT_KERNEL: 9,
  LINE_THRESH: 40,
  HOR_KERNEL: 15,
  VER_KERNEL: 31,
  MAX_SKEW_DEG: 15.0,
  PEAK_HEIGHT: 0.06,
  GAP_TOL: 0.22,
  MAX_MISSING: 3,
  MAX_MISSING_COVERED: 6,
  COVERED_FRAC: 0.4,
  MIN_GROUP: 3,
  MIN_LINE_STRENGTH: 0.6,
  EXTRAPOLATE: 2,
  CAR_COVER: 0.4,
  ISLAND_FRAC: 0.25,
  HATCH_FRAC: 0.12,
  PAINT_ROW_FRAC: 0.2,
  PAINT_SLOT_FRAC: 0.4,
  IRREGULAR_MIN: 0.85,
  IRREGULAR_MAX: 1.45,
  EDGE_MIN_VISIBLE: 0.6,
  OVERLAP_THRESH: 0.3,
  EMA_ALPHA: 0.35,
  ON_THRESH: 0.6,
  OFF_THRESH: 0.35,
  CROSSWISE_CLASSES: ["truck", "bus"],
  CROSSWISE_ASPECT: 1.5,
  CROSSWISE_OVERLAP: 0.2,
  CURB_EXCLUDE: true,
  CURB_LANE_GAP: 1.0,
  CURB_ISLAND_FRAC: 0.3,
  CURB_ISLAND_GAP: 6,
  CURB_ISLAND_START: 1.0,
  CURB_MAX_EXTENT: 5.0,
  CURB_MIN_WIDTH: 15,
  STAB_SCALE: 0.5,
  STAB_POINTS: 2000,
  TRACK_HIGH_THRESH: 0.25,
  TRACK_LOW_THRESH: 0.1,
  MATCH_IOU_HIGH: 0.2,
  MATCH_IOU_LOW: 0.4,
  OCM_WEIGHT: 0.2,
  OCM_DELTA_T: 3,
  NEW_TRACK_IOU: 0.5,
  BOX_SIZE_ALPHA: 0.5,
  MAX_MISSED: 12,
  KF_PROCESS_NOISE: 0.05,
  KF_MEASURE_NOISE: 1.5,
  MIN_TRACK_AGE: 8,
  MOVE_ON_SPEED: 0.5,
  MOVE_OFF_SPEED: 0.25,
  MOVE_WINDOW: 15,
  MOVE_MIN_DISPLACEMENT: 5.0,
  PREDICT_SECONDS: 2.0,
  HEADING_WINDOW: 30,
  YAW_RATE_ALPHA: 0.3,
  YAW_DEADBAND_DEG: 10.0,
  MAX_YAW_RATE_DEG: 90.0,
  YAW_DECAY: 0.97,
  PREDICT_TARGET_SLOT: true,
  TARGET_SLOT_DIST: 0.6,
  SLOT_WIDTH_M: 2.5,
  COLOR_OCCUPIED: [40, 40, 235],
  COLOR_EMPTY: [60, 220, 60],
  ALPHA_OCCUPIED: 0.4,
  ALPHA_EMPTY: 0.22,
  SHOW_SLOT_BORDERS: true,
  BORDER_ALPHA: 0.5,
  SHOW_SLOT_IDS: false,
  SHOW_BOXES: false,
  TRACK_COLOR: [255, 80, 0],
  TRAIL_LENGTH: 45,
  DOT_SPACING: 9.0,
  INPUT_VIDEO: "Aerial-Parking-Lot.mp4",
  TIMESERIES_CSV: "Parking-Lot-Occupancy-timeseries.csv",
  TRACKS_CSV: "Parking-Lot-Vehicle-Tracks.csv",
  SUMMARY_JSON: "Parking-Lot-Occupancy-summary.json",
};

// the VisDrone model's classes
export const NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"];

// ---- numpy and Python arithmetic ------------------------------------------------------------------------------------
const fr = Math.fround;
const DEG = 180 / Math.PI, RAD = Math.PI / 180;

// np.hypot as the C library computes it, sqrt(fma(small, small, big * big)), with the fma done in double-double
const SPLIT = 134217729;
function twoProd(a, b) {
  const p = a * b, c = SPLIT * a, ah = c - (c - a), al = a - ah, d = SPLIT * b, bh = d - (d - b), bl = b - bh;
  return [p, ((ah * bh - p) + ah * bl + al * bh) + al * bl];
}
export function hypot(x, y) {
  let p = Math.abs(x), q = Math.abs(y);
  if (q > p) [p, q] = [q, p];
  if (p === 0 || !Number.isFinite(p)) return Math.hypot(x, y);
  const s = p * p, [qh, ql] = twoProd(q, q), sh = qh + s, bb = sh - qh, sl = (qh - (sh - bb)) + (s - bb);
  return Math.sqrt(sh + (sl + ql));
}

// Python's round() and numpy's rint: a half goes to the even neighbour
export const pyRound = (v) => {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};

// f"{x:.{d}f}": the exact value of the double, a half to the even digit, "-0.0" kept
export function pyFixed(x, d) {
  if (!Number.isFinite(x)) return String(x);
  const neg = x < 0 || Object.is(x, -0);
  const exact = Math.abs(x).toFixed(100);
  const dot = exact.indexOf(".");
  const rest = exact.slice(dot + 1 + d);
  let out;
  if (/^50*$/.test(rest)) {
    // an exact tie: keep the even digit
    const head = exact.slice(0, dot + 1 + d).replace(".", "").replace(/^0+(?=\d)/, "");
    let n = BigInt(head || "0");
    if (n % 2n === 1n) n += 1n;
    const s = n.toString().padStart(d + 1, "0");
    out = d ? `${s.slice(0, s.length - d)}.${s.slice(s.length - d)}` : s;
  } else out = Math.abs(x).toFixed(d);
  return (neg ? "-" : "") + out;
}

// round(x, d) on a Python float (correctly rounded), and on a numpy float (scaled, rint, scaled back)
export const pyRoundN = (x, d) => Number(pyFixed(x, d));
export const npRoundN = (x, d) => pyRound(x * 10 ** d) / 10 ** d;

// repr() of a Python float, as json.dump writes it
export function pyRepr(x) {
  if (!Number.isFinite(x)) return x > 0 ? "Infinity" : x < 0 ? "-Infinity" : "NaN";
  if (Number.isInteger(x) && Math.abs(x) < 1e16) return x.toFixed(1);
  const a = Math.abs(x);
  if (a >= 1e16 || a < 1e-4) {
    const [m, e] = x.toExponential().split("e");
    const n = Number(e);
    return `${m}e${n < 0 ? "-" : "+"}${String(Math.abs(n)).padStart(2, "0")}`;
  }
  return String(x);
}

function median(values) {
  const s = Float64Array.from(values).sort(), n = s.length;
  if (!n) return NaN;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// np.percentile(values, q), "linear" method
function percentile(values, q) {
  const s = Float64Array.from(values).sort(), n = s.length;
  const vi = (n - 1) * (q / 100);
  let lo = Math.floor(vi), hi = lo + 1;
  if (vi >= n - 1) lo = hi = n - 1;
  else if (vi < 0) lo = hi = 0;
  const g = vi - lo, a = s[lo], b = s[hi], diff = b - a;
  return g >= 0.5 ? b - diff * (1 - g) : a + diff * g;
}

// a[start:stop] of Python on an axis of length n, as [from, to)
function pySlice(start, stop, n) {
  const s = start < 0 ? Math.max(0, start + n) : Math.min(start, n);
  const e = stop < 0 ? Math.max(0, stop + n) : Math.min(stop, n);
  return [s, Math.max(s, e)];
}

// np.convolve(x, kernel, "same") with a symmetric kernel, summed left to right as numpy does
function convolveSame(x, k) {
  const n = x.length, m = k.length, left = m >> 1, out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < m; j++) {
      const p = i - left + j;
      if (p >= 0 && p < n) s += x[p] * k[j];
    }
    out[i] = s;
  }
  return out;
}

// numpy's pairwise sum of float32 values, accumulated in float32
function pairwiseF32(a, off, n, stride) {
  if (n < 8) {
    let res = fr(0);
    for (let i = 0; i < n; i++) res = fr(res + a[off + i * stride]);
    return res;
  }
  if (n <= 128) {
    const r = [];
    for (let j = 0; j < 8; j++) r[j] = a[off + j * stride];
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] = fr(r[j] + a[off + (i + j) * stride]);
    let res = fr(fr(fr(r[0] + r[1]) + fr(r[2] + r[3])) + fr(fr(r[4] + r[5]) + fr(r[6] + r[7])));
    for (; i < n; i++) res = fr(res + a[off + i * stride]);
    return res;
  }
  let n2 = Math.trunc(n / 2);
  n2 -= n2 % 8;
  return fr(pairwiseF32(a, off, n2, stride) + pairwiseF32(a, off + n2 * stride, n - n2, stride));
}

// np.polyfit(x, y, 1)[0]: the slope of the least-squares line
function slope(xs, ys) {
  const n = xs.length;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) (mx += xs[i]), (my += ys[i]);
  mx /= n;
  my /= n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) (sxy += (xs[i] - mx) * (ys[i] - my)), (sxx += (xs[i] - mx) ** 2);
  return sxy / sxx;
}

// np.polyfit(t, y, 2): [a, b, c] of a t^2 + b t + c, by Householder QR of the column-scaled Vandermonde matrix
function polyfit2(t, y) {
  const n = t.length, A = [[], [], []];
  for (let i = 0; i < n; i++) (A[0][i] = t[i] * t[i]), (A[1][i] = t[i]), (A[2][i] = 1);
  const scale = A.map((c) => Math.sqrt(c.reduce((s, v) => s + v * v, 0)));
  for (let j = 0; j < 3; j++) for (let i = 0; i < n; i++) A[j][i] /= scale[j];
  const b = Float64Array.from(y);
  for (let j = 0; j < 3; j++) {
    let norm = 0;
    for (let i = j; i < n; i++) norm += A[j][i] ** 2;
    norm = Math.sqrt(norm);
    const alpha = A[j][j] > 0 ? -norm : norm, v = new Float64Array(n);
    for (let i = j; i < n; i++) v[i] = A[j][i];
    v[j] -= alpha;
    let vv = 0;
    for (let i = j; i < n; i++) vv += v[i] ** 2;
    if (vv === 0) continue;
    for (let c = j; c < 3; c++) {
      let d = 0;
      for (let i = j; i < n; i++) d += v[i] * A[c][i];
      for (let i = j; i < n; i++) A[c][i] -= (2 * d * v[i]) / vv;
    }
    let d = 0;
    for (let i = j; i < n; i++) d += v[i] * b[i];
    for (let i = j; i < n; i++) b[i] -= (2 * d * v[i]) / vv;
  }
  const x = [0, 0, 0];
  for (let j = 2; j >= 0; j--) {
    let s = b[j];
    for (let c = j + 1; c < 3; c++) s -= A[c][j] * x[c];
    x[j] = s / A[j][j];
  }
  return x.map((v, j) => v / scale[j]);
}

// scipy.signal.find_peaks(x, height=height, distance=distance): plateau midpoints, then the height condition, then
// the distance condition, highest peaks first
function findPeaks(x, height, distance) {
  const n = x.length, peaks = [];
  let i = 1;
  const iMax = n - 1;
  while (i < iMax) {
    if (x[i - 1] < x[i]) {
      let ahead = i + 1;
      while (ahead < iMax && x[ahead] === x[i]) ahead++;
      if (x[ahead] < x[i]) {
        peaks.push((i + ahead - 1) >> 1);
        i = ahead;
      }
    }
    i++;
  }
  const p = peaks.filter((k) => x[k] >= height);
  const dist = Math.ceil(distance), keep = new Uint8Array(p.length).fill(1);
  const order = p.map((_, k) => k).sort((a, b) => x[p[a]] - x[p[b]] || a - b);
  for (let i = p.length - 1; i >= 0; i--) {
    const j = order[i];
    if (!keep[j]) continue;
    for (let k = j - 1; k >= 0 && p[j] - p[k] < dist; k--) keep[k] = 0;
    for (let k = j + 1; k < p.length && p[k] - p[j] < dist; k++) keep[k] = 0;
  }
  return p.filter((_, k) => keep[k]);
}

// ---- OpenCV.js helpers ----------------------------------------------------------------------------------------------
function matU8(cv, arr, w, h) {
  const m = new cv.Mat(h, w, cv.CV_8UC1);
  m.data.set(arr);
  return m;
}

// morphologyEx / dilate with a rectangle (kw x kh), an ellipse, or a given 0/1 kernel (rows of kw values)
function morph(cv, src, w, h, op, kernel) {
  const s = matU8(cv, src, w, h), d = new cv.Mat();
  let k;
  if (kernel.ellipse) k = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(kernel.w, kernel.h));
  else if (kernel.data) k = cv.matFromArray(kernel.h, kernel.w, cv.CV_8UC1, kernel.data);
  else k = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(kernel.w, kernel.h));
  if (op === "dilate") cv.dilate(s, d, k);
  else cv.morphologyEx(s, d, op, k);
  const out = new Uint8Array(d.data);
  s.delete();
  d.delete();
  k.delete();
  return out;
}

// warpAffine of a mask or an RGBA image
function warp(cv, src, w, h, channels, M, nw, nh, interp) {
  const s = new cv.Mat(h, w, channels === 4 ? cv.CV_8UC4 : cv.CV_8UC1), d = new cv.Mat();
  s.data.set(src);
  const m = cv.matFromArray(2, 3, cv.CV_64FC1, M.flat());
  cv.warpAffine(s, d, m, new cv.Size(nw, nh), interp, cv.BORDER_CONSTANT, new cv.Scalar());
  const out = new Uint8Array(d.data);
  s.delete();
  d.delete();
  m.delete();
  return out;
}

// cv2.cvtColor(img, COLOR_BGR2HSV) of an RGBA image: [H, S, V] planes
function hsvPlanes(cv, rgba, w, h) {
  const s = new cv.Mat(h, w, cv.CV_8UC4), rgb = new cv.Mat(), hsv = new cv.Mat();
  s.data.set(rgba);
  cv.cvtColor(s, rgb, cv.COLOR_RGBA2RGB);
  cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
  const d = hsv.data, n = w * h, H = new Uint8Array(n), S = new Uint8Array(n), V = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 3) (H[i] = d[j]), (S[i] = d[j + 1]), (V[i] = d[j + 2]);
  s.delete();
  rgb.delete();
  hsv.delete();
  return [H, S, V];
}

// cv2.getRotationMatrix2D
function rotMat(cx, cy, angle, scale = 1) {
  const a = angle * (Math.PI / 180), alpha = Math.cos(a) * scale, beta = Math.sin(a) * scale;
  return [[alpha, beta, (1 - alpha) * cx - beta * cy], [-beta, alpha, beta * cx + (1 - alpha) * cy]];
}

// cv2.invertAffineTransform
function invertAffine(M) {
  let D = M[0][0] * M[1][1] - M[0][1] * M[1][0];
  D = D !== 0 ? 1 / D : 0;
  const A11 = M[1][1] * D, A22 = M[0][0] * D, A12 = -M[0][1] * D, A21 = -M[1][0] * D;
  return [[A11, A12, -A11 * M[0][2] - A12 * M[1][2]], [A21, A22, -A21 * M[0][2] - A22 * M[1][2]]];
}

const applyAffine = (M, x, y) => [x * M[0][0] + y * M[0][1] + M[0][2], x * M[1][0] + y * M[1][1] + M[1][2]];

// ---- slot extraction ----------------------------------------------------------------------------------------------------
// boxes_to_mask(): boxes [x1, y1, x2, y2] as filled rectangles, shrunk by `shrink` px
function boxesToMask(w, h, boxes, shrink = 3) {
  const m = new Uint8Array(w * h);
  for (const b of boxes) {
    const [x1, y1, x2, y2] = b.map(pyRound);
    const [ys, ye] = pySlice(Math.max(0, y1 + shrink), Math.max(0, y2 - shrink + 1), h);
    const [xs, xe] = pySlice(Math.max(0, x1 + shrink), Math.max(0, x2 - shrink + 1), w);
    for (let y = ys; y < ye; y++) m.fill(1, y * w + xs, y * w + xe);
  }
  return m;
}

// line_masks(): top-hat of max(R, G, B), vehicles masked out, horizontal and vertical line segments
function lineMasks(cv, rgba, w, h, boxes) {
  const v = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < v.length; i++, j += 4) v[i] = Math.max(rgba[j], rgba[j + 1], rgba[j + 2]);
  const top = morph(cv, v, w, h, cv.MORPH_TOPHAT, { w: config.TOPHAT_KERNEL, h: config.TOPHAT_KERNEL });
  const raw = new Uint8Array(w * h), clean = new Uint8Array(w * h), cars = boxesToMask(w, h, boxes);
  for (let i = 0; i < raw.length; i++) (raw[i] = top[i] > config.LINE_THRESH ? 1 : 0), (clean[i] = raw[i] & (1 - cars[i]));
  const hor = morph(cv, clean, w, h, cv.MORPH_OPEN, { w: config.HOR_KERNEL, h: 1 });
  const ver = morph(cv, clean, w, h, cv.MORPH_OPEN, { w: 1, h: config.VER_KERNEL });
  return { raw, clean, hor, ver };
}

// np.arange(start, stop, step) of floats, as numpy fills it
function arange(start, stop, step) {
  const n = Math.ceil((stop - start) / step), out = [start];
  if (n > 1) {
    const second = start + step, delta = second - start;
    out.push(second);
    for (let i = 2; i < n; i++) out.push(start + i * delta);
  }
  return out.slice(0, Math.max(0, n));
}

// estimate_skew(): the rotation that makes the slot dividers horizontal
function estimateSkew(cv, clean, W, H) {
  const c255 = matU8(cv, clean.map((v) => v * 255), W, H), small8 = new cv.Mat(), small = new cv.Mat();
  cv.resize(c255, small8, new cv.Size(0, 0), 0.5, 0.5, cv.INTER_AREA);
  small8.convertTo(small, cv.CV_32F);
  const w = small.cols, h = small.rows, out = new cv.Mat(), sq = new Float32Array(h);
  const score = (a) => {
    const m = cv.matFromArray(2, 3, cv.CV_64FC1, rotMat(w / 2, h / 2, a).flat());
    cv.warpAffine(small, out, m, new cv.Size(w, h));
    m.delete();
    const d = out.data32F;
    for (let y = 0; y < h; y++) {
      const s = pairwiseF32(d, y * w, w, 1);
      sq[y] = fr(s * s);
    }
    return pairwiseF32(sq, 0, h, 1);
  };
  const best = (angles) => {
    let b = angles[0], bs = score(b);
    for (const a of angles.slice(1)) {
      const s = score(a);
      if (s > bs) (b = a), (bs = s);
    }
    return b;
  };
  const coarse = best(arange(-config.MAX_SKEW_DEG, config.MAX_SKEW_DEG + 1e-6, 1.0));
  let angle = best(arange(coarse - 1.0, coarse + 1.0 + 1e-6, 0.1));
  [c255, small8, small, out].forEach((m) => m.delete());

  // fine refinement: fit lines to the divider segments until the residual slope is about 0
  for (let it = 0; it < 3; it++) {
    const rot = warp(cv, clean, W, H, 1, rotMat(W / 2, H / 2, angle), W, H, cv.INTER_NEAREST);
    const hor = morph(cv, rot, W, H, cv.MORPH_OPEN, { w: 15, h: 1 });
    const src = matU8(cv, hor, W, H), lab = new cv.Mat(), st = new cv.Mat(), cen = new cv.Mat();
    const n = cv.connectedComponentsWithStats(src, lab, st, cen);
    const L = lab.data32S, S = st.data32S, slopes = [];
    for (let i = 1; i < n; i++) {
      const x = S[i * 5], y = S[i * 5 + 1], bw = S[i * 5 + 2], bh = S[i * 5 + 3];
      if (bw >= 40 && bh <= 7) {
        const xs = [], ys = [];
        for (let yy = 0; yy < bh; yy++) for (let xx = 0; xx < bw; xx++) if (L[(y + yy) * W + x + xx] === i) (ys.push(yy), xs.push(xx));
        slopes.push(slope(xs, ys));
      }
    }
    [src, lab, st, cen].forEach((m) => m.delete());
    if (slopes.length < 10) break;
    const residual = Math.atan(median(slopes)) * DEG;
    angle += residual;
    if (Math.abs(residual) < 0.01) break;
  }
  return angle;
}

// rotation_matrix(): rotate the image without cropping
function rotationMatrix(w, h, angle) {
  const M = rotMat(w / 2, h / 2, angle);
  const cos = Math.abs(M[0][0]), sin = Math.abs(M[0][1]);
  const nw = pyRound(h * sin + w * cos), nh = pyRound(h * cos + w * sin);
  M[0][2] += nw / 2 - w / 2;
  M[1][2] += nh / 2 - h / 2;
  return { M, nw, nh };
}

// find_runs(): parking lanes as plateaus of the horizontal line histogram
function findRuns(hor, w, h) {
  const col = new Float64Array(w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) col[x] += hor[y * w + x];
  const hx = convolveSame(col, [0.2, 0.2, 0.2, 0.2, 0.2]);
  const nz = hx.filter((v) => v > 0);
  if (!nz.length) return { runs: [], hx };
  const thr = 0.15 * percentile(nz, 95), runs = [];
  for (let i = 0; i < w; ) {
    if (hx[i] > thr) {
      let j = i;
      while (j < w && hx[j] > thr) j++;
      runs.push([i, j - 1]);
      i = j;
    } else i++;
  }
  return { runs, hx };
}

// lane_profile(): the fraction of the lane width covered by divider lines, per row, widened by one row each way
function laneProfile(hor, w, h, a, b) {
  const [xs, xe] = pySlice(a, b + 1, w), n = xe - xs, prof = new Float64Array(h);
  for (let y = 0; y < h; y++) {
    let c = 0;
    for (let x = xs; x < xe; x++) c += hor[y * w + x];
    prof[y] = c / n;
  }
  const out = new Float64Array(h);
  for (let y = 0; y < h; y++) out[y] = Math.max(prof[y], prof[(y - 1 + h) % h], prof[(y + 1) % h]);
  return out;
}

// subpixel_peaks(): divider peaks at the centroid of 5 rows
function subpixelPeaks(prof, height, distance) {
  const peaks = findPeaks(prof, height, Math.max(1, Math.trunc(distance)));
  return peaks.map((y) => {
    const lo = Math.max(0, y - 2), hi = Math.min(prof.length, y + 3);
    let num = 0, den = 0;
    for (let i = lo; i < hi; i++) num += prof[i] * i;
    for (let i = lo; i < hi; i++) den += prof[i];
    return num / den;
  });
}

const diff = (a) => a.slice(1).map((v, i) => v - a[i]);

// estimate_pitch(): the distance between dividers, from all lanes
function estimatePitch(hor, w, h, runs) {
  const diffs = [];
  for (const [a, b] of runs) for (const d of diff(subpixelPeaks(laneProfile(hor, w, h, a, b), config.PEAK_HEIGHT, 8))) if (d > 8 && d < 200) diffs.push(d);
  if (!diffs.length) throw new Error("No parking divider lines were found.");
  const hist = new Array(192).fill(0);
  for (const d of diffs) hist[Math.min(191, Math.floor(d - 8))]++;
  const k = [1, 2, 3, 2, 1];
  let best = -1, idx = 0;
  for (let i = 0; i < 192; i++) {
    let s = 0;
    for (let j = 0; j < 5; j++) {
      const p = i - 2 + j;
      if (p >= 0 && p < 192) s += hist[p] * k[j];
    }
    if (s > best) (best = s), (idx = i);
  }
  const mode = 8 + idx + 0.5;
  return median(diffs.filter((d) => Math.abs(d - mode) < 0.2 * mode));
}

// split_lanes(): lane edges, double rows split at the painted centre line
function splitLanes(runs, hx, ver, w, h, pitch) {
  const lanes = [];
  for (const [a, b] of runs) {
    if (b - a < 1.2 * pitch) continue;
    const part = hx.slice(a, b + 1), m = 0.35 * median(part);
    let first = -1, last = -1;
    part.forEach((v, i) => {
      if (v > m) {
        if (first < 0) first = i;
        last = i;
      }
    });
    const a2 = a + first, b2 = a + last, wd = b2 - a2;
    if (wd > 3.3 * pitch) {
      const lo = a2 + Math.floor(wd / 3), hi = b2 - Math.floor(wd / 3);
      let best = -1, arg = 0;
      for (let x = lo; x < hi; x++) {
        let s = 0;
        for (let y = 0; y < h; y++) s += ver[y * w + x];
        if (s > best) (best = s), (arg = x - lo);
      }
      const c = best > 0 ? lo + arg : Math.floor((a2 + b2) / 2);
      lanes.push([a2, c], [c, b2]);
    } else lanes.push([a2, b2]);
  }
  return lanes;
}

// SlotValidator: is a candidate slot a vehicle, empty asphalt, or no slot at all (island, hatched or painted zone)?
class SlotValidator {
  constructor(cv, img, w, h, raw, vehicles, valid, maxCarWidth) {
    Object.assign(this, { w, h, H: h, valid, maxCarWidth, vehicles, rows: new Map() });
    const [Hh, S, V] = hsvPlanes(cv, img, w, h), n = w * h;
    const isl = new Uint8Array(n), yellow = new Uint8Array(n), paint = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      isl[i] = V[i] > 160 && S[i] < 100 ? 1 : 0;
      yellow[i] = S[i] > 45 && Hh[i] > 8 && Hh[i] < 35 ? 1 : 0;
      paint[i] = yellow[i] && S[i] > 55 && V[i] > 90 ? 1 : 0;
    }
    // islands: large bright, low-saturation concrete areas
    this.island = morph(cv, isl, w, h, cv.MORPH_OPEN, { ellipse: true, w: 7, h: 7 });
    // hatched zones: diagonal stripes in yellow paint
    const eye = new Uint8Array(81), flip = new Uint8Array(81);
    for (let i = 0; i < 9; i++) (eye[i * 9 + i] = 1), (flip[i * 9 + 8 - i] = 1);
    const d1 = morph(cv, raw, w, h, cv.MORPH_OPEN, { w: 9, h: 9, data: eye }), d2 = morph(cv, raw, w, h, cv.MORPH_OPEN, { w: 9, h: 9, data: flip });
    for (let i = 0; i < n; i++) d1[i] |= d2[i];
    const dil = morph(cv, d1, w, h, "dilate", { w: 7, h: 7 });
    this.hatch = new Uint8Array(n);
    for (let i = 0; i < n; i++) this.hatch[i] = dil[i] & yellow[i];
    // painted no-parking zones: bright yellow paint (hatched aisles, loading bands)
    const src = matU8(cv, paint, w, h), lab = new cv.Mat(), st = new cv.Mat(), cen = new cv.Mat();
    const nl = cv.connectedComponentsWithStats(src, lab, st, cen), big = new Uint8Array(nl);
    for (let i = 1; i < nl; i++) big[i] = st.data32S[i * 5 + 4] >= 150 || st.data32S[i * 5 + 2] >= 25 ? 1 : 0;
    this.paint = new Uint8Array(n);
    const L = lab.data32S;
    for (let i = 0; i < n; i++) this.paint[i] = big[L[i]];
    [src, lab, st, cen].forEach((m) => m.delete());
    this.vehicleMask = boxesToMask(w, h, vehicles);
    // vehicles parked inside a slot (vehicles parked across a painted band are wider)
    const cars = vehicles.filter((b) => fr(b[2] - b[0]) <= fr(maxCarWidth));
    this.carMask = boxesToMask(w, h, cars, -2);
  }

  // carry a painted band hidden under a wide vehicle over from the other row of the lane
  markCrossingVehicles(lanes) {
    for (const [x1, y1, x2, y2] of this.vehicles) {
      if (fr(x2 - x1) <= fr(this.maxCarWidth)) continue;
      const cols = lanes.filter(([a, b]) => fr(Math.min(x2, b) - Math.max(x1, a)) > fr(0.5 * (b - a)));
      if (cols.some(([a, b]) => this.painted(a, b, y1, y2) >= 0.3))
        for (const [a, b] of cols) {
          const rows = this.paintedRows(a, b), [s, e] = pySlice(Math.trunc(y1), Math.trunc(Math.ceil(y2)) + 1, this.h);
          rows.fill(1, s, e);
        }
    }
  }

  // per row of a lane: covered by yellow paint (parked cars left out)
  paintedRows(a, b) {
    const key = `${a},${b}`;
    if (!this.rows.has(key)) {
      const { w, h } = this, [xs, xe] = pySlice(a + 4, b - 3, w), frac = new Float64Array(h);
      for (let y = 0; y < h; y++) {
        let n = 0, p = 0;
        for (let x = xs; x < xe; x++) {
          const free = 1 - this.carMask[y * w + x];
          n += free;
          p += this.paint[y * w + x] * free;
        }
        frac[y] = n >= 8 ? p / Math.max(n, 1) : 0;
      }
      const t = 1 / 3, sm = convolveSame(frac, [t, t, t]);
      let rows = Uint8Array.from(sm, (v) => (v > config.PAINT_ROW_FRAC ? 1 : 0));
      // close then open with a 7 x 1 kernel: thin lines dropped
      const run = (r, f) => Uint8Array.from(r, (_, i) => f(...r.slice(Math.max(0, i - 3), Math.min(h, i + 4))));
      rows = run(run(rows, Math.max), Math.min);
      rows = run(run(rows, Math.min), Math.max);
      this.rows.set(key, rows);
    }
    return this.rows.get(key);
  }

  // part of the rows of [ya, yb] that are painted
  painted(a, b, ya, yb) {
    const rows = this.paintedRows(a, b), [s, e] = pySlice(Math.max(0, pyRound(ya)), Math.max(0, pyRound(yb)), this.h);
    if (e <= s) return 0;
    let c = 0;
    for (let i = s; i < e; i++) c += rows[i];
    return c / (e - s);
  }

  // part of the lane width where bright concrete fills most of the rows of [ya, yb]
  islandSpan(a, b, ya, yb) {
    const [ys, ye] = pySlice(Math.trunc(ya) + 3, Math.trunc(yb) - 2, this.h), [xs, xe] = pySlice(a + 3, b - 2, this.w);
    if (ye <= ys || xe <= xs) return 0;
    let c = 0;
    for (let x = xs; x < xe; x++) {
      let s = 0;
      for (let y = ys; y < ye; y++) s += this.island[y * this.w + x];
      if (s / (ye - ys) > 0.5) c++;
    }
    return c / (xe - xs);
  }

  // part of the lane area [ya, yb] covered by vehicles
  covered(a, b, ya, yb) {
    const [ys, ye] = pySlice(Math.max(0, Math.trunc(ya)), Math.max(0, Math.trunc(yb)), this.h), [xs, xe] = pySlice(a, b, this.w);
    if (ye <= ys || xe <= xs) return 0;
    let c = 0;
    for (let y = ys; y < ye; y++) for (let x = xs; x < xe; x++) c += this.vehicleMask[y * this.w + x];
    return c / ((ye - ys) * (xe - xs));
  }

  vehicleCover(a, b, ya, yb) {
    if (!this.vehicles.length) return 0;
    let m = -Infinity;
    for (const v of this.vehicles) {
      const ix = Math.max(0, Math.min(v[2], b) - Math.max(v[0], a)), iy = Math.max(0, Math.min(v[3], yb) - Math.max(v[1], ya));
      m = Math.max(m, ix * iy);
    }
    return m / ((b - a) * (yb - ya));
  }

  // part of [ya, yb] inside the video frame over the whole lane width
  visible(a, b, ya, yb) {
    const y0 = Math.max(0, Math.trunc(Math.floor(ya))), y1 = Math.min(this.H, Math.trunc(Math.ceil(yb)));
    let first = -1, last = -1;
    if (y1 > y0) {
      const [xs, xe] = pySlice(a, b + 1, this.w);
      for (let y = y0; y < y1; y++) {
        let all = xe > xs ? 1 : 0;
        for (let x = xs; x < xe && all; x++) all = this.valid[y * this.w + x];
        if (all) {
          if (first < 0) first = y - y0;
          last = y - y0;
        }
      }
    }
    if (first < 0) return [ya, ya];
    return [Math.max(ya, y0 + first), Math.min(yb, y0 + last + 1)];
  }

  kind(a, b, ya0, yb0, { inset = 3, paint = true, hatch = true, island = true } = {}) {
    const full = yb0 - ya0;
    const [ya, yb] = this.visible(a, b, ya0, yb0);
    if (yb - ya < config.EDGE_MIN_VISIBLE * full) return "bad";
    const [ys, ye] = pySlice(Math.trunc(ya) + inset, Math.trunc(yb) - inset + 1, this.h), [xs, xe] = pySlice(a + 3, b - 2, this.w);
    const size = (ye - ys) * (xe - xs);
    let valid = 0, free = 0, hatchFree = 0, islandFree = 0;
    for (let y = ys; y < ye; y++)
      for (let x = xs; x < xe; x++) {
        const i = y * this.w + x;
        valid += this.valid[i];
        if (!this.vehicleMask[i]) (free++, (hatchFree += this.hatch[i]), (islandFree += this.island[i]));
      }
    if (valid / size < 0.95) return "bad";
    if (paint && this.painted(a, b, ya, yb) > config.PAINT_SLOT_FRAC) return "bad";
    const cover = this.vehicleCover(a, b, ya, yb);
    if (free >= 0.25 * size) {
      if (hatch && hatchFree / free > config.HATCH_FRAC) return "bad";
      if (island && cover < config.CAR_COVER && islandFree / free > config.ISLAND_FRAC) return "bad";
    }
    return cover >= config.CAR_COVER ? "vehicle" : "asphalt";
  }
}

// lane_slots(): divider grid, dividers hidden by vehicles, row ends, irregular slots between painted zones
function laneSlots(hor, w, h, lane, pitch, val) {
  const [a, b] = lane, prof = laneProfile(hor, w, h, a, b);
  const ys = subpixelPeaks(prof, config.PEAK_HEIGHT, 0.6 * pitch);
  if (ys.length < 2) return [];
  const d = diff(ys), good = d.filter((v) => Math.abs(v - pitch) < 0.2 * pitch);
  const lp = good.length ? median(good) : pitch; // lane specific pitch

  // chain consecutive dividers into rows, filling dividers hidden by vehicles
  const groups = [];
  let cur = [[ys[0], true]];
  for (let i = 0; i + 1 < ys.length; i++) {
    const y0 = ys[i], y1 = ys[i + 1], k = pyRound((y1 - y0) / lp);
    // long gaps are allowed only when large vehicles (trucks, trailers) hide the dividers
    const maxK = val.covered(a, b, y0, y1) >= config.COVERED_FRAC ? config.MAX_MISSING_COVERED : config.MAX_MISSING;
    if (k >= 1 && k <= maxK && Math.abs(y1 - y0 - k * lp) <= config.GAP_TOL * lp) {
      for (let j = 1; j <= k; j++) cur.push([y0 + ((y1 - y0) * j) / k, j === k]);
    } else {
      groups.push(cur);
      cur = [[y1, true]];
    }
  }
  groups.push(cur);

  let slots = [];
  const H = prof.length;
  for (const g of groups) {
    if (g.length < config.MIN_GROUP) continue;
    const strength = g.filter(([, real]) => real).map(([y]) => {
      const r = pyRound(y), [s, e] = pySlice(Math.max(0, r - 1), r + 2, H);
      return Math.max(...prof.slice(s, e));
    });
    if (median(strength) < config.MIN_LINE_STRENGTH) continue;
    const bounds = g.map(([y]) => y);

    // extend row ends with the grid (slots bounded by an island instead of a painted line)
    for (const dir of [-1, 1]) {
      for (let it = 0; it < config.EXTRAPOLATE; it++) {
        const edge = dir < 0 ? bounds[0] : bounds[bounds.length - 1];
        const [ya, yb] = [edge, edge + dir * lp].sort((p, q) => p - q);
        // next to a painted zone the slots are irregular, handled below
        const [pa, pb] = [edge, edge + dir * 1.5 * lp].sort((p, q) => p - q);
        if (val.painted(a, b, pa, pb) > 0) break;
        const kind = val.kind(a, b, ya, yb);
        if (kind === "bad") break;
        if (kind === "asphalt") {
          const ny = edge + dir * lp, nyi = pyRound(ny);
          let weak = false;
          if (nyi >= 0 && nyi < H) {
            const [s, e] = pySlice(Math.max(0, nyi - 2), nyi + 3, H);
            weak = Math.max(...prof.slice(s, e)) > 0.02;
          }
          const [na, nb] = [ny, ny + dir * 0.8 * lp].sort((p, q) => p - q);
          if (!(weak || val.kind(a, b, na, nb) === "bad")) break;
        }
        if (dir < 0) bounds.unshift(edge - lp);
        else bounds.push(edge + lp);
      }
    }

    const pairs = bounds.slice(0, -1).map((y, i) => [y, bounds[i + 1]]);
    const ok = pairs.map(([ya, yb]) => val.kind(a, b, ya, yb) !== "bad");
    // a bright undetected vehicle between two valid slots does not span the whole lane like an island
    for (let i = 1; i < pairs.length - 1; i++)
      if (!ok[i] && ok[i - 1] && ok[i + 1] && val.islandSpan(a, b, ...pairs[i]) < 0.6) ok[i] = val.kind(a, b, ...pairs[i], { island: false }) !== "bad";
    slots.push(...pairs.filter((_, i) => ok[i]));
  }

  // irregular slots between painted zones (e.g. accessible spaces separated by hatched aisles)
  const grid = slots;
  slots = [];
  const painted = val.paintedRows(a, b), edges = [];
  for (let i = 0; i + 1 < painted.length; i++) if (painted[i + 1] !== painted[i]) edges.push(i + 0.5);
  const p0 = painted[0], runs = [];
  const starts = edges.filter((_, i) => i >= p0 && (i - p0) % 2 === 0), ends = edges.filter((_, i) => i >= p0 + 1 && (i - p0 - 1) % 2 === 0);
  for (let i = 0; i < Math.min(starts.length, ends.length); i++) runs.push([starts[i], ends[i]]);
  const cand = [...ys.filter((y) => prof[pyRound(y)] >= 0.3), ...edges].sort((p, q) => p - q);
  for (let i = 0; i + 1 < cand.length; i++) {
    let ya = cand[i], yb = cand[i + 1], paintOk = false;
    if (yb - ya < config.IRREGULAR_MIN * lp) {
      // take the missing length from an unusually long neighbouring painted run
      const target = 1.1 * lp;
      for (const [s, e] of runs) {
        if (Math.abs(e - ya) < 1 && e - s > lp && e - s - (target - (yb - ya)) >= 0.5 * lp) (ya = yb - target), (paintOk = true);
        else if (Math.abs(s - yb) < 1 && e - s > lp && e - s - (target - (yb - ya)) >= 0.5 * lp) (yb = ya + target), (paintOk = true);
      }
      if (!paintOk || yb - ya < config.IRREGULAR_MIN * lp) continue;
    }
    if (yb - ya > config.IRREGULAR_MAX * lp) continue;
    const near = val.painted(a, b, ya - 0.5 * lp, ya) > 0 || val.painted(a, b, yb, yb + 0.5 * lp) > 0;
    if (!near || slots.some(([y0, y1]) => Math.min(yb, y1) - Math.max(ya, y0) > 0.3 * lp)) continue;
    const kind = val.kind(a, b, ya, yb, { inset: 7, paint: !paintOk, hatch: false });
    if (kind === "bad") continue;
    // an empty space must be next to an aisle-sized painted block, not to a large painted zone
    if (kind === "asphalt") {
      const nb = runs.filter(([s, e]) => (ya - 0.5 * lp <= e && e <= ya + 1) || (yb - 1 <= s && s <= yb + 0.5 * lp)).map(([s, e]) => e - s);
      if ((nb.length ? Math.max(...nb) : Infinity) > 1.5 * lp) continue;
    }
    slots.push([ya, yb]);
  }
  slots.push(...grid.filter(([y0, y1]) => slots.every(([ya, yb]) => Math.min(y1, yb) - Math.max(y0, ya) <= 0.3 * lp)));

  // slots cut by the frame border keep only their visible part
  slots.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  return slots.map(([ya, yb]) => val.visible(a, b, ya, yb)).map(([ya, yb]) => [[a, ya], [b, ya], [b, yb], [a, yb]]);
}

// extract_slots(): all parking slots of the lot, from one frame and its detections (boxes [x1, y1, x2, y2] as
// float32 values, isVehicle per box). Polygons are rounded to 3 decimals, as the project saves and loads them.
export function extractSlots(cv, img, boxes, isVehicle, debug = null) {
  const { width: w, height: h, data } = img;
  // deskew the image so that the slot dividers are horizontal
  const { clean } = lineMasks(cv, data, w, h, boxes);
  let skew = estimateSkew(cv, clean, w, h);
  if (debug) debug.skewRaw = skew;
  skew = Math.abs(skew) < 0.05 ? 0.0 : skew;
  const { M, nw, nh } = rotationMatrix(w, h, skew);
  const rimg = warp(cv, data, w, h, 4, M, nw, nh, cv.INTER_LINEAR);
  const valid = warp(cv, new Uint8Array(w * h).fill(1), w, h, 1, M, nw, nh, cv.INTER_NEAREST);
  const rboxes = boxes.map(([x1, y1, x2, y2]) => {
    const c = [applyAffine(M, x1, y1), applyAffine(M, x2, y1), applyAffine(M, x2, y2), applyAffine(M, x1, y2)];
    return [fr(Math.min(...c.map((p) => p[0]))), fr(Math.min(...c.map((p) => p[1]))), fr(Math.max(...c.map((p) => p[0]))), fr(Math.max(...c.map((p) => p[1])))];
  });

  // lanes, pitch and slots in the deskewed image
  const { raw, hor, ver } = lineMasks(cv, rimg, nw, nh, rboxes);
  const { runs, hx } = findRuns(hor, nw, nh);
  const pitch = estimatePitch(hor, nw, nh, runs);
  const lanes = splitLanes(runs, hx, ver, nw, nh, pitch);
  if (debug) Object.assign(debug, { M, nw, nh, runs, pitch, lanes, clean, rimg, valid, raw, hor, ver, hx });
  const laneW = median(lanes.map(([a, b]) => b - a));
  const val = new SlotValidator(cv, rimg, nw, nh, raw, rboxes.filter((_, i) => isVehicle[i]), valid, 1.25 * laneW);
  val.markCrossingVehicles(lanes);

  // rotate the slot polygons back to the original image
  const Minv = invertAffine(M), slots = [];
  lanes.forEach((lane, li) => {
    for (const q of laneSlots(hor, nw, nh, lane, pitch, val))
      slots.push({ id: slots.length + 1, lane: li, polygon: q.map(([x, y]) => applyAffine(Minv, x, y).map((v) => npRoundN(v, 3))) });
  });
  return { frame_size: [w, h], skew_deg: pyRoundN(skew, 3), pitch_px: pyRoundN(pitch, 3), lanes: lanes.length, slots };
}

// ---- curb zones -------------------------------------------------------------------------------------------------------
// island_end(): how far a bright concrete island continues past the end of a parking row
function islandEnd(island, w, h, a, b, y, step, limit, startGap) {
  let end = y, weak = 0;
  for (let k = 1; k <= limit; k++) {
    const yy = y + step * k;
    if (!(yy >= 0 && yy < h)) break;
    let s = 0;
    for (let x = a; x < b; x++) s += island[yy * w + x];
    if (s / (b - a) >= config.CURB_ISLAND_FRAC) (end = yy), (weak = 0);
    else {
      weak++;
      if (weak > (end === y ? startGap : config.CURB_ISLAND_GAP)) break;
    }
  }
  return end;
}

// build_curb_mask(): islands, medians, loading bands and hatched blocks of the parking rows (never a vehicle)
export function buildCurbMask(cv, img, slots, pitch) {
  const { width: w, height: h } = img, [, S, V] = hsvPlanes(cv, img.data, w, h), n = w * h;
  const bright = new Uint8Array(n);
  for (let i = 0; i < n; i++) bright[i] = V[i] > 160 && S[i] < 100 ? 1 : 0;
  const island = morph(cv, bright, w, h, cv.MORPH_OPEN, { w: 7, h: 7 });

  // parking rows: lanes closer than CURB_LANE_GAP form one row (the gap between them is a median)
  const lanes = new Map();
  for (const s of slots) (lanes.get(s.lane) || lanes.set(s.lane, []).get(s.lane)).push(...s.polygon);
  const spans = [...lanes.values()].map((p) => [Math.min(...p.map((q) => q[0])), Math.max(...p.map((q) => q[0])), Math.min(...p.map((q) => q[1])), Math.max(...p.map((q) => q[1]))]);
  spans.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2] || p[3] - q[3]);
  const rows = [];
  for (const [x0, x1, y0, y1] of spans) {
    const r = rows[rows.length - 1];
    if (r && x0 - r[1] < config.CURB_LANE_GAP * pitch) rows[rows.length - 1] = [r[0], Math.max(r[1], x1), Math.min(r[2], y0), Math.max(r[3], y1)];
    else rows.push([x0, x1, y0, y1]);
  }

  // whole row area plus the islands at both ends, minus the parking slots
  const mask = new Uint8Array(n), limit = Math.trunc(config.CURB_MAX_EXTENT * pitch), startGap = Math.trunc(config.CURB_ISLAND_START * pitch);
  for (const [x0, x1, y0, y1] of rows) {
    const a = Math.max(0, Math.floor(x0)), b = Math.min(w, Math.ceil(x1) + 1);
    const top = islandEnd(island, w, h, a, b, Math.floor(y0), -1, limit, startGap);
    const bottom = islandEnd(island, w, h, a, b, Math.ceil(y1), 1, limit, startGap);
    for (let y = Math.max(0, top); y < Math.min(h, bottom + 1); y++) mask.fill(1, y * w + a, y * w + b);
  }
  const m = matU8(cv, mask, w, h), polys = new cv.MatVector();
  for (const s of slots) {
    const p = cv.matFromArray(4, 1, cv.CV_32SC2, s.polygon.flat().map(pyRound));
    polys.push_back(p);
    p.delete();
  }
  cv.fillPoly(m, polys, new cv.Scalar(0));
  const filled = new Uint8Array(m.data);
  m.delete();
  polys.delete();
  return morph(cv, filled, w, h, cv.MORPH_OPEN, { w: config.CURB_MIN_WIDTH, h: config.CURB_MIN_WIDTH });
}

// ---- homographies -------------------------------------------------------------------------------------------------------
export function inv3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}

// cv2.perspectiveTransform of one point
export function project(H, x, y) {
  let w = x * H[2][0] + y * H[2][1] + H[2][2];
  if (Math.abs(w) <= 1.1920928955078125e-7) return [0, 0];
  w = 1 / w;
  return [(x * H[0][0] + y * H[0][1] + H[0][2]) * w, (x * H[1][0] + y * H[1][1] + H[1][2]) * w];
}

// ---- stabilization (drone drift and perspective change) ---------------------------------------------------------------------
// Stabilizer: the reference -> current frame homography, from LK optical flow (checked forwards and backwards) on
// corners of the reference frame, with ORB matches when the flow fails
export class Stabilizer {
  constructor(cv, ref) {
    this.cv = cv;
    this.scale = config.STAB_SCALE;
    this.ref = this.prepare(ref);
    this.pts = new cv.Mat();
    const none = new cv.Mat();
    cv.goodFeaturesToTrack(this.ref, this.pts, config.STAB_POINTS, 0.01, 8, none, 7, false, 0.04);
    this.orb = new cv.ORB(3000);
    this.matcher = new cv.BFMatcher(cv.NORM_HAMMING, true);
    this.kpRef = new cv.KeyPointVector();
    this.desRef = new cv.Mat();
    this.orb.detectAndCompute(this.ref, none, this.kpRef, this.desRef);
    none.delete();
    this.Hs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; // last homography in scaled coordinates
    this.inliers = 0;
  }

  prepare(img) {
    const cv = this.cv, s = new cv.Mat(img.height, img.width, cv.CV_8UC4), g = new cv.Mat(), out = new cv.Mat();
    s.data.set(img.data);
    cv.cvtColor(s, g, cv.COLOR_RGBA2GRAY);
    cv.resize(g, out, new cv.Size(0, 0), this.scale, this.scale, cv.INTER_AREA);
    s.delete();
    g.delete();
    return out;
  }

  trackLk(cur) {
    const cv = this.cv, n = this.pts.rows, P = this.pts.data32F;
    const guess = new cv.Mat(n, 1, cv.CV_32FC2), back = new cv.Mat(n, 1, cv.CV_32FC2);
    for (let i = 0; i < n; i++) {
      const [x, y] = project(this.Hs, P[2 * i], P[2 * i + 1]);
      guess.data32F[2 * i] = fr(x);
      guess.data32F[2 * i + 1] = fr(y);
    }
    back.data32F.set(P);
    const st1 = new cv.Mat(), st2 = new cv.Mat(), err = new cv.Mat(), win = new cv.Size(21, 21);
    const crit = new cv.TermCriteria(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.01);
    cv.calcOpticalFlowPyrLK(this.ref, cur, this.pts, guess, st1, err, win, 4, crit, cv.OPTFLOW_USE_INITIAL_FLOW);
    cv.calcOpticalFlowPyrLK(cur, this.ref, guess, back, st2, err, win, 4, crit, cv.OPTFLOW_USE_INITIAL_FLOW);
    const p0 = [], p1 = [], G = guess.data32F, B = back.data32F;
    for (let i = 0; i < n; i++) {
      const dx = fr(B[2 * i] - P[2 * i]), dy = fr(B[2 * i + 1] - P[2 * i + 1]);
      if (st1.data[i] === 1 && st2.data[i] === 1 && fr(Math.sqrt(fr(fr(dx * dx) + fr(dy * dy)))) < 0.5) {
        p0.push(P[2 * i], P[2 * i + 1]);
        p1.push(G[2 * i], G[2 * i + 1]);
      }
    }
    [guess, back, st1, st2, err].forEach((m) => m.delete());
    return [p0, p1];
  }

  matchOrb(cur) {
    const cv = this.cv, kp = new cv.KeyPointVector(), des = new cv.Mat(), none = new cv.Mat();
    this.orb.detectAndCompute(cur, none, kp, des);
    const p0 = [], p1 = [];
    if (!des.empty() && kp.size() >= 50) {
      const ms = new cv.DMatchVector();
      this.matcher.match(this.desRef, des, ms);
      for (let i = 0; i < ms.size(); i++) {
        const m = ms.get(i), a = this.kpRef.get(m.queryIdx).pt, b = kp.get(m.trainIdx).pt;
        p0.push(a.x, a.y);
        p1.push(b.x, b.y);
      }
      ms.delete();
    }
    [kp, des, none].forEach((m) => m.delete());
    return [p0, p1];
  }

  // the full resolution homography reference -> frame
  apply(frame) {
    const cv = this.cv, cur = this.prepare(frame);
    for (const method of ["trackLk", "matchOrb"]) {
      const [p0, p1] = this[method](cur);
      if (p0.length / 2 < 40) continue;
      const a = cv.matFromArray(p0.length / 2, 1, cv.CV_32FC2, p0), b = cv.matFromArray(p1.length / 2, 1, cv.CV_32FC2, p1), mask = new cv.Mat();
      const H = cv.findHomography(a, b, cv.RANSAC, 1.0, mask, 3000, 0.999);
      let inl = 0;
      for (let i = 0; i < mask.rows; i++) inl += mask.data[i] ? 1 : 0;
      const ok = !H.empty() && inl >= 40;
      if (ok) {
        const d = H.data64F;
        this.Hs = [[d[0], d[1], d[2]], [d[3], d[4], d[5]], [d[6], d[7], d[8]]];
        this.inliers = inl;
      }
      [a, b, mask, H].forEach((m) => m.delete());
      if (ok) break;
    }
    cur.delete();
    const s = 1 / this.scale, k = [s, s, 1];
    return this.Hs.map((row, i) => row.map((v, j) => (v * k[i]) / k[j]));
  }

  dispose() {
    [this.ref, this.pts, this.kpRef, this.desRef, this.orb, this.matcher].forEach((m) => m.delete());
  }
}

// ---- slot occupancy -------------------------------------------------------------------------------------------------------
// OccupancyTracker: max(vehicle ∩ slot) / slot area per slot, smoothed over time with hysteresis
export class OccupancyTracker {
  constructor(cv, slotsRef) {
    this.cv = cv;
    this.slots = slotsRef.map((p) => p.map(([x, y]) => [fr(x), fr(y)]));
    this.mats = this.slots.map((p) => cv.matFromArray(4, 1, cv.CV_32FC2, p.flat()));
    this.area = this.mats.map((m) => cv.contourArea(m));
    this.lo = this.slots.map((p) => [Math.min(...p.map((q) => q[0])), Math.min(...p.map((q) => q[1]))]);
    this.hi = this.slots.map((p) => [Math.max(...p.map((q) => q[0])), Math.max(...p.map((q) => q[1]))]);
    this.score = null;
    this.state = new Uint8Array(this.slots.length);
    this.occupiedFrames = new Int32Array(this.slots.length);
    this.out = new cv.Mat();
  }

  // vehicles: 4-corner polygons (float32 values)
  overlap(vehicles) {
    const cv = this.cv, ratio = new Float64Array(this.slots.length);
    if (!vehicles.length) return ratio;
    const vm = vehicles.map((p) => cv.matFromArray(4, 1, cv.CV_32FC2, p.flat()));
    const vlo = vehicles.map((p) => [Math.min(...p.map((q) => q[0])), Math.min(...p.map((q) => q[1]))]);
    const vhi = vehicles.map((p) => [Math.max(...p.map((q) => q[0])), Math.max(...p.map((q) => q[1]))]);
    for (let i = 0; i < this.slots.length; i++) {
      const lo = this.lo[i], hi = this.hi[i];
      for (let j = 0; j < vehicles.length; j++) {
        if (!(lo[0] < vhi[j][0] && hi[0] > vlo[j][0] && lo[1] < vhi[j][1] && hi[1] > vlo[j][1])) continue;
        const inter = cv.intersectConvexConvex(this.mats[i], vm[j], this.out, true);
        ratio[i] = Math.max(ratio[i], inter / this.area[i]);
      }
    }
    vm.forEach((m) => m.delete());
    return ratio;
  }

  update(vehicles, crosswise = []) {
    const raw = Float64Array.from(this.overlap(vehicles), (r) => (r >= config.OVERLAP_THRESH ? 1 : 0));
    // trucks and trailers parked across the slots cover only part of each slot they block
    if (crosswise.length) this.overlap(crosswise).forEach((r, i) => r >= config.CROSSWISE_OVERLAP && (raw[i] = 1));
    const a = config.EMA_ALPHA;
    this.score = this.score ? raw.map((r, i) => a * r + (1 - a) * this.score[i]) : raw;
    for (let i = 0; i < raw.length; i++) {
      if (this.score[i] >= config.ON_THRESH) this.state[i] = 1;
      else if (this.score[i] <= config.OFF_THRESH) this.state[i] = 0;
      this.occupiedFrames[i] += this.state[i];
    }
    return this.state;
  }

  dispose() {
    this.mats.forEach((m) => m.delete());
    this.out.delete();
  }
}

// ---- vehicle tracking (OC-SORT with ByteTrack's two-stage matching) ----------------------------------------------------------
// scipy.optimize.linear_sum_assignment (the shortest augmenting path solver of scipy, same ties): [rows, cols]
export function lsap(cost) {
  let nr = cost.length, nc = nr ? cost[0].length : 0;
  if (!nr || !nc) return [[], []];
  const transpose = nc < nr;
  let C = cost;
  if (transpose) {
    C = Array.from({ length: nc }, (_, j) => Array.from({ length: nr }, (_, i) => cost[i][j]));
    [nr, nc] = [nc, nr];
  }
  const u = new Float64Array(nr), v = new Float64Array(nc), spc = new Float64Array(nc), path = new Int32Array(nc).fill(-1);
  const col4row = new Int32Array(nr).fill(-1), row4col = new Int32Array(nc).fill(-1), SR = new Uint8Array(nr), SC = new Uint8Array(nc), remaining = new Int32Array(nc);
  for (let cur = 0; cur < nr; cur++) {
    let minVal = 0, i = cur, numRem = nc, sink = -1;
    for (let it = 0; it < nc; it++) remaining[it] = nc - it - 1;
    SR.fill(0);
    SC.fill(0);
    spc.fill(Infinity);
    while (sink === -1) {
      let index = -1, lowest = Infinity;
      SR[i] = 1;
      for (let it = 0; it < numRem; it++) {
        const j = remaining[it], r = minVal + C[i][j] - u[i] - v[j];
        if (r < spc[j]) (path[j] = i), (spc[j] = r);
        if (spc[j] < lowest || (spc[j] === lowest && row4col[j] === -1)) (lowest = spc[j]), (index = it);
      }
      minVal = lowest;
      if (minVal === Infinity) return [[], []];
      const j = remaining[index];
      if (row4col[j] === -1) sink = j;
      else i = row4col[j];
      SC[j] = 1;
      remaining[index] = remaining[--numRem];
    }
    u[cur] += minVal;
    for (let r = 0; r < nr; r++) if (SR[r] && r !== cur) u[r] += minVal - spc[col4row[r]];
    for (let j = 0; j < nc; j++) if (SC[j]) v[j] -= minVal - spc[j];
    let j = sink;
    for (;;) {
      const r = path[j];
      row4col[j] = r;
      [col4row[r], j] = [j, col4row[r]];
      if (r === cur) break;
    }
  }
  if (transpose) {
    const order = Array.from(col4row.keys()).sort((p, q) => col4row[p] - col4row[q]);
    return [order.map((k) => col4row[k]), order];
  }
  return [Array.from(col4row.keys()), Array.from(col4row)];
}

// iou_matrix(): IoU of two sets of axis-aligned boxes [x1, y1, x2, y2]
function iouMatrix(a, b) {
  return a.map((p) =>
    b.map((q) => {
      const iw = Math.max(0, Math.min(p[2], q[2]) - Math.max(p[0], q[0])), ih = Math.max(0, Math.min(p[3], q[3]) - Math.max(p[1], q[1]));
      const inter = iw * ih;
      return inter / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter + 1e-9);
    }),
  );
}

// assign(): an assignment on a cost matrix, keeping only pairs that pass the validity mask
function assign(cost, valid) {
  if (!cost.length || !cost[0].length || !valid.some((r) => r.some(Boolean))) return [];
  const [rows, cols] = lsap(cost.map((r, i) => r.map((c, j) => (valid[i][j] ? c : 1e6))));
  return rows.map((r, k) => [r, cols[k]]).filter(([r, c]) => valid[r][c]);
}

// numpy's pairwise sum of float64 values (np.mean)
function pairwiseF64(a, off = 0, n = a.length) {
  if (n < 8) {
    let res = 0;
    for (let i = 0; i < n; i++) res += a[off + i];
    return res;
  }
  if (n <= 128) {
    const r = a.slice(off, off + 8);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[off + i + j];
    let res = r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7]));
    for (; i < n; i++) res += a[off + i];
    return res;
  }
  let n2 = Math.trunc(n / 2);
  n2 -= n2 % 8;
  return pairwiseF64(a, off, n2) + pairwiseF64(a, off + n2, n - n2);
}
export const npMean = (a) => pairwiseF64(a) / a.length;

const mat4 = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const T4 = (A) => A[0].map((_, j) => A.map((r) => r[j]));

// Track: one vehicle, a constant-velocity Kalman filter on its box centre
class Track {
  static F = [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]];
  static get Q() {
    const q = config.KF_PROCESS_NOISE;
    return [[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5], [0.5, 0, 1, 0], [0, 0.5, 0, 1]].map((r) => r.map((v) => q * v));
  }

  constructor(tid, box, cls, frameIdx, fps) {
    const center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
    Object.assign(this, { id: tid, cls, fps, age: 1, missed: 0, fitSpeed: 0, moving: false, everMoving: false, heading: null, yawRate: 0, targetSlot: null });
    this.x = [center[0], center[1], 0, 0];
    this.P = [[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 4]];
    this.size = [box[2] - box[0], box[3] - box[1]];
    this.history = [center.slice()];
    this.raw = [center.slice()]; // detection centres (heading and turn-rate fit)
    this.obs = [[frameIdx, center.slice()]]; // recent real observations (OCM direction)
    this.snapshot = [this.x.slice(), this.P.map((r) => r.slice())];
    this.firstFrame = this.lastFrame = frameIdx;
    this.movingFrames = 0;
    this.distancePx = 0;
    this.speeds = [];
  }

  predict() {
    const F = Track.F, Q = Track.Q;
    this.x = F.map((r) => r.reduce((s, v, k) => s + v * this.x[k], 0));
    this.P = mat4(mat4(F, this.P), T4(F)).map((r, i) => r.map((v, j) => v + Q[i][j]));
  }

  kfUpdate(center) {
    const P = this.P, R = config.KF_MEASURE_NOISE ** 2;
    const y = [center[0] - this.x[0], center[1] - this.x[1]];
    const S = [[P[0][0] + R, P[0][1]], [P[1][0], P[1][1] + R]];
    // np.linalg.inv by LU with partial pivoting (S stays diagonal, so this is 1 / S00 and 1 / S11)
    const swap = Math.abs(S[1][0]) > Math.abs(S[0][0]), A = swap ? [S[1], S[0]] : S;
    const l = A[1][0] * (1 / A[0][0]), u11 = A[1][1] - l * A[0][1];
    const col = (b0, b1) => {
      const y1 = b1 - l * b0, x1 = y1 / u11;
      return [(b0 - A[0][1] * x1) / A[0][0], x1];
    };
    const [c0, c1] = swap ? [col(0, 1), col(1, 0)] : [col(1, 0), col(0, 1)], Si = [[c0[0], c1[0]], [c0[1], c1[1]]];
    const K = P.map((r) => [r[0] * Si[0][0] + r[1] * Si[1][0], r[0] * Si[0][1] + r[1] * Si[1][1]]);
    this.x = this.x.map((v, i) => v + (K[i][0] * y[0] + K[i][1] * y[1]));
    const IKH = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0) - (j < 2 ? K[i][j] : 0)));
    this.P = mat4(IKH, P);
  }

  addPoint(center) {
    this.history.push([this.x[0], this.x[1]]);
    this.history = this.history.slice(-Math.max(config.TRAIL_LENGTH, config.MOVE_WINDOW + 1));
    this.raw.push(center.slice());
    this.raw = this.raw.slice(-config.HEADING_WINDOW);
  }

  update(box, cls, frameIdx) {
    const center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], gap = frameIdx - this.lastFrame;
    if (gap > 1) {
      // ORU: back to the last observation, the filter run again over virtual observations
      const last = this.obs[this.obs.length - 1][1];
      this.x = this.snapshot[0].slice();
      this.P = this.snapshot[1].map((r) => r.slice());
      for (let i = 1; i < gap; i++) {
        const virtual = [last[0] + ((center[0] - last[0]) * i) / gap, last[1] + ((center[1] - last[1]) * i) / gap];
        this.predict();
        this.kfUpdate(virtual);
        this.addPoint(virtual);
      }
      this.predict();
    }
    this.kfUpdate(center);
    this.addPoint(center);
    const a = config.BOX_SIZE_ALPHA;
    this.size = [a * (box[2] - box[0]) + (1 - a) * this.size[0], a * (box[3] - box[1]) + (1 - a) * this.size[1]];
    this.cls = cls;
    this.age++;
    this.missed = 0;
    this.lastFrame = frameIdx;
    this.obs.push([frameIdx, center.slice()]);
    this.obs = this.obs.slice(-(config.OCM_DELTA_T + 2));
    this.snapshot = [this.x.slice(), this.P.map((r) => r.slice())];
  }

  get pos() {
    return [this.x[0], this.x[1]];
  }
  get box() {
    return [this.x[0] - this.size[0] / 2, this.x[1] - this.size[1] / 2, this.x[0] + this.size[0] / 2, this.x[1] + this.size[1] / 2];
  }
  get lastBox() {
    const c = this.obs[this.obs.length - 1][1];
    return [c[0] - this.size[0] / 2, c[1] - this.size[1] / 2, c[0] + this.size[0] / 2, c[1] + this.size[1] / 2];
  }
  get obsDirection() {
    const [fLast, cLast] = this.obs[this.obs.length - 1], older = this.obs.filter(([f]) => f <= fLast - config.OCM_DELTA_T);
    if (!older.length) return null;
    const o = older[older.length - 1][1], d = [cLast[0] - o[0], cLast[1] - o[1]], n = hypot(d[0], d[1]);
    return n > 1.0 ? [d[0] / n, d[1] / n] : null;
  }
  get speed() {
    return hypot(this.x[2], this.x[3]);
  }

  // moving or parked, with hysteresis and a displacement check
  updateMotion() {
    const h = this.history, fps = this.fps;
    const disp = h.length > config.MOVE_WINDOW ? hypot(h[h.length - 1][0] - h[0][0], h[h.length - 1][1] - h[0][1]) : 0;
    if (!this.moving) this.moving = this.age >= config.MIN_TRACK_AGE && this.speed > config.MOVE_ON_SPEED && disp > config.MOVE_MIN_DISPLACEMENT;
    else if (this.speed < config.MOVE_OFF_SPEED) this.moving = false;
    if (!this.moving) {
      this.yawRate = 0;
      this.targetSlot = null;
      this.heading = null;
      return;
    }
    this.everMoving = true;
    this.movingFrames++;
    this.speeds.push(this.speed);
    if (h.length >= 2) this.distancePx += hypot(h[h.length - 1][0] - h[h.length - 2][0], h[h.length - 1][1] - h[h.length - 2][1]);
    // heading and turn rate from a quadratic fit of the last raw positions
    const W = config.HEADING_WINDOW;
    if (this.raw.length < W) return;
    const tt = Array.from({ length: W }, (_, i) => i - (W - 1)), pts = this.raw.slice(-W);
    const [ax, bx] = polyfit2(tt, pts.map((p) => p[0])), [ay, by] = polyfit2(tt, pts.map((p) => p[1]));
    const vx = bx, vy = by, acx = 2 * ax, acy = 2 * ay, v2 = vx * vx + vy * vy;
    if (v2 < 1e-6) return;
    const maxRate = (config.MAX_YAW_RATE_DEG * RAD) / fps;
    let rate = Math.min(Math.max((vx * acy - vy * acx) / v2, -maxRate), maxRate);
    if (Math.abs(rate) < (config.YAW_DEADBAND_DEG * RAD) / fps) rate = 0; // jitter on straight driving
    this.yawRate = this.heading === null ? rate : config.YAW_RATE_ALPHA * rate + (1 - config.YAW_RATE_ALPHA) * this.yawRate;
    this.heading = Math.atan2(vy, vx);
    this.fitSpeed = Math.sqrt(v2);
  }

  // predicted path (CTRV; the turn rate decays so the path does not curl up)
  predictPath(steps) {
    let [x, y] = this.pos, th = this.heading, w = this.yawRate;
    const v = this.fitSpeed || this.speed, pts = [[x, y]];
    for (let i = 0; i < steps; i++) {
      th += w;
      w *= config.YAW_DECAY;
      x += v * Math.cos(th);
      y += v * Math.sin(th);
      pts.push([x, y]);
    }
    return pts;
  }
}

// Tracker: detections matched to vehicle tracks (OC-SORT + ByteTrack two-stage matching)
export class Tracker {
  constructor(fps) {
    this.tracks = [];
    this.nextId = 1;
    this.fps = fps;
  }

  // boxes: [x1, y1, x2, y2] in reference coordinates; scores: float32; classes: names
  update(boxes, scores, classes, frameIdx) {
    for (const t of this.tracks) t.predict();
    const high = [], low = [];
    scores.forEach((s, i) => (s >= fr(config.TRACK_HIGH_THRESH) ? high : low).push(i));
    let freeT = this.tracks.map((_, i) => i), freeH = high.slice();
    const commit = (pairs, tIdx, dIdx) => {
      const usedT = new Set(), usedD = new Set();
      for (const [r, c] of pairs) {
        const t = this.tracks[tIdx[r]], d = dIdx[c];
        t.update(boxes[d], classes[d], frameIdx);
        usedT.add(tIdx[r]);
        usedD.add(d);
      }
      return [tIdx.filter((i) => !usedT.has(i)), dIdx.filter((d) => !usedD.has(d))];
    };

    // stage 1: high detections, IoU + direction consistency
    if (freeT.length && freeH.length) {
      const T = freeT.map((i) => this.tracks[i]), iou = iouMatrix(T.map((t) => t.box), freeH.map((d) => boxes[d]));
      const cost = iou.map((r) => r.map((v) => 1.0 - v));
      const centers = freeH.map((d) => [(boxes[d][0] + boxes[d][2]) / 2, (boxes[d][1] + boxes[d][3]) / 2]);
      T.forEach((t, r) => {
        const d = t.obsDirection;
        if (!d) return;
        const o = t.obs[t.obs.length - 1][1];
        centers.forEach(([cx, cy], c) => {
          const vx = cx - o[0], vy = cy - o[1], norm = Math.sqrt(vx * vx + vy * vy);
          const cos = norm > 1.0 ? (vx * d[0] + vy * d[1]) / Math.max(norm, 1e-9) : 1.0;
          cost[r][c] += (config.OCM_WEIGHT * Math.acos(Math.min(Math.max(cos, -1), 1))) / Math.PI;
        });
      });
      [freeT, freeH] = commit(assign(cost, iou.map((r) => r.map((v) => v >= config.MATCH_IOU_HIGH))), freeT, freeH);
    }

    // stage 2: low detections (ByteTrack), IoU only
    if (freeT.length && low.length) {
      const iou = iouMatrix(freeT.map((i) => this.tracks[i].box), low.map((d) => boxes[d]));
      [freeT] = commit(assign(iou.map((r) => r.map((v) => 1.0 - v)), iou.map((r) => r.map((v) => v >= config.MATCH_IOU_LOW))), freeT, low);
    }

    // stage 3: OC-SORT recovery with the last observed boxes
    if (freeT.length && freeH.length) {
      const iou = iouMatrix(freeT.map((i) => this.tracks[i].lastBox), freeH.map((d) => boxes[d]));
      [freeT, freeH] = commit(assign(iou.map((r) => r.map((v) => 1.0 - v)), iou.map((r) => r.map((v) => v >= config.MATCH_IOU_HIGH))), freeT, freeH);
    }
    for (const i of freeT) this.tracks[i].missed = frameIdx - this.tracks[i].lastFrame;

    // track-aware initialization: no new track from a box overlapping a track or a stronger new detection
    const existing = this.tracks.map((t) => t.box), accepted = [];
    for (const d of freeH.slice().sort((p, q) => scores[q] - scores[p])) {
      if (existing.length && Math.max(...iouMatrix([boxes[d]], existing)[0]) >= config.NEW_TRACK_IOU) continue;
      if (accepted.length && Math.max(...iouMatrix([boxes[d]], accepted.map((k) => boxes[k]))[0]) >= config.NEW_TRACK_IOU) continue;
      accepted.push(d);
      this.tracks.push(new Track(this.nextId++, boxes[d], classes[d], frameIdx, this.fps));
    }

    this.tracks = this.tracks.filter((t) => t.missed <= config.MAX_MISSED);
    for (const t of this.tracks) if (t.missed === 0) t.updateMotion();
  }
}

// cv2.pointPolygonTest(float32 polygon, Point2f, False) >= 0
function inPolygonF(poly, px, py) {
  px = fr(px);
  py = fr(py);
  let counter = 0, [vx, vy] = poly[poly.length - 1];
  for (const [nx, ny] of poly) {
    const [ux, uy] = [vx, vy];
    [vx, vy] = [nx, ny];
    if ((uy <= py && vy <= py) || (uy > py && vy > py) || (ux < px && vx < px)) {
      if (py === vy && (px === vx || (py === uy && ((ux <= px && px <= vx) || (vx <= px && px <= ux))))) return true;
      continue;
    }
    let d = fr(py - uy) * fr(vx - ux) - fr(px - ux) * fr(vy - uy);
    if (d === 0) return true;
    if (vy < uy) d = -d;
    counter += d > 0;
  }
  return counter % 2 === 1;
}

// find_target_slot(): the first empty slot the predicted path drives into
function findTargetSlot(path, centers, empty, maxDist) {
  const idx = [];
  empty.forEach((e, i) => e && idx.push(i));
  if (!idx.length) return null;
  let best = null, bestStep = Infinity;
  for (const i of idx) {
    let dmin = Infinity, arg = 0;
    for (let k = 1; k < path.length; k++) {
      const d = Math.sqrt((centers[i][0] - path[k][0]) ** 2 + (centers[i][1] - path[k][1]) ** 2);
      if (d < dmin) (dmin = d), (arg = k - 1);
    }
    if (dmin <= maxDist && arg < bestStep) (bestStep = arg), (best = i);
  }
  return best;
}

// ---- detections as Ultralytics' predict() returns them ---------------------------------------------------------------------
// raw: the model output [1, 4 + classes, anchors] and the letterbox it ran on (yolo.js with decode: false); W0 x H0: the
// frame. non_max_suppression(): the anchors whose best class scores above conf, the class filter applied to that best
// class, torchvision's NMS per class (float32) at iou, at most maxDet boxes; then scale_boxes() and clip_boxes(), in
// float32 like the tensors. Returns { boxes: [[x1, y1, x2, y2]], scores, cls }, highest score first.
export function ultralyticsBoxes({ data, dims, lb }, W0, H0, { conf, classes = null, iou = 0.7, maxDet = 300 }) {
  const nc = dims[1] - 4, A = dims[2], thr = fr(conf), keep = classes ? new Set(classes) : null, MAX_WH = 7680;
  const cand = [];
  for (let a = 0; a < A; a++) {
    let s = data[4 * A + a], j = 0;
    for (let c = 1; c < nc; c++) {
      const v = data[(4 + c) * A + a];
      if (v > s) (s = v), (j = c);
    }
    if (!(s > thr) || (keep && !keep.has(j))) continue;
    const cx = data[a], cy = data[A + a], hw = fr(data[2 * A + a] / 2), hh = fr(data[3 * A + a] / 2);
    const box = [fr(cx - hw), fr(cy - hh), fr(cx + hw), fr(cy + hh)], o = j * MAX_WH;
    const b = box.map((v) => fr(v + o));
    cand.push({ box, b, area: fr(fr(b[2] - b[0]) * fr(b[3] - b[1])), s, j });
  }
  // torchvision.ops.nms: a stable sort by score, then every box against the kept boxes (the class offsets keep the
  // classes apart)
  cand.sort((p, q) => q.s - p.s);
  const kept = [], byClass = new Map();
  for (const c of cand) {
    const same = byClass.get(c.j) || byClass.set(c.j, []).get(c.j);
    const over = same.some((k) => {
      const w = Math.max(0, fr(Math.min(k.b[2], c.b[2]) - Math.max(k.b[0], c.b[0]))), h = Math.max(0, fr(Math.min(k.b[3], c.b[3]) - Math.max(k.b[1], c.b[1])));
      const inter = fr(w * h);
      return fr(inter / fr(fr(k.area + c.area) - inter)) > iou;
    });
    if (over) continue;
    same.push(c);
    kept.push(c);
  }
  // scale_boxes(): each side of the letterboxed image was rounded, so each axis has its own gain
  const gain = Math.min(lb.H / H0, lb.W / W0), nh = Math.max(pyRound(H0 * gain), 1), nw = Math.max(pyRound(W0 * gain), 1);
  const axes = [[pyRound((lb.W - nw) / 2 - 0.1), fr(nw / W0), nw / W0, W0], [pyRound((lb.H - nh) / 2 - 0.1), fr(nh / H0), nh / H0, H0]];
  const scale = (v, [pad, g32, g, lim]) => {
    if (pad) v = fr(v - pad);
    if (g !== 1) v = fr(v / g32);
    return Math.min(Math.max(v, 0), lim);
  };
  const out = kept.slice(0, maxDet);
  return {
    boxes: out.map(({ box }) => box.map((v, i) => scale(v, axes[i % 2]))),
    scores: out.map((c) => c.s),
    cls: out.map((c) => c.j),
  };
}

// ---- the main loop of the project, frame by frame -----------------------------------------------------------------------------
const VEHICLE_IDS = () => NAMES.map((n, i) => (config.VEHICLE_CLASSES.includes(n) ? i : -1)).filter((i) => i >= 0);
const CROSSWISE_IDS = () => NAMES.map((n, i) => (config.CROSSWISE_CLASSES.includes(n) ? i : -1)).filter((i) => i >= 0);
export const detectClasses = () => [...new Set([...VEHICLE_IDS(), ...CROSSWISE_IDS()])].sort((a, b) => a - b);

export class Pipeline {
  // ref: the reference frame; lot: the result of extractSlots(); fps: of the video; stabilize: false to give the
  // homography to step() (tests)
  constructor(cv, { ref, lot, fps, stabilize = true }) {
    this.cv = cv;
    this.W = ref.width;
    this.H = ref.height;
    this.lot = lot;
    this.slotIds = lot.slots.map((s) => s.id);
    this.slotsRef = lot.slots.map((s) => s.polygon);
    this.slotCenters = this.slotsRef.map((p) => [(((p[0][0] + p[1][0]) + p[2][0]) + p[3][0]) / 4, (((p[0][1] + p[1][1]) + p[2][1]) + p[3][1]) / 4]);
    this.slotPolys = this.slotsRef.map((p) => p.map(([x, y]) => [fr(x), fr(y)]));
    this.slotLo = this.slotsRef.map((p) => [Math.min(...p.map((q) => q[0])), Math.min(...p.map((q) => q[1]))]);
    this.slotHi = this.slotsRef.map((p) => [Math.max(...p.map((q) => q[0])), Math.max(...p.map((q) => q[1]))]);
    this.pitch = lot.pitch_px || 31.0;
    this.mPerPx = config.SLOT_WIDTH_M / this.pitch;
    this.curb = buildCurbMask(cv, ref, lot.slots, this.pitch);
    this.stabilizer = stabilize ? new Stabilizer(cv, ref) : null;
    this.fps = fps;
    this.restart(0);
  }

  // a new run from frame frameIdx (after a seek): the slots, curb zones and stabilization reference stay, occupancy,
  // tracks and the output rows start again
  restart(frameIdx) {
    this.occ?.dispose();
    this.occ = new OccupancyTracker(this.cv, this.slotsRef);
    this.tracker = new Tracker(this.fps);
    this.timeseries = [];
    this.trackRows = [];
    this.history = [];
    this.shown = new Map();
    this.frameIdx = frameIdx;
    this.processed = 0;
  }

  inParkingArea([px, py]) {
    for (let i = 0; i < this.slotsRef.length; i++) {
      const lo = this.slotLo[i], hi = this.slotHi[i];
      if (lo[0] <= px && px <= hi[0] && lo[1] <= py && py <= hi[1] && inPolygonF(this.slotPolys[i], px, py)) return true;
    }
    return false;
  }

  // one frame: det = { boxes: [[x1, y1, x2, y2]] (float32 values), scores, cls }; frame: the image (for the
  // stabilizer); given: { H, inliers } instead of the stabilizer
  step(frame, det, given = null) {
    const H = given ? given.H : this.stabilizer.apply(frame), inliers = given ? given.inliers : this.stabilizer.inliers;
    const Hinv = inv3(H), vehicleIds = VEHICLE_IDS(), crossIds = CROSSWISE_IDS();
    let all = det.boxes.map((b, i) => {
      const corners = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]].map(([x, y]) => project(Hinv, x, y).map(fr));
      return { box: b, score: det.scores[i], cls: det.cls[i], corners };
    });

    // detections on curb zones (islands, medians, loading bands) are never vehicles
    if (config.CURB_EXCLUDE)
      all = all.filter(({ corners: c }) => {
        const mx = fr(fr(fr(fr(c[0][0] + c[1][0]) + c[2][0]) + c[3][0]) / 4), my = fr(fr(fr(fr(c[0][1] + c[1][1]) + c[2][1]) + c[3][1]) / 4);
        const cx = pyRound(mx), cy = pyRound(my);
        return !(cx >= 0 && cx < this.W && cy >= 0 && cy < this.H && this.curb[cy * this.W + cx] > 0);
      });

    // occupancy detections (confidence >= CONF_THRESH); large vehicles across the slots (tall boxes)
    const sel = all.filter((d) => d.score >= fr(config.CONF_THRESH));
    const isCross = (d) => {
      const xs = d.corners.map((p) => p[0]), ys = d.corners.map((p) => p[1]);
      return crossIds.includes(d.cls) && fr(Math.max(...ys) - Math.min(...ys)) > fr(fr(config.CROSSWISE_ASPECT) * fr(Math.max(...xs) - Math.min(...xs)));
    };
    const vehicles = sel.filter((d) => vehicleIds.includes(d.cls)), crosswise = sel.filter(isCross);
    const shownBoxes = sel.filter((d) => vehicleIds.includes(d.cls) || isCross(d)).map((d) => d.box);
    const state = this.occ.update(vehicles.map((d) => d.corners), crosswise.map((d) => d.corners));
    const occupied = state.reduce((s, v) => s + v, 0);
    this.history.push(occupied);

    // vehicle tracks, and the predicted path of the moving ones outside the slots
    const keep = all.filter((d) => vehicleIds.includes(d.cls));
    const boxesRef = keep.map(({ corners: c }) => [Math.min(...c.map((p) => p[0])), Math.min(...c.map((p) => p[1])), Math.max(...c.map((p) => p[0])), Math.max(...c.map((p) => p[1]))]);
    this.tracker.update(boxesRef, keep.map((d) => d.score), keep.map((d) => NAMES[d.cls]), this.frameIdx);
    const moving = this.tracker.tracks.filter((t) => t.moving && t.missed <= 2 && t.heading !== null && !this.inParkingArea(t.pos));
    const fps = this.fps, fi = this.frameIdx, paths = new Map(), steps = Math.max(1, pyRound(config.PREDICT_SECONDS * fps));
    for (const t of moving) {
      this.shown.set(t.id, t);
      const path = t.predictPath(steps);
      paths.set(t.id, path);
      t.targetSlot = config.PREDICT_TARGET_SLOT ? findTargetSlot(path, this.slotCenters, Array.from(state, (s) => !s), config.TARGET_SLOT_DIST * this.pitch) : null;
      const end = path[path.length - 1];
      this.trackRows.push([fi, pyFixed(fi / fps, 3), t.id, t.cls, pyFixed(t.pos[0], 2), pyFixed(t.pos[1], 2), pyFixed(t.speed * fps * this.mPerPx * 3.6, 2), pyFixed(t.heading * DEG, 1), pyFixed(t.yawRate * DEG * fps, 2), pyFixed(end[0], 2), pyFixed(end[1], 2), t.targetSlot !== null ? this.slotIds[t.targetSlot] : ""]);
    }

    // per-frame statistics (camera motion measured at the image centre)
    const c0 = project(H, this.W / 2, this.H / 2), c1 = project(H, this.W / 2 + 100, this.H / 2), dx = c1[0] - c0[0], dy = c1[1] - c0[1], n = state.length;
    this.timeseries.push([fi, pyFixed(fi / fps, 3), n, occupied, n - occupied, pyFixed((100 * occupied) / Math.max(1, n), 2), pyFixed(c0[0] - this.W / 2, 3), pyFixed(c0[1] - this.H / 2, 3), pyFixed(Math.atan2(dy, dx) * DEG, 4), pyFixed(hypot(dx, dy) / 100, 5), inliers, shownBoxes.length, moving.length]);
    this.frameIdx++;
    this.processed++;
    return { H, state, boxes: shownBoxes, moving, paths, occupied };
  }

  timeseriesCsv() {
    const head = ["frame", "time_sec", "total", "occupied", "empty", "occupancy_pct", "shift_x", "shift_y", "rotation_deg", "scale", "stab_inliers", "vehicles", "moving_vehicles"];
    return [head, ...this.timeseries].map((r) => r.join(",")).join("\r\n") + "\r\n";
  }

  tracksCsv() {
    const head = ["frame", "time_sec", "track_id", "class", "x_ref", "y_ref", "speed_kmh", "heading_deg", "turn_rate_deg_s", "pred_x_ref", "pred_y_ref", "target_slot"];
    return [head, ...this.trackRows].map((r) => r.join(",")).join("\r\n") + "\r\n";
  }

  // the summary report, as json.dump(..., indent=2) writes it
  summaryJson({ video, elapsed }) {
    // frame_idx of the project: the frames processed (the same when the run starts at the first frame)
    const F = (v) => ({ f: v }), fps = this.fps, fi = this.processed, ids = this.slotIds;
    const hist = this.history.length ? this.history : [0], mean = npMean(hist), last = hist[hist.length - 1];
    const movers = [...this.shown.values()].sort((a, b) => a.id - b.id), mpp = this.mPerPx;
    const kmh = (v) => F(pyRoundN(v * fps * mpp * 3.6, 1));
    const lot = this.lot;
    const data = {
      video, resolution: `${this.W}x${this.H}`, fps: F(pyRoundN(fps, 2)), processed_frames: fi, analysis_duration_sec: F(pyRoundN(elapsed, 2)),
      model: config.MODEL_PATH, img_size: config.IMG_SIZE, conf: F(config.CONF_THRESH), overlap_thresh: F(config.OVERLAP_THRESH),
      lot: { skew_deg: F(lot.skew_deg), pitch_px: F(lot.pitch_px), lanes: lot.lanes, total_slots: ids.length },
      occupancy: {
        final_occupied: last, final_empty: ids.length - last, mean_occupied: F(pyRoundN(mean, 2)), min_occupied: Math.min(...hist), max_occupied: Math.max(...hist),
        mean_occupancy_pct: F(pyRoundN((100 * mean) / Math.max(1, ids.length), 2)),
      },
      slots: Object.fromEntries(ids.map((id, i) => [String(id), { occupied_ratio: F(npRoundN(this.occ.occupiedFrames[i] / Math.max(1, fi), 3)), final_state: this.occ.state[i] ? "occupied" : "empty" }])),
      trajectories: {
        prediction_horizon_sec: F(config.PREDICT_SECONDS), meters_per_pixel: F(pyRoundN(mpp, 5)), vehicles_with_trajectory: movers.length,
        vehicles: Object.fromEntries(movers.map((t) => [String(t.id), {
          class: t.cls, first_frame: t.firstFrame, last_frame: t.lastFrame, moving_sec: F(pyRoundN(t.movingFrames / fps, 2)),
          distance_m: F(npRoundN(t.distancePx * mpp, 1)), mean_speed_kmh: t.speeds.length ? kmh(npMean(t.speeds)) : F(0.0), max_speed_kmh: t.speeds.length ? kmh(Math.max(...t.speeds)) : F(0.0),
        }])),
      },
    };
    return pyJson(data);
  }

  dispose() {
    this.stabilizer?.dispose();
    this.occ.dispose();
  }
}

// json.dump(obj, indent=2) of Python, floats marked as { f: value }
export function pyJson(v, ind = "") {
  const next = ind + "  ";
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return String(v);
  if (typeof v === "number") return String(v);
  if (typeof v === "string") return JSON.stringify(v).replace(/[\u007f-￿]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
  if (typeof v === "object" && "f" in v && Object.keys(v).length === 1) return pyRepr(v.f);
  if (Array.isArray(v)) return v.length ? `[\n${v.map((x) => next + pyJson(x, next)).join(",\n")}\n${ind}]` : "[]";
  const e = Object.entries(v);
  return e.length ? `{\n${e.map(([k, x]) => `${next}${JSON.stringify(k)}: ${pyJson(x, next)}`).join(",\n")}\n${ind}}` : "{}";
}
