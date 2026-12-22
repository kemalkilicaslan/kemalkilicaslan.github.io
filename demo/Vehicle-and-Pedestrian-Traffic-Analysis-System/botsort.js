// The project's from-scratch BoT-SORT tracker (BotSort.cpp, STrack.cpp, KalmanFilterXYWH.cpp, Matching.cpp,
// Hungarian.cpp, GMC.cpp), ported line by line. The C++ keeps boxes in float and the Kalman state in double; the
// port does the same with Math.fround where the C++ rounds to float.
const f = Math.fround;

// ---- KalmanFilterXYWH: 8-state constant velocity filter on (x, y, w, h) ------------------------------------------------
const STD_POS = 1 / 20, STD_VEL = 1 / 160;

function initiate(m) {
  const mean = new Float64Array(8), cov = new Float64Array(64);
  for (let i = 0; i < 4; i++) mean[i] = m[i];
  const w = m[2], h = m[3];
  const s = [2 * STD_POS * w, 2 * STD_POS * h, 2 * STD_POS * w, 2 * STD_POS * h, 10 * STD_VEL * w, 10 * STD_VEL * h, 10 * STD_VEL * w, 10 * STD_VEL * h];
  for (let i = 0; i < 8; i++) cov[i * 9] = s[i] * s[i];
  return { mean, cov };
}

function predict(mean, cov) {
  const w = mean[2], h = mean[3];
  const q = [STD_POS * w, STD_POS * h, STD_POS * w, STD_POS * h, STD_VEL * w, STD_VEL * h, STD_VEL * w, STD_VEL * h];
  // mean = F mean, F = [[I, I], [0, I]]
  for (let i = 0; i < 4; i++) mean[i] += mean[i + 4];
  // cov = F cov F^T + Q
  const fc = new Float64Array(64);
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) fc[r * 8 + c] = cov[r * 8 + c] + (r < 4 ? cov[(r + 4) * 8 + c] : 0);
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) cov[r * 8 + c] = fc[r * 8 + c] + (c < 4 ? fc[r * 8 + c + 4] : 0);
  for (let i = 0; i < 8; i++) cov[i * 9] += q[i] * q[i];
}

// Kalman update; the gain is solved with a Cholesky factorization, as cv::solve(DECOMP_CHOLESKY) does
function update(mean, cov, m) {
  const w = mean[2], h = mean[3];
  const s = [STD_POS * w, STD_POS * h, STD_POS * w, STD_POS * h];
  const S = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) S[r * 4 + c] = cov[r * 8 + c] + (r === c ? s[r] * s[r] : 0);
  // S = L L^T
  const L = new Float64Array(16);
  for (let i = 0; i < 4; i++)
    for (let j = 0; j <= i; j++) {
      let sum = S[i * 4 + j];
      for (let k = 0; k < j; k++) sum -= L[i * 4 + k] * L[j * 4 + k];
      L[i * 4 + j] = i === j ? Math.sqrt(sum) : sum / L[j * 4 + j];
    }
  // K^T (4 x 8) solves S K^T = (cov H^T)^T, column by column
  const KT = new Float64Array(32);
  for (let col = 0; col < 8; col++) {
    const b = [cov[col * 8], cov[col * 8 + 1], cov[col * 8 + 2], cov[col * 8 + 3]], y = [0, 0, 0, 0], x = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      let v = b[i];
      for (let k = 0; k < i; k++) v -= L[i * 4 + k] * y[k];
      y[i] = v / L[i * 5];
    }
    for (let i = 3; i >= 0; i--) {
      let v = y[i];
      for (let k = i + 1; k < 4; k++) v -= L[k * 4 + i] * x[k];
      x[i] = v / L[i * 5];
    }
    for (let i = 0; i < 4; i++) KT[i * 8 + col] = x[i];
  }
  const inn = [m[0] - mean[0], m[1] - mean[1], m[2] - mean[2], m[3] - mean[3]];
  for (let r = 0; r < 8; r++) for (let k = 0; k < 4; k++) mean[r] += KT[k * 8 + r] * inn[k];
  // cov -= K S K^T
  const KS = new Float64Array(32);
  for (let r = 0; r < 8; r++) for (let c = 0; c < 4; c++) {
    let v = 0;
    for (let k = 0; k < 4; k++) v += KT[k * 8 + r] * S[k * 4 + c];
    KS[r * 4 + c] = v;
  }
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    let v = 0;
    for (let k = 0; k < 4; k++) v += KS[r * 4 + k] * KT[k * 8 + c];
    cov[r * 8 + c] -= v;
  }
}

// ---- STrack ------------------------------------------------------------------------------------------------------------
export const State = { New: 0, Tracked: 1, Lost: 2, Removed: 3 };

class STrack {
  constructor(tlwh, score, cls, ids) {
    Object.assign(this, { raw: tlwh, score, cls, ids, trackId: 0, isActivated: false, state: State.New, frameId: 0, startFrame: 0, trackletLen: 0, mean: null, cov: null });
  }
  tlwh() {
    if (!this.mean) return this.raw;
    const x = f(this.mean[0]), y = f(this.mean[1]), w = f(this.mean[2]), h = f(this.mean[3]);
    return [f(x - f(w / 2)), f(y - f(h / 2)), w, h];
  }
  // (x1, y1, x2, y2)
  tlbr() {
    const [x, y, w, h] = this.tlwh();
    return [x, y, f(x + w), f(y + h)];
  }
  static meas([x, y, w, h]) {
    return [f(x + f(w / 2)), f(y + f(h / 2)), w, h];
  }
  activate(frameId) {
    this.trackId = this.ids.next();
    Object.assign(this, initiate(STrack.meas(this.raw)));
    this.trackletLen = 0;
    this.state = State.Tracked;
    if (frameId === 1) this.isActivated = true;
    this.frameId = this.startFrame = frameId;
  }
  reActivate(t, frameId) {
    update(this.mean, this.cov, STrack.meas(t.tlwh()));
    this.trackletLen = 0;
    this.state = State.Tracked;
    this.isActivated = true;
    this.frameId = frameId;
    this.score = t.score;
    this.cls = t.cls;
  }
  update(t, frameId) {
    this.frameId = frameId;
    this.trackletLen++;
    update(this.mean, this.cov, STrack.meas(t.tlwh()));
    this.state = State.Tracked;
    this.isActivated = true;
    this.score = t.score;
    this.cls = t.cls;
  }
  predict() {
    if (this.state !== State.Tracked) this.mean[6] = this.mean[7] = 0;
    predict(this.mean, this.cov);
  }
}

// multi_gmc: the affine's 2 x 2 block applied to every (x, y), (w, h), (vx, vy), (vw, vh) pair, its shift to (x, y)
function multiGmc(tracks, H) {
  const [a, b, tx, c, d, ty] = H;
  for (const t of tracks) {
    if (!t.mean) continue;
    const m = t.mean, P = t.cov;
    for (let k = 0; k < 8; k += 2) [m[k], m[k + 1]] = [a * m[k] + b * m[k + 1], c * m[k] + d * m[k + 1]];
    m[0] += tx;
    m[1] += ty;
    // P = R8 P R8^T
    const T = new Float64Array(64);
    for (let r = 0; r < 8; r++) {
      const r0 = r & ~1, [p, q] = r % 2 ? [c, d] : [a, b];
      for (let col = 0; col < 8; col++) T[r * 8 + col] = p * P[r0 * 8 + col] + q * P[(r0 + 1) * 8 + col];
    }
    for (let r = 0; r < 8; r++)
      for (let col = 0; col < 8; col++) {
        const c0 = col & ~1, [p, q] = col % 2 ? [c, d] : [a, b];
        P[r * 8 + col] = T[r * 8 + c0] * p + T[r * 8 + c0 + 1] * q;
      }
  }
}

// ---- Matching ----------------------------------------------------------------------------------------------------------
function iouOf(a, b) {
  const iw = Math.max(0, f(Math.min(a[2], b[2]) - Math.max(a[0], b[0])));
  const ih = Math.max(0, f(Math.min(a[3], b[3]) - Math.max(a[1], b[1])));
  const inter = f(iw * ih);
  const areaA = f(Math.max(0, f(a[2] - a[0])) * Math.max(0, f(a[3] - a[1])));
  const areaB = f(Math.max(0, f(b[2] - b[0])) * Math.max(0, f(b[3] - b[1])));
  const uni = f(f(areaA + areaB) - inter);
  return uni <= 0 ? 0 : f(inter / uni);
}

function iouDistance(tracks, dets) {
  const db = dets.map((d) => d.tlbr());
  return tracks.map((t) => {
    const a = t.tlbr();
    return db.map((b) => 1 - iouOf(a, b));
  });
}

function fuseScore(cost, dets) {
  for (const row of cost) for (let j = 0; j < row.length; j++) row[j] = 1 - (1 - row[j]) * dets[j].score;
}

// Kuhn-Munkres with potentials (Hungarian.cpp), transposed when there are more rows than columns
export function hungarian(costIn) {
  const n = costIn.length;
  if (!n) return [];
  const m = costIn[0].length;
  if (!m) return new Array(n).fill(-1);
  const transposed = n > m;
  const a = transposed ? Array.from({ length: m }, (_, j) => costIn.map((row) => row[j])) : costIn;
  const rows = transposed ? m : n, cols = transposed ? n : m;
  const INF = Number.MAX_VALUE / 4;
  const u = new Float64Array(rows + 1), v = new Float64Array(cols + 1);
  const p = new Int32Array(cols + 1), way = new Int32Array(cols + 1);
  for (let i = 1; i <= rows; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(cols + 1).fill(INF), used = new Uint8Array(cols + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let j1 = -1, delta = INF;
      for (let j = 1; j <= cols; j++)
        if (!used[j]) {
          const cur = a[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      for (let j = 0; j <= cols; j++)
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }
  const rowToCol = new Array(rows).fill(-1);
  for (let j = 1; j <= cols; j++) if (p[j] !== 0) rowToCol[p[j] - 1] = j - 1;
  if (!transposed) return rowToCol;
  const out = new Array(n).fill(-1);
  for (let k = 0; k < rows; k++) if (rowToCol[k] >= 0 && rowToCol[k] < n) out[rowToCol[k]] = k;
  return out;
}

function linearAssignment(cost, nRows, nCols, thresh) {
  const r = { matches: [], unmatchedRows: [], unmatchedCols: [] };
  if (!nRows || !nCols) {
    for (let i = 0; i < nRows; i++) r.unmatchedRows.push(i);
    for (let j = 0; j < nCols; j++) r.unmatchedCols.push(j);
    return r;
  }
  const rowToCol = hungarian(cost), used = new Uint8Array(nCols);
  for (let i = 0; i < nRows; i++) {
    const j = rowToCol[i];
    if (j >= 0 && cost[i][j] <= thresh) {
      r.matches.push([i, j]);
      used[j] = 1;
    } else r.unmatchedRows.push(i);
  }
  for (let j = 0; j < nCols; j++) if (!used[j]) r.unmatchedCols.push(j);
  return r;
}

// ---- GMC: sparse optical flow camera motion (GMC.cpp, downscale 2) -----------------------------------------------------
// OpenCV.js has no estimateAffinePartial2D, so the 4-parameter fit is done here: RANSAC on 2-point samples with
// OpenCV's random generator and stopping rule (3 px threshold, 2000 iterations, 0.99 confidence), then the
// least-squares fit on the inliers, which is what OpenCV's 10 Levenberg-Marquardt refinement steps converge to.
class CvRng {
  constructor() {
    this.state = 0xffffffffffffffffn;
  }
  next() {
    this.state = (this.state & 0xffffffffn) * 4164903690n + (this.state >> 32n);
    this.state &= 0xffffffffffffffffn;
    return Number(this.state & 0xffffffffn);
  }
  uniform(n) {
    return this.next() % n;
  }
}

function similarityFrom2(p, q, i, j) {
  const dx = p[2 * i] - p[2 * j], dy = p[2 * i + 1] - p[2 * j + 1], DX = q[2 * i] - q[2 * j], DY = q[2 * i + 1] - q[2 * j + 1];
  const d = dx * dx + dy * dy;
  if (d < 1e-12) return null;
  const a = (dx * DX + dy * DY) / d, b = (dx * DY - dy * DX) / d;
  return [a, b, q[2 * i] - (a * p[2 * i] - b * p[2 * i + 1]), q[2 * i + 1] - (b * p[2 * i] + a * p[2 * i + 1])];
}

export function estimateAffinePartial2D(p, q, thresh = 3, maxIters = 2000, confidence = 0.99) {
  const n = p.length / 2;
  if (n < 2) return null;
  const t2 = f(thresh * thresh), rng = new CvRng();
  let best = null, bestCount = 0, niters = maxIters;
  const inliers = (M) => {
    const mask = new Uint8Array(n);
    let k = 0;
    for (let i = 0; i < n; i++) {
      const ex = M[0] * p[2 * i] - M[1] * p[2 * i + 1] + M[2] - q[2 * i], ey = M[1] * p[2 * i] + M[0] * p[2 * i + 1] + M[3] - q[2 * i + 1];
      if (f(ex * ex + ey * ey) <= t2) (mask[i] = 1), k++;
    }
    return [k, mask];
  };
  let bestMask = null;
  for (let iter = 0; iter < niters; iter++) {
    let i = rng.uniform(n), j = rng.uniform(n), tries = 0;
    while (j === i && tries++ < 100) j = rng.uniform(n);
    const M = similarityFrom2(p, q, i, j);
    if (!M) continue;
    const [k, mask] = inliers(M);
    if (k > Math.max(bestCount, 1)) {
      [best, bestCount, bestMask] = [M, k, mask];
      const ep = (n - k) / n, num = Math.log(Math.max(1 - confidence, Number.MIN_VALUE)), den = 1 - (1 - ep) ** 2;
      if (den >= Number.MIN_VALUE) {
        const ld = Math.log(den);
        niters = ld >= 0 || -num >= niters * -ld ? niters : Math.round(num / ld);
      }
    }
  }
  if (!best) return null;
  if (bestCount > 2) {
    // least squares on the inliers
    let mx = 0, my = 0, MX = 0, MY = 0;
    for (let i = 0; i < n; i++) if (bestMask[i]) (mx += p[2 * i]), (my += p[2 * i + 1]), (MX += q[2 * i]), (MY += q[2 * i + 1]);
    [mx, my, MX, MY] = [mx / bestCount, my / bestCount, MX / bestCount, MY / bestCount];
    let sa = 0, sb = 0, ss = 0;
    for (let i = 0; i < n; i++) {
      if (!bestMask[i]) continue;
      const x = p[2 * i] - mx, y = p[2 * i + 1] - my, X = q[2 * i] - MX, Y = q[2 * i + 1] - MY;
      sa += x * X + y * Y;
      sb += x * Y - y * X;
      ss += x * x + y * y;
    }
    if (ss > 1e-12) {
      const a = sa / ss, b = sb / ss;
      best = [a, b, MX - (a * mx - b * my), MY - (b * mx + a * my)];
    }
  }
  const [a, b, tx, ty] = best;
  return [a, -b, tx, b, a, ty];
}

class GMC {
  constructor(cv, downscale = 2) {
    Object.assign(this, { cv, downscale, prev: null, prevPts: null });
  }
  reset() {
    this.prev?.delete();
    this.prevPts?.delete();
    this.prev = this.prevPts = null;
  }
  // rgba: a cv.Mat of the frame; returns [a, b, tx, c, d, ty]
  apply(rgba) {
    const cv = this.cv, H = [1, 0, 0, 0, 1, 0];
    const gray = new cv.Mat();
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
    if (this.downscale > 1) cv.resize(gray, gray, new cv.Size(Math.trunc(rgba.cols / this.downscale), Math.trunc(rgba.rows / this.downscale)));
    const pts = new cv.Mat(), none = new cv.Mat();
    cv.goodFeaturesToTrack(gray, pts, 1000, 0.01, 1, none, 3, false, 0.04);
    none.delete();
    if (!this.prev || !this.prevPts || this.prevPts.rows === 0) {
      this.reset();
      [this.prev, this.prevPts] = [gray, pts];
      return H;
    }
    const next = new cv.Mat(), status = new cv.Mat(), err = new cv.Mat();
    cv.calcOpticalFlowPyrLK(this.prev, gray, this.prevPts, next, status, err, new cv.Size(21, 21), 3, new cv.TermCriteria(cv.TERM_CRITERIA_COUNT + cv.TERM_CRITERIA_EPS, 30, 0.01));
    const a = [], b = [];
    for (let i = 0; i < status.rows; i++)
      if (status.data[i]) {
        a.push(this.prevPts.data32F[2 * i], this.prevPts.data32F[2 * i + 1]);
        b.push(next.data32F[2 * i], next.data32F[2 * i + 1]);
      }
    next.delete();
    status.delete();
    err.delete();
    if (a.length / 2 > 4) {
      const M = estimateAffinePartial2D(Float32Array.from(a), Float32Array.from(b));
      if (M) {
        H.splice(0, 6, ...M);
        if (this.downscale > 1) {
          H[2] *= this.downscale;
          H[5] *= this.downscale;
        }
      }
    }
    this.reset();
    [this.prev, this.prevPts] = [gray, pts];
    return H;
  }
}

// ---- BotSort (botsort.yaml defaults) -----------------------------------------------------------------------------------
export const BOTSORT = { trackHighThresh: 0.5, trackLowThresh: 0.1, newTrackThresh: 0.6, trackBuffer: 30, matchThresh: 0.8, fuseScore: true, proximityThresh: 0.5 };

const joint = (a, b) => {
  const seen = new Set(a.map((t) => t.trackId));
  return [...a, ...b.filter((t) => !seen.has(t.trackId) && seen.add(t.trackId))];
};
const sub = (a, b) => {
  const drop = new Set(b.map((t) => t.trackId));
  return a.filter((t) => !drop.has(t.trackId));
};

export class BotSort {
  constructor(cv, frameRate = 30) {
    this.p = BOTSORT;
    this.gmc = new GMC(cv, 2);
    this.ids = { n: 0, next() { return ++this.n; } };
    this.frameId = 0;
    this.tracked = [];
    this.lost = [];
    this.setFrameRate(frameRate);
  }
  setFrameRate(fps) {
    this.maxTimeLost = Math.max(1, Math.trunc((fps / 30) * this.p.trackBuffer));
  }
  dispose() {
    this.gmc.reset();
  }
  #dists(tracks, dets) {
    const d = iouDistance(tracks, dets);
    if (this.p.fuseScore) fuseScore(d, dets);
    return d;
  }
  // detections: [{ tlwh: [x, y, w, h], score, cls }]; rgba: the frame as a cv.Mat (warp: a given camera motion, for
  // tests). Returns the active tracks.
  update(detections, rgba, warpIn = null) {
    const p = this.p, fid = ++this.frameId;
    const activated = [], refind = [], lostNow = [];
    const make = (ds) => ds.map((d) => new STrack(d.tlwh, d.score, d.cls, this.ids));
    const detsHigh = make(detections.filter((d) => d.score >= p.trackHighThresh));
    const detsLow = make(detections.filter((d) => d.score < p.trackHighThresh && d.score > p.trackLowThresh));
    const unconfirmed = this.tracked.filter((t) => !t.isActivated);
    const pool = joint(this.tracked.filter((t) => t.isActivated), this.lost);
    for (const t of pool) t.predict();
    const warp = warpIn || this.gmc.apply(rgba);
    multiGmc(pool, warp);
    multiGmc(unconfirmed, warp);

    // first association: high-score detections with the whole pool
    const a1 = linearAssignment(this.#dists(pool, detsHigh), pool.length, detsHigh.length, p.matchThresh);
    for (const [ti, di] of a1.matches) {
      const t = pool[ti];
      if (t.state === State.Tracked) (t.update(detsHigh[di], fid), activated.push(t));
      else (t.reActivate(detsHigh[di], fid), refind.push(t));
    }
    // second association: low-score detections with the tracks still unmatched
    const rTracked = a1.unmatchedRows.map((i) => pool[i]).filter((t) => t.state === State.Tracked);
    const a2 = linearAssignment(iouDistance(rTracked, detsLow), rTracked.length, detsLow.length, 0.5);
    for (const [ti, di] of a2.matches) {
      const t = rTracked[ti];
      if (t.state === State.Tracked) (t.update(detsLow[di], fid), activated.push(t));
      else (t.reActivate(detsLow[di], fid), refind.push(t));
    }
    for (const i of a2.unmatchedRows) {
      const t = rTracked[i];
      if (t.state !== State.Lost) {
        t.state = State.Lost;
        lostNow.push(t);
      }
    }
    // unconfirmed tracks with the remaining high-score detections
    const rest = a1.unmatchedCols.map((i) => detsHigh[i]);
    const a3 = linearAssignment(this.#dists(unconfirmed, rest), unconfirmed.length, rest.length, 0.7);
    for (const [ti, di] of a3.matches) {
      unconfirmed[ti].update(rest[di], fid);
      activated.push(unconfirmed[ti]);
    }
    for (const i of a3.unmatchedRows) unconfirmed[i].state = State.Removed;
    // new tracks from the high-score detections left over
    for (const i of a3.unmatchedCols) {
      const t = rest[i];
      if (t.score < p.newTrackThresh) continue;
      t.activate(fid);
      activated.push(t);
    }
    // lost tracks missing for too long
    this.lost = this.lost.filter((t) => {
      if (fid - t.frameId > this.maxTimeLost) {
        t.state = State.Removed;
        return false;
      }
      return true;
    });
    this.tracked = joint(joint(this.tracked.filter((t) => t.state === State.Tracked), activated), refind);
    this.lost = [...sub(this.lost, this.tracked), ...lostNow];
    return this.tracked.filter((t) => t.isActivated);
  }
}
