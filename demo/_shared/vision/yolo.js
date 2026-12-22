// Ultralytics YOLO models (ONNX) in the browser with ONNX Runtime Web: WebGPU when the browser has it, WebAssembly otherwise.
// Pre-processing follows Ultralytics' LetterBox (keep the aspect ratio, pad with grey 114, centre the image);
// post-processing reads the output layouts the demos use:
//   end-to-end [1, N, 6]      x1, y1, x2, y2, score, class  (YOLO26, no NMS needed)
//   raw        [1, 4+nc, A]   cx, cy, w, h, one score per class (YOLOv8 / YOLO12), followed by NMS
//   raw pose   [1, 56, A]     cx, cy, w, h, person score, 17 x (x, y, confidence)
//   raw seg    [1, 4+nc+32, A] and prototypes [1, 32, H/4, W/4]: the 32 mask coefficients follow the class scores
// iPhone and iPad (where every browser runs Safari's WebKit) get the WebAssembly-only build of ONNX Runtime and no WebGPU:
// it needs about 140 MB less memory, and Safari on iOS closes a page that uses too much ("A problem repeatedly occurred").
// They get version 1.22.0 of it (in ort/ios/): from 1.23 on, Safari on iOS 16 runs past its memory limit (1.5 GB on an
// iPhone 8 Plus) while it starts ONNX Runtime, about 45 s after the page opens, and closes the page again and again;
// 1.22.0 starts in about 3 s and peaks at about 0.6 GB there (measured on an iPhone 8 Plus with iOS 16.7.2). Its memory is
// not shared (see ort/ios/ort-wasm-simd-threaded.mjs), so it always runs on one thread.
export const IOS = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const ORT = IOS ? "../ort/ios/" : "../ort/";
const ort = await import(IOS ? "../ort/ios/ort.wasm.min.mjs" : "../ort/ort.webgpu.min.mjs");

ort.env.wasm.wasmPaths = new URL(ORT, import.meta.url).href;
ort.env.wasm.numThreads = globalThis.crossOriginIsolated && !IOS ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = "error";

export const COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
  "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
  "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
  "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
  "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
  "teddy bear", "hair drier", "toothbrush"];

export const MODELS = new URL("../models/", import.meta.url).href;

// Python's round(): a half goes to the even neighbour, as in Ultralytics' letterbox arithmetic
const pyRound = (v) => {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};

async function download(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.split("/").pop()}: HTTP ${res.status}`);
  // content-length is the size on the wire. GitHub Pages sends these files gzip-compressed, so the body the browser
  // hands over is larger than that: the buffer grows as needed and the whole stream is read.
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  let out = new Uint8Array(total);
  const reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) {
      const bigger = new Uint8Array(Math.max(Math.ceil(out.length * 1.25), got + value.length));
      bigger.set(out.subarray(0, got));
      out = bigger;
    }
    out.set(value, got);
    got += value.length;
    onProgress?.(Math.min(got / total, 1), total);
  }
  return got === out.length ? out : out.subarray(0, got);
}

// .onnxq files (written by the site's pack script): the fp32 graph plus its large weights stored as IEEE half floats.
// The weights are widened back to fp32 here and handed to ONNX Runtime as external data, so the model that runs is
// the original fp32 graph; only the download is half the size.
//   "ONQ1", uint32 header length, JSON header, graph (padded to 4 bytes), weights
let HALF = null;
function halfTable() {
  if (HALF) return HALF;
  HALF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    HALF[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return HALF;
}
function unpack(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== "ONQ1") return { model: bytes };
  const hlen = view.getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + hlen)));
  const gstart = 8 + hlen, model = bytes.subarray(gstart, gstart + head.graph);
  let p = gstart + head.graph + ((4 - (head.graph % 4)) % 4);
  const out = new Float32Array(head.size / 4), T = halfTable();
  for (const t of head.tensors) {
    if (t.enc !== "f16") throw new Error(`unknown weight encoding ${t.enc}`);
    const src = new Uint16Array(bytes.buffer.slice(bytes.byteOffset + p, bytes.byteOffset + p + t.n * 2));
    for (let i = 0, o = t.off / 4; i < t.n; i++) out[o + i] = T[src[i]];
    p += t.n * 2 + ((4 - ((t.n * 2) % 4)) % 4);
  }
  return { model, externalData: [{ path: head.location, data: new Uint8Array(out.buffer) }] };
}

async function hasWebGPU() {
  try {
    return !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
  } catch {
    return false;
  }
}

export { ort };

// Download a model from the shared models folder and open an ONNX Runtime session on it: WebGPU first, then WebAssembly.
// parts: the file is split into file.1 ... file.N (each under GitHub's 100 MB limit) and joined here
export async function openSession(file, { parts = 1, onProgress, eps = null } = {}) {
  let bytes;
  if (parts > 1) {
    const chunks = [];
    for (let i = 0; i < parts; i++)
      chunks.push(await download(`${MODELS}${file}.${i + 1}`, (f, total) => onProgress?.((i + f) / parts, total * parts)));
    bytes = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
    chunks.reduce((o, c) => (bytes.set(c, o), o + c.length), 0);
  } else bytes = await download(MODELS + file, onProgress);
  const { model, externalData } = unpack(bytes);
  let error = null;
  for (const ep of eps || (!IOS && (await hasWebGPU()) ? ["webgpu", "wasm"] : ["wasm"])) {
    try {
      const session = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: "all", logSeverityLevel: 3, ...(externalData && { externalData }) });
      return { session, backend: ep };
    } catch (e) {
      error = e;
    }
  }
  throw error;
}

export const backendName = (backend) => (backend === "webgpu" ? "WebGPU" : "WebAssembly (CPU)");

export class Yolo {
  // kind: "detect", "pose" or "segment"
  // rect: for a model exported with dynamic=True, pad the image only up to the next multiple of 32, as Ultralytics'
  //       predict() does (rect=True), instead of to a size x size square
  // linear: shrink the image as cv2.resize(INTER_LINEAR) does in Ultralytics' LetterBox (no smoothing) instead of
  //       with the canvas; slower, but the model sees the pixels it sees in Python, which matters for large frames
  static async load(file, { kind = "detect", size = 0, parts = 1, rect = false, linear = false, onProgress } = {}) {
    const { session, backend } = await openSession(file, { parts, onProgress });
    return new Yolo(session, backend, kind, size, rect, linear);
  }

  constructor(session, backend, kind, size, rect = false, linear = false) {
    this.session = session;
    this.backend = backend;
    this.kind = kind;
    this.input = session.inputNames[0];
    const meta = session.inputMetadata?.[0];
    this.fixed = Array.isArray(meta?.shape) && typeof meta.shape[3] === "number" ? meta.shape[3] : 0;
    this.rect = rect && !this.fixed;
    this.linear = linear;
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    this.busy = Promise.resolve();
    this.resize(size || this.fixed || 640);
  }

  // input size in pixels; only a model exported with dynamic=True takes another size than its own
  resize(size) {
    if (this.fixed && size !== this.fixed) throw new Error(`this model only takes ${this.fixed} px`);
    this.size = size;
  }

  get backendName() {
    return backendName(this.backend);
  }

  // source: a canvas, image or video; crop: optional [x, y, w, h] in source pixels
  letterbox(source, crop) {
    const S = this.size;
    const [sx, sy, sw, sh] = crop || [0, 0, source.videoWidth || source.naturalWidth || source.width, source.videoHeight || source.naturalHeight || source.height];
    const r = Math.min(S / sw, S / sh);
    const nw = Math.max(pyRound(sw * r), 1), nh = Math.max(pyRound(sh * r), 1);
    // the model input: the square, or with rect the image plus the padding that makes each side a multiple of 32
    const W = this.rect ? nw + ((S - nw) % 32) : S, H = this.rect ? nh + ((S - nh) % 32) : S;
    const left = pyRound((W - nw) / 2 - 0.1), top = pyRound((H - nh) / 2 - 0.1);
    if (this.canvas.width !== W || this.canvas.height !== H) Object.assign(this.canvas, { width: W, height: H });
    if (this.tensor?.length !== 3 * W * H) this.tensor = new Float32Array(3 * W * H);
    if (this.linear) this.#resizeLinear(source, [sx, sy, sw, sh], nw, nh, left, top, W, H);
    else this.#drawCanvas(source, [sx, sy, sw, sh], nw, nh, left, top, W, H);
    // map from model input pixels back to source pixels, each axis by its own rounded side as scale_boxes() does
    const gx = nw / sw, gy = nh / sh;
    return { r, left, top, sx, sy, sw, sh, W, H, back: (x, y) => [sx + (x - left) / gx, sy + (y - top) / gy] };
  }

  #drawCanvas(source, [sx, sy, sw, sh], nw, nh, left, top, W, H) {
    const c = this.ctx;
    c.fillStyle = "rgb(114,114,114)";
    c.fillRect(0, 0, W, H);
    c.imageSmoothingQuality = "medium";
    c.drawImage(source, sx, sy, sw, sh, left, top, nw, nh);
    const px = c.getImageData(0, 0, W, H).data;
    const t = this.tensor, plane = W * H;
    for (let i = 0, j = 0; i < plane; i++, j += 4) {
      t[i] = px[j] / 255;
      t[i + plane] = px[j + 1] / 255;
      t[i + 2 * plane] = px[j + 2] / 255;
    }
  }

  // cv2.resize(INTER_LINEAR): every output pixel blends the 2 x 2 source pixels around (d + 0.5) * scale - 0.5,
  // with no smoothing when shrinking; the image goes into the grey (114) letterbox at (left, top)
  #resizeLinear(source, crop, nw, nh, left, top, W, H) {
    const [sx, sy, sw, sh] = crop.map(Math.round);
    let ctx = source.getContext?.("2d", { willReadFrequently: true });
    if (!ctx) {
      // a video or image: copy the crop to a canvas first
      const c = Object.assign(document.createElement("canvas"), { width: sw, height: sh });
      ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, sw, sh);
    }
    const px = ctx.canvas === source ? ctx.getImageData(sx, sy, sw, sh).data : ctx.getImageData(0, 0, sw, sh).data;
    const taps = (n, m) => {
      const o = new Int32Array(n), a = new Float32Array(n), s = m / n;
      for (let d = 0; d < n; d++) {
        let f = (d + 0.5) * s - 0.5, i = Math.floor(f);
        f -= i;
        if (i < 0) [i, f] = [0, 0];
        if (i >= m - 1) [i, f] = [m - 1, 0];
        o[d] = i;
        a[d] = f;
      }
      return [o, a];
    };
    const [xo, xa] = taps(nw, sw), [yo, ya] = taps(nh, sh);
    const t = this.tensor, plane = W * H, g = 114 / 255;
    t.fill(g);
    for (let dy = 0; dy < nh; dy++) {
      const r0 = yo[dy] * sw, r1 = Math.min(yo[dy] + 1, sh - 1) * sw, b = ya[dy], o = (top + dy) * W + left;
      for (let dx = 0; dx < nw; dx++) {
        const c0 = xo[dx], c1 = Math.min(c0 + 1, sw - 1), a = xa[dx];
        const p00 = (r0 + c0) * 4, p01 = (r0 + c1) * 4, p10 = (r1 + c0) * 4, p11 = (r1 + c1) * 4;
        for (let k = 0; k < 3; k++) {
          const u = px[p00 + k] + (px[p01 + k] - px[p00 + k]) * a, v = px[p10 + k] + (px[p11 + k] - px[p10 + k]) * a;
          t[o + dx + k * plane] = Math.round(u + (v - u) * b) / 255;
        }
      }
    }
  }

  // Returns { boxes: [{ x1, y1, x2, y2, score, cls, kpts? }], ms, raw }
  // opts: conf, iou, classes (array of class ids or null), agnostic, maxDet, crop; decode: false returns only raw, for
  // demos that decode the output the way their project does
  async run(source, opts = {}) {
    const job = this.busy.then(() => this.#run(source, opts));
    this.busy = job.catch(() => {});
    return job;
  }

  async #run(source, { conf = 0.25, iou = 0.7, classes = null, agnostic = false, maxDet = 300, crop = null, decode = true } = {}) {
    const t0 = performance.now();
    const lb = this.letterbox(source, crop);
    const feeds = { [this.input]: new ort.Tensor("float32", this.tensor, [1, 3, lb.H, lb.W]) };
    const out = await this.session.run(feeds);
    const y = out[this.session.outputNames[0]];
    const data = y.data, dims = y.dims;
    if (!decode) return { boxes: [], ms: performance.now() - t0, raw: { data, dims, lb } };
    const keep = classes ? new Set(classes) : null;
    let boxes = [];
    const clip = (b) => {
      b.x1 = Math.max(lb.sx, Math.min(lb.sx + lb.sw, b.x1));
      b.x2 = Math.max(lb.sx, Math.min(lb.sx + lb.sw, b.x2));
      b.y1 = Math.max(lb.sy, Math.min(lb.sy + lb.sh, b.y1));
      b.y2 = Math.max(lb.sy, Math.min(lb.sy + lb.sh, b.y2));
      return b;
    };
    if (dims[2] === 6 && dims[1] <= 3000) {
      // end-to-end: rows of x1, y1, x2, y2, score, class
      for (let i = 0; i < dims[1]; i++) {
        const o = i * 6, score = data[o + 4], cls = Math.round(data[o + 5]);
        if (score < conf || (keep && !keep.has(cls))) continue;
        const [x1, y1] = lb.back(data[o], data[o + 1]);
        const [x2, y2] = lb.back(data[o + 2], data[o + 3]);
        boxes.push(clip({ x1, y1, x2, y2, score, cls }));
      }
      boxes.sort((a, b) => b.score - a.score);
      boxes = boxes.slice(0, maxDet);
    } else {
      // raw: channels first, one column per anchor
      const C = dims[1], A = dims[2];
      const pose = this.kind === "pose";
      const seg = this.kind === "segment" ? out[this.session.outputNames[1]] : null;
      const nm = seg ? seg.dims[1] : 0;
      const nc = pose ? 1 : C - 4 - nm;
      for (let a = 0; a < A; a++) {
        let best = -1, score = 0;
        for (let c = 0; c < nc; c++) {
          const s = data[(4 + c) * A + a];
          if (s > score && (!keep || keep.has(c))) [score, best] = [s, c];
        }
        if (score < conf) continue;
        const cx = data[a], cy = data[A + a], w = data[2 * A + a], h = data[3 * A + a];
        const [x1, y1] = lb.back(cx - w / 2, cy - h / 2);
        const [x2, y2] = lb.back(cx + w / 2, cy + h / 2);
        const b = clip({ x1, y1, x2, y2, score, cls: best });
        if (pose) {
          const k = new Float32Array(51);
          for (let p = 0; p < 17; p++) {
            const [kx, ky] = lb.back(data[(5 + p * 3) * A + a], data[(6 + p * 3) * A + a]);
            k[p * 3] = kx;
            k[p * 3 + 1] = ky;
            k[p * 3 + 2] = data[(7 + p * 3) * A + a];
          }
          b.kpts = k;
        }
        if (seg) {
          const k = new Float32Array(nm);
          for (let m = 0; m < nm; m++) k[m] = data[(4 + nc + m) * A + a];
          b.coef = k;
        }
        boxes.push(b);
      }
      boxes = nms(boxes, iou, agnostic || pose, maxDet);
      if (seg) return { boxes, ms: performance.now() - t0, raw: { data, dims, lb, protos: { data: seg.data, dims: seg.dims } } };
    }
    return { boxes, ms: performance.now() - t0, raw: { data, dims, lb } };
  }
}

export function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

export function nms(boxes, thr, agnostic = false, maxDet = 300) {
  boxes.sort((a, b) => b.score - a.score);
  const out = [];
  for (const b of boxes) {
    if (out.length >= maxDet) break;
    if (out.every((k) => (!agnostic && k.cls !== b.cls) || iou(k, b) <= thr)) out.push(b);
  }
  return out;
}

// Instance masks at the size of the source image (W x H), as Ultralytics' process_mask_local() makes them with
// retina_masks (the default in predict): every pixel of a box samples the prototype logits bilinearly, columns first,
// with the letterbox padding left out, and belongs to the mask where the logit is above 0.
// raw: the raw output of run() on a segmentation model; boxes: its boxes, in source pixels, each with .coef
// Returns one { x, y, w, h, data: Uint8Array(w * h), area } per box, or null where the mask is empty (Ultralytics
// drops those detections).
export function decodeMasks(raw, boxes, W, H) {
  const { data: P, dims } = raw.protos;
  const [, nm, mh, mw] = dims;
  // letterbox_span((4 mh, 4 mw), (H, W)): where the image sits inside the model input
  const gain = Math.min((4 * mh) / H, (4 * mw) / W);
  const ch = Math.max(pyRound(H * gain), 1), cw = Math.max(pyRound(W * gain), 1);
  const top = pyRound((4 * mh - ch) / 2 - 0.1), left = pyRound((4 * mw - cw) / 2 - 0.1);
  const proto = (i, n, span, off) => Math.min(Math.max((i + 0.5) * (span / n) + off, off + 2), off + span - 2) / 4 - 0.5;
  const clip = (v, m) => Math.min(Math.max(v, 0), m);
  return boxes.map((b) => {
    const x = clip(Math.ceil(b.x1), W), y = clip(Math.ceil(b.y1), H);
    const w = Math.max(0, clip(Math.ceil(b.x2), W) - x), h = Math.max(0, clip(Math.ceil(b.y2), H) - y);
    if (!w || !h) return null;
    const ix = new Int32Array(w), fx = new Float32Array(w), iy = new Int32Array(h), fy = new Float32Array(h);
    for (let c = 0; c < w; c++) {
      const v = proto(x + c, W, cw, left);
      ix[c] = Math.floor(v);
      fx[c] = v - ix[c];
    }
    for (let r = 0; r < h; r++) {
      const v = proto(y + r, H, ch, top);
      iy[r] = Math.floor(v);
      fy[r] = v - iy[r];
    }
    // logits = coefficients x prototypes, only over the prototype window this box samples
    const px0 = ix[0], px1 = Math.min(ix[w - 1] + 1, mw - 1), py0 = iy[0], py1 = Math.min(iy[h - 1] + 1, mh - 1);
    const lw = px1 - px0 + 1, lh = py1 - py0 + 1, L = new Float32Array(lw * lh);
    for (let m = 0; m < nm; m++) {
      const k = b.coef[m], base = m * mh * mw;
      for (let yy = 0; yy < lh; yy++) {
        const row = base + (py0 + yy) * mw + px0, o = yy * lw;
        for (let xx = 0; xx < lw; xx++) L[o + xx] += k * P[row + xx];
      }
    }
    const out = new Uint8Array(w * h);
    let area = 0;
    for (let r = 0; r < h; r++) {
      const r0 = (iy[r] - py0) * lw, r1 = (Math.min(iy[r] + 1, mh - 1) - py0) * lw, wy = fy[r];
      for (let c = 0; c < w; c++) {
        const c0 = ix[c] - px0, c1 = Math.min(ix[c] + 1, mw - 1) - px0, wx = fx[c];
        const a = L[r0 + c0] + (L[r0 + c1] - L[r0 + c0]) * wx, bb = L[r1 + c0] + (L[r1 + c1] - L[r1 + c0]) * wx;
        if (a + (bb - a) * wy > 0) {
          out[r * w + c] = 1;
          area++;
        }
      }
    }
    return area ? { x, y, w, h, data: out, area } : null;
  });
}
