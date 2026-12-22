// RF-DETR detection models (ONNX, written by rfdetr's model.export()) in the browser with ONNX Runtime Web.
// Pre-processing follows rfdetr's predict(): the image is stretched to the model's square input (no letterbox),
// scaled to 0..1 and normalised with the ImageNet mean and standard deviation.
// Outputs: dets [1, Q, 4] boxes as cx, cy, w, h in 0..1 of the image, labels [1, Q, C] class logits.
// Post-processing follows rfdetr's PostProcess: sigmoid, then the best Q (query, class) pairs above the threshold.
import { ort, openSession, backendName } from "./yolo.js";

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

export class RfDetr {
  static async load(file, { parts = 1, onProgress } = {}) {
    const { session, backend } = await openSession(file, { parts, onProgress });
    return new RfDetr(session, backend);
  }

  constructor(session, backend) {
    this.session = session;
    this.backend = backend;
    this.input = session.inputNames[0];
    const shape = session.inputMetadata?.[0]?.shape;
    this.size = Array.isArray(shape) && typeof shape[3] === "number" ? shape[3] : 704;
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = this.size;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
    this.tensor = new Float32Array(3 * this.size * this.size);
    this.busy = Promise.resolve();
  }

  get backendName() {
    return backendName(this.backend);
  }

  // Returns { boxes: [{ x1, y1, x2, y2, score, cls }] in source pixels, best first, ms }
  async run(source, opts = {}) {
    const job = this.busy.then(() => this.#run(source, opts));
    this.busy = job.catch(() => {});
    return job;
  }

  async #run(source, { conf = 0.5, classes = null, maxDet = 300 } = {}) {
    const t0 = performance.now();
    const W = source.videoWidth || source.naturalWidth || source.width, H = source.videoHeight || source.naturalHeight || source.height;
    const S = this.size, c = this.ctx, plane = S * S, t = this.tensor;
    c.imageSmoothingQuality = "medium";
    c.drawImage(source, 0, 0, W, H, 0, 0, S, S);
    const px = c.getImageData(0, 0, S, S).data;
    for (let i = 0, j = 0; i < plane; i++, j += 4) {
      t[i] = (px[j] / 255 - MEAN[0]) / STD[0];
      t[i + plane] = (px[j + 1] / 255 - MEAN[1]) / STD[1];
      t[i + 2 * plane] = (px[j + 2] / 255 - MEAN[2]) / STD[2];
    }
    const out = await this.session.run({ [this.input]: new ort.Tensor("float32", t, [1, 3, S, S]) });
    const dets = out[this.session.outputNames[0]].data, logits = out[this.session.outputNames[1]];
    const [, Q, C] = logits.dims, L = logits.data, keep = classes ? new Set(classes) : null;
    const boxes = [];
    for (let q = 0; q < Q; q++)
      for (let k = 0; k < C; k++) {
        const score = 1 / (1 + Math.exp(-L[q * C + k]));
        if (score <= conf) continue;
        const cx = dets[q * 4], cy = dets[q * 4 + 1], w = dets[q * 4 + 2], h = dets[q * 4 + 3];
        const clamp = (v, m) => Math.max(0, Math.min(m, v));
        boxes.push({ x1: clamp((cx - w / 2) * W, W), y1: clamp((cy - h / 2) * H, H), x2: clamp((cx + w / 2) * W, W), y2: clamp((cy + h / 2) * H, H), score, cls: k });
      }
    boxes.sort((a, b) => b.score - a.score);
    // the class filter comes after the top-Q cut, as when the caller filters predict()'s detections
    const top = boxes.slice(0, Math.min(maxDet, Q)).filter((b) => !keep || keep.has(b.cls));
    return { boxes: top, ms: performance.now() - t0 };
  }
}
