// Facial expression recognition in the browser, on the project's FER-2013 test images, a photo, a video or the camera.
//   The faces are found with OpenCV's Haar cascade (detectMultiScale on the gray frame, as in the site's face detection
//   project), each face is cut out of the gray frame with its margin and classified by the YOLO26n-cls model trained on
//   FER-2013 (fer-2013-yolo26n-cls.pt), as model(face) does in Python: Resize(224) on the short side with Pillow's arithmetic,
//   CenterCrop(224), pixels / 255.
//   The probabilities are drawn as the notebook's view_classify() draws them: the image, then one bar per class.
import { loadCV } from "../_shared/cv.js";
import { Stage } from "../_shared/vision/stage.js";
import { openSession, ort, backendName } from "../_shared/vision/yolo.js";
import { copyButton } from "../_shared/vision/ui.js";
import { resizeCenterCrop } from "../_shared/vision/pil.js";

const $ = (s) => document.querySelector(s);
const NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"];
const SIZE = 224; // imgsz of the model
const MAX_FACES = 20; // the largest faces of a frame that are classified
const DEFAULTS = { scale: 1.3, neigh: 5, minsize: 0, margin: 10 }; // a Haar box spans about 83% of the width of a FER-2013 image
const p = { ...DEFAULTS };

let cv = null, classifier = null, session = null, backend = "";
let mats = null; // OpenCV buffers for the frame size in use
let whole = false; // the whole picture is one face: no face detection
let nextWhole = null; // the setting for the source being opened (the test images are whole faces)
let truth = null; // true label of a test image
let faces = []; // [{ x, y, w, h, crop: [x, y, w, h], probs, top, pix }], largest first
let found = 0, sel = 0, tDetect = 0, tClassify = 0;

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), camera: $("#camera"), flip: $("#flip") },
  emptyText: "Open a photo or video",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek, width }) => {
    if (seek) return;
    // a small picture, such as a 48 px FER-2013 image, is shown with its pixels
    $("#view").style.imageRendering = width < 256 ? "pixelated" : "";
    whole = nextWhole ?? false;
    truth = nextWhole ? truth : null;
    nextWhole = null;
    faces = [];
    found = sel = 0;
    $("#whole").checked = whole;
    showControls();
    showPanel();
  },
  onFrame: (a) => analyse(a),
});

// ---- one frame --------------------------------------------------------------------------------------------------------
// a refresh (a setting changed) that comes while a frame is in the model waits, and only the last one runs
let running = false, again = null;
async function analyse(a) {
  if (!cv || !session) return;
  if (running) {
    again = a;
    return;
  }
  running = true;
  try {
    for (let cur = a; cur; cur = again) {
      again = null;
      await run(cur.frame);
    }
  } finally {
    running = false;
  }
}

async function run(frame) {
  const W = frame.width, H = frame.height;
  if (!mats || mats.w !== W || mats.h !== H) {
    if (mats) for (const k of ["src", "gray", "rects"]) mats[k].delete();
    mats = { w: W, h: H, src: new cv.Mat(H, W, cv.CV_8UC4), gray: new cv.Mat(), rects: new cv.RectVector() };
  }
  mats.src.data.set(stage.fctx.getImageData(0, 0, W, H).data);
  let t = performance.now();
  cv.cvtColor(mats.src, mats.gray, cv.COLOR_RGBA2GRAY);
  let boxes = [];
  if (whole) boxes = [[0, 0, W, H]];
  else {
    classifier.detectMultiScale(mats.gray, mats.rects, p.scale, p.neigh, 0, new cv.Size(p.minsize, p.minsize), new cv.Size(0, 0));
    for (let i = 0; i < mats.rects.size(); i++) {
      const r = mats.rects.get(i);
      boxes.push([r.x, r.y, r.width, r.height]);
    }
    boxes.sort((a, b) => b[2] * b[3] - a[2] * a[3]);
  }
  tDetect = performance.now() - t;
  found = boxes.length;
  t = performance.now();
  const out = [];
  for (const [x, y, w, h] of boxes.slice(0, MAX_FACES)) {
    // gray[max(y - m, 0):y + h + m, max(x - m, 0):x + w + m] with m = int(margin * w)
    const m = whole ? 0 : Math.floor((p.margin / 100) * w);
    const x0 = Math.max(x - m, 0), y0 = Math.max(y - m, 0), x1 = Math.min(x + w + m, W), y1 = Math.min(y + h + m, H);
    const { probs, pix } = await classify([x0, y0, x1 - x0, y1 - y0]);
    let top = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[top]) top = k;
    out.push({ x, y, w, h, crop: [x0, y0, x1 - x0, y1 - y0], probs, top, pix });
  }
  tClassify = out.length ? (performance.now() - t) / out.length : 0;
  faces = out;
  if (sel >= faces.length) sel = 0;
  render(frame);
}

// Ultralytics' classify transforms on the cut-out face, with the same arithmetic as in Python: Resize(224) (the short
// side to 224 px, Pillow's bilinear resampling), CenterCrop(224), pixels / 255, the gray value in all three channels
// (cv2.COLOR_GRAY2BGR)
const input = new Float32Array(3 * SIZE * SIZE);
async function classify([x, y, w, h]) {
  const gray = mats.gray.data, W = mats.w, cut = new Uint8Array(w * h);
  for (let r = 0; r < h; r++) cut.set(gray.subarray((y + r) * W + x, (y + r) * W + x + w), r * w);
  const pix = resizeCenterCrop(cut, w, h, SIZE), N = SIZE * SIZE;
  for (let i = 0; i < N; i++) input[i] = input[i + N] = input[i + 2 * N] = pix[i] / 255;
  const res = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  return { probs: Float32Array.from(res[session.outputNames[0]].data), pix };
}

// ---- drawing ----------------------------------------------------------------------------------------------------------
function render(frame) {
  const c = stage.vctx, W = frame.width, H = frame.height;
  c.drawImage(frame, 0, 0);
  if (!whole) {
    // a yellow box per face (BGR (0, 255, 255)) with the expression and its probability on top, left aligned
    const lw = Math.max(2, Math.round(W / 480)), size = Math.max(12, Math.round(W / 64));
    c.font = `600 ${size}px system-ui, sans-serif`;
    c.textBaseline = "bottom";
    faces.forEach((f, i) => {
      c.strokeStyle = "rgb(255,255,0)";
      c.lineWidth = i === sel && faces.length > 1 ? lw * 2 : lw;
      c.strokeRect(f.x, f.y, f.w, f.h);
      const text = `${faces.length > 1 ? `${i + 1} ` : ""}${NAMES[f.top]} ${f.probs[f.top].toFixed(2)}`;
      const tw = c.measureText(text).width + 2 * lw, th = size + 2 * lw;
      const ty = f.y - th >= 0 ? f.y - th : f.y;
      c.fillStyle = "rgb(255,255,0)";
      c.fillRect(f.x - c.lineWidth / 2, ty, tw, th);
      c.fillStyle = "#000";
      c.fillText(text, f.x + lw, ty + th - lw);
    });
  }
  showPanel(frame);
}

const fmt = (v) => v.toFixed(4);

// one row per class: name, bar, value
const bars = NAMES.map((n) => {
  const row = { name: document.createElement("span"), track: document.createElement("span"), fill: document.createElement("span"), val: document.createElement("span") };
  row.name.className = "name";
  row.name.textContent = n;
  row.track.className = "track";
  row.fill.className = "fill";
  row.val.className = "val";
  row.track.append(row.fill);
  $("#bars").append(row.name, row.track, row.val);
  return row;
});

function showPanel(frame = null) {
  const f = faces[sel];
  // the face as the model sees it, and its class probabilities
  const cc = $("#crop").getContext("2d");
  if (f) {
    const img = cc.createImageData(SIZE, SIZE);
    for (let i = 0; i < f.pix.length; i++) {
      const v = f.pix[i];
      img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v;
      img.data[4 * i + 3] = 255;
    }
    cc.putImageData(img, 0, 0);
  } else cc.clearRect(0, 0, SIZE, SIZE);
  // the bars are kept and only their lengths change, so that they slide to the new probabilities
  bars.forEach((b, k) => {
    const v = f ? f.probs[k] : 0, top = !!f && k === f.top;
    b.fill.style.width = `${(v * 100).toFixed(1)}%`;
    b.val.textContent = f ? v.toFixed(2) : "";
    b.track.title = `${NAMES[k]}: ${f ? fmt(v) : "-"}`;
    b.name.classList.toggle("top", top);
    b.val.classList.toggle("top", top);
  });
  $("#result").innerHTML = f
    ? (truth ? `True label: <strong>${truth}</strong>, ` : "") + `Predicted label: <strong>${NAMES[f.top]}</strong>, probability ${fmt(f.probs[f.top])}` + (truth ? (truth === NAMES[f.top] ? " (right)" : " (wrong)") : "")
    : stage.kind ? `<span class="hint">No face found. Ask for fewer overlapping hits, or tick "The whole picture is one face" for a close-up of one face.</span>` : "";

  $("#faces").innerHTML = faces.length
    ? `<tr><th>#</th><th>Expression</th><th class="n">Probability</th><th class="n">Size, px</th></tr>` +
      faces.map((g, i) => `<tr data-i="${i}" class="${i === sel ? "on" : ""}"><td>${i + 1}</td><td>${NAMES[g.top]}</td><td class="n">${fmt(g.probs[g.top])}</td><td class="n">${g.w}</td></tr>`).join("") +
      (found > faces.length ? `<tr><td colspan="4" class="hint">The ${faces.length} largest of ${found} faces are classified.</td></tr>` : "")
    : `<tr><td class="hint">${stage.kind ? "No faces with these settings." : "Nothing open yet."}</td></tr>`;

  if (!frame) return;
  const src = `${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}`;
  $("#stats").innerHTML =
    `<dt>Faces</dt><dd><strong>${whole ? "whole picture" : found}</strong></dd><dt>Frame</dt><dd>${src}</dd>` +
    (whole ? "" : `<dt>Face detection</dt><dd>${tDetect.toFixed(0)} ms</dd>`) +
    `<dt>Classification</dt><dd>${faces.length ? `${tClassify.toFixed(0)} ms per face, ` : ""}${backendName(backend)}</dd>`;
}

$("#faces").addEventListener("click", (e) => {
  const row = e.target.closest("tr[data-i]");
  if (!row) return;
  sel = Number(row.dataset.i);
  if (stage.playing) return showPanel();
  render(stage.frame);
});

// ---- controls ---------------------------------------------------------------------------------------------------------
function showControls() {
  for (const k of ["scale", "neigh", "minsize", "margin"]) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = k === "scale" ? p[k].toFixed(2) : p[k];
  }
  $("#haar").hidden = whole;
  $("#margin").closest(".field").hidden = whole;
  const size = p.minsize ? `, minSize=(${p.minsize}, ${p.minsize})` : "";
  const cut = p.margin
    ? `    m = int(${p.margin / 100} * w)\n    face = gray[max(y - m, 0):y + h + m,\n                max(x - m, 0):x + w + m]\n`
    : `    face = gray[y:y + h, x:x + w]\n`;
  const head = `import cv2\nfrom ultralytics import YOLO\n\nmodel = YOLO('fer-2013-yolo26n-cls.pt')\n`;
  $("#code").textContent = whole
    ? `${head}\ngray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)\nface = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)\nprobs = model(face, imgsz=224)[0].probs\nprint(model.names[probs.top1],\n      f'{probs.top1conf:.4f}')`
    : `${head}face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades\n    + 'haarcascade_frontalface_default.xml')\n\ngray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)\nfaces = face_cascade.detectMultiScale(\n    gray, ${p.scale.toFixed(2).replace(/0$/, "")}, ${p.neigh}${size})\nfor (x, y, w, h) in faces:\n${cut}    face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)\n    probs = model(face, imgsz=224)[0].probs\n    print(model.names[probs.top1],\n          f'{probs.top1conf:.4f}')`;
}
for (const k of ["scale", "neigh", "minsize", "margin"])
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    showControls();
    stage.refresh();
  });
$("#whole").addEventListener("change", (e) => {
  whole = e.target.checked;
  showControls();
  stage.refresh();
});
$("#reset").addEventListener("click", () => {
  Object.assign(p, DEFAULTS);
  showControls();
  stage.refresh();
});
copyButton($("#copy"), $("#code"));

$("#camera").addEventListener("click", async () => {
  if (stage.kind === "camera" && stage.playing) {
    stage.close();
    $("#camera").textContent = "Use my camera";
    return;
  }
  if (await stage.openCamera()) {
    $("#camera").textContent = "Stop the camera";
    selectThumb(camBtn);
  }
});
$("#file").addEventListener("change", () => {
  selectThumb(null);
  $("#camera").textContent = "Use my camera";
});

// ---- gallery: the first test image of each class (the ones the notebook's predict() shows), then the camera ---------
function selectThumb(btn) {
  document.querySelectorAll("#gallery button").forEach((x) => x.classList.toggle("on", x === btn));
}
// a test image is one whole face of the class cls
const samples = {};
function openSample(cls) {
  selectThumb(samples[cls]);
  $("#camera").textContent = "Use my camera";
  nextWhole = true;
  truth = cls;
  return stage.openImage(`./samples/${cls}.jpg`, `FER-2013 test image of the class ${cls}`);
}
for (const n of NAMES) {
  const b = document.createElement("button"), label = `FER-2013 test image of the class ${n}`;
  b.title = label;
  b.innerHTML = `<img class="face" src="./samples/${n}.jpg" alt="${label}" /><span>${n}</span>`;
  b.addEventListener("click", () => openSample(n));
  samples[n] = b;
  $("#gallery").append(b);
}
const camBtn = document.createElement("button");
camBtn.title = "Use my camera";
camBtn.innerHTML = `<div class="cam">&#9679; Camera</div>`;
camBtn.addEventListener("click", () => $("#camera").click());
$("#gallery").append(camBtn);

// ---- start ------------------------------------------------------------------------------------------------------------
showControls();
showPanel();
try {
  const opencv = (async () => {
    const c = await loadCV();
    const xml = new Uint8Array(await (await fetch("../Face-Detection-and-Person-Recognition-System/haarcascade_frontalface_default.xml")).arrayBuffer());
    c.FS_createDataFile("/", "haarcascade_frontalface_default.xml", xml, true, false, false);
    const k = new c.CascadeClassifier();
    if (!k.load("haarcascade_frontalface_default.xml")) throw new Error("the cascade file could not be read");
    return [c, k];
  })();
  const model = openSession("fer-2013-yolo26n-cls.onnx", {
    onProgress: (f, total) => {
      $("#bar").style.width = `${Math.round(f * 100)}%`;
      $("#status").textContent = `Loading the model: ${((f * total) / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
    },
  });
  [[cv, classifier], { session, backend }] = await Promise.all([opencv, model]);
  $("#bar").parentElement.hidden = true;
  $("#status").textContent = `Ready (${backendName(backend)}). Open a photo or video, use your camera, or pick an example below.`;
  await openSample(NAMES[0]);
  window.demoReady = true;
} catch (err) {
  $("#status").textContent = `Could not start: ${err.message}`;
}
