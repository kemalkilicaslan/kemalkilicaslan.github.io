// Garbage classification in the browser, on TrashNet validation images, a photo, a video or the camera.
//   Every picture goes through the notebook's model_testing(): image.load_img(path, target_size=(224, 224)) squashes it
//   to 224 x 224 px with Pillow's nearest-neighbour resampling (Keras' default), img_to_array() / 255.0, and the
//   notebook's CNN (mymodel.keras, converted to ONNX) gives the six class probabilities.
//   The result is shown as the notebook's view_classify() and predict_random_samples() show it: the predicted label
//   and its probability on the picture (green when right, red when wrong for a validation image), and one bar per class.
import { Stage } from "../_shared/vision/stage.js";
import { openSession, ort, backendName } from "../_shared/vision/yolo.js";
import { copyButton, label } from "../_shared/vision/ui.js";
import { pilNearest } from "../_shared/vision/pil.js";

const $ = (s) => document.querySelector(s);
const NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]; // waste_labels in the notebook
const SIZE = 224; // target_size

let session = null, backend = "";
let truth = null; // true label of a validation image
let nextTruth = null; // the label for the image being opened
let result = null; // { probs, top, pix }
let tClassify = 0;

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), camera: $("#camera"), flip: $("#flip") },
  maxWidth: 4096, // a photo is squashed from its own pixels, as load_img() does, up to 4096 px wide
  emptyText: "Open a photo or video",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: ({ seek }) => {
    if (seek) return;
    truth = nextTruth;
    nextTruth = null;
    result = null;
    showCode();
    showPanel();
  },
  onFrame: (a) => analyse(a),
});

// ---- one frame --------------------------------------------------------------------------------------------------------
let running = false, again = null;
async function analyse(a) {
  if (!session) return;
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

// model_testing(): load_img(target_size=(224, 224)) (Pillow's NEAREST on the whole picture, its shape not kept),
// img_to_array(dtype=np.uint8) / 255.0, model.predict(img.reshape(1, 224, 224, 3))
const input = new Float32Array(SIZE * SIZE * 3);
async function run(frame) {
  const W = frame.width, H = frame.height, t = performance.now();
  const pix = pilNearest(stage.fctx.getImageData(0, 0, W, H).data, W, H, SIZE, SIZE, 4);
  for (let i = 0, j = 0; i < pix.length; i += 4, j += 3) {
    input[j] = pix[i] / 255;
    input[j + 1] = pix[i + 1] / 255;
    input[j + 2] = pix[i + 2] / 255;
  }
  const res = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, SIZE, SIZE, 3]) });
  const probs = Float32Array.from(res[session.outputNames[0]].data);
  let top = 0;
  for (let k = 1; k < probs.length; k++) if (probs[k] > probs[top]) top = k;
  tClassify = performance.now() - t;
  result = { probs, top, pix };
  render(frame);
}

// ---- drawing ----------------------------------------------------------------------------------------------------------
function render(frame) {
  const c = stage.vctx, W = frame.width;
  c.drawImage(frame, 0, 0);
  if (result) {
    // the label in the top left corner; for a validation image green when right and red when wrong, as the
    // notebook colours its titles
    const right = truth && truth === NAMES[result.top];
    const bg = truth ? (right ? "rgb(0,150,0)" : "rgb(200,30,30)") : "rgba(0,0,0,0.72)";
    const size = Math.max(14, Math.round(W / 26));
    label(c, `${NAMES[result.top]} ${result.probs[result.top].toFixed(2)}`, 0, 0, { anchor: "below", bg, size, pad: Math.round(size / 3) });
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
  const r = result;
  // the picture as the model sees it: 224 x 224 px, squashed
  const cc = $("#seen").getContext("2d");
  if (r) cc.putImageData(new ImageData(new Uint8ClampedArray(r.pix.buffer, r.pix.byteOffset, r.pix.length), SIZE, SIZE), 0, 0);
  else cc.clearRect(0, 0, SIZE, SIZE);
  // the bars are kept and only their lengths change, so that they slide to the new probabilities
  bars.forEach((b, k) => {
    const v = r ? r.probs[k] : 0, top = !!r && k === r.top;
    b.fill.style.width = `${(v * 100).toFixed(1)}%`;
    b.val.textContent = r ? v.toFixed(2) : "";
    b.track.title = `${NAMES[k]}: ${r ? fmt(v) : "-"}`;
    b.name.classList.toggle("top", top);
    b.val.classList.toggle("top", top);
  });
  // as the notebook prints it
  $("#result").innerHTML = r
    ? (truth ? `True label: <strong>${truth}</strong>, ` : "") + `Predicted label: <strong>${NAMES[r.top]}</strong>, probability ${fmt(r.probs[r.top])}` + (truth ? (truth === NAMES[r.top] ? " (right)" : " (wrong)") : "")
    : "";
  if (!frame) return;
  const src = `${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}`;
  $("#stats").innerHTML =
    `<dt>Prediction</dt><dd><strong>${r ? NAMES[r.top] : "-"}</strong></dd><dt>Frame</dt><dd>${src}</dd>` +
    `<dt>Classification</dt><dd>${tClassify.toFixed(0)} ms, ${backendName(backend)}</dd>`;
}

// ---- Python -----------------------------------------------------------------------------------------------------------
const pyStr = (s) => `'${String(s).replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
function showCode() {
  const head = `model = load_model('mymodel.keras')\nlabels = ['cardboard', 'glass', 'metal',\n          'paper', 'plastic', 'trash']\n`;
  const out = `print(labels[np.argmax(p)], f'{np.max(p):.4f}')`;
  if (stage.kind === "video" || stage.kind === "camera") {
    const src = stage.kind === "camera" ? "0" : pyStr(stage.label || "video.mp4");
    $("#code").textContent =
      `import cv2\nimport numpy as np\nfrom PIL import Image\nfrom tensorflow.keras.models import load_model\n\n${head}\ncap = cv2.VideoCapture(${src})\nwhile True:\n    ok, frame = cap.read()\n    if not ok:\n        break\n` +
      `    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)\n    img = Image.fromarray(rgb).resize((224, 224), Image.NEAREST)\n    img = np.asarray(img) / 255.0\n    p = model.predict(img.reshape(1, 224, 224, 3), verbose=0)[0]\n    ${out}`;
  } else {
    // a validation image by its path in the notebook's dir_path, a photo by its file name
    const file = stage.file?.name ?? (truth ? `Garbage-Classification/${truth}/${truth}1.jpg` : "photo.jpg");
    $("#code").textContent =
      `import numpy as np\nfrom tensorflow.keras.models import load_model\nfrom tensorflow.keras.preprocessing import image\n\n${head}\nimg = image.load_img(${pyStr(file)},\n                     target_size=(224, 224))\nimg = image.img_to_array(img, dtype=np.uint8) / 255.0\np = model.predict(img.reshape(1, 224, 224, 3))[0]\n${out}`;
  }
}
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

// ---- gallery: the first validation image of each class, then the camera -----------------------------------------------
function selectThumb(btn) {
  document.querySelectorAll("#gallery button").forEach((x) => x.classList.toggle("on", x === btn));
}
const samples = {};
function openSample(cls) {
  selectThumb(samples[cls]);
  $("#camera").textContent = "Use my camera";
  nextTruth = cls;
  return stage.openImage(`./samples/${cls}.jpg`, `TrashNet validation image of the class ${cls}`);
}
for (const n of NAMES) {
  const b = document.createElement("button"), text = `TrashNet validation image of the class ${n}`;
  b.title = text;
  b.innerHTML = `<img src="./samples/${n}.jpg" alt="${text}" /><span>${n}</span>`;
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
showCode();
showPanel();
try {
  ({ session, backend } = await openSession("garbage-cnn.onnx", {
    onProgress: (f, total) => {
      $("#bar").style.width = `${Math.round(f * 100)}%`;
      $("#status").textContent = `Loading the model: ${((f * total) / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
    },
  }));
  $("#bar").parentElement.hidden = true;
  $("#status").textContent = `Ready (${backendName(backend)}). Open a photo or video, use your camera, or pick an example below.`;
  await openSample(NAMES[0]);
  window.demoReady = true;
} catch (err) {
  $("#status").textContent = `Could not start: ${err.message}`;
}
