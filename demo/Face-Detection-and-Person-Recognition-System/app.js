// The two halves of the project in the browser, on a photo, a video or the camera:
//   Face detection: Detect-Faces-in-Photo.py / Detect-Faces-in-Video.py / Real-Time-Face-Detection.py with OpenCV.js,
//     the same cascade file and detectMultiScale(gray, 1.3, 5), yellow boxes (BGR (0, 255, 255)), 4 px on photos and
//     14 px on videos and the camera (on 1920 px frames).
//   Person recognition: Person-Recognition-in-Photo-and-Video.py, model(source) with a YOLOv8n-seg model in place of the project's YOLOv8m weights and
//     the Ultralytics defaults (conf 0.25, iou 0.7), drawn like the boxes Ultralytics saves.
import { loadCV } from "../_shared/cv.js";
import { Stage } from "../_shared/vision/stage.js";
import { loadModel } from "../_shared/vision/ui.js";

const $ = (s) => document.querySelector(s);
const ASSETS = "../../assets/projects/Face-Detection-and-Person-Recognition-System/";
const SAMPLES = {
  face: { src: ASSETS + "How-I-Met-Your-Mother-Photo.webp", label: "Sample photo for face detection", tag: "faces" },
  person: { src: ASSETS + "How-I-Met-Your-Mother-Person-Photo.webp", label: "Sample photo for person recognition", tag: "people" },
};
const FACE = { scale: 1.3, neigh: 5, minsize: 0 };
const PERSON = { conf: 0.25, iou: 0.7 };
// class names of the model and the colours of the project's saved result image
const PEOPLE = [
  { name: "Barney-Stinson", box: "rgb(5,41,248)", text: "#fff" },
  { name: "Robin-Scherbatsky", box: "rgb(18,218,226)", text: "rgb(25,36,100)" },
  { name: "Ted-Mosby", box: "rgb(250,240,240)", text: "rgb(25,36,100)" },
];
const p = { ...FACE, ...PERSON };

let mode = "face";
let cv = null, classifier = null, mats = null;
let yolo = null, yoloLoading = null;
let faces = [], people = [], ms = 0;

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), camera: $("#camera"), flip: $("#flip") },
  emptyText: "Open a photo or video",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: () => {
    faces = [];
    people = [];
  },
  onFrame: async ({ frame }) => {
    if (mode === "face") {
      if (!cv) return;
      detectFaces(frame);
    } else {
      if (!yolo) return;
      const r = await yolo.run(frame, { conf: p.conf, iou: p.iou });
      people = r.boxes;
      ms = r.ms;
    }
    render(frame);
  },
});

// ---- face detection ---------------------------------------------------------------------------------------------------
function detectFaces(frame) {
  const w = frame.width, h = frame.height;
  if (!mats || mats.w !== w || mats.h !== h) {
    if (mats) for (const k of ["src", "gray", "rects"]) mats[k].delete();
    mats = { w, h, src: new cv.Mat(h, w, cv.CV_8UC4), gray: new cv.Mat(), rects: new cv.RectVector() };
  }
  mats.src.data.set(stage.fctx.getImageData(0, 0, w, h).data);
  const start = performance.now();
  cv.cvtColor(mats.src, mats.gray, cv.COLOR_RGBA2GRAY);
  classifier.detectMultiScale(mats.gray, mats.rects, p.scale, p.neigh, 0, new cv.Size(p.minsize, p.minsize), new cv.Size(0, 0));
  ms = performance.now() - start;
  faces = [];
  for (let i = 0; i < mats.rects.size(); i++) {
    const r = mats.rects.get(i);
    faces.push([r.x, r.y, r.width, r.height]);
  }
}

// ---- drawing ----------------------------------------------------------------------------------------------------------
function render(frame) {
  const c = stage.vctx, W = frame.width, H = frame.height;
  c.drawImage(frame, 0, 0);
  if (mode === "face") {
    // cv2.rectangle centres the line on the box edge; the weight is kept relative to the 1920 px frames of the scripts
    c.strokeStyle = "rgb(255,255,0)";
    c.lineWidth = Math.max(2, Math.round(((stage.kind === "image" ? 4 : 14) * W) / 1920));
    for (const [x, y, w, h] of faces) c.strokeRect(x, y, w, h);
  } else {
    // Ultralytics' Annotator: line width max(round((W + H) / 2 * 0.003), 2), label on top of the box, left aligned
    const lw = Math.max(Math.round(((W + H) / 2) * 0.003), 2), size = Math.round(lw * 8.5);
    c.font = `${size}px system-ui, sans-serif`;
    c.textBaseline = "bottom";
    for (const b of people) {
      const style = PEOPLE[b.cls];
      c.strokeStyle = style.box;
      c.lineWidth = lw;
      c.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
      const text = `${style.name} ${b.score.toFixed(2)}`;
      const tw = c.measureText(text).width + lw, th = size + lw;
      const ty = b.y1 - th >= 0 ? b.y1 - th : b.y1;
      c.fillStyle = style.box;
      c.fillRect(b.x1 - lw / 2, ty, tw, th);
      c.fillStyle = style.text;
      c.fillText(text, b.x1, ty + th - lw / 2);
    }
  }
  showStats(frame);
}

function showStats(frame) {
  const src = `${frame.width} &times; ${frame.height} px${stage.kind === "video" ? `, ${stage.fps.toFixed(0)} fps` : ""}`;
  if (mode === "face") {
    $("#stats").innerHTML = `<dt>Faces found</dt><dd><strong>${faces.length}</strong></dd><dt>Frame</dt><dd>${src}</dd><dt>Detection</dt><dd>${ms.toFixed(0)} ms</dd>`;
    $("#boxes").innerHTML = faces.length
      ? `<tr><th>#</th><th class="n">x</th><th class="n">y</th><th class="n">w</th><th class="n">h</th></tr>` +
        faces.map(([x, y, w, h], i) => `<tr><td>${i + 1}</td><td class="n">${x}</td><td class="n">${y}</td><td class="n">${w}</td><td class="n">${h}</td></tr>`).join("")
      : `<tr><td class="hint">No faces with these settings.</td></tr>`;
  } else {
    $("#stats").innerHTML =
      `<dt>People found</dt><dd><strong>${people.length}</strong></dd><dt>Frame</dt><dd>${src}</dd>` +
      `<dt>Inference</dt><dd>${ms.toFixed(0)} ms, ${yolo.backendName}</dd>`;
    $("#people").innerHTML = people.length
      ? `<tr><th>Person</th><th class="n">Confidence</th></tr>` +
        people.map((b) => `<tr><td><span class="swatch" style="background:${PEOPLE[b.cls].box}"></span>${PEOPLE[b.cls].name}</td><td class="n">${b.score.toFixed(2)}</td></tr>`).join("")
      : `<tr><td class="hint">Nobody recognised above the threshold.</td></tr>`;
  }
}

// ---- controls ---------------------------------------------------------------------------------------------------------
function showControls() {
  for (const k of ["scale", "neigh", "minsize", "conf", "iou"]) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = ["scale", "conf", "iou"].includes(k) ? p[k].toFixed(2) : p[k];
  }
  const size = p.minsize ? `, minSize=(${p.minsize}, ${p.minsize})` : "";
  $("#code").textContent = `face_cascade.detectMultiScale(\n    gray, ${p.scale.toFixed(2).replace(/0$/, "")}, ${p.neigh}${size})`;
  const args = p.conf === PERSON.conf && p.iou === PERSON.iou ? "" : `, conf=${p.conf}, iou=${p.iou}`;
  $("#pcode").textContent = `model = YOLO(\n    'How-I-Met-Your-Mother-Person-Recognition-model.pt')\nresults = model(source${args}, save=True)`;
}
for (const k of ["scale", "neigh", "minsize", "conf", "iou"])
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    showControls();
    stage.refresh();
  });
$("#reset").addEventListener("click", () => {
  Object.assign(p, FACE);
  showControls();
  stage.refresh();
});
$("#preset").addEventListener("click", () => {
  Object.assign(p, PERSON);
  showControls();
  stage.refresh();
});

async function setMode(m, { openSample = false } = {}) {
  mode = m;
  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  $("#face-ui").hidden = m !== "face";
  $("#person-ui").hidden = m !== "person";
  if (m === "person" && !yolo) {
    $("#bar").parentElement.hidden = false;
    yoloLoading ??= loadModel("himym-actor-detection-yolov8n-seg.onnx", { status: $("#status"), bar: $("#bar"), label: "the person recognition model", kind: "segment" });
    try {
      yolo = await yoloLoading;
      $("#status").textContent = `Ready (${yolo.backendName}). Open a photo or video, or use your camera.`;
    } catch (e) {
      yoloLoading = null;
      $("#status").textContent = `The model could not be loaded: ${e.message}`;
      return;
    }
    if (mode !== "person") return;
  }
  if (openSample || !stage.kind) return openSampleFor(m);
  stage.refresh();
}
document.querySelectorAll("[data-mode]").forEach((b) =>
  b.addEventListener("click", () => {
    // switching task on a sample photo opens the sample of the other task
    const onSample = !!document.querySelector("#gallery button.on[data-sample]");
    setMode(b.dataset.mode, { openSample: onSample });
  }),
);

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

// ---- gallery ----------------------------------------------------------------------------------------------------------
function selectThumb(btn) {
  document.querySelectorAll("#gallery button").forEach((x) => x.classList.toggle("on", x === btn));
}
const thumbs = {};
function openSampleFor(m) {
  selectThumb(thumbs[m]);
  $("#camera").textContent = "Use my camera";
  return stage.openImage(SAMPLES[m].src, SAMPLES[m].label);
}
for (const [m, s] of Object.entries(SAMPLES)) {
  const b = document.createElement("button");
  b.dataset.sample = m;
  b.title = s.label;
  b.innerHTML = `<img src="${s.src}" alt="${s.label}" /><span>${s.tag}</span>`;
  b.addEventListener("click", () => (mode === m ? openSampleFor(m) : setMode(m, { openSample: true })));
  thumbs[m] = b;
}
const camBtn = document.createElement("button");
camBtn.title = "Use my camera";
camBtn.innerHTML = `<div class="cam">&#9679; Camera</div>`;
camBtn.addEventListener("click", () => $("#camera").click());
$("#gallery").append(thumbs.face, thumbs.person, camBtn);

showControls();
try {
  cv = await loadCV();
  const xml = new Uint8Array(await (await fetch("./haarcascade_frontalface_default.xml")).arrayBuffer());
  cv.FS_createDataFile("/", "haarcascade_frontalface_default.xml", xml, true, false, false);
  classifier = new cv.CascadeClassifier();
  if (!classifier.load("haarcascade_frontalface_default.xml")) throw new Error("the cascade file could not be read");
  $("#status").textContent = "Ready. Open a photo or video, use your camera, or switch to person recognition.";
  if (mode === "face") await openSampleFor("face");
  window.demoReady = true;
} catch (err) {
  $("#status").textContent = `Could not start: ${err.message}`;
}
