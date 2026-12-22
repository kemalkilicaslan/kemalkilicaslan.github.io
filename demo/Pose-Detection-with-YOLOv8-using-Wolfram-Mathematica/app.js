// netevaluate[net, img, detectionThreshold, overlapThreshold] of the project's notebook, in the browser:
// YOLOv8 pose gives 8400 candidate boxes, each with an objectness score and 17 keypoints (x, y, confidence);
// candidates below the detection threshold are dropped and the rest go through non-maximum suppression.
import { Yolo } from "../_shared/vision/yolo.js";
import { Stage } from "../_shared/vision/stage.js";

const $ = (s) => document.querySelector(s);
const NOTEBOOK = { det: 0.25, ovl: 0.5, kpc: 0 };
const p = { ...NOTEBOOK };
const LABELS = ["Nose", "LeftEye", "RightEye", "LeftEar", "RightEar", "LeftShoulder", "RightShoulder", "LeftElbow", "RightElbow",
  "LeftWrist", "RightWrist", "LeftHip", "RightHip", "LeftKnee", "RightKnee", "LeftAnkle", "RightAnkle"];
const SIDES = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]; // each point's counterpart on the other side
// COCO skeleton (0-based) grouped by body part
const LIMBS = [
  ["#338ced", [[15, 13], [13, 11], [16, 14], [14, 12]]], // legs
  ["#00b894", [[11, 12], [5, 11], [6, 12], [5, 6]]], // torso
  ["#ffd60a", [[5, 7], [6, 8], [7, 9], [8, 10]]], // arms
  ["#ff2bd6", [[1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]], // head
];
const DOT = "#ff2bd6";

let model = null;
let view = "keypoints";
let last = null;

const stage = new Stage({
  pane: $("#pane"),
  view: $("#view"),
  overlay: $("#overlay"),
  ui: { file: $("#file"), play: $("#play"), seek: $("#seek"), time: $("#time"), camera: $("#camera"), flip: $("#flip") },
  emptyText: "Open a photo or video of people",
  onStatus: (t) => ($("#status").textContent = t),
  onReset: () => (last = null),
  onFrame: async ({ frame, refresh }) => {
    if (!model) return;
    last = await model.run(frame, { conf: p.det, iou: p.ovl });
    render(frame);
  },
});

// ---- drawing ------------------------------------------------------------------------------------------------------
function render(frame) {
  const c = stage.vctx, W = frame.width, H = frame.height;
  const people = last.boxes;
  if (view === "heat" || view === "boxes") {
    c.fillStyle = "#fff";
    c.fillRect(0, 0, W, H);
    view === "heat" ? drawHeat(c, W) : drawAllBoxes(c, W);
  } else {
    c.drawImage(frame, 0, 0);
    const r = Math.max(3, W / 160);
    for (const b of people) {
      const k = b.kpts;
      if (view === "skeleton") {
        c.lineWidth = Math.max(2, W / 400);
        c.strokeStyle = "#ffffffcc";
        c.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
        c.lineCap = "round";
        c.lineWidth = Math.max(2.5, W / 260);
        for (const [color, pairs] of LIMBS) {
          c.strokeStyle = color;
          c.beginPath();
          for (const [a, d] of pairs) {
            if (k[a * 3 + 2] < Math.max(p.kpc, 0.5) || k[d * 3 + 2] < Math.max(p.kpc, 0.5)) continue;
            c.moveTo(k[a * 3], k[a * 3 + 1]);
            c.lineTo(k[d * 3], k[d * 3 + 1]);
          }
          c.stroke();
        }
      }
      c.fillStyle = DOT;
      for (let i = 0; i < 17; i++) {
        if (k[i * 3 + 2] < p.kpc) continue;
        c.beginPath();
        c.arc(k[i * 3], k[i * 3 + 1], r, 0, Math.PI * 2);
        c.fill();
      }
    }
  }
  showStats(frame);
}

// every keypoint of all 8400 candidates, coloured by its confidence (the notebook's heat map), with a palette close to
// Mathematica's "TemperatureMap": blue at 0, near-white at 0.5, red at 1
const HEAT = [[45, 70, 208], [139, 187, 244], [241, 241, 219], [240, 160, 160], [214, 48, 38]];
const heatColor = (v) => {
  const x = Math.min(0.9999, Math.max(0, v)) * (HEAT.length - 1), i = Math.floor(x), f = x - i;
  return `rgb(${HEAT[i].map((a, j) => Math.round(a + (HEAT[i + 1][j] - a) * f)).join(",")})`;
};
function drawHeat(c, W) {
  const { data, dims, lb } = last.raw;
  const A = dims[2], bins = 24, paths = Array.from({ length: bins }, () => new Path2D());
  const s = Math.max(1.5, W / 450);
  for (let a = 0; a < A; a++)
    for (let k = 0; k < 17; k++) {
      const v = data[(7 + k * 3) * A + a];
      const [x, y] = lb.back(data[(5 + k * 3) * A + a], data[(6 + k * 3) * A + a]);
      paths[Math.min(bins - 1, Math.floor(v * bins))].rect(x - s / 2, y - s / 2, s, s);
    }
  paths.forEach((path, i) => {
    c.fillStyle = heatColor((i + 0.5) / bins);
    c.fill(path);
  });
}

// all 8400 candidate boxes, each with opacity = objectness + 0.01 (the notebook's Graphics[...])
function drawAllBoxes(c, W) {
  const { data, dims, lb } = last.raw;
  const A = dims[2], bins = 20, paths = Array.from({ length: bins }, () => new Path2D());
  for (let a = 0; a < A; a++) {
    const cx = data[a], cy = data[A + a], w = data[2 * A + a], h = data[3 * A + a];
    const [x1, y1] = lb.back(cx - w / 2, cy - h / 2);
    const [x2, y2] = lb.back(cx + w / 2, cy + h / 2);
    const o = Math.min(1, data[4 * A + a] + 0.01);
    paths[Math.min(bins - 1, Math.floor(o * bins))].rect(x1, y1, x2 - x1, y2 - y1);
  }
  c.strokeStyle = "#000";
  c.lineWidth = Math.max(1, W / 1400);
  paths.forEach((path, i) => {
    c.globalAlpha = (i + 0.5) / bins;
    c.stroke(path);
  });
  c.globalAlpha = 1;
}

const NOTES = {
  keypoints: "HighlightImage[img, keypoints]: the 17 keypoints of every person found.",
  skeleton: "The keypoints joined into a skeleton (lines between points with confidence of at least 0.5), with each person's box.",
  heat: `All ${17 * 8400} keypoint candidates (17 for each of the 8400 boxes), coloured by confidence from blue (low) through white to red (high).`,
  boxes: "All 8400 candidate boxes, each drawn with an opacity equal to its objectness score plus 0.01.",
};

function showStats(frame) {
  const people = last.boxes;
  $("#stats").innerHTML =
    `<dt>People</dt><dd><strong>${people.length}</strong></dd><dt>Image</dt><dd>${frame.width} &times; ${frame.height} px</dd>` +
    `<dt>Inference</dt><dd>${last.ms.toFixed(0)} ms, ${model.backendName}</dd>`;
  $("#viewnote").textContent = NOTES[view];
  const top = people[0];
  $("#kptitle").textContent = top ? `Keypoints of person 1${people.length > 1 ? ` of ${people.length}` : ""} (score ${top.score.toFixed(2)})` : "Keypoints";
  $("#kp").innerHTML = top
    ? `<tr><th>Point</th><th class="n">x</th><th class="n">y</th><th class="n">Conf.</th><th></th></tr>` +
      LABELS.map((name, j) => {
        // in the mirrored picture of a front camera a person's right side is where a left side would be, so the model
        // calls each side by the other's name: the names are swapped back
        const i = stage.mirrored ? SIDES[j] : j, v = top.kpts[i * 3 + 2];
        return `<tr><td>${name}</td><td class="n">${Math.round(top.kpts[i * 3])}</td><td class="n">${Math.round(top.kpts[i * 3 + 1])}</td>` +
          `<td class="n">${v.toFixed(2)}</td><td><span class="bar" style="width:${Math.round(v * 40)}px"></span></td></tr>`;
      }).join("")
    : `<tr><td class="hint">No person above the detection threshold.</td></tr>`;
}

// ---- controls -------------------------------------------------------------------------------------------------------
const SLIDERS = ["det", "ovl", "kpc"];
function showControls() {
  for (const k of SLIDERS) {
    $(`#${k}`).value = p[k];
    $(`#o-${k}`).textContent = p[k].toFixed(2);
  }
  $("#code").textContent = `netevaluate[net, img, ${p.det}, ${p.ovl}]`;
}
for (const k of SLIDERS)
  $(`#${k}`).addEventListener("input", (e) => {
    p[k] = Number(e.target.value);
    showControls();
    if (k === "kpc" && last) render(stage.frame);
    else stage.refresh();
  });
document.querySelectorAll("[data-view]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("on", x === b));
    view = b.dataset.view;
    if (last) render(stage.frame);
  }),
);
$("#camera").addEventListener("click", async () => {
  if (!model) return;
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
const sampleBtn = document.createElement("button");
sampleBtn.title = "The project's test photo";
sampleBtn.innerHTML = `<img src="testImage.jpg" alt="The project's test photo" />`;
sampleBtn.addEventListener("click", () => {
  if (!model) return;
  selectThumb(sampleBtn);
  $("#camera").textContent = "Use my camera";
  stage.openImage("testImage.jpg", "Test photo");
});
const camBtn = document.createElement("button");
camBtn.title = "Use my camera";
camBtn.innerHTML = `<div class="cam">&#9679; Camera</div>`;
camBtn.addEventListener("click", () => $("#camera").click());
$("#gallery").append(sampleBtn, camBtn);

showControls();
try {
  model = await Yolo.load("yolov8n-pose.onnx", {
    kind: "pose",
    onProgress: (f, total) => {
      $("#bar").style.width = `${Math.round(f * 100)}%`;
      $("#status").textContent = `Loading the YOLOv8n-pose model: ${(f * total / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
    },
  });
  $("#bar").parentElement.hidden = true;
  $("#status").textContent = `Ready (${model.backendName}). Open a photo or a video, or use your camera.`;
  selectThumb(sampleBtn);
  await stage.openImage("testImage.jpg", "Test photo");
  window.demoReady = true;
} catch (e) {
  $("#status").textContent = `The model could not be loaded: ${e.message}`;
}
