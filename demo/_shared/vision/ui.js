// Small pieces shared by the video demos.
import { Yolo } from "./yolo.js";

// Load a model and show the download in a status line and a progress bar.
// loader: the class whose static load() opens the model (Yolo unless given)
export async function loadModel(file, { status, bar, label, kind = "detect", size = 0, parts = 1, rect = false, linear = false, loader = Yolo }) {
  const model = await loader.load(file, {
    kind,
    size,
    parts,
    rect,
    linear,
    onProgress: (f, total) => {
      if (bar) bar.style.width = `${Math.round(f * 100)}%`;
      if (status) status.textContent = `Loading ${label}: ${((f * total) / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
    },
  });
  if (bar) bar.parentElement.hidden = true;
  return model;
}

// A filled label box like supervision's LabelAnnotator / cv2.putText on a rectangle.
// anchor: "top-center" puts the box above (x, y); "below" puts it under (x, y)
export function label(ctx, text, x, y, { bg = "rgb(0,150,0)", fg = "#fff", size = 22, pad = 6, anchor = "top-center", border = null, alpha = 1, outline = null, weight = 600 } = {}) {
  ctx.save();
  ctx.font = `${weight} ${size}px system-ui, sans-serif`;
  const w = ctx.measureText(text).width + 2 * pad, h = size + 2 * pad;
  let bx = x - w / 2, by = anchor === "below" ? y : y - h;
  bx = Math.max(0, Math.min(ctx.canvas.width - w, bx));
  by = Math.max(0, Math.min(ctx.canvas.height - h, by));
  ctx.globalAlpha = alpha;
  ctx.fillStyle = bg;
  ctx.fillRect(bx, by, w, h);
  ctx.globalAlpha = 1;
  if (border) {
    ctx.strokeStyle = border;
    ctx.lineWidth = Math.max(1, size / 11);
    ctx.strokeRect(bx, by, w, h);
  }
  ctx.textBaseline = "middle";
  if (outline) {
    ctx.strokeStyle = outline;
    ctx.lineWidth = Math.max(2, size / 7);
    ctx.lineJoin = "round";
    ctx.strokeText(text, bx + pad, by + h / 2 + 1);
  }
  ctx.fillStyle = fg;
  ctx.fillText(text, bx + pad, by + h / 2 + 1);
  ctx.restore();
  return { x: bx, y: by, w, h };
}

export function copyButton(button, source) {
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(source.textContent);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Select and copy";
    }
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
}

// "[[750, 350], [1150, 350]]" as in config.py
export const pyPoints = (pts) => `[${pts.map(([x, y]) => `[${Math.round(x)}, ${Math.round(y)}]`).join(", ")}]`;

export const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
