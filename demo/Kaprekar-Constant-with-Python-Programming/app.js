// Kaprekar's routine, the same loop as Kaprekar-Constant-with-Python-Programming.py:
// pad to the number of digits, sort the digits both ways, subtract, repeat until the constant.
const MODES = {
  4: { constant: 6174, cols: 100, rows: 100 },
  3: { constant: 495, cols: 50, rows: 20 },
};
const $ = (s) => document.querySelector(s);
const pad = (n, d) => String(n).padStart(d, "0");

function step(n, d) {
  const digits = pad(n, d).split("").map(Number);
  const asc = Number([...digits].sort((a, b) => a - b).join(""));
  const desc = Number([...digits].sort((a, b) => b - a).join(""));
  return { desc, asc, res: desc - asc };
}

// The steps from n: stops at the constant, or at 0 for numbers with one repeated digit
function routine(n, d) {
  const { constant } = MODES[d];
  const out = [];
  let x = n;
  if (x === constant) return [{ ...step(x, d), from: x }];
  while (x !== constant && out.length < 12) {
    const s = step(x, d);
    out.push({ ...s, from: x });
    if (s.res === 0) break;
    x = s.res;
  }
  return out;
}

// Iterations for every starting value; -1 for numbers that fall to 0
const tables = {};
for (const d of [3, 4]) {
  const { constant } = MODES[d];
  const size = 10 ** d;
  const it = new Int8Array(size);
  for (let n = 0; n < size; n++) {
    const r = routine(n, d);
    it[n] = n === constant ? 0 : r[r.length - 1].res === constant ? r.length : -1;
  }
  tables[d] = it;
}

let digits = 4;
let current = null; // { n, steps }
let timer = null;

// ---- steps -------------------------------------------------------------------------------------------------
function run(n) {
  const d = digits;
  const { constant } = MODES[d];
  const steps = routine(n, d);
  current = { n, steps, shown: 0 };
  $("#num").value = pad(n, d);
  const box = $("#steps");
  const it = tables[d][n];
  box.innerHTML = "";
  const lead = document.createElement("p");
  lead.className = "lead";
  lead.textContent =
    it === 0
      ? `${constant} is the constant itself: one more step gives ${constant} again.`
      : `Start from ${pad(n, d)}: arrange its digits from largest to smallest and from smallest to largest, then subtract.`;
  box.append(lead);
  const ol = document.createElement("ol");
  ol.className = "run";
  box.append(ol);
  clearInterval(timer);
  const add = () => {
    const k = current.shown;
    const s = steps[k];
    const li = document.createElement("li");
    li.className = s.res === constant ? "hit" : s.res === 0 ? "zero" : "";
    li.innerHTML =
      `<span class="k">${k + 1}</span><span>${pad(s.desc, d)}</span><span class="op">&minus;</span>` +
      `<span>${pad(s.asc, d)}</span><span class="op">=</span><span class="res">${pad(s.res, d)}</span>`;
    ol.append(li);
    current.shown++;
    drawMap();
    if (current.shown === steps.length) {
      clearInterval(timer);
      const v = document.createElement("p");
      v.className = "verdict";
      v.innerHTML =
        it < 0
          ? `All digits are the same, so the difference is 0 and stays 0. The routine needs at least two different digits.`
          : it === 0
            ? `<strong>${constant}</strong> maps to itself: it is the fixed point of the routine.`
            : `Reached <strong>${constant}</strong> after ${it} iteration${it > 1 ? "s" : ""}.`;
      box.append(v);
    }
  };
  add();
  timer = setInterval(add, 260);
  status(it < 0 ? `${pad(n, d)}: no constant (repeated digit)` : `${pad(n, d)}: ${it} iteration${it === 1 ? "" : "s"} to ${constant}`);
  markCount(it);
}

function status(t) {
  $("#status").textContent = t;
}

function randomNumber(withIterations) {
  const it = tables[digits];
  const pool = [];
  for (let n = 0; n < it.length; n++) if (withIterations === undefined ? it[n] >= 0 : it[n] === withIterations) pool.push(n);
  return pool[Math.floor(Math.random() * pool.length)];
}

// ---- counts table --------------------------------------------------------------------------------------------
function seq(i, max) {
  // iterations 1..max on the upper steps of the blue ramp; more steps sit farther from the surface
  const k = max <= 1 ? 8 : Math.round(2 + ((i - 1) * 6) / (max - 1));
  return css(`--seq-${k}`);
}
function colorFor(it, max) {
  if (it < 0) return css("--line");
  if (it === 0) return css("--series-3"); // the constant itself: green, apart from the blue ramp of the other steps
  return seq(it, max);
}

function renderCounts() {
  const it = tables[digits];
  const max = Math.max(...it);
  const counts = new Map();
  for (const v of it) counts.set(v, (counts.get(v) || 0) + 1);
  const total = it.length;
  const biggest = Math.max(...counts.values());
  const rows = [...counts.keys()].sort((a, b) => (a < 0) - (b < 0) || a - b);
  $("#countstitle").textContent = `Iterations to reach ${MODES[digits].constant}`;
  $("#counts").innerHTML =
    `<tr><th>Iterations</th><th class="n">Numbers</th><th class="n">Share</th><th></th></tr>` +
    rows
      .map((v) => {
        const c = counts.get(v);
        const w = Math.max(2, Math.round((c / biggest) * 100));
        return (
          `<tr data-it="${v}"><td>${v < 0 ? "never" : v}</td><td class="n">${c.toLocaleString("en")}</td>` +
          `<td class="n">${((c / total) * 100).toFixed(1)} %</td>` +
          `<td class="bar"><div class="b" style="width:${w}%;background:${colorFor(v, max)}"></div></td></tr>`
        );
      })
      .join("");
  const p = $("#counts").nextElementSibling;
  p.textContent = `Over every starting value from ${pad(0, digits)} to ${"9".repeat(digits)}, with leading zeros kept. Click a row to run a random number that needs that many iterations.`;
  if (current) markCount(tables[digits][current.n]);
}

function markCount(v) {
  document.querySelectorAll("#counts tr").forEach((tr) => tr.classList.toggle("on", Number(tr.dataset.it) === v && tr.dataset.it !== undefined));
}

$("#counts").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-it]");
  if (tr) run(randomNumber(Number(tr.dataset.it)));
});

// ---- map of every number -----------------------------------------------------------------------------------------
const canvas = $("#map");
const ctx = canvas.getContext("2d");
let geom = null;

function layout() {
  const { cols, rows } = MODES[digits];
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
  const left = 44, top = 58, bottom = 40, right = 16;
  const cell = Math.max(1, Math.min((r.width - left - right) / cols, (r.height - top - bottom) / rows));
  const w = cell * cols, h = cell * rows;
  const x0 = left + (r.width - left - right - w) / 2;
  const y0 = top + (r.height - top - bottom - h) / 2;
  geom = { cols, rows, cell, x0, y0, w, h, dpr };
}

function center(n) {
  const { cols, cell, x0, y0 } = geom;
  return [x0 + (n % cols) * cell + cell / 2, y0 + Math.floor(n / cols) * cell + cell / 2];
}

function drawMap() {
  if (!geom) layout();
  const { cols, rows, cell, x0, y0, dpr } = geom;
  const it = tables[digits];
  const max = Math.max(...it);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const palette = new Map();
  for (let v = -1; v <= max; v++) palette.set(v, colorFor(v, max));
  const gap = cell >= 5 ? 0.5 : 0;
  for (let n = 0; n < it.length; n++) {
    ctx.fillStyle = palette.get(it[n]);
    ctx.fillRect(x0 + (n % cols) * cell + gap / 2, y0 + Math.floor(n / cols) * cell + gap / 2, cell - gap, cell - gap);
  }
  // axes: row starts on the left, the offset inside the row on top
  ctx.fillStyle = css("--muted");
  ctx.font = "11px Inter, system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const rowStep = rows >= 50 ? 10 : 2;
  for (let r = 0; r < rows; r += rowStep) ctx.fillText(pad(r * cols, digits), x0 - 6, y0 + r * cell + cell / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  for (let c = 0; c < cols; c += 10) ctx.fillText(`+${pad(c, 2)}`, x0 + c * cell + cell / 2, y0 - 4);
  // the path of the current run
  if (current && current.shown) {
    const pts = [current.n, ...current.steps.slice(0, current.shown).map((s) => s.res)];
    ctx.strokeStyle = css("--text");
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.beginPath();
    pts.forEach((n, i) => {
      const [x, y] = center(n);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
    pts.forEach((n, i) => {
      const [x, y] = center(n);
      ctx.beginPath();
      ctx.arc(x, y, i === pts.length - 1 ? 5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? css("--bg") : css("--text");
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = css("--text");
      ctx.stroke();
    });
  }
  $("#maptitle").textContent = `All ${(10 ** digits).toLocaleString("en")} numbers (hover, click to run)`;
}

function legend() {
  const it = tables[digits];
  const max = Math.max(...it);
  const items = [[0, `${MODES[digits].constant} itself`]];
  for (let v = 1; v <= max; v++) items.push([v, String(v)]);
  items.push([-1, "never"]);
  $("#legend").innerHTML =
    "Iterations: " + items.map(([v, t]) => `<span><i style="background:${colorFor(v, max)}"></i>${t}</span>`).join("");
}

function hit(e) {
  const r = canvas.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  const { cols, rows, cell, x0, y0 } = geom;
  const c = Math.floor((x - x0) / cell), rr = Math.floor((y - y0) / cell);
  if (c < 0 || rr < 0 || c >= cols || rr >= rows) return null;
  const n = rr * cols + c;
  return n < 10 ** digits ? { n, x, y } : null;
}

canvas.addEventListener("mousemove", (e) => {
  const h = hit(e);
  const tip = $("#tip");
  if (!h) return (tip.hidden = true);
  const v = tables[digits][h.n];
  tip.hidden = false;
  tip.textContent = `${pad(h.n, digits)}: ${v < 0 ? "never (one repeated digit)" : v === 0 ? "the constant" : `${v} iteration${v > 1 ? "s" : ""}`}`;
  const pane = canvas.closest(".pane").getBoundingClientRect();
  const cr = canvas.getBoundingClientRect();
  tip.style.left = `${Math.min(cr.left - pane.left + h.x + 12, pane.width - tip.offsetWidth - 6)}px`;
  tip.style.top = `${cr.top - pane.top + h.y + 12}px`;
});
canvas.addEventListener("mouseleave", () => ($("#tip").hidden = true));
canvas.addEventListener("click", (e) => {
  const h = hit(e);
  if (h) run(h.n);
});

new ResizeObserver(() => {
  layout();
  drawMap();
}).observe(canvas);

// ---- controls -----------------------------------------------------------------------------------------------
$("#form").addEventListener("submit", (e) => {
  e.preventDefault();
  const raw = $("#num").value.replace(/\D/g, "");
  if (!raw) return status(`Type a number with up to ${digits} digits.`);
  run(Number(raw.slice(-digits)));
});
$("#num").addEventListener("input", (e) => (e.target.value = e.target.value.replace(/\D/g, "").slice(0, digits)));
$("#random").addEventListener("click", () => run(randomNumber()));
document.querySelectorAll("[data-digits]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-digits]").forEach((x) => x.classList.toggle("on", x === b));
    digits = Number(b.dataset.digits);
    $("#num").maxLength = digits;
    current = null;
    layout();
    renderCounts();
    legend();
    run(digits === 4 ? 1000 : 100);
  }),
);
window.addEventListener("themechange", () => {
  if (!geom) return;
  renderCounts();
  legend();
  drawMap();
});

renderCounts();
legend();
run(1000); // the number the Python script runs
