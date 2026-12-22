// Turkey's census by province (TR-population.csv) on the project's province borders (TR-map.json), drawn with Plotly.js.
const $ = (s) => document.querySelector(s);
const fmt = (n) => Math.round(n).toLocaleString("en");
const short = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 1 : 2)} M` : n >= 1e3 ? `${Math.round(n / 1e3)} k` : String(n));
const pct = (x, d = 1) => `${x.toFixed(d)} %`;
const signed = (x, f) => (x > 0 ? "+" : x < 0 ? "−" : "±") + f(Math.abs(x));
const MEASURES = {
  Toplam: { label: "Total population", bar: "Largest provinces" },
  Erkek: { label: "Men", bar: "Most men" },
  Kadın: { label: "Women", bar: "Most women" },
  share: { label: "Share of women", bar: "Highest share of women" },
};
// Plotly reads its base-map file from here instead of cdn.plot.ly
const CONFIG = { displayModeBar: false, responsive: true, topojsonURL: new URL("../_shared/plotly/topojson/", location.href).href };

const [csv, geo] = await Promise.all([
  fetch("./data/TR-population.csv").then((r) => r.text()),
  fetch("./data/TR-map.json").then((r) => r.json()),
]);
await new Promise((r) => (window.Plotly ? r() : window.addEventListener("load", r)));
$("#loading").remove();

// ---- data -------------------------------------------------------------------------------------------------------
const rows = csv
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((l) => {
    const [y, name, t, m, w] = l.split(",");
    return { year: +y, name, Toplam: +t, Erkek: +m, Kadın: +w };
  });
const years = [...new Set(rows.map((r) => r.year))].sort((a, b) => a - b);
const provinces = geo.features.map((f) => f.properties.name).sort((a, b) => a.localeCompare(b, "tr"));
const byYear = new Map(years.map((y) => [y, new Map()]));
const byName = new Map(provinces.map((p) => [p, []]));
for (const r of rows) {
  byYear.get(r.year).set(r.name, r);
  byName.get(r.name).push(r);
}
for (const list of byName.values()) list.sort((a, b) => a.year - b.year); // the CSV lists the newest year first
const turkey = years.map((year) => {
  const t = { year, name: "Turkey", Toplam: 0, Erkek: 0, Kadın: 0 };
  for (const r of byYear.get(year).values()) for (const k of ["Toplam", "Erkek", "Kadın"]) t[k] += r[k];
  return t;
});
const value = (r, m) => (m === "share" ? (r.Kadın / r.Toplam) * 100 : r[m]);
const range = {};
for (const m of Object.keys(MEASURES)) {
  const v = rows.map((r) => value(r, m));
  range[m] = [Math.min(...v), Math.max(...v)];
}
const shareSpan = 10; // 40-60 %: a few provinces lie outside and take the end colours

let yearIdx = years.length - 1;
let measure = "Toplam";
let selected = null;

// ---- colours: the theme's sequential blue ramp, and a diverging men/women scale around 50 % ----------------------
const seqScale = () => Array.from({ length: 9 }, (_, i) => [i / 8, css(`--seq-${i}`)]);
const divScale = () => [[0, css("--series-2")], [0.5, css("--div-mid")], [1, css("--series-3")]];
const base = () => ({
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "Inter, system-ui, sans-serif", size: 11, color: css("--muted") },
  hoverlabel: { bgcolor: css("--panel"), bordercolor: css("--line"), font: { color: css("--text"), size: 12 } },
});

// ---- map --------------------------------------------------------------------------------------------------------
function drawMap() {
  const year = years[yearIdx];
  const inYear = byYear.get(year);
  const present = provinces.filter((p) => inYear.has(p));
  const missing = provinces.filter((p) => !inYear.has(p));
  const share = measure === "share";
  const v = present.map((p) => value(inYear.get(p), measure));
  const lo = range[measure][0], hi = range[measure][1];
  let colorbar;
  if (share) {
    const ticks = [40, 45, 50, 55, 60];
    colorbar = { tickvals: ticks, ticktext: ticks.map((t) => `${t} %`) };
  } else {
    const ticks = [1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7].filter((t) => t >= lo * 0.98 && t <= hi);
    colorbar = { tickvals: ticks.map(Math.log10), ticktext: ticks.map(short) };
  }
  const line = { color: css("--panel"), width: 0.6 };
  const traces = [
    {
      type: "choropleth",
      geojson: geo,
      featureidkey: "properties.name",
      locations: present,
      z: share ? v : v.map(Math.log10),
      zmin: share ? 50 - shareSpan : Math.log10(lo),
      zmax: share ? 50 + shareSpan : Math.log10(hi),
      colorscale: share ? divScale() : seqScale(),
      customdata: v.map((x) => (share ? pct(x) : fmt(x))),
      hovertemplate: `<b>%{location}</b><br>${MEASURES[measure].label}: %{customdata}<extra>${year}</extra>`,
      marker: { line },
      colorbar: {
        ...colorbar,
        orientation: "h",
        thickness: 8,
        len: 0.42,
        x: 0.98,
        xanchor: "right",
        y: 0,
        yanchor: "bottom",
        outlinewidth: 0,
        tickfont: { color: css("--muted"), size: 10 },
        title: { text: share ? "share of women" : "people", side: "top", font: { size: 10, color: css("--muted") } },
      },
    },
  ];
  if (missing.length)
    traces.push({
      type: "choropleth",
      geojson: geo,
      featureidkey: "properties.name",
      locations: missing,
      z: missing.map(() => 0),
      colorscale: [[0, css("--line")], [1, css("--line")]],
      showscale: false,
      marker: { line },
      hovertemplate: `<b>%{location}</b><br>not a province yet<extra>${year}</extra>`,
    });
  if (selected)
    traces.push({
      type: "choropleth",
      geojson: geo,
      featureidkey: "properties.name",
      locations: [selected],
      z: [0],
      colorscale: [[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
      showscale: false,
      marker: { line: { color: css("--text"), width: 2.4 } },
      hoverinfo: "skip",
    });
  Plotly.react(
    "map",
    traces,
    {
      ...base(),
      margin: { l: 0, r: 0, t: 0, b: 0 },
      geo: {
        visible: false,
        bgcolor: "rgba(0,0,0,0)",
        projection: { type: "mercator" },
        domain: { x: [0, 1], y: [0.13, 1] },
        lonaxis: { range: [25.6, 44.9] },
        lataxis: { range: [35.75, 42.15] },
      },
      dragmode: false,
    },
    CONFIG,
  );
  $("#maptitle").textContent = `${MEASURES[measure].label}, ${year}${share ? "" : " (log scale)"}`;
}

// ---- trend of the selected province (or Turkey) -------------------------------------------------------------------
function drawLine() {
  const series = selected ? byName.get(selected) : turkey;
  const x = series.map((r) => r.year);
  const year = years[yearIdx];
  const share = measure === "share";
  const defs = share
    ? [["Share of women", (r) => value(r, "share"), "--series-3"]]
    : [
        ["Total", (r) => r.Toplam, "--series-1"],
        ["Men", (r) => r.Erkek, "--series-2"],
        ["Women", (r) => r.Kadın, "--series-3"],
      ];
  const traces = defs.map(([name, f, c]) => ({
    type: "scatter",
    mode: "lines",
    name,
    x,
    y: series.map(f),
    line: { color: css(c), width: 2 },
    hovertemplate: share ? "%{y:.2f} %" : "%{y:,}",
  }));
  const last = series[series.length - 1];
  const annotations = defs.map(([name, f], i) => ({
    x: last.year,
    y: f(last),
    xanchor: "left",
    yanchor: "middle",
    xshift: 6,
    yshift: share ? 0 : [0, 7, -7][i],
    text: name,
    showarrow: false,
    font: { color: css("--text"), size: 11 },
  }));
  Plotly.react(
    "line",
    traces,
    {
      ...base(),
      margin: { l: 46, r: share ? 92 : 52, t: 8, b: 24 },
      showlegend: !share,
      legend: { orientation: "h", x: 1, xanchor: "right", y: 1.02, yanchor: "bottom", font: { color: css("--muted") } },
      hovermode: "x unified",
      xaxis: { showgrid: false, linecolor: css("--axis"), tickfont: { color: css("--muted") }, fixedrange: true, range: [x[0] - 2, 2024] },
      yaxis: {
        gridcolor: css("--gridline"),
        zeroline: false,
        rangemode: share ? "normal" : "tozero",
        tickformat: share ? ".0f" : "~s",
        ticksuffix: share ? " %" : "",
        tickfont: { color: css("--muted") },
        fixedrange: true,
      },
      shapes: [
        { type: "line", xref: "x", x0: year, x1: year, yref: "paper", y0: 0, y1: 1, line: { color: css("--muted"), width: 1, dash: "dot" } },
        ...(share ? [{ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 50, y1: 50, line: { color: css("--axis"), width: 1 } }] : []),
      ],
      annotations,
    },
    CONFIG,
  );
  $("#linetitle").textContent = `${selected || "Turkey"}, ${x[0]}-${x[x.length - 1]}`;
}

// ---- ranking -----------------------------------------------------------------------------------------------------
function drawBar() {
  const year = years[yearIdx];
  const list = [...byYear.get(year).values()].map((r) => ({ name: r.name, v: value(r, measure) })).sort((a, b) => b.v - a.v);
  const top = list.slice(0, 10).reverse();
  const share = measure === "share";
  Plotly.react(
    "bar",
    [
      {
        type: "bar",
        orientation: "h",
        y: top.map((d) => d.name),
        x: top.map((d) => d.v),
        marker: { color: top.map((d) => (d.name === selected ? css("--seq-8") : css("--series-1"))), cornerradius: 4 },
        text: top.map((d) => (share ? pct(d.v) : short(d.v))),
        textposition: "outside",
        cliponaxis: false,
        textfont: { color: css("--text"), size: 11 },
        hovertemplate: share ? "<b>%{y}</b><br>%{x:.2f} %<extra></extra>" : "<b>%{y}</b><br>%{x:,}<extra></extra>",
      },
    ],
    {
      ...base(),
      margin: { l: 92, r: 54, t: 4, b: 18 },
      bargap: 0.28,
      xaxis: { visible: false, fixedrange: true, range: share ? [Math.min(...top.map((d) => d.v)) - 3, Math.max(...top.map((d) => d.v))] : undefined },
      yaxis: { tickfont: { color: css("--text") }, fixedrange: true, automargin: true },
    },
    CONFIG,
  );
  $("#bartitle").textContent = `${MEASURES[measure].bar} in ${year}`;
}

// ---- facts and the men/women split ----------------------------------------------------------------------------------
function drawFacts() {
  const year = years[yearIdx];
  const series = selected ? byName.get(selected) : turkey;
  const r = series.find((d) => d.year === year);
  $("#placetitle").textContent = selected || "Turkey";
  if (!r) {
    $("#bignum").textContent = "";
    $("#facts").innerHTML = `<dt>${year}</dt><dd>Not a province yet; first in the data in ${series[0].year}.</dd>`;
    Plotly.purge("donut");
    $("#donut").innerHTML = "";
    return;
  }
  const i = series.indexOf(r);
  const prev = series[i - 1];
  const first = series[0];
  const list = [...byYear.get(year).values()].sort((a, b) => b.Toplam - a.Toplam);
  const rank = selected ? list.findIndex((d) => d.name === selected) + 1 : null;
  const cagr = (a, b) => ((b.Toplam / a.Toplam) ** (1 / (b.year - a.year)) - 1) * 100;
  const facts = [
    ["Year", year],
    ["Men", `${fmt(r.Erkek)} · ${pct((r.Erkek / r.Toplam) * 100)}`],
    ["Women", `${fmt(r.Kadın)} · ${pct((r.Kadın / r.Toplam) * 100)}`],
    ["Gender difference", fmt(Math.abs(r.Erkek - r.Kadın))],
  ];
  if (rank) facts.push(["Rank", `${rank} of ${list.length}`]);
  if (prev) {
    facts.push([`Growth since ${prev.year}`, `${signed(r.Toplam - prev.Toplam, fmt)} (${signed(((r.Toplam - prev.Toplam) / prev.Toplam) * 100, (x) => pct(x))})`]);
    facts.push([`CAGR since ${prev.year}`, `${signed(cagr(prev, r), (x) => pct(x, 2))} a year`]);
  }
  if (first !== r && first !== prev) facts.push([`CAGR since ${first.year}`, `${signed(cagr(first, r), (x) => pct(x, 2))} a year`]);
  $("#bignum").textContent = fmt(r.Toplam);
  $("#facts").innerHTML = facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  Plotly.react(
    "donut",
    [
      {
        type: "pie",
        hole: 0.62,
        sort: false,
        direction: "clockwise",
        labels: ["Men", "Women"],
        values: [r.Erkek, r.Kadın],
        marker: { colors: [css("--series-2"), css("--series-3")], line: { color: css("--panel"), width: 2 } },
        textinfo: "label+percent",
        textposition: "outside",
        texttemplate: "%{label}<br>%{percent:.1%}",
        textfont: { color: css("--text"), size: 11 },
        hovertemplate: "%{label}: %{value:,}<extra></extra>",
      },
    ],
    { ...base(), margin: { l: 50, r: 50, t: 16, b: 16 }, showlegend: false },
    CONFIG,
  );
}

function drawAll() {
  $("#year").value = yearIdx;
  $("#yearout").textContent = years[yearIdx];
  drawMap();
  drawLine();
  drawBar();
  drawFacts();
}

function select(name) {
  selected = name === selected ? null : name;
  $("#status").textContent = selected ? `${selected}: click it again for Turkey.` : "Click a province on the map or in the ranking.";
  drawAll();
}

// ---- controls ------------------------------------------------------------------------------------------------------
$("#year").max = years.length - 1;
$("#year").addEventListener("input", (e) => {
  stop();
  yearIdx = Number(e.target.value);
  drawAll();
});
document.querySelectorAll("[data-measure]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-measure]").forEach((x) => x.classList.toggle("on", x === b));
    measure = b.dataset.measure;
    drawAll();
  }),
);
let timer = null;
function stop() {
  clearInterval(timer);
  timer = null;
  $("#play").innerHTML = "&#9654; Play";
}
$("#play").addEventListener("click", () => {
  if (timer) return stop();
  if (yearIdx === years.length - 1) yearIdx = 0;
  $("#play").innerHTML = "&#10074;&#10074; Pause";
  drawAll();
  timer = setInterval(() => {
    if (yearIdx >= years.length - 1) return stop();
    yearIdx++;
    drawAll();
  }, 650);
});
window.addEventListener("themechange", drawAll);
for (const id of ["map", "line", "bar", "donut"]) new ResizeObserver(() => document.getElementById(id)._fullLayout && Plotly.Plots.resize(id)).observe(document.getElementById(id));

drawAll();
$("#map").on("plotly_click", (e) => e.points[0] && select(e.points[0].location));
$("#bar").on("plotly_click", (e) => e.points[0] && select(e.points[0].y));
window.demoReady = true;
