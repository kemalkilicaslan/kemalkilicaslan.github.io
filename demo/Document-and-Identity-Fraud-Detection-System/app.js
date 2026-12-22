// The rule engine of the Document and Identity Fraud Detection System, on one application in the browser.
// Rules and decision bands: rules.json, converted from configs/rules.yaml and configs/rules_candidate.yaml.
// Validators: the same algorithms as src/docfraud/validators (tckn.py, mrz.py, dates.py).
const $ = (s) => document.querySelector(s);
const cfg = await fetch("./rules.json").then((r) => r.json());

// ---- validators -----------------------------------------------------------------------------------------------------
function tcknCheckDigits(first9) {
  const d = [...first9].map(Number);
  const d10 = (((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10 + 10) % 10;
  const d11 = (d.reduce((a, b) => a + b, 0) + d10) % 10;
  return `${d10}${d11}`;
}
function tcknProblem(s) {
  if (!/^\d{11}$/.test(s)) return "needs 11 digits";
  if (s[0] === "0") return "cannot start with 0";
  const cd = tcknCheckDigits(s.slice(0, 9));
  return s.slice(9) === cd ? null : `check digits should be ${cd}`;
}
const tckn = (first9) => first9 + tcknCheckDigits(first9);
const corrupt = (t) => t.slice(0, 10) + ((Number(t[10]) + 5) % 10);

const charValue = (c) => (/\d/.test(c) ? Number(c) : c === "<" ? 0 : c.toUpperCase().charCodeAt(0) - 55);
const checkDigit = (f) => String([...f].reduce((s, c, i) => s + charValue(c) * [7, 3, 1][i % 3], 0) % 10);
const normalizeMrz = (line) => [...line.toUpperCase().replace(/ /g, "")].filter((c) => /[A-Z0-9<]/.test(c)).join("").slice(0, 44).padEnd(44, "<");
function checkTd3Line2(line) {
  const s = normalizeMrz(line);
  const res = {
    "document number": checkDigit(s.slice(0, 9)) === s[9],
    "birth date": checkDigit(s.slice(13, 19)) === s[19],
    "expiry date": checkDigit(s.slice(21, 27)) === s[27],
  };
  if (s.slice(28, 42).replace(/</g, "")) res.optional = checkDigit(s.slice(28, 42)) === s[42];
  res.composite = checkDigit(s.slice(0, 10) + s.slice(13, 20) + s.slice(21, 43)) === s[43];
  return res;
}
const GOOD_MRZ = "C193895647AZE9408148M28081525188L2V<<<<<<<42"; // a valid line of the project's tests
const TAMPERED_MRZ = "AK69955741GRC8801026M2303174<<<<<<<<<<<<<<02"; // the tests' tampered line: birth year changed

function dateFlags(birth, issue, expiry) {
  const d = (s) => (s ? new Date(`${s}T00:00:00`) : null);
  const [b, i, e] = [d(birth), d(issue), d(expiry)];
  const f = {};
  if (b && i) f["issued after birth"] = !(i <= b);
  if (i && e) {
    f["expires after issue"] = !(e <= i);
    f["valid for 15 years or less"] = !(e.getFullYear() - i.getFullYear() > 15);
  }
  if (b) f["birth date not in the future"] = !(b > new Date());
  return f; // true means the check passed
}

// ---- SQL conditions: comparisons, AND, OR, NOT and parentheses, with SQL's NULL logic ------------------------------
function tokenize(src) {
  const re = /\s*(>=|<=|<>|!=|=|<|>|\(|\)|-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*)/y;
  const out = [];
  let m;
  while (re.lastIndex < src.length && (m = re.exec(src))) out.push(m[1]);
  if (re.lastIndex < src.trimEnd().length) throw new Error(`cannot read condition: ${src}`);
  return out;
}
function compile(src) {
  const t = tokenize(src);
  let p = 0;
  const peek = () => (t[p] || "").toUpperCase();
  const or = () => {
    let a = and();
    while (peek() === "OR") { p++; const l = a, r = and(); a = (f) => { const x = l(f), y = r(f); return x === true || y === true ? true : x === null || y === null ? null : false; }; }
    return a;
  };
  const and = () => {
    let a = not();
    while (peek() === "AND") { p++; const l = a, r = not(); a = (f) => { const x = l(f), y = r(f); return x === false || y === false ? false : x === null || y === null ? null : true; }; }
    return a;
  };
  const not = () => {
    if (peek() === "NOT") { p++; const a = not(); return (f) => { const x = a(f); return x === null ? null : !x; }; }
    return cmp();
  };
  const OPS = { ">=": (a, b) => a >= b, "<=": (a, b) => a <= b, "<": (a, b) => a < b, ">": (a, b) => a > b, "=": (a, b) => a === b, "<>": (a, b) => a !== b, "!=": (a, b) => a !== b };
  const cmp = () => {
    const a = primary();
    if (OPS[t[p]]) { const op = OPS[t[p++]], b = primary(); return (f) => { const x = a(f), y = b(f); return x === null || y === null ? null : op(x, y); }; }
    return a;
  };
  const primary = () => {
    const tok = t[p++];
    if (tok === "(") { const e = or(); p++; return e; }
    if (/^-?\d/.test(tok)) { const v = Number(tok); return () => v; }
    const u = tok.toUpperCase();
    if (u === "TRUE") return () => true;
    if (u === "FALSE") return () => false;
    if (u === "NULL") return () => null;
    return (f) => (f[tok] === undefined ? null : f[tok]);
  };
  const fn = or();
  return { fn, names: [...new Set(t.filter((x) => /^[a-z_][a-z0-9_]*$/.test(x)))] };
}
const RULES = [...cfg.rules.map((r) => ({ ...r, candidate: false })), ...cfg.candidate_rules.map((r) => ({ ...r, candidate: true }))].map((r) => ({ ...r, ...compile(r.condition) }));

// ---- examples, shaped like the scenarios of src/docfraud/data/synthetic.py ---------------------------------------
const BASE = {
  doc_score: 0.06, mrz: GOOD_MRZ, mrz_viz_mismatch: false, birth: "1994-08-14", issue: "2018-08-16", expiry: "2028-08-15",
  tckn: tckn("384102756"), age: 32, guarantor: "",
  same_tckn_other_branch_30d: 0, phone_other_tckn_90d: 0, iban_other_tckn_90d: 0, address_other_tckn_30d: 0,
  guarantor_other_apps_180d: 0, device_other_tckn_7d: 0, ipnet_other_tckn_7d: 0,
  income_to_occupation_median: 1.05, down_payment_months_income: 4.8, allocation_month: 31,
  agent_early_cancel_rate_180d: 0.06, agent_prior_apps_180d: 42, channel: "BRANCH", hour: 14,
};
const SCENARIOS = [
  ["Legitimate application", "An ordinary applicant: a genuine ID, income close to the occupation median, a usual down payment and no links to other applications.", {}],
  ["Forged ID (FORGED_ID)", "A forged ID document, a 30-50 % down payment with the home or vehicle allocated within six months (a bust-out), and the same identity used at another branch.",
    { doc_score: 0.93, mrz_viz_mismatch: true, same_tckn_other_branch_30d: 1, income_to_occupation_median: 1.3, down_payment_months_income: 15.6, allocation_month: 4, channel: "MOBILE", hour: 11 }],
  ["Synthetic identity (SYNTHETIC_ID)", "A made-up person aged 19-25 who declares 2.5-5 times their real income, often with an invalid national ID number, applying online, often at night.",
    { doc_score: 0.41, tckn: corrupt(tckn("517093284")), age: 21, birth: "2005-03-09", income_to_occupation_median: 3.6, down_payment_months_income: 5, allocation_month: 5, channel: "WEB", hour: 3 }],
  ["Fraud ring (FRAUD_RING)", "One of 4-12 people at one branch who share one or two phone numbers and IBANs, and declare about twice their real income.",
    { doc_score: 0.2, phone_other_tckn_90d: 5, iban_other_tckn_90d: 3, address_other_tckn_30d: 2, income_to_occupation_median: 2.2, allocation_month: 4, hour: 11 }],
  ["Agent fraud (AGENT_FRAUD)", "A contract written by a sales agent who collects the commission and has it cancelled. Nothing about the applicant stands out; the agent's cancellation rate does.",
    { agent_early_cancel_rate_180d: 0.38, agent_prior_apps_180d: 41, hour: 16 }],
  ["Income fraud (INCOME_FRAUD)", "Income declared at 3-6 times the occupation median, with a large down payment and a fast allocation.",
    { income_to_occupation_median: 4.4, down_payment_months_income: 17, allocation_month: 3 }],
  ["Guarantor fraud (GUARANTOR_FRAUD)", "One guarantor backs 3-6 applicants within a few months; in 30 % of these cases the guarantor's ID number is invalid.",
    { guarantor: tckn("261840573"), guarantor_other_apps_180d: 4, doc_score: 0.18 }],
  ["Device farm (DEVICE_FARM, new)", "From April 2026, 6-15 identities arrive from one mobile device and one /24 IP network within ten days, while phones, IBANs and addresses all differ. No production rule fires; turn on the candidate rules to see how R16-R17 catch it.",
    { device_other_tckn_7d: 9, ipnet_other_tckn_7d: 11, channel: "MOBILE", hour: 22 }],
];

let app = {};
let scenario = 0;

function features(a) {
  const mrz = a.mrz.trim() ? checkTd3Line2(a.mrz) : {};
  const flags = dateFlags(a.birth, a.issue, a.expiry);
  return {
    doc_score: a.doc_score,
    mrz_checkdigit_fail: Object.values(mrz).some((ok) => !ok),
    mrz_viz_mismatch: a.mrz_viz_mismatch,
    date_logic_fail: Object.values(flags).some((ok) => !ok),
    tckn_invalid: tcknProblem(a.tckn) !== null,
    guarantor_tckn_invalid: a.guarantor !== "" && tcknProblem(a.guarantor) !== null,
    age: a.age,
    same_tckn_other_branch_30d: a.same_tckn_other_branch_30d,
    phone_other_tckn_90d: a.phone_other_tckn_90d,
    iban_other_tckn_90d: a.iban_other_tckn_90d,
    address_other_tckn_30d: a.address_other_tckn_30d,
    guarantor_other_apps_180d: a.guarantor_other_apps_180d,
    device_other_tckn_7d: a.device_other_tckn_7d,
    ipnet_other_tckn_7d: a.ipnet_other_tckn_7d,
    income_to_occupation_median: a.income_to_occupation_median,
    down_payment_months_income: a.down_payment_months_income,
    allocation_month: a.allocation_month,
    agent_prior_apps_180d: a.agent_prior_apps_180d,
    // the SQL divides by the agent's application count, so no applications means NULL
    agent_early_cancel_rate_180d: a.agent_prior_apps_180d > 0 ? a.agent_early_cancel_rate_180d : null,
    is_online: a.channel === "WEB" || a.channel === "MOBILE",
    is_night: a.hour < 6,
  };
}

// ---- form -----------------------------------------------------------------------------------------------------------
const NUM = (key, label, o = {}) => ({ key, label, type: "num", min: 0, max: 999, step: 1, ...o });
const FORM = [
  ["Document", [
    { key: "doc_score", label: "Forgery score of the ID", type: "slider", min: 0, max: 1, step: 0.01 },
    { custom: "mrz" },
    { key: "mrz_viz_mismatch", label: "MRZ disagrees with the visual zone", type: "bool" },
    { custom: "dates" },
  ]],
  ["Identity", [
    { custom: "tckn" },
    NUM("age", "Age", { min: 16, max: 99 }),
    { custom: "guarantor" },
  ]],
  ["Links to other applications", [
    NUM("same_tckn_other_branch_30d", "Same identity at another branch, 30 days"),
    NUM("phone_other_tckn_90d", "Other identities with this phone, 90 days"),
    NUM("iban_other_tckn_90d", "Other identities with this IBAN, 90 days"),
    NUM("address_other_tckn_30d", "Other identities at this address, 30 days"),
    NUM("guarantor_other_apps_180d", "Other applicants of this guarantor, 180 days"),
    NUM("device_other_tckn_7d", "Other identities on this device, 7 days"),
    NUM("ipnet_other_tckn_7d", "Other identities from this /24 network, 7 days"),
  ]],
  ["Income and product", [
    NUM("income_to_occupation_median", "Declared income / occupation median", { step: 0.1 }),
    NUM("down_payment_months_income", "Down payment in months of income", { step: 0.5 }),
    NUM("allocation_month", "Allocation month", { min: 1, max: 120 }),
  ]],
  ["Sales agent", [
    { key: "agent_early_cancel_rate_180d", label: "Early-cancellation rate, 180 days", type: "slider", min: 0, max: 1, step: 0.01, pct: true },
    NUM("agent_prior_apps_180d", "Applications, 180 days"),
  ]],
  ["Channel and time", [
    { key: "channel", label: "Channel", type: "select", options: ["BRANCH", "WEB", "MOBILE", "CALL_CENTER"], derived: "is_online" },
    NUM("hour", "Hour of the application", { max: 23, derived: "is_night" }),
  ]],
];

function field(f) {
  if (f.custom === "mrz")
    return `<div class="frow full"><span>MRZ line 2 of a passport (TD3)<small>mrz_checkdigit_fail</small></span>
      <input class="mono" data-k="mrz" type="text" maxlength="44" spellcheck="false" aria-label="MRZ line 2" />
      <div class="checks" id="mrzchecks"></div>
      <div><button class="linkbtn" data-set-mrz="good">valid line</button> &middot; <button class="linkbtn" data-set-mrz="bad">tampered birth date</button> &middot; <button class="linkbtn" data-set-mrz="">no MRZ</button></div></div>`;
  if (f.custom === "dates")
    return `<div class="frow full"><span>Dates on the document<small>date_logic_fail</small></span>
      <div class="dates"><label>Birth<input type="date" data-k="birth" /></label><label>Issue<input type="date" data-k="issue" /></label><label>Expiry<input type="date" data-k="expiry" /></label></div>
      <div class="checks" id="datechecks"></div></div>`;
  if (f.custom === "tckn")
    return `<div class="frow full"><span>National ID number (TCKN)<small>tckn_invalid</small></span>
      <input class="mono" data-k="tckn" type="text" inputmode="numeric" maxlength="11" spellcheck="false" aria-label="National ID number" />
      <div class="checks" id="tcknchecks"></div>
      <div><button class="linkbtn" data-new-tckn="tckn">new valid number</button> &middot; <button class="linkbtn" data-break-tckn="tckn">change the last digit</button></div></div>`;
  if (f.custom === "guarantor")
    return `<div class="frow full"><span>Guarantor's ID number, if any<small>guarantor_tckn_invalid</small></span>
      <input class="mono" data-k="guarantor" type="text" inputmode="numeric" maxlength="11" spellcheck="false" placeholder="no guarantor" aria-label="Guarantor ID number" />
      <div class="checks" id="guarantorchecks"></div></div>`;
  const small = `<small>${f.derived || f.key}</small>`;
  if (f.type === "slider")
    return `<div class="field"><label for="f-${f.key}">${f.label}${small}</label><output id="o-${f.key}"></output>
      <input id="f-${f.key}" data-k="${f.key}" type="range" min="${f.min}" max="${f.max}" step="${f.step}" /></div>`;
  if (f.type === "bool")
    return `<label class="frow"><span>${f.label}${small}</span><input data-k="${f.key}" type="checkbox" /></label>`;
  if (f.type === "select")
    return `<label class="frow"><span>${f.label}${small}</span><select data-k="${f.key}">${f.options.map((o) => `<option>${o}</option>`).join("")}</select></label>`;
  return `<label class="frow"><span>${f.label}${small}</span><input data-k="${f.key}" type="number" min="${f.min}" max="${f.max}" step="${f.step}" /></label>`;
}

$("#form").innerHTML = FORM.map(([g, list]) => `<h2>${g}</h2>` + list.map(field).join("")).join("");

function fill() {
  document.querySelectorAll("#form [data-k]").forEach((el) => {
    const v = app[el.dataset.k];
    if (el.type === "checkbox") el.checked = v;
    else el.value = v;
  });
}

function read(el) {
  const k = el.dataset.k;
  if (el.type === "checkbox") app[k] = el.checked;
  else if (el.type === "number" || el.type === "range") app[k] = el.value === "" ? 0 : Number(el.value);
  else if (k === "tckn" || k === "guarantor") app[k] = el.value.replace(/\D/g, "").slice(0, 11);
  else app[k] = el.value;
}

$("#form").addEventListener("input", (e) => {
  if (!e.target.dataset.k) return;
  read(e.target);
  update();
});
$("#form").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  e.preventDefault();
  if (b.dataset.setMrz !== undefined) app.mrz = b.dataset.setMrz === "good" ? GOOD_MRZ : b.dataset.setMrz === "bad" ? TAMPERED_MRZ : "";
  if (b.dataset.newTckn) app.tckn = tckn(String(1 + Math.floor(Math.random() * 9)) + String(Math.floor(Math.random() * 1e8)).padStart(8, "0"));
  if (b.dataset.breakTckn) app.tckn = app.tckn.length === 11 ? corrupt(app.tckn) : app.tckn;
  fill();
  update();
});

const chips = (obj) => Object.entries(obj).map(([k, ok]) => `<span class="${ok ? "ok" : "no"}">${k}</span>`).join("");

// ---- evaluation -------------------------------------------------------------------------------------------------------
const show = (v) => (v === null ? "NULL" : typeof v === "boolean" ? String(v).toUpperCase() : Number.isInteger(v) ? v : Number(v).toFixed(2));

function update() {
  const f = features(app);
  // validator read-outs
  $("#mrzchecks").innerHTML = app.mrz.trim() ? chips(checkTd3Line2(app.mrz)) : `<span class="hint">No MRZ: the check is skipped.</span>`;
  const df = dateFlags(app.birth, app.issue, app.expiry);
  $("#datechecks").innerHTML = Object.keys(df).length ? chips(df) : "";
  const tp = tcknProblem(app.tckn);
  $("#tcknchecks").innerHTML = tp ? `<span class="no">${tp}</span>` : `<span class="ok">check digits valid</span>`;
  const gp = app.guarantor ? tcknProblem(app.guarantor) : null;
  $("#guarantorchecks").innerHTML = app.guarantor ? (gp ? `<span class="no">${gp}</span>` : `<span class="ok">check digits valid</span>`) : "";
  document.querySelectorAll("#form output").forEach((o) => {
    const k = o.id.slice(2);
    o.textContent = k === "agent_early_cancel_rate_180d" ? `${Math.round(app[k] * 100)} %${f[k] === null ? " (NULL: no applications)" : ""}` : app[k].toFixed(2);
  });

  // rules
  const useCand = $("#cand").checked;
  const active = RULES.filter((r) => useCand || !r.candidate);
  const results = active.map((r) => ({ r, fired: r.fn(f) === true }));
  $("#rulestitle").textContent = `Rules (${results.filter((x) => x.fired).length} of ${active.length} fired)`;
  $("#rules").innerHTML = results
    .map(({ r, fired }) => {
      const vals = r.names.map((n) => `${n} = ${show(f[n])}`).join(", ");
      return `<div class="rule${fired ? " fired" : ""}"><div class="w">${r.weight}</div>
        <div><div class="id">${r.id}${r.candidate ? '<span class="tag">candidate</span>' : ""}<span class="tag">${r.owner}</span></div>
        <div class="desc">${r.description}</div><code>${r.condition}</code><div class="vals">${vals}</div></div>
        <div class="state">${fired ? "FIRED" : "no"}</div></div>`;
    })
    .join("");

  // score and decision, as in rules/engine.py
  const fired = results.filter((x) => x.fired).map((x) => x.r);
  const sum = fired.reduce((s, r) => s + r.weight, 0);
  const score = Math.min(100, sum);
  const { DECLINE, REVIEW } = cfg.decision_bands;
  const decision = score >= DECLINE ? "DECLINE" : score >= REVIEW ? "REVIEW" : "APPROVE";
  const color = { APPROVE: "--good", REVIEW: "--warning", DECLINE: "--critical" }[decision];
  $("#score").innerHTML = `${score}<small> / 100</small>`;
  $("#bands").style.gridTemplateColumns = `${REVIEW}fr ${DECLINE - REVIEW}fr ${100 - DECLINE}fr`;
  $("#bands").innerHTML =
    `<span style="background:var(--good);opacity:.55;border-radius:6px 0 0 6px"></span><span style="background:var(--warning);opacity:.55"></span>` +
    `<span style="background:var(--critical);opacity:.55;border-radius:0 6px 6px 0"></span>` +
    `<span class="lbl" style="left:${REVIEW / 2}%">APPROVE</span><span class="lbl" style="left:${(REVIEW + DECLINE) / 2}%">REVIEW</span>` +
    `<span class="lbl" style="left:${(DECLINE + 100) / 2}%">DECLINE</span><span class="mark" style="left:${score}%"></span>`;
  $("#decision").innerHTML = `Decision: <span class="badge" style="--c:var(${color})">${decision}</span>`;
  $("#sumnote").textContent = `Sum of the fired weights: ${sum}${sum > 100 ? ", capped at 100" : ""}. REVIEW from ${REVIEW}, DECLINE from ${DECLINE}.`;
  $("#fired").innerHTML = fired.length
    ? fired.map((r) => `<li><code>${r.id}</code><span>+${r.weight}</span></li>`).join("") +
      `<li class="hint">Owners: ${[...new Set(fired.map((r) => r.owner))].join(", ")}</li>`
    : `<li class="hint">None.</li>`;
}

// ---- examples -------------------------------------------------------------------------------------------------------
$("#scenario").innerHTML = SCENARIOS.map(([name], i) => `<option value="${i}">${name}</option>`).join("");
function load(i) {
  scenario = i;
  app = { ...BASE, ...SCENARIOS[i][2] };
  $("#scenario").value = i;
  $("#about").textContent = SCENARIOS[i][1];
  fill();
  update();
}
$("#scenario").addEventListener("change", (e) => load(Number(e.target.value)));
$("#reset").addEventListener("click", () => load(scenario));
$("#cand").addEventListener("change", update);
load(0);
window.demoReady = true;
