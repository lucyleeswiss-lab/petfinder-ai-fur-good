// FurFund — the page. Everything here runs client-side: the model, the counterfactuals, the
// fundraising arithmetic, the poster and the engagement filter. There is no backend to call.

import { predict, dayBand, speedScore } from "./model.js";
import { featurize } from "./features.js";

const $ = (sel) => document.querySelector(sel);
const fmtRM = (n) => "RM " + Math.round(n).toLocaleString("en-MY");
const pct = (p) => (p * 100).toFixed(1) + "%";
const fmtDays = (d) => (d < 1 ? "<1 day" : `${Math.round(d)} days`);

const state = {
  model: null,
  calibration: null,
  catalog: null,
  samples: [],
  activeSample: null,
  record: null,
  row: null,
  prediction: null,
  idx: null,
  slug: "mochi-7f3a",
  fund: { days: 30, daily: 12, vet: 450, other: 0, donations: 0, matched: 0, goal: 0 },
  daysEdited: false,
  donorAmount: 25,
};

/* ─────────────────────────── boot ─────────────────────────── */
async function loadJSON(path) {
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`);
  return res.json();
}

async function init() {
  try {
    const [model, calibration, catalog, samples] = await Promise.all([
      loadJSON("model.json"), loadJSON("calibration.json"),
      loadJSON("catalog.json"), loadJSON("samples.json"),
    ]);
    Object.assign(state, { model, calibration, catalog, samples });
    buildSelects();
    bindForm();
    bindFund();
    bindShare();
    renderPresetButtons();
    loadRecord(samples[0].record, samples[0]);
    window.__furfundReady = true;
  } catch (err) {
    console.error(err);
    window.__furfundError = String(err.message || err);
    $("#calnote").textContent =
      "Could not load the model files (" + err.message + "). Open this folder over HTTP — " +
      "for example `python3 -m http.server` — because browsers block local file reads from file://.";
  }
}

/* ─────────────────────────── form plumbing ─────────────────────────── */
const RAW_NUMERIC = ["Age", "Quantity", "Fee", "PhotoAmt", "VideoAmt"];
const CODED = ["Breed1", "Breed2", "Gender", "Color1", "Color2", "MaturitySize", "FurLength",
  "Vaccinated", "Dewormed", "Sterilized", "Health", "State"];

function option(value, text) {
  const o = document.createElement("option");
  o.value = String(value);
  o.textContent = text;
  return o;
}

function buildSelects() {
  const { labels, colors, states } = state.catalog;
  $("#f-Gender").replaceChildren(...Object.entries(labels.gender).map(([v, t]) => option(v, t)));
  $("#f-MaturitySize").replaceChildren(...["1", "2", "3", "4"].map((v) => option(v, labels.maturitysize[v])));
  $("#f-FurLength").replaceChildren(...["1", "2", "3"].map((v) => option(v, labels.furlength[v])));
  for (const k of ["Vaccinated", "Dewormed", "Sterilized"]) {
    document.getElementById(`f-${k}`).replaceChildren(...Object.entries(labels.vaccinated).map(([v, t]) => option(v, t)));
  }
  $("#f-Health").replaceChildren(...["1", "2", "3"].map((v) => option(v, labels.health[v])));
  $("#f-Color1").replaceChildren(...colors.map((c) => option(c.id, c.name)));
  $("#f-Color2").replaceChildren(option(0, "—"), ...colors.map((c) => option(c.id, c.name)));
  $("#f-State").replaceChildren(...states.map((s) => option(s.id, s.name)));
  buildBreedSelects(2);
}

function buildBreedSelects(type) {
  const breeds = state.catalog.breeds.filter((b) => b.type === Number(type));
  $("#f-Breed1").replaceChildren(...breeds.map((b) => option(b.id, b.name)));
  $("#f-Breed2").replaceChildren(option(0, "— not mixed —"), ...breeds.map((b) => option(b.id, b.name)));
}

function readRecord() {
  const rec = {};
  for (const el of document.querySelectorAll("#listing input, #listing select, #listing textarea")) {
    if (el.type === "radio") { if (el.checked) rec[el.name] = Number(el.value); continue; }
    if (RAW_NUMERIC.includes(el.name)) rec[el.name] = Number(el.value) || 0;
    else if (CODED.includes(el.name)) rec[el.name] = Number(el.value);
    else rec[el.name] = el.value;
  }
  return rec;
}

function setField(name, value) {
  for (const el of document.getElementsByName(name)) {
    if (el.type === "radio") el.checked = Number(el.value) === Number(value);
    else if (el.tagName === "SELECT") el.value = String(value ?? "");
    else el.value = value ?? "";
  }
}

function writeRecord(rec) {
  setField("Type", rec.Type);
  buildBreedSelects(rec.Type);
  for (const k of ["Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "MaturitySize",
    "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
    "PhotoAmt", "VideoAmt", "Description"]) {
    if (rec[k] === undefined) continue;
    setField(k, rec[k] === null ? "" : rec[k]);
  }
  updateWordCount();
}

let renderTimer = null;
const scheduleRender = () => {
  window.clearTimeout(renderTimer);
  renderTimer = window.setTimeout(render, 60);
};

function bindForm() {
  const form = $("#listing");
  form.addEventListener("input", scheduleRender);
  form.addEventListener("change", (e) => {
    if (e.target.name === "Type") {
      const breeds = state.catalog.breeds.filter((b) => b.type === Number(e.target.value));
      buildBreedSelects(e.target.value);
      setField("Breed1", breeds[0]?.id ?? "");
      setField("Breed2", 0);
    }
    scheduleRender();
  });
  $("#reset").addEventListener("click", () => {
    loadRecord(state.samples[0].record, state.samples[0]);
  });
  $("#apply-all").addEventListener("click", () => {
    const rec = readRecord();
    if (Number(rec.PhotoAmt) < 3) setField("PhotoAmt", 3);
    if (Number(rec.VideoAmt) < 1) setField("VideoAmt", 1);
    if (Number(rec.Fee) > 0) setField("Fee", 0);
    for (const k of ["Vaccinated", "Dewormed", "Sterilized"]) {
      if (Number(rec[k]) !== 1) setField(k, 1);
    }
    render();
  });
}

function updateWordCount() {
  const text = $("#f-Description").value.trim();
  const words = text ? text.split(/\s+/).length : 0;
  $("#wordcount").textContent = `${words} word${words === 1 ? "" : "s"}`;
}

/* ─────────────────────────── presets ─────────────────────────── */
function renderPresetButtons() {
  const wrap = $("#preset-buttons");
  wrap.replaceChildren();
  state.samples.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "preset" + (i === 0 ? " is-on" : "");
    b.innerHTML = `<b>${s.name}</b><span>${s.note}</span>`;
    b.addEventListener("click", () => {
      document.querySelectorAll(".preset").forEach((x) => x.classList.remove("is-on"));
      b.classList.add("is-on");
      loadRecord(s.record, s);
    });
    wrap.appendChild(b);
  });
}

function loadRecord(record, sample) {
  writeRecord(record);
  state.activeSample = sample || null;
  state.daysEdited = false;
  state.slug = (String(record.Name || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "") || "pet") + "-" + Math.random().toString(16).slice(2, 6);
  render();
}

/* ─────────────────────────── prediction ─────────────────────────── */
const CLASS_LABELS = ["same day", "≤ 1 week", "≤ 1 month", "≤ 3 months", "100+ days"];

function render() {
  if (!state.model) return;
  const record = readRecord();
  const row = featurize(record, state.model, state.catalog);
  const pred = predict(state.model, state.calibration, row);
  state.record = record;
  state.row = row;
  state.prediction = pred;
  state.idx = state.idx || Object.fromEntries(state.model.features.map((n, i) => [n, i]));
  updateWordCount();
  renderScore(pred, record);
  renderFixes(record, row, pred);
  renderFund(pred);
  renderPoster(record, pred);
  renderShareText(record, pred);
}

function renderScore(pred, record) {
  const score = speedScore(pred.p30);
  const band = dayBand(pred.probs);
  $("#score").textContent = score;

  const chip = $("#band");
  chip.textContent = pred.p30 >= 0.62 ? "likely fast" : pred.p30 >= 0.42 ? "typical" : "likely slow";
  chip.className = "chip" + (pred.p30 >= 0.62 ? "" : pred.p30 >= 0.42 ? " mid" : " slow");

  $("#p30").textContent = pct(pred.p30);
  $("#wait-median").textContent = fmtDays(band.p50);
  $("#wait-band").textContent = `${fmtDays(band.p25)} – ${fmtDays(band.p75)}`;
  $("#wait-mean").textContent = `${Math.round(pred.expectedDays)} days`;

  const dist = $("#dist");
  dist.replaceChildren();
  pred.probs.forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "dist-row" + (i <= 1 ? " top" : i >= 3 ? " slow" : "");
    row.innerHTML = `<span>${CLASS_LABELS[i]}</span>
      <span class="dist-track"><span class="dist-fill" style="width:${Math.max(p * 100, 1.2)}%"></span></span>
      <span class="pct">${pct(p)}</span>`;
    dist.appendChild(row);
  });

  $("#p7").textContent = pct(pred.probs[0] + pred.probs[1]);
  $("#p30b").textContent = pct(pred.p30);
  $("#p100").textContent = pct(pred.probs[4]);
  $("#mb-score").textContent = score;
  $("#mb-wait").textContent = fmtDays(band.p50);

  const s = state.activeSample;
  const bench = $("#benchmark");
  if (s && s.benchmark && s.benchmark.rate_30d != null) {
    bench.hidden = false;
    bench.innerHTML = `Dataset reference: of ${s.benchmark.n.toLocaleString()} training listings with ` +
      `${s.benchmark.condition}, <b>${(s.benchmark.rate_30d * 100).toFixed(0)}%</b> were adopted within ` +
      `30 days. That is what happened to similar listings; the score above is this one's estimate.`;
  } else {
    bench.hidden = true;
  }
}

/* ─────────────────────────── fix list ─────────────────────────── */
const codeFor = (col, value) => {
  const m = state.catalog.codes[col] || {};
  const c = m[String(value)];
  return Number.isFinite(c) ? c : 0;
};

const words = (text) => {
  const t = String(text ?? "").trim();
  return t ? t.split(/\s+/).length : 0;
};

const FIXES = [
  {
    id: "desc",
    title: "Describe the animal in 60+ words",
    detail: (rec) => `${words(rec.Description)} words now — listing text is the strongest thing a rescuer controls`,
    applies: (rec) => words(rec.Description) < 60,
    apply: (row, i) => {
      row[i.desc_words] = 60;
      row[i.desc_chars] = Math.max(row[i.desc_chars], 330);
      row[i.desc_short] = 0;
    },
    form: null,
  },
  {
    id: "photos",
    title: "Add photos — at least three",
    detail: (rec) => `${rec.PhotoAmt} photo${Number(rec.PhotoAmt) === 1 ? "" : "s"} now`,
    applies: (rec) => Number(rec.PhotoAmt) < 3,
    apply: (row, i) => {
      const n = Math.max(row[i.photo_amt], 3);
      row[i.photo_amt] = n;
      row[i.photo_log] = Math.log1p(n);
      row[i.no_photo] = 0;
      row[i.photo_many] = n >= 8 ? 1 : 0;
    },
    form: () => setField("PhotoAmt", Math.max(3, Number($("#f-PhotoAmt").value) || 0)),
  },
  {
    id: "fee",
    title: "Waive the adoption fee",
    detail: (rec) => `RM ${rec.Fee} asked now`,
    applies: (rec) => Number(rec.Fee) > 0,
    apply: (row, i) => { row[i.fee] = 0; row[i.is_free] = 1; row[i.fee_band] = 0; },
    form: () => setField("Fee", 0),
  },
  {
    id: "vaccinated",
    title: "Record the vaccination status",
    detail: () => "“not sure” is read as unknown — if it is done, say so",
    applies: (rec) => Number(rec.Vaccinated) === 3,
    apply: (row, i) => {
      if (row[i.vaccinated] === 3) row[i.unknown_health_fields] = Math.max(0, row[i.unknown_health_fields] - 1);
      row[i.vaccinated] = codeFor("vaccinated", 1);
    },
    form: () => setField("Vaccinated", 1),
  },
  {
    id: "dewormed",
    title: "Record the deworming status",
    detail: () => "same as vaccination: an unknown answer reads as no",
    applies: (rec) => Number(rec.Dewormed) === 3,
    apply: (row, i) => {
      if (row[i.dewormed] === 3) row[i.unknown_health_fields] = Math.max(0, row[i.unknown_health_fields] - 1);
      row[i.dewormed] = codeFor("dewormed", 1);
    },
    form: () => setField("Dewormed", 1),
  },
  {
    id: "sterilized",
    title: "Record whether the animal is sterilised",
    detail: () => "if it is done, say so; “not sure” stalls replies",
    applies: (rec) => Number(rec.Sterilized) === 3,
    apply: (row, i) => {
      if (row[i.sterilized] === 3) row[i.unknown_health_fields] = Math.max(0, row[i.unknown_health_fields] - 1);
      row[i.sterilized] = codeFor("sterilized", 1);
    },
    form: () => setField("Sterilized", 1),
  },
  {
    id: "video",
    title: "Add a short video",
    detail: () => "cheap to shoot, small effect here",
    applies: (rec) => Number(rec.VideoAmt) < 1,
    apply: (row, i) => { row[i.video_amt] = 1; row[i.has_video] = 1; },
    form: () => setField("VideoAmt", 1),
  },
  {
    id: "name",
    title: "Give the animal a name",
    detail: () => "a name reads as an individual, not a case",
    applies: (rec) => !String(rec.Name || "").trim(),
    apply: (row, i) => { row[i.name_present] = 1; row[i.name_len] = Math.max(row[i.name_len], 4); },
    form: () => $("#f-Name").focus(),
  },
];

function renderFixes(record, row, pred) {
  const idx = state.idx;
  let items = FIXES.map((f) => {
    if (!f.applies(record)) return null;
    const alt = row.slice();
    f.apply(alt, idx);
    const after = predict(state.model, state.calibration, alt);
    return {
      ...f,
      liftPp: (after.p30 - pred.p30) * 100,
      dayDelta: after.expectedDays - pred.expectedDays,
      detailText: f.detail(record),
    };
  }).filter(Boolean).sort((a, b) => b.liftPp - a.liftPp);

  const host = $("#fixes-list");
  host.replaceChildren();
  const gains = items.filter((i) => i.liftPp > 0.05);
  const flat = items.filter((i) => i.liftPp <= 0.05);
  if (!gains.length) {
    host.innerHTML = `<div class="allgood"><b>Nothing here moves the odds.</b> The model finds no
      field worth changing on this profile${flat.length ? ` (tested: ${flat.map((f) => f.id).join(", ")})` : ""}.
      That is a result too: keep the listing as it is and spend the effort on sharing.</div>`;
    return;
  }
  items = gains;
  items.forEach((item, i) => {
    const el = document.createElement("div");
    el.className = "fix" + (i === 0 ? " best" : "");
    const dayText = Math.abs(item.dayDelta) >= 1
      ? `≈ ${Math.abs(Math.round(item.dayDelta))} days ${item.dayDelta < 0 ? "sooner" : "later"}`
      : "under a day";
    el.innerHTML = `
      <div class="fix-main"><b>${item.title}</b><p>${item.detailText}</p></div>
      <div class="fix-lift">
        <b>+${item.liftPp.toFixed(1)} pp</b><span>${dayText}</span>
      </div>
      <button type="button" class="fix-apply">apply</button>`;
    el.querySelector(".fix-apply").addEventListener("click", () => {
      if (item.form) item.form();
      render();
    });
    host.appendChild(el);
  });
  if (flat.length) {
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = `Also tested, no gain on this profile: ${flat.map((f) => f.id).join(", ")}. ` +
      "The model re-ran for each one; it simply found nothing to gain, so the page does not ask for it.";
    host.appendChild(note);
  }
}

/* ─────────────────────────── fund ─────────────────────────── */
function bindFund() {
  $("#u-days").addEventListener("input", () => { state.daysEdited = true; updateFund(); });
  ["#u-daily", "#u-vet", "#u-other"].forEach((sel) => $(sel).addEventListener("input", updateFund));
  $("#use-model").addEventListener("click", () => {
    state.daysEdited = true;
    $("#u-days").value = String(Math.round(state.prediction?.expectedDays ?? 30));
    updateFund();
  });
  document.querySelectorAll(".chip-btn").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".chip-btn").forEach((x) => x.classList.remove("is-on"));
    b.classList.add("is-on");
    state.donorAmount = Number(b.dataset.amount);
  }));
  $("#donate").addEventListener("click", () => {
    state.fund.donations += state.donorAmount;
    updateFund();
  });
  $("#sponsor").addEventListener("change", updateFund);
}

function updateFund() {
  renderFund(state.prediction);
  renderPoster(state.record, state.prediction);
  renderShareText(state.record, state.prediction);
}

function renderFund(pred) {
  const f = state.fund;
  if (pred) {
    $("#mdays").textContent = Math.round(pred.expectedDays);
    if (!state.daysEdited) {
      f.days = Math.round(pred.expectedDays);
      $("#u-days").value = String(f.days);
    }
  }
  f.days = Math.max(0, Number($("#u-days").value) || 0);
  f.daily = Math.max(0, Number($("#u-daily").value) || 0);
  f.vet = Math.max(0, Number($("#u-vet").value) || 0);
  f.other = Math.max(0, Number($("#u-other").value) || 0);

  const boarding = f.days * f.daily;
  f.goal = f.vet + f.other + boarding;
  f.matched = $("#sponsor").checked ? Math.min(100, f.donations) : 0;

  $("#goal").textContent = Math.round(f.goal).toLocaleString("en-MY");
  $("#goal-sub").textContent = `RM ${f.vet + f.other} one-off care + ${f.days} days × RM ${f.daily} food & boarding`;
  $("#goal2").textContent = fmtRM(f.goal);

  const ladder = $("#ladder");
  ladder.replaceChildren();
  const slices = 3;
  const per = boarding / slices;
  const rungs = [["Day 0–2", f.vet + f.other, "vet visit, medication, transport"]];
  for (let i = 0; i < slices; i++) {
    const from = Math.round((f.days * i) / slices) + (i === 0 ? 3 : 1);
    const to = Math.round((f.days * (i + 1)) / slices);
    rungs.push([`Day ${from}–${to}`, per, i === 0 ? "food & boarding, first third" : "food & boarding"]);
  }
  rungs.forEach(([when, amount, what]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="rung"></span>
      <span>${when} · <span class="muted">${what}</span></span>
      <b>${fmtRM(amount)}</b>`;
    ladder.appendChild(li);
  });

  const raised = f.donations + f.matched;
  $("#bar").style.width = (f.goal > 0 ? Math.min(100, (raised / f.goal) * 100) : 0) + "%";
  $("#raised").textContent = fmtRM(f.donations);
  $("#matched-note").textContent = f.matched ? ` + ${fmtRM(f.matched)} matched` : "";
}

/* ─────────────────────────── poster ─────────────────────────── */
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function fitText(ctx, text, maxWidth, font, weight = "600") {
  let size = font;
  do {
    ctx.font = `${weight} ${size}px "Helvetica Neue", Helvetica, "Liberation Sans", Arial, sans-serif`;
    if (ctx.measureText(text).width <= maxWidth) return text;
    size -= 2;
  } while (size > 16);
  return text;
}

function renderPoster(record, pred) {
  const c = $("#poster");
  if (!c || !pred) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  const band = dayBand(pred.probs);
  const score = speedScore(pred.p30);
  const font = (size, weight = "400") =>
    `${weight} ${size}px "Helvetica Neue", Helvetica, "Liberation Sans", Arial, sans-serif`;

  const g = ctx.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, "#0a4038");
  g.addColorStop(0.55, "#0f5f57");
  g.addColorStop(1, "#134a45");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);

  // watermark paw
  ctx.save();
  ctx.globalAlpha = 0.06;
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.ellipse(W * 0.84, H * 0.13, 132, 112, -0.3, 0, Math.PI * 2);
  ctx.fill();
  for (let i = 0; i < 4; i++) {
    const a = -1.95 + i * 0.45;
    ctx.beginPath();
    ctx.ellipse(W * 0.84 + Math.cos(a) * 160, H * 0.13 + Math.sin(a) * 140, 32, 44, a, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  ctx.textAlign = "left";
  ctx.fillStyle = "#d9ece7";
  ctx.font = font(36, "600");
  ctx.fillText("FurFund", 72, 108);
  ctx.fillStyle = "rgba(217,236,231,.55)";
  ctx.font = font(22);
  ctx.fillText("adoption forecast · PetFinder.my AI Fur Good", 72, 146);

  // score dial
  const cx = 196, cy = 336, r = 100;
  ctx.lineWidth = 16;
  ctx.strokeStyle = "rgba(255,255,255,.16)";
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = "#7dd6a8";
  ctx.beginPath();
  ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * (score / 100));
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillStyle = "#ffffff";
  ctx.font = font(78, "700");
  ctx.fillText(String(score), cx, cy + 16);
  ctx.fillStyle = "rgba(255,255,255,.62)";
  ctx.font = font(19, "600");
  ctx.fillText("SPEED SCORE", cx, cy + 56);
  ctx.textAlign = "left";

  const typeText = Number(record.Type) === 2 ? "Cat" : "Dog";
  const ageText = `${record.Age} month${Number(record.Age) === 1 ? "" : "s"}`;
  const stateName = state.catalog.states.find((sn) => sn.id === Number(record.State))?.name ?? "Malaysia";
  const breedName = state.catalog.breeds.find((b) => b.id === Number(record.Breed1))?.name ?? "";
  const name = String(record.Name || "Looking for a home");

  ctx.fillStyle = "#ffffff";
  ctx.font = font(56, "700");
  ctx.fillText(fitText(ctx, name, 640, 56, "700"), 348, 300);
  ctx.fillStyle = "rgba(255,255,255,.76)";
  ctx.font = font(25);
  ctx.fillText(fitText(ctx, [ageText, breedName, typeText, stateName].filter(Boolean).join(" · "), 640, 25), 348, 344);

  ctx.strokeStyle = "rgba(255,255,255,.14)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(72, 452);
  ctx.lineTo(W - 72, 452);
  ctx.stroke();

  ctx.fillStyle = "rgba(255,255,255,.96)";
  ctx.font = font(42, "600");
  ctx.fillText(`Likely adopted in ${Math.round(band.p25)}–${Math.round(band.p75)} days`, 72, 540);
  ctx.fillStyle = "rgba(255,255,255,.6)";
  ctx.font = font(25);
  ctx.fillText(`median ${Math.round(band.p50)} days · budgeted for ${Math.round(pred.expectedDays)} days of care`,
    72, 588);

  const gy = 640, gh = 300;
  ctx.fillStyle = "rgba(255,255,255,.09)";
  roundRect(ctx, 72, gy, W - 144, gh, 30);
  ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,.6)";
  ctx.font = font(23, "600");
  ctx.fillText("TO FUND THE WAIT", 108, gy + 56);
  ctx.fillStyle = "#ffffff";
  ctx.font = font(84, "700");
  ctx.fillText(fmtRM(state.fund.goal), 108, gy + 166);
  ctx.fillStyle = "rgba(255,255,255,.74)";
  ctx.font = font(25);
  ctx.fillText("food, boarding and vet care until adoption", 108, gy + 220);
  ctx.fillStyle = "rgba(255,255,255,.54)";
  ctx.font = font(23);
  ctx.fillText(`${state.fund.days} days × RM ${state.fund.daily} + RM ${state.fund.vet + state.fund.other} one-off care`,
    108, gy + 258);

  // distribution strip
  const dx = 72, dy = 1010, dw = W - 144;
  let x = dx;
  const colors = ["#a9e6c6", "#7dd6a8", "#4fae82", "#c68a52", "#7d4f33"];
  pred.probs.forEach((pr, i) => {
    const w = Math.max(pr * dw, 2);
    ctx.fillStyle = colors[i];
    ctx.fillRect(x, dy, Math.max(w - 3, 1), 26);
    x += w;
  });
  const legend = [["same day", 0], ["week", 1], ["month", 2], ["3 months", 3], ["100+ days", 4]];
  ctx.font = font(21);
  let lx = dx;
  legend.forEach(([label, i]) => {
    ctx.fillStyle = colors[i];
    ctx.fillRect(lx, dy + 46, 14, 14);
    ctx.fillStyle = "rgba(255,255,255,.62)";
    ctx.fillText(label, lx + 22, dy + 59);
    lx += 22 + ctx.measureText(label).width + 34;
  });

  ctx.fillStyle = "rgba(255,255,255,.52)";
  ctx.font = font(21);
  ctx.fillText("Scored on this device · 4-hazard gradient boosting · no server", dx, 1180);
  ctx.fillStyle = "rgba(255,255,255,.85)";
  ctx.font = font(23, "600");
  ctx.fillText(`furfund.example/p/${state.slug}`, dx, 1226);
  ctx.fillStyle = "rgba(255,255,255,.38)";
  ctx.font = font(20);
  ctx.fillText("An estimate, not a promise. Prototype poster layout.", dx, 1290);
}

/* ─────────────────────────── share & engagement ─────────────────────────── */
function bindShare() {
  $("#download").addEventListener("click", () => {
    const c = $("#poster");
    c.toBlob((blob) => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `furfund-${state.slug}.png`;
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    }, "image/png");
  });
  $("#copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("#share-text").value);
      $("#copy-note").textContent = "copied";
    } catch {
      $("#share-text").select();
      $("#copy-note").textContent = "select and copy (clipboard blocked)";
    }
    window.setTimeout(() => { $("#copy-note").textContent = ""; }, 2500);
  });
  $("#sim-human").addEventListener("click", () => recordEngagement("human"));
  $("#sim-bot").addEventListener("click", () => recordEngagement("bot"));
}

function renderShareText(record, pred) {
  if (!pred) return;
  const band = dayBand(pred.probs);
  const name = record.Name || "This one";
  $("#share-text").value =
    `${name} is looking for a home. FurFund scores the listing ${speedScore(pred.p30)}/100 for adoption ` +
    `within 30 days, with a likely wait of ${Math.round(band.p25)}–${Math.round(band.p75)} days ` +
    `(median ${Math.round(band.p50)}).\n\n` +
    `${fmtRM(state.fund.goal)} funds food, boarding and vet care for that wait.\n` +
    `Poster and listing: furfund.example/p/${state.slug}\n\n#AdoptDontShop #FurFund`;
}

const session = {
  key: Math.random().toString(16).slice(2) + Date.now().toString(16),
  credits: 3,
  verified: 0,
  rejected: 0,
  events: [],
};

function fnv1a(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

const sign = (payload) => fnv1a(payload + "|" + session.key);

function evaluate(token, dwell, moves) {
  const [petId, nonce, sig] = String(token).split(".");
  const okToken = sig === sign(petId + "." + nonce) && petId === state.slug;
  if (!okToken) return [false, "token not signed by this session", false];
  if (dwell < 2.5) return [true, `dwell ${dwell.toFixed(1)}s < 2.5s`, false];
  if (moves < 1) return [true, "no pointer movement", false];
  if (session.credits <= 0) return [true, "session limit (3 credits)", false];
  return [true, "credited", true];
}

function recordEngagement(kind) {
  const batch = kind === "bot" ? 12 : 1;
  for (let i = 0; i < batch; i++) {
    const petId = state.slug;
    const nonce = kind === "bot" ? "farm" + i + "-" + Math.random().toString(16).slice(2, 6)
      : Math.random().toString(16).slice(2, 10);
    const sig = kind === "bot" ? fnv1a(nonce + "|attacker") : sign(petId + "." + nonce);
    const dwell = kind === "bot" ? 0.2 + Math.random() * 0.4 : 3 + Math.random() * 4;
    const moves = kind === "bot" ? 0 : 6 + Math.floor(Math.random() * 20);
    const [okToken, reason, credited] = evaluate(`${petId}.${nonce}.${sig}`, dwell, moves);
    if (credited) { session.verified++; session.credits--; } else session.rejected++;
    session.events.unshift({
      time: new Date().toLocaleTimeString("en-GB"), dwell: dwell.toFixed(1), moves, okToken, reason, credited,
    });
  }
  renderEngagement();
}

function renderEngagement() {
  $("#v-count").textContent = session.verified;
  $("#r-count").textContent = session.rejected;
  $("#s-credit").textContent = fmtRM(Math.min(100, session.verified));
  const list = $("#events");
  list.replaceChildren();
  session.events.slice(0, 8).forEach((e) => {
    const li = document.createElement("li");
    li.className = e.credited ? "ok" : "no";
    li.innerHTML = `<span>${e.time}</span>
      <span class="muted">dwell ${e.dwell}s · ${e.moves} moves · ${e.okToken ? "token ok" : "token bad"} — ${e.reason}</span>
      <span>${e.credited ? "✓ credited" : "✕ rejected"}</span>`;
    list.appendChild(li);
  });
}

window.addEventListener("error", (e) => { window.__furfundError = String(e.message); });

init();
