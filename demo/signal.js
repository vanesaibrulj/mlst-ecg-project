"use strict";
// The models have already run. No network or browser storage is required.
const $ = (id) => document.getElementById(id);
const { fs, records, classes, modelIds } = globalThis.ecgData || JSON.parse($("data").textContent);
const ids = Object.keys(records);
const models = {
  rf_specialist: "Random Forest · S specialist",
  rf_context: "Random Forest · updated",
  xgb_context: "XGBoost · updated",
  rf: "Random Forest · original",
  xgb: "XGBoost · original",
  svm: "SVM",
};
const labels = { N: "Normal", S: "Supraventricular", V: "Ventricular", F: "Fusion" };
const fullLabels = {
  N: "Normal and related beats",
  S: "Supraventricular ectopic beat",
  V: "Ventricular ectopic beat",
  F: "Fusion beat",
};
let colors, tints, plotColors;
const symbols = {
  system: "M3 4h18v13H3zM12 17v4M8 21h8",
  light:
    "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  dark: "M20.8 14.4A9 9 0 0 1 9.6 3.2 9 9 0 1 0 20.8 14.4Z",
  find: "M20.5 20.5 16 16M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M7 11h2l1.4-3 1.5 5 1-2h1.5",
  inspect: "M20 12h-3l-3 5-4-10-3 5H4M12 2a10 10 0 1 1 0 20 10 10 0 1 1 0-20",
  compare: "M4 5h16M4 12h16M4 19h16M9 3.5v3M15 10.5v3M8 17.5v3",
  matrix: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  pulse: "M1 12h5l3-8 4.2 16 3-11 1.7 3H23",
  wave: "M2 12h3l3-8 5 16 3-11 2 3h4",
  chart: "M4 19V9m6 10V4m6 15v-6m5 6H2",
  down: "m6 9 6 6 6-6",
  left: "m15 6-6 6 6 6",
  right: "m9 6 6 6-6 6",
  expand: "M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5",
  collapse: "M4 9h5V4m6 0v5h5M4 15h5v5m6 0v-5h5",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  help: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9.5 9a2.5 2.5 0 1 1 4.3 1.7c-1 1-1.8 1-1.8 2.6M12 16.7v.1",
  model: "m12 3 9 5v8l-9 5-9-5V8zM3 8l9 5 9-5m-9 5v8M8 5.5l9 5",
  stack: "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  back: "M5 5v14M19 5 8 12l11 7z",
  next: "M19 5v14M5 5l11 7-11 7z",
  play: "M6 4v16l14-8z",
  pause: "M6 5h3v14H6zm9 0h3v14h-3z",
  skip: "M4 12h15m-6-6 6 6-6 6",
  close: "M6 6l12 12M6 18 18 6",
  book: "M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14",
  ok: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0m-13 0 3 3 5-6",
  err: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 8v5m0 3v.1",
};
function icon(key) {
  const fill = ["play", "pause", "back", "next"].includes(key) ? "currentColor" : "none";
  return `<svg viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${symbols[key]}"/></svg>`;
}
document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
const fmt = (n) => n.toLocaleString("en-US");
const pct = (x) => (x === null ? "—" : (100 * x).toFixed(1) + "%");
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const badge = (c) => `<b class="${c}">${c}</b>`;
const tag = (c, word = labels[c]) => `<span class="tag">${badge(c)}<span>${word}</span></span>`;
function time(sample, exact = false) {
  const ms = Math.round((sample * 1000) / fs),
    two = (n) => String(n).padStart(2, "0");
  return (
    two(Math.floor(ms / 60000)) +
    ":" +
    two(Math.floor(ms / 1000) % 60) +
    (exact ? "." + String(ms % 1000).padStart(3, "0") : "")
  );
}
function signal(record) {
  const bytes = atob(record.signal),
    result = new Float64Array(record.samples);
  let i = 0,
    adc = 0;
  for (let j = 0; j < result.length; j++) {
    const v = bytes.charCodeAt(i++);
    if (v === 128) {
      adc = bytes.charCodeAt(i++) | (bytes.charCodeAt(i++) << 8);
      if (adc >= 32768) adc -= 65536;
    } else adc += v > 127 ? v - 256 : v;
    result[j] = (adc - record.baseline) / record.gain;
  }
  if (i !== bytes.length) throw Error("Incomplete signal.");
  return result;
}
function nearest(peaks, sample) {
  let a = 0,
    b = peaks.length - 1;
  while (a < b) {
    const m = (a + b) >> 1;
    if (peaks[m] < sample) a = m + 1;
    else b = m;
  }
  return a && sample - peaks[a - 1] < peaks[a] - sample ? a - 1 : a;
}
function score(recordIds, model) {
  const cm = classes.map(() => [0, 0, 0, 0]);
  let n = 0,
    correct = 0;
  for (const id of recordIds) {
    const { truth, pred } = records[id];
    const values = pred[model];
    for (let i = 0; i < truth.length; i++) {
      cm[classes.indexOf(truth[i])][classes.indexOf(values[i])]++;
      if (values[i] === truth[i]) correct++;
    }
    n += truth.length;
  }
  const ratio = (a, b) => (b ? a / b : null);
  const metrics = cm.map((row, i) => {
    const tp = row[i],
      count = row.reduce((a, b) => a + b, 0);
    const calls = cm.reduce((a, r) => a + r[i], 0);
    return {
      count,
      precision: ratio(tp, calls),
      recall: ratio(tp, count),
      specificity: ratio(n - count - calls + tp, n - count),
      f1: ratio(2 * tp, count + calls) ?? 0,
    };
  });
  return {
    cm,
    n,
    correct,
    accuracy: correct / n,
    metrics,
    macro: metrics.reduce((a, m) => a + m.f1, 0) / classes.length,
  };
}
// Summarise the selected model and evaluation set, including records with no S beats.
function showSupraventricularCounts({ cm, metrics }) {
  const i = classes.indexOf("S");
  const hits = cm[i][i];
  const missed = metrics[i].count - hits;
  const falseCalls = cm.reduce((sum, row) => sum + row[i], 0) - hits;
  $("sResults").innerHTML = `<strong>Supraventricular (S)</strong>
    <span><b>${fmt(hits)}</b> detected</span>
    <span><b>${fmt(missed)}</b> missed</span>
    <span><b>${fmt(falseCalls)}</b> false ${falseCalls === 1 ? "alarm" : "alarms"}</span>`;
}

// Show how much the largest source of S beats affects pooled recall.
function specialistComparison(set, base, name) {
  const before = set[base],
    now = set.rf_specialist;
  const s = classes.indexOf("S");
  const note = $("changes");
  note.hidden = false;
  note.innerHTML = `<strong>S specialist vs ${name}</strong> · S precision ${pct(before.metrics[s].precision)} → ${pct(now.metrics[s].precision)} · S recall ${pct(before.metrics[s].recall)} → ${pct(now.metrics[s].recall)} · Errors ${fmt(before.n - before.correct)} → ${fmt(now.n - now.correct)}`;
  if (set !== totalScores) return;
  const [id, count] = ids
    .map((id) => [id, records[id].truth.split("S").length - 1])
    .sort((a, b) => b[1] - a[1])[0];
  const remaining = now.metrics[s].count - count;
  if (!remaining) return;
  const except = (key) =>
    ((100 * (set[key].cm[s][s] - score([id], key).cm[s][s])) / remaining).toFixed(2) + "%";
  const detail = document.createElement("span");
  detail.textContent = `Record ${id} contains ${fmt(count)} of ${fmt(now.metrics[s].count)} S beats. Without it, S recall changes from ${except(base)} to ${except("rf_specialist")}.`;
  note.append(document.createElement("br"), detail);
}

const allScores = (set) => Object.fromEntries(Object.keys(models).map((m) => [m, score(set, m)]));
const totalScores = allScores(ids);
const without232 = ids.filter((id) => id !== "232");
let reducedScores;

function scopeRecords() {
  if ($("scope").value === "one") return [rid];
  return $("scope").value === "without232" ? without232 : ids;
}

function scopeMetrics() {
  if ($("scope").value === "one") return recordScores;
  if ($("scope").value === "without232") return (reducedScores ??= allScores(without232));
  return totalScores;
}

function scopeTitle() {
  if ($("scope").value === "one") return "Record " + rid;
  return $("scope").value === "without232" ? "Without 232" : "All 21 records";
}

function scopeFile() {
  return $("scope").value === "without232" ? "DS2_without_202_232" : "DS2_without_202";
}

let rid = "200",
  model = "rf_context",
  start = 0,
  windowSize = 10 * fs,
  selected = 0,
  mode = "pred";
let rec,
  samples,
  recordScores,
  live = false,
  frame = 0,
  lastTime = 0,
  remainder = 0,
  perf = false;
let plot = {},
  hover = -1;
const mismatch = (idx, m = model) => rec.truth[idx] !== rec.pred[m][idx];
const lastStart = () => rec.samples - windowSize;

// All chart geometry is in CSS pixels, with a high resolution backing store.
function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight;
  const dpr = Math.min(devicePixelRatio || 1, 3);
  if (!w || !h) return null;
  const width = Math.round(w * dpr),
    height = Math.round(h * dpr);
  if (el.width !== width || el.height !== height) {
    el.width = width;
    el.height = height;
  }
  const c = el.getContext("2d");
  c.setTransform(width / w, 0, 0, height / h, 0, 0);
  c.clearRect(0, 0, w, h);
  c.lineCap = "round";
  c.lineJoin = "round";
  return { c, w, h };
}
function line(c, x, y, x2, y2, color, width = 1) {
  c.strokeStyle = color;
  c.lineWidth = width;
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(x2, y2);
  c.stroke();
}
function dot(c, x, y, r, fill) {
  c.fillStyle = fill;
  c.beginPath();
  c.arc(x, y, r, 0, 2 * Math.PI);
  c.fill();
}
function text(c, value, x, y, color, size = 11, weight = 500, align = "center") {
  c.font = `${weight} ${size}px -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif`;
  c.textBaseline = "middle";
  c.textAlign = align;
  c.fillStyle = color;
  c.fillText(value, x, y);
}
function extent(from, to) {
  let lo = Infinity,
    hi = -Infinity;
  for (let i = from; i < to; i++) {
    lo = Math.min(lo, samples[i]);
    hi = Math.max(hi, samples[i]);
  }
  return [lo, hi];
}
function trace(c, a, b, x, y, color, weight) {
  c.beginPath();
  c.strokeStyle = color;
  c.lineWidth = weight;
  for (let i = a; i < b; i++) c.lineTo(x(i), y(samples[i]));
  c.stroke();
}
function marker(c, x, y, cls, active, small) {
  const r = small ? 8.5 : 10.5;
  c.fillStyle = active ? colors[cls] : tints[cls];
  c.beginPath();
  if (c.roundRect) c.roundRect(x - r, y - r, 2 * r, 2 * r, 6);
  else c.rect(x - r, y - r, 2 * r, 2 * r);
  c.fill();
  text(c, cls, x, y + 0.4, active ? plotColors.surface : colors[cls], small ? 10 : 12, 700);
}
function drawWave() {
  const box = canvas("wave");
  if (!box) return;
  const { c, w, h } = box,
    small = w < 630;
  const x0 = small ? 33 : 46,
    x1 = w - (small ? 14 : 20),
    y0 = mode === "both" ? 54 : 34,
    y1 = h - 26;
  const end = start + windowSize;
  const [min, max] = extent(start, end);
  const low = Math.floor(Math.min(-0.5, min - 0.1) * 2) / 2,
    high = Math.ceil(Math.max(0.5, max + 0.1) * 2) / 2;
  const x = (s) => x0 + ((x1 - x0) * (s - start)) / windowSize,
    y = (v) => y1 - ((v - low) * (y1 - y0)) / (high - low);
  plot = { x0, x1, y0, y1 };
  c.fillStyle = plotColors.surface;
  c.fillRect(x0, y0, x1 - x0, y1 - y0);
  const step = windowSize === 20 * fs ? fs / 10 : fs / 20;
  const timeTick = [0.5, 1, 2, 5, 10].find((t) => ((x1 - x0) * t * fs) / windowSize > 58) || 10;
  for (let t = Math.ceil(start / step) * step; t <= end; t += step) {
    const major = t % (fs / 2) === 0;
    if (major || ((x1 - x0) * step) / windowSize > 3)
      line(c, x(t), y0, x(t), y1, major ? plotColors.major : plotColors.minor, major ? 1 : 0.75);
    if (t % (timeTick * fs) === 0) {
      const tick = time(t) + (timeTick < 1 ? (t % fs ? ".5" : ".0") : "");
      text(c, tick, clamp(x(t), 23, w - 21), y1 + 16, plotColors.muted, small ? 10 : 11);
    }
  }
  const yStride = high - low > 5 ? 10 : 5;
  for (let v = low * 10; v <= high * 10; v++) {
    const pos = y(v / 10),
      large = v % yStride === 0;
    line(
      c,
      x0,
      pos,
      x1,
      pos,
      v === 0 ? plotColors.zero : large ? plotColors.major : plotColors.minor,
      large ? 1 : 0.75,
    );
    if (large)
      text(c, (v / 10).toFixed(1), x0 - 7, pos, plotColors.muted, small ? 9 : 11, 450, "right");
  }
  text(c, "mV", x0 - 6, y0 - 16, plotColors.muted, 10, 550, "right");
  const visible = [];
  for (let i = nearest(rec.peaks, start); i < rec.peaks.length && rec.peaks[i] < end; i++) {
    if (rec.peaks[i] >= start) visible.push(i);
  }
  const count = visible.filter((i) => mismatch(i)).length;
  const info = `${visible.length} beats · ${count} ${count === 1 ? "error" : "errors"}`;
  if ($("windowInfo").textContent !== info) $("windowInfo").textContent = info;
  const label = (i) => (mode === "true" ? rec.truth[i] : rec.pred[model][i]);
  c.save();
  c.beginPath();
  c.rect(x0, y0, x1 - x0, y1 - y0);
  c.clip();
  for (const idx of visible) {
    const pos = rec.peaks[idx],
      px = x(pos),
      cls = label(idx);
    if (idx === selected) {
      c.globalAlpha = 0.72;
      c.fillStyle = tints[cls];
      c.fillRect(x(pos - 90), y0, x(pos + 144) - x(pos - 90), y1 - y0);
      c.globalAlpha = 1;
      c.setLineDash([4, 4]);
      line(c, px, y0, px, y1, colors[cls], 1.2);
      c.setLineDash([]);
    } else if (mismatch(idx)) {
      c.fillStyle = plotColors.errorBand;
      c.fillRect(x(pos - 40), y0, x(pos + 40) - x(pos - 40), y1 - y0);
    }
  }
  trace(c, start, end, x, y, plotColors.trace, small ? 1.35 : 1.85);
  c.restore();
  const dense = (x1 - x0) / Math.max(1, visible.length) < (small ? 18 : 23);
  for (const idx of visible) {
    const px = x(rec.peaks[idx]),
      active = idx === selected || idx === hover,
      cls = label(idx),
      py = y(samples[rec.peaks[idx]]);
    const gap =
      (Math.min(
        (rec.peaks[idx + 1] ?? Infinity) - rec.peaks[idx],
        rec.peaks[idx] - (rec.peaks[idx - 1] ?? -Infinity),
      ) *
        (x1 - x0)) /
      windowSize;
    const compact = !active && (dense || gap < (small ? 18 : 23));
    dot(c, px, py, active ? 5.8 : 3.9, plotColors.surface);
    dot(c, px, py, active ? 4.2 : 2.65, colors[cls]);
    if (compact) {
      dot(c, px, 15, 3.4, colors[cls]);
      if (mode === "both") dot(c, px, 37, 3.4, colors[rec.truth[idx]]);
    } else {
      marker(c, px, 15, cls, active, small);
      if (mode === "both") marker(c, px, 38, rec.truth[idx], active, small);
    }
    if (mismatch(idx)) {
      const dx = compact ? 0 : px > w - 15 ? -9 : small ? 8 : 10;
      dot(c, px + dx, 6, 4.4, plotColors.surface);
      dot(c, px + dx, 6, 3.1, plotColors.errorPoint);
    }
  }
}
function drawSingle() {
  const box = canvas("single");
  if (!box) return;
  const { c, w, h } = box,
    peak = rec.peaks[selected],
    a = peak - 90,
    b = peak + 144;
  const [min, max] = extent(a, b),
    x = (i) => (w * (i - a)) / 233,
    y = (v) => h - 19 - ((v - min) * (h - 29)) / Math.max(0.1, max - min);
  for (let i = 0; i < w; i += 14) line(c, i, 0, i, h, plotColors.minor);
  for (let i = 0; i < h; i += 14) line(c, 0, i, w, i, plotColors.minor);
  c.setLineDash([3, 3]);
  line(c, x(peak), 0, x(peak), h, plotColors.axis);
  c.setLineDash([]);
  const color = colors[rec.pred[model][selected]];
  trace(c, a, b, x, y, color, 1.8);
  dot(c, x(peak), y(samples[peak]), 3.2, color);
}
function drawOverview() {
  const box = canvas("strip");
  if (!box) return;
  const { c, w, h } = box,
    stride = samples.length / w;
  for (let col = 0; col < w; col++) {
    const [min, max] = extent(Math.floor(col * stride), Math.floor((col + 1) * stride));
    const y = (v) => clamp(h / 2 - v * h * 0.165, 2, h - 2);
    line(c, col + 0.5, y(min), col + 0.5, y(max), plotColors.overview, 0.9);
  }
}
function showTime() {
  $("seek").max = lastStart();
  $("seek").value = start;
  $("current").textContent = time(start);
  $("total").textContent = time(rec.samples);
  $("seek").setAttribute("aria-valuetext", time(start));
  const strip = $("strip").clientWidth;
  const thumb = Math.max(8, (strip * windowSize) / rec.samples);
  $("cursor").style.width = thumb + "px";
  $("cursor").style.left = ((strip - thumb) * start) / lastStart() + "px";
  $("prevWindow").disabled = start === 0;
  $("nextWindow").disabled = start === lastStart();
}

// Shared navigation in both offline viewers. The form uses one-based beat numbers.
function setupFinder() {
  const dialog = $("finder"),
    input = $("jumpInput");
  function openFinder() {
    stop();
    hideHover();
    input.max = rec.peaks.length;
    input.value = selected + 1;
    $("jumpLabel").textContent = `Record ${rid} · Beat number (1–${fmt(rec.peaks.length)})`;
    dialog.showModal();
    input.focus();
    input.select();
  }
  function reveal() {
    window.scrollTo(0, 0);
    $("wave").focus({ preventScroll: true });
  }
  $("findBtn").onclick = $("jumpBtn").onclick = openFinder;
  $("dismissFinder").onclick = () => dialog.close();
  $("jumpForm").onsubmit = (e) => {
    e.preventDefault();
    const idx = input.valueAsNumber - 1;
    if (!Number.isInteger(idx) || idx < 0 || idx >= rec.peaks.length) return;
    dialog.close();
    if (perf) setPage(false);
    focusBeat(idx, true);
    reveal();
  };
  for (const btn of dialog.querySelectorAll("[data-example]")) {
    btn.onclick = () => {
      dialog.close();
      model = btn.dataset.target;
      $("model").value = model;
      $("modelLabel").textContent = models[model];
      perf = false;
      loadRecord("200", Number(btn.dataset.example) - 1);
      reveal();
    };
  }
}
function showResult(note) {
  const error = mismatch(selected);
  note.dataset.error = error;
  const title = document.createElement("strong");
  title.textContent = error ? "Mismatch with reference" : "Matches reference";
  note.prepend(title);
}
function updateRecordMeta() {
  const parts =
    perf && $("scope").value !== "one"
      ? ["MIT-BIH · DS2 without 202", `${scopeRecords().length} records`, `${fmt(scopeMetrics()[model].n)} beats`]
      : ["MIT-BIH Arrhythmia Database", `${fs} Hz`, `${fmt(rec.peaks.length)} beats`];
  $("recordMeta").innerHTML = parts.map((s) => `<span>${s}</span>`).join("");
}
// Cache computed colors once per theme change, outside the animation loop.
function setupTheme() {
  const root = document.documentElement;
  const media = matchMedia("(prefers-color-scheme: dark)");
  const select = $("theme");
  select.value = root.dataset.mode;
  function apply() {
    const mode = select.value;
    root.dataset.mode = mode;
    root.dataset.theme = mode === "system" ? (media.matches ? "dark" : "light") : mode;
    $("themeIcon").innerHTML = icon(mode);
    $("themeLabel").textContent = select.selectedOptions[0].text;
    const css = getComputedStyle(root);
    const read = (key) => css.getPropertyValue("--" + key).trim();
    document.querySelector('meta[name="theme-color"]').content = read("page");
    colors = Object.fromEntries(classes.map((k) => [k, read(k.toLowerCase())]));
    tints = Object.fromEntries(classes.map((k) => [k, read(k.toLowerCase() + "-bg")]));
    plotColors = Object.fromEntries(
      [
        "surface",
        "major",
        "minor",
        "muted",
        "zero",
        "trace",
        "errorBand",
        "errorPoint",
        "axis",
        "overview",
      ].map((k) => [k, read(k)]),
    );
    if (rec) {
      hideHover();
      drawAll();
    }
  }
  select.onchange = () => {
    try {
      localStorage.setItem("mlst-ecg-theme", select.value);
    } catch {}
    apply();
  };
  media.addEventListener("change", () => {
    if (select.value === "system") apply();
  });
  apply();
}
function selectModelRow(e) {
  const btn =
    e.target.closest("button[data-model]") ||
    e.target.closest("tr")?.querySelector("button[data-model]:not(.pickPrediction)");
  if (!btn) return;
  const container = btn.closest(".tableWrap");
  const keyboard = e.detail === 0;
  const key = btn.dataset.model;
  chooseModel(key);
  if (keyboard) container.querySelector(`[data-model="${key}"]`)?.focus({ preventScroll: true });
}

// Keep table labels visible and indicate when more metrics are off screen.
function setupTableHints() {
  for (const id of ["modelTable", "classTable"]) {
    const wrap = $(id);
    const hint = document.createElement("p");
    hint.className = "scrollHint";
    hint.textContent = "Scroll sideways for more metrics ↔";
    hint.hidden = true;
    wrap.before(hint);
    const update = () => {
      const overflow = wrap.scrollWidth > wrap.clientWidth + 1;
      hint.hidden = !overflow;
      wrap.tabIndex = overflow ? 0 : -1;
    };
    new ResizeObserver(update).observe(wrap);
    new MutationObserver(update).observe(wrap, { childList: true });
  }
}
function setupPresentation() {
  const panel = $("tour");
  const names = {...models, rf_keep:"RF · two-stage", svm_keep:"SVM · two-stage"};
  let ownsScreen = false;
  const cases = [
    ["200", 52, "svm", "svm_keep", "A ventricular beat the SVM missed",
      "The original SVM chose N. The second stage used recording context and correctly chose V."],
    ["200", 444, "rf_keep", "rf_specialist", "The specialist removes a false alarm",
      "The two-stage forest called this normal beat S. The specialist rejected that call."],
    ["200", 295, "rf_keep", "rf_specialist", "The same rule misses a real S beat",
      "Here the first S call was correct. Rejecting it cost one true detection."],
    ["232", 37, "rf_keep", "rf_specialist", "One record changes the picture",
      "The specialist detected 1,378 of 1,381 S beats in record 232. This example was one of them."],
  ];
  let step = 0, timer, previousFocus;
  function strip(id, beat) {
    const record = records[id], p = record.peaks[beat - 1], wave = signal(record);
    const points = [];
    for (let i = -900; i <= 900; i++) {
      points.push(((i + 900) * 2/3).toFixed(2) + "," + (128 - 46 * wave[p+i]).toFixed(2));
    }
    return `<svg viewBox="0 0 1200 256" role="img" aria-label="Five seconds of ECG, selected beat at centre">
      <path d="M600 0V256" stroke="#ffc975" stroke-dasharray="6 5" stroke-width="2"/>
      <polyline points="${points.join(" ")}" fill="none" stroke="#b3ddff" stroke-width="2.4" stroke-linejoin="round"/>
      <circle cx="600" cy="${128-46*wave[p]}" r="6" fill="#ffc975"/>
    </svg>`;
  }
  function scene(i) {
    step = i;
    $("tourBack").disabled = !step;
    $("tourNext").textContent = step === 5 ? "Replay" : "Next →";
    $("tourCount").textContent = "0" + (i+1) + " / 06";
    $("tourProgress").value = i+1;
    let title, note, meta, graphic;
    if (step < cases.length) {
      const [id, beat, a, b, heading, explanation] = cases[step];
      const r = records[id], k = beat - 1;
      title = heading;
      note = explanation;
      meta = `RECORD ${id}　 /　 BEAT ${beat}　 /　 ${time(r.peaks[k],true)}　 /　 MLII　 360 Hz`;
      const label = (name, value) => `<div>${name} <strong style="color:${value===r.truth[k]?"#9ddfff":"#ffacc8"}">${value}</strong></div>`;
      graphic = strip(id, beat) + '<div class="tourLabels">' +
        label("Reference",r.truth[k]) + label(names[a].replace("Random Forest","RF"),r.pred[a][k]) +
        label(names[b].replace("Random Forest","RF"),r.pred[b][k]) + '</div>';
    } else {
      const all = step === 4;
      const set = Object.fromEntries(["rf_keep","rf_specialist"].map(key => [key,score(all ? ids : without232,key)]));
      const s = classes.indexOf("S");
      meta = all ? "21 RECORDS　 /　 47,527 BEATS" : "20 RECORDS　 /　 45,749 BEATS";
      title = all ? "S recall rises across the full test set" : "Without record 232, the gain reverses";
      note = all ? "One patient contributes 1,381 of 1,781 S beats. What happens when we leave this recording out?" :
        "The specialist finds 14 fewer S beats in the other 20 recordings. We need new patients to confirm the result.";
      graphic = ["rf_keep","rf_specialist"].map(key => {
        const m = set[key], rate = m.metrics[s].recall*100;
        return `<div class="tourRow">${names[key]} <b>${rate.toFixed(2)}%</b>
          <div><div style="width:${rate}%"></div></div>
          ${fmt(m.cm[s][s])} of ${fmt(m.metrics[s].count)} S beats detected</div>`;
      }).join("");
    }
    $("tourBody").innerHTML = `<small>${meta}</small><h2 id="tourTitle">${title}</h2>${graphic}<p>${note}</p>`;
    panel.scrollTop = 0;
  }
  function pause() {
    clearInterval(timer);
    timer = null;
    $("tourAuto").textContent = "Auto play";
  }
  function move(delta) {
    pause();
    scene(Math.max(0, (step + delta) % 6));
  }
  $("tourStart").onclick = () => {
    stop();
    previousFocus = document.activeElement;
    panel.showModal();
    scene(0);
    $("tourNext").focus({preventScroll:true});
    ownsScreen = !document.fullscreenElement;
    if (ownsScreen) document.documentElement.requestFullscreen?.().catch(() => {});
  };
  $("tourBack").onclick = () => move(-1);
  $("tourNext").onclick = () => move(1);
  $("tourAuto").onclick = () => {
    if (timer) return pause();
    if (step === 5) scene(0);
    $("tourAuto").textContent = "Pause";
    timer = setInterval(() => {
      scene(step+1);
      if (step === 5) pause();
    }, 8500);
  };
  $("tourExit").onclick = () => panel.close();
  panel.onclose = () => {
    pause();
    if (ownsScreen && document.fullscreenElement === document.documentElement) document.exitFullscreen().catch(() => {});
    previousFocus?.focus();
  };
  panel.onkeydown = e => {
    e.stopPropagation();
    if (["ArrowRight","ArrowLeft"].includes(e.key)) {
      e.preventDefault();
      move(e.key === "ArrowRight" ? 1 : -1);
    }
  };
}
