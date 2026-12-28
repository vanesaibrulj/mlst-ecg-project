// The drawing and scoring functions come from the existing offline demo.
Object.assign(models, {
  svm: "SVM · original",
  rf_context: "Random Forest · context",
  xgb_context: "XGBoost · context",
  rf_keep: "Random Forest · two-stage",
  xgb_keep: "XGBoost · two-stage",
  svm_keep: "SVM · two-stage",
});
const modelOrder = [
  "svm",
  "svm_keep",
  "rf",
  "rf_context",
  "rf_keep",
  "rf_specialist",
  "xgb",
  "xgb_context",
  "xgb_keep",
];
for (const key of modelOrder) {
  if (!totalScores[key]) totalScores[key] = score(ids, key);
}
model = "rf_specialist";

function modelButton(key) {
  const [name, version] = models[key].split(" · ");
  const badge = version ? `<span class="version">${version}</span>` : "";
  return `<button aria-label="${models[key]}" data-model="${key}" class="${key === model ? "chosen" : ""}" aria-pressed="${key === model}"><i class="modelDot"></i>${name}${badge}</button>`;
}
function drawDetails() {
  const ref = rec.truth[selected],
    pred = rec.pred[model][selected],
    rr = rec.rr[selected];
  $("beatNumber").textContent = "Beat " + fmt(selected + 1);
  $("previous").disabled = selected === 0;
  $("next").disabled = selected === rec.peaks.length - 1;
  $("stamp").textContent = time(rec.peaks[selected], true);
  $("pair").innerHTML =
    `<div><small>Prediction</small>${tag(pred)}</div><div><small>Reference</small>${tag(ref)}</div>`;
  $("before").textContent = fmt(rr[0]) + " ms";
  $("after").textContent = fmt(rr[1]) + " ms";
  $("single").setAttribute(
    "aria-label",
    `Beat ${selected + 1} at ${time(rec.peaks[selected], true)}, predicted ${pred}, reference ${ref}`,
  );
  $("compareHint").textContent = `Reference · ${ref}`;
  function predictionCell(key) {
    if (!models[key])
      return '<td class="muted" title="The context update covered only tree models">—</td>';
    const label = rec.pred[key][selected],
      err = label !== ref;
    const title = `${models[key]} · ${label} · ${err ? "Mismatch" : "Match"}`;
    return `<td><button class="pickPrediction" data-model="${key}" aria-pressed="${key === model}" aria-label="${title}" title="${title}">${badge(label)}<span class="${err ? "miss" : "match"}">${icon(err ? "err" : "ok")}</span></button></td>`;
  }
  $("compareBody").innerHTML =
    ["svm", "rf", "xgb"]
      .map(
        (key) =>
          `<tr><th scope="row">${models[key].split(" · ")[0]}</th>${predictionCell(key)}${predictionCell(key + "_context")}${predictionCell(key + "_keep")}</tr>`,
      )
      .join("") +
    `<tr><th scope="row" colspan="3">Random Forest · S specialist</th>${predictionCell("rf_specialist")}</tr>`;
  const family = model.split("_")[0],
    orig = rec.pred[family][selected],
    after = rec.pred[family + "_keep"][selected];
  const name = models[family].split(" · ")[0];
  const comparison =
    orig === after
      ? `Original and two-stage ${name} both predict ${orig}.`
      : `Two-stage ${name} changed the original prediction from ${orig} to ${after}.`;
  const extra =
    family === "svm" ? "" : ` Context predicts ${rec.pred[family + "_context"][selected]}.`;
  $("comparisonNote").textContent =
    model === "rf_specialist"
      ? `S specialist predicts ${pred}. Two-stage Random Forest predicts ${after}. The reference is ${ref}.`
      : comparison + extra + ` The reference is ${ref}.`;
  showResult($("comparisonNote"));
  $("nextError").disabled = recordScores[model].correct === rec.truth.length;
  drawSingle();
}
function compareVersions(set) {
  const family = model.split("_")[0];
  if (model === "rf_specialist")
    return specialistComparison(set, "rf_keep", "two-stage Random Forest");
  // Context is the earlier tree update. Show that comparison when its row is selected.
  const key = model.endsWith("_context") ? model : family + "_keep";
  let fixed = 0,
    introduced = 0;
  for (const id of $("scope").value === "all" ? ids : [rid]) {
    const { truth, pred } = records[id];
    for (let i = 0; i < truth.length; i++) {
      const before = pred[family][i] === truth[i],
        now = pred[key][i] === truth[i];
      if (!before && now) fixed++;
      if (before && !now) introduced++;
    }
  }
  const a = set[family],
    b = set[key];
  const [name, version] = models[key].split(" · ");
  const title = version[0].toUpperCase() + version.slice(1) + " " + name;
  const n = a.metrics[1].count,
    hits = b.cm[1][1];
  const falseCalls = b.cm.reduce((sum, row) => sum + row[1], 0) - hits;
  const t = n ? `found ${fmt(hits)} of ${fmt(n)} S beats` : "had no reference S beats";
  const details = key.endsWith("_keep")
    ? `Both versions ${t} and made ${fmt(falseCalls)} false S ${falseCalls === 1 ? "call" : "calls"}.`
    : `The context model ${t} and made ${fmt(falseCalls)} false S ${falseCalls === 1 ? "call" : "calls"}.`;
  const loss = classes.flatMap((c, i) => {
    const from = a.metrics[i].recall,
      to = b.metrics[i].recall;
    return from !== null && to < from && pct(from) !== pct(to)
      ? [`${c} recall fell from ${pct(from)} to ${pct(to)}.`]
      : [];
  });
  const note = $("changes");
  note.hidden = false;
  note.innerHTML = `<strong>${title}</strong> corrected ${fmt(fixed)} original ${fixed === 1 ? "error" : "errors"} and introduced ${fmt(introduced)} new ${introduced === 1 ? "one" : "ones"}. ${details} ${loss.join(" ")}`;
}
function renderStats() {
  const aggregated = $("scope").value === "all";
  const set = aggregated ? totalScores : recordScores,
    s = set[model];
  $("scopeLabel").textContent = aggregated ? "All 21 records" : "Record " + rid;
  $("evalHint").textContent =
    `${fmt(s.n)} beats · ${aggregated ? "All 21 records" : "Record " + rid}`;
  compareVersions(set);
  showSupraventricularCounts(s);
  $("summary").innerHTML = [
    ["Accuracy", pct(s.accuracy)],
    ["Macro F1", s.macro.toFixed(3)],
    ["S recall", pct(s.metrics[1].recall)],
    ["S precision", pct(s.metrics[1].precision)],
  ]
    .map(
      ([label, n]) =>
        `<div class="${label === "Errors" ? "errors" : ""}">${label}<b>${n}</b></div>`,
    )
    .join("");
  $("matrix").innerHTML =
    "<span></span>" +
    classes.map((c) => `<span>${badge(c)}</span>`).join("") +
    s.cm
      .map(
        (row, i) =>
          `<span>${badge(classes[i])}</span>` +
          row
            .map((num, j) => {
              const frac = s.metrics[i].count ? num / s.metrics[i].count : 0;
              const val = $("percent").checked ? (s.metrics[i].count ? pct(frac) : "—") : fmt(num);
              const bg = i === j ? "var(--correct-rgb)" : "var(--error-rgb)";
              const desc = `${classes[i]} predicted as ${classes[j]} · ${fmt(num)} ${num === 1 ? "beat" : "beats"}`;
              return `<button data-pair="${classes[i]}${classes[j]}" title="${desc}" aria-label="${desc}"
        ${num ? "" : "disabled"} style="color:${frac >= 0.5 ? "var(--strong-cell)" : "var(--ink)"};background:rgba(${bg},${num ? (frac >= 0.5 ? 0.55 + frac * 0.45 : 0.08 + frac * 0.55) : 0.025})">${val}</button>`;
            })
            .join(""),
      )
      .join("");
  const table = (
    cols,
    rows,
  ) => `<table><thead><tr>${cols.map((v) => `<th>${v}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((cells) => `<tr>${cells.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  $("classTable").innerHTML = table(
    ["Class", "Beats", "Precision", "Recall", "Specificity", "F1"],
    s.metrics.map((v, i) => [
      badge(classes[i]),
      fmt(v.count),
      pct(v.precision),
      pct(v.recall),
      pct(v.specificity),
      v.f1.toFixed(3),
    ]),
  );
  $("modelTable").innerHTML = table(
    ["Model", "Accuracy", "Macro F1", "S recall", "S precision", "V recall", "F recall", "Errors"],
    modelOrder.map((k) => {
      const row = set[k];
      return [
        modelButton(k),
        pct(row.accuracy),
        row.macro.toFixed(3),
        pct(row.metrics[1].recall),
        pct(row.metrics[1].precision),
        pct(row.metrics[2].recall),
        pct(row.metrics[3].recall),
        fmt(row.n - row.correct),
      ];
    }),
  );
}
function drawAll() {
  if (perf) renderStats();
  else {
    drawWave();
    drawOverview();
    showTime();
    drawDetails();
  }
}
function setPage(showStats) {
  stop();
  perf = showStats;
  $("viewer").hidden = perf;
  $("stats").hidden = !perf;
  $("scopeWrap").hidden = !perf;
  for (const id of ["viewerTab", "statsTab"]) {
    const active = (id === "statsTab") === perf;
    $(id).classList.toggle("active", active);
    $(id).setAttribute("aria-pressed", active);
  }
  $("recTitle").textContent =
    perf && $("scope").value === "all" ? "All test records" : "Record " + rid;
  $("record").disabled = perf && $("scope").value === "all";
  document.querySelector(".recordSelect i").hidden = $("record").disabled;
  $("record").hidden = $("record").disabled;
  updateRecordMeta();
  drawAll();
}
function hideHover() {
  hover = -1;
  $("hoverInfo").hidden = true;
}
function windowFor(idx) {
  return clamp(Math.round(rec.peaks[idx] - windowSize / 2), 0, lastStart());
}
function loadRecord(id, idx = 0) {
  stop();
  hideHover();
  rid = id;
  $("record").value = id;
  rec = records[rid];
  samples = signal(rec);
  recordScores = allScores([rid]);
  selected = idx;
  start = windowFor(idx);
  setPage(perf);
}
function chooseModel(key) {
  stop();
  hideHover();
  model = key;
  $("model").value = key;
  $("modelLabel").textContent = models[key];
  drawAll();
}
function focusBeat(idx, center = false) {
  stop();
  hideHover();
  selected = clamp(idx, 0, rec.peaks.length - 1);
  const peak = rec.peaks[selected];
  if (center || peak < start || peak >= start + windowSize) start = windowFor(selected);
  drawDetails();
  showTime();
  drawWave();
}
function seek(s) {
  hideHover();
  start = clamp(Math.round(s), 0, lastStart());
  const idx = nearest(rec.peaks, start + windowSize / 2);
  if (idx !== selected) {
    selected = idx;
    drawDetails();
  }
  showTime();
  drawWave();
}
function nextError() {
  for (let d = 1; d <= rec.truth.length; d++) {
    const i = (selected + d) % rec.truth.length;
    if (mismatch(i)) {
      focusBeat(i, true);
      return;
    }
  }
}
function stop() {
  if (!live) return;
  live = false;
  cancelAnimationFrame(frame);
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "Play");
}
function play() {
  if (live) {
    stop();
    return;
  }
  if (start === lastStart()) seek(0);
  live = true;
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "Pause");
  lastTime = performance.now();
  remainder = 0;
  function tick(now) {
    if (!live) return;
    const seconds = Math.min(0.2, (now - lastTime) / 1000);
    if (seconds >= 1 / 40) {
      const delta = fs * seconds * Number($("rate").value) + remainder;
      remainder = delta - Math.floor(delta);
      lastTime = now;
      seek(start + Math.floor(delta));
    }
    if (start === lastStart()) stop();
    else frame = requestAnimationFrame(tick);
  }
  frame = requestAnimationFrame(tick);
}
function exportCsv() {
  const all = perf && $("scope").value === "all";
  const rows = [
    "record,beat,sample,time_s,rr_before_ms,rr_after_ms,reference,random_forest,xgboost,svm,random_forest_context,xgboost_context,svm_two_stage,random_forest_two_stage,xgboost_two_stage,rf_s_specialist",
  ];
  for (const key of all ? ids : [rid]) {
    const r = records[key];
    r.peaks.forEach((p, i) =>
      rows.push(
        [
          key,
          i + 1,
          p,
          (p / fs).toFixed(6),
          ...r.rr[i],
          r.truth[i],
          r.pred.rf[i],
          r.pred.xgb[i],
          r.pred.svm[i],
          r.pred.rf_context[i],
          r.pred.xgb_context[i],
          r.pred.svm_keep[i],
          r.pred.rf_keep[i],
          r.pred.xgb_keep[i],
          r.pred.rf_specialist[i],
        ].join(","),
      ),
    );
  }
  const file = URL.createObjectURL(
    new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }),
  );
  const anchor = document.createElement("a");
  anchor.href = file;
  anchor.download = "MLST_ECG_comparison_" + (all ? "DS2_without_202" : "record_" + rid) + ".csv";
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(file), 1000);
}

function setup() {
  setupTheme();
  setupFinder();
  setupTableHints();
  // Some browsers retain form values after the page is reloaded.
  for (const key of ["scope", "rate", "labels"]) {
    const field = $(key);
    field.value = { scope: "all", rate: "1", labels: mode }[key];
  }
  $("model").replaceChildren(...modelOrder.map((key) => new Option(models[key], key)));
  $("model").value = model;
  $("modelLabel").textContent = models[model];
  $("percent").checked = false;
  $("record").innerHTML = ids.map((id) => `<option value="${id}">Record ${id}</option>`).join("");
  $("record").onchange = (e) => loadRecord(e.target.value);
  $("model").onchange = (e) => chooseModel(e.target.value);
  $("scope").onchange = () => setPage(true);
  $("percent").onchange = renderStats;
  $("duration").onclick = (e) => {
    const value = e.target.dataset.sec;
    if (!value) return;
    stop();
    hideHover();
    windowSize = Number(value) * fs;
    document.querySelectorAll("[data-sec]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sec === value);
      btn.setAttribute("aria-pressed", btn.dataset.sec === value);
    });
    start = windowFor(selected);
    showTime();
    drawWave();
  };
  $("expand").onclick = () => {
    const large = $("viewer").classList.toggle("enlarged");
    $("expand").innerHTML = icon(large ? "collapse" : "expand");
    $("expand").setAttribute("aria-label", large ? "Reduce waveform" : "Enlarge waveform");
    $("expand").title = large ? "Reduce waveform" : "Enlarge waveform";
    drawWave();
  };
  $("labels").onchange = (e) => {
    mode = e.target.value;
    $("labelOrder").hidden = mode !== "both";
    $("labelMode").textContent = e.target.selectedOptions[0].text;
    hideHover();
    drawWave();
  };
  $("seek").oninput = (e) => {
    stop();
    seek(Number(e.target.value));
  };
  $("previous").onclick = () => focusBeat(selected - 1);
  $("next").onclick = () => focusBeat(selected + 1);
  $("prevWindow").onclick = () => {
    stop();
    seek(start - windowSize);
  };
  $("nextWindow").onclick = () => {
    stop();
    seek(start + windowSize);
  };
  $("nextError").onclick = nextError;
  $("play").onclick = play;
  $("rate").onchange = (e) => {
    $("rateLabel").textContent = e.target.selectedOptions[0].text;
  };
  for (const tab of ["viewerTab", "statsTab"]) {
    $(tab).onclick = () => {
      setPage(tab === "statsTab");
      window.scrollTo(0, 0);
    };
  }
  $("exportBtn").onclick = exportCsv;
  $("helpBtn").onclick = () => {
    stop();
    $("help").showModal();
  };
  $("close").onclick = () => $("help").close();
  $("definitions").innerHTML = classes.map((c) => tag(c, fullLabels[c])).join("");
  $("scopeNote").textContent =
    `This educational viewer contains ${fmt(totalScores.rf.n)} annotated beats from ${ids.length} MIT-BIH recordings. Record 202 is excluded because record 201 from the same person is in the training data. The project uses lead MLII sampled at 360 Hz.`;
  $("ids").textContent = Object.entries(modelIds)
    .map(([file, hash]) => file + "  " + hash)
    .join("\n");
  $("matrix").onclick = (e) => {
    const cell = e.target.closest("button[data-pair]");
    if (!cell || cell.disabled) return;
    const [ref, pred] = cell.dataset.pair;
    for (const id of $("scope").value === "all" ? ids : [rid]) {
      const r = records[id];
      const idx = r.peaks.findIndex((_, i) => r.truth[i] === ref && r.pred[model][i] === pred);
      if (idx >= 0) {
        perf = false;
        loadRecord(id, idx);
        window.scrollTo(0, 0);
        $("wave").focus({ preventScroll: true });
        return;
      }
    }
  };
  document.addEventListener("click", selectModelRow);
  function hit(e) {
    const x = e.clientX - $("wave").getBoundingClientRect().left;
    const idx = nearest(
      rec.peaks,
      start + windowSize * clamp((x - plot.x0) / (plot.x1 - plot.x0), 0, 1),
    );
    if (rec.peaks[idx] >= start && rec.peaks[idx] < start + windowSize) return idx;
    return -1;
  }
  $("wave").onclick = (e) => {
    const i = hit(e);
    if (i >= 0) focusBeat(i);
  };
  $("wave").onpointermove = (e) => {
    if (live || e.pointerType === "touch") return;
    const idx = hit(e);
    if (idx === hover) return;
    hover = idx;
    drawWave();
    if (hover === -1) {
      hideHover();
      return;
    }
    const t = $("hoverInfo");
    t.textContent = `${time(rec.peaks[hover], true)}  ·  Predicted ${rec.pred[model][hover]}  ·  Reference ${rec.truth[hover]}`;
    t.hidden = false;
    const width = $("wave").clientWidth,
      x = plot.x0 + ((rec.peaks[hover] - start) * (plot.x1 - plot.x0)) / windowSize;
    t.style.left = clamp(x - t.offsetWidth / 2, 3, width - t.offsetWidth - 3) + "px";
  };
  $("wave").onpointerleave = () => {
    hideHover();
    drawWave();
  };
  document.addEventListener("keydown", (e) => {
    if (
      perf ||
      $("help").open ||
      $("finder").open ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target.matches("select, input")
    )
      return;
    if (e.code === "Space" && !e.target.closest("button")) {
      e.preventDefault();
      play();
    }
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      focusBeat(selected - 1);
    }
    if (e.key === "ArrowRight") {
      e.preventDefault();
      focusBeat(selected + 1);
    }
    if (e.key.toLowerCase() === "e") nextError();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  window.addEventListener("resize", () => {
    if (!perf) {
      hideHover();
      drawAll();
    }
  });
  loadRecord("200", 51);
}
try {
  setup();
} catch (err) {
  $("warning").hidden = false;
  $("warning").textContent =
    "Unable to open this recording. Rebuild the viewer from the project files. " + err.message;
  throw err;
}
