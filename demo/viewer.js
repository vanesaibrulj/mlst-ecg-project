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
  $("compareBody").innerHTML = Object.keys(models)
    .map((key) => {
      const score = recordScores[key].accuracy,
        err = mismatch(selected, key);
      return `<tr class="${key === model ? "isActive" : ""}">
      <td>${modelButton(key)}</td><td>${tag(rec.pred[key][selected])}</td>
      <td><span class="${err ? "miss" : "match"}">${icon(err ? "err" : "ok")}${err ? "Mismatch" : "Match"}</span></td>
      <td><div class="scoreline"><span class="bar"><i style="width:${100 * score}%"></i></span><b>${pct(score)}</b></div></td></tr>`;
    })
    .join("");
  const family = model.split("_")[0];
  const result = $("comparisonNote");
  if (model === "rf_specialist") {
    result.textContent = `S specialist predicts ${pred}. Original Random Forest predicts ${rec.pred.rf[selected]}. The reference is ${ref}.`;
  } else if (family === "svm") {
    result.textContent = mismatch(selected)
      ? `SVM predicted ${pred}. The reference annotation is ${ref}.`
      : `SVM matches the reference annotation (${ref}).`;
  } else {
    const oldLabel = rec.pred[family][selected];
    const newLabel = rec.pred[family + "_context"][selected];
    const change =
      oldLabel === newLabel
        ? `Both versions predict ${newLabel}.`
        : `Original predicts ${oldLabel}. Updated predicts ${newLabel}.`;
    result.textContent = `${models[family].split(" · ")[0]} · ${change} The reference is ${ref}.`;
  }
  showResult($("comparisonNote"));
  $("nextError").disabled = recordScores[model].correct === rec.truth.length;
  drawSingle();
}
function compareVersions(set) {
  const note = $("changes");
  if (model === "rf_specialist") return specialistComparison(set, "rf", "original Random Forest");
  note.hidden = model === "svm";
  if (note.hidden) return;
  const family = model.split("_")[0];
  const original = set[family],
    updated = set[family + "_context"];
  const name = models[family].split(" · ")[0];
  const change = updated.correct - original.correct;
  const count = fmt(Math.abs(change));
  const errors =
    change === 0
      ? "the same number of errors"
      : `${count} ${change > 0 ? "fewer" : "more"} ${Math.abs(change) === 1 ? "error" : "errors"}`;
  const declines = classes.flatMap((label, i) => {
    const a = original.metrics[i].recall,
      b = updated.metrics[i].recall;
    return a !== null && b < a ? [`${label} recall fell from ${pct(a)} to ${pct(b)}.`] : [];
  });
  const vs = change === 0 ? "as" : "than";
  note.textContent = [`Updated ${name} made ${errors} ${vs} the original.`, ...declines].join(" ");
}
function renderStats() {
  const aggregated = $("scope").value === "all";
  const set = aggregated ? totalScores : recordScores,
    s = set[model];
  $("scopeLabel").textContent = aggregated ? "All 21 records" : "Record " + rid;
  $("evalHint").textContent = aggregated ? "All test records" : "Record " + rid;
  compareVersions(set);
  showSupraventricularCounts(s);
  $("summary").innerHTML = [
    ["Beats evaluated", fmt(s.n)],
    ["Accuracy", pct(s.accuracy)],
    ["Macro F1", s.macro.toFixed(3)],
    ["Errors", fmt(s.n - s.correct)],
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
    ["Model", "Accuracy", "Macro F1", "S recall", "V recall", "F recall", "Errors"],
    Object.keys(models).map((k) => {
      const row = set[k];
      return [
        modelButton(k),
        pct(row.accuracy),
        row.macro.toFixed(3),
        ...row.metrics.slice(1).map((v) => pct(v.recall)),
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
    "record,beat,sample,time_s,rr_before_ms,rr_after_ms,reference,random_forest,xgboost,svm,random_forest_context,xgboost_context,rf_s_specialist",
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
  anchor.download = "MLST_ECG_" + (all ? "DS2_without_202" : "record_" + rid) + ".csv";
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
  $("model").replaceChildren(...Object.entries(models).map(([key, name]) => new Option(name, key)));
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
  // Open the example from the original viewer on the beat we used to compare the two versions.
  loadRecord("200", nearest(records["200"].peaks, 307.061 * fs));
  start = 300 * fs;
  drawAll();
}
try {
  setup();
} catch (err) {
  $("warning").hidden = false;
  $("warning").textContent =
    "Unable to open this recording. Rebuild the viewer from the project files. " + err.message;
  throw err;
}
