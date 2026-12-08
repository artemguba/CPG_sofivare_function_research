"use strict";

const constrained = data => data?.jointLimitsDeg ? data : null;
const datasets = {
  original: constrained(window.surfaceStudy),
  higher: constrained(window.surfaceStudyHighInertia),
};
let study = datasets.higher ?? datasets.original;
const el = id => document.getElementById(id);
const ink = "#172e33", muted = "#50656a", gridLine = "#dedfd5";
const teal = "#185f5e", rust = "#a64c38", violet = "#6a4283", thresholdColor = "#858777";
const classNames = {
  antiphase_peaks: "Близко к противофазе",
  high_overlap: "Сильное перекрытие",
  shifted_peaks: "Смещённые пики",
  irregular: "Нерегулярный выход",
  unilateral: "Односторонняя активность",
  inactive: "Нет мышечной активности",
};
const descriptions = {
  sine: "Период 150 мс · периодический сигнал от неровностей",
  noise: "Время корреляции 100 мс · нерегулярный сенсорный сигнал",
  step: "Положительный сдвиг сигнала от 5 с до конца прогона",
};
const format = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const display = value => format.format(value);
const signed = value => (value > 0 ? "+" : value < 0 ? "−" : "") + display(Math.abs(value));
const state = {
  inertia: datasets.higher ? "higher" : "original",
  wave: "sine", dose: "2", pair: "", mode: "delta", time: 0, speed: 0.5,
};
let frame = null;
let lastFrame = null;
let tracePair;
let forceLimit;
let signalLimit;

const pairKey = ([jf, je]) => jf + "," + je;
const pairName = key => "(" + key.replace(",", ", ") + ")";
const condition = () => state.wave + "-" + state.dose;
const percentage = count => 100 * count / study.sampleCount;

function color(value) {
  const neutral = [240, 238, 230];
  const target = value < 0 ? [158, 59, 43] : [21, 100, 103];
  const strength = Math.abs(value) / 100;
  return "rgb(" + target.map((component, i) => Math.round(neutral[i] + strength * (component - neutral[i]))).join(",") + ")";
}

function text(value, className = "tick") {
  const span = document.createElement("span");
  span.className = className;
  span.textContent = value;
  return span;
}

function renderMap() {
  const grid = el("grid");
  const cells = document.createDocumentFragment();
  const doses = study.mapLevels;
  const cutoff = Math.ceil(study.sampleCount * study.threshold);
  const activeCell = grid.contains(document.activeElement) ? document.activeElement.dataset.pair : null;
  for (const je of [...doses].reverse()) {
    cells.append(text(je));
    for (const jf of doses) {
      const key = pairKey([jf, je]);
      const base = study.nodes[key].control.count;
      const loaded = study.nodes[key][condition()].count;
      const delta = percentage(loaded - base);
      const value = state.mode === "share" ? percentage(loaded) : delta;
      const before = base >= cutoff;
      const after = loaded >= cutoff;
      const mark = before && after ? "●" : after ? "○" : before ? "×" : "";
      const cell = document.createElement("button");
      cell.type = "button";
      cell.className = "cell";
      cell.dataset.pair = key;
      cell.style.backgroundColor = color(value);
      cell.style.color = Math.abs(value) >= 70 ? "#fff" : ink;
      cell.setAttribute("aria-pressed", String(key === state.pair));
      const summary = pairName(key) + ". Контроль " + base + ", с сигналом " +
        loaded + " из " + study.sampleCount + ". Разность " + signed(delta) + " п. п.";
      cell.title = summary;
      cell.setAttribute("aria-label", summary);
      cell.append(text(state.mode === "delta" ? signed(value) : display(value), ""));
      if (mark) {
        const indicator = text(mark, "mark");
        indicator.setAttribute("aria-hidden", "true");
        cell.append(indicator);
      }
      cells.append(cell);
    }
  }
  cells.append(text(""), ...doses.map(value => text(value)));
  grid.replaceChildren(cells);
  if (activeCell) grid.querySelector('[data-pair="' + activeCell + '"]').focus({ preventScroll: true });

  const stops = state.mode === "share" ? [0, 50, 100] : [-100, -50, 0, 50, 100];
  el("scale-strip").style.background = "linear-gradient(to right, " + stops.map(color).join(", ") + ")";
  el("scale-labels").replaceChildren(...stops.map(v => text(state.mode === "share" ? display(v) : signed(v), "")));
}

function line(ctx, points, stroke, width = 2, dash = []) {
  ctx.beginPath();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawText(ctx, value, x, y, { align = "left", size = 15, fill = muted } = {}) {
  ctx.font = size + "px Segoe UI, sans-serif";
  ctx.fillStyle = fill;
  ctx.textAlign = align;
  ctx.textBaseline = "alphabetic";
  ctx.fillText(value, x, y);
}

function dot(ctx, x, y, radius, fill, border) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  if (border) {
    ctx.strokeStyle = border;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

function sliceLayout(canvas) {
  const left = 44, right = canvas.width - 18;
  const values = study.slicePoints.map(([, je]) => je);
  const first = values[0], last = values.at(-1);
  const x = je => left + (je - first) / (last - first) * (right - left);
  return { left, right, x };
}

function drawSlice() {
  const canvas = el("slice");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const { left, right, x } = sliceLayout(canvas);
  const top = 23, bottom = canvas.height - 46;
  const y = share => bottom - share * (bottom - top) / 100;
  for (const tick of [0, 35, 70, 100]) {
    const isThreshold = tick === study.threshold * 100;
    line(ctx, [[left, y(tick)], [right, y(tick)]], isThreshold ? thresholdColor : gridLine,
         1, isThreshold ? [5, 4] : []);
    drawText(ctx, display(tick), left - 7, y(tick) + 5, { align: "right" });
  }
  drawText(ctx, "%", 14, 14);
  for (const [, je] of study.slicePoints.filter((_, i) => i % 2 === 0)) {
    drawText(ctx, je, x(je), bottom + 21, { align: "center" });
  }
  drawText(ctx, "Jᴇ · ток разгибателя", (left + right) / 2, canvas.height - 6, { align: "center" });
  const [, selectedJe] = state.pair.split(",").map(Number);
  if (study.slicePoints.some(point => pairKey(point) === state.pair)) {
    line(ctx, [[x(selectedJe), top], [x(selectedJe), bottom]], "#bcb5a7", 1.4);
  }
  for (const [key, stroke, dash] of [["control", muted, [6, 4]], [condition(), teal, []]]) {
    const coordinates = study.slicePoints.map(point => {
      const share = percentage(study.nodes[pairKey(point)][key].count);
      return [x(point[1]), y(share)];
    });
    line(ctx, coordinates, stroke, 2.4, dash);
    for (const [tx, ty] of coordinates) {
      dot(ctx, tx, ty, 3.2, stroke);
    }
  }
}

function selectPair(key) {
  if (!study.nodes[key]) return;
  state.pair = key;
  render();
}

function fillSummary() {
  const node = study.nodes[state.pair];
  const base = node.control;
  const loaded = node[condition()];
  const suffix = " из " + study.sampleCount;
  const share = count => display(percentage(count)) + "%";
  el("selected-title").textContent = "Пара токов " + pairName(state.pair);
  el("control-count").textContent = share(base.count);
  el("loaded-count").textContent = share(loaded.count);
  el("difference").textContent = signed(percentage(loaded.count - base.count)) + " п. п.";
  el("matched-changes").textContent =
    base.count + suffix + " → " + loaded.count + suffix + " · режим появился в " +
    loaded.gained + ", исчез в " + loaded.lost + " прогонах";
  const rows = Object.entries(classNames).map(([key, name]) => {
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = name;
    row.append(heading);
    for (const result of [base, loaded]) {
      const count = document.createElement("td");
      count.textContent = result.classes[key] ?? 0;
      row.append(count);
    }
    return row;
  });
  el("class-counts").tBodies[0].replaceChildren(...rows);
  tracePair = [base.trace, loaded.trace];
  forceLimit = Math.ceil(Math.max(0.01, ...tracePair.flatMap(trace => [...trace.flex, ...trace.ext])) * 10) / 10;
  signalLimit = Math.ceil(Math.max(1, ...loaded.trace.surface.map(Math.abs)));
  el("control-class").textContent = classNames[base.trace.class];
  el("loaded-class").textContent = classNames[loaded.trace.class];
  for (const [id, trace] of [["control-path", base.trace], ["loaded-path", loaded.trace]]) {
    const min = display(Math.min(...trace.q));
    const max = display(Math.max(...trace.q));
    el(id).textContent = "Диапазон угла за клип · " + min + "–" + max + "°";
  }
}

function limb(canvas, angleDegrees, stroke) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const x = canvas.width / 2, y = 118, radius = 89;
  const angle = angleDegrees * Math.PI / 180;
  const [lower, upper] = study.jointLimitsDeg.map(degrees => degrees * Math.PI / 180);
  const point = (r, a) => [x + r * Math.cos(a), y + r * Math.sin(a)];
  const end = point(radius, angle);
  line(ctx, [[x - radius, y], [x + radius, y]], gridLine, 1, [5, 5]);
  line(ctx, [[x, y - radius], [x, y + radius]], gridLine, 1, [5, 5]);
  ctx.beginPath();
  ctx.arc(x, y, radius, lower, upper);
  ctx.strokeStyle = "#c8cdc3";
  ctx.lineWidth = 2;
  ctx.stroke();
  for (const stop of [lower, upper]) {
    line(ctx, [point(radius - 7, stop), point(radius + 7, stop)], muted, 2);
  }
  line(ctx, [[x, y], end], stroke, 13);
  dot(ctx, ...end, 9.5, stroke);
  dot(ctx, x, y, 13, "#fffdf8", stroke);
  dot(ctx, x, y, 3.6, stroke);
  drawText(ctx, display(angleDegrees) + "°", x, 247, { align: "center", size: 23, fill: ink });
}

function traceChart(canvas, series, min, max, label, cursor) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const left = 47, right = canvas.width - 17, top = 28, bottom = canvas.height - 27;
  const x = ms => left + (ms - study.firstMs) / (study.lastMs - study.firstMs) * (right - left);
  const y = value => bottom - (value - min) / (max - min) * (bottom - top);
  const ticks = min < 0 ? [min, 0, max] : [0, max];
  for (const tick of ticks) {
    line(ctx, [[left, y(tick)], [right, y(tick)]], gridLine, 1);
    drawText(ctx, display(tick), left - 6, y(tick) + 4, { align: "right", size: 13 });
  }
  drawText(ctx, label, left, 18, { size: 14, fill: ink });
  for (const ms of [5000, 6000, 7000, 8000]) {
    drawText(ctx, display(ms / 1000), x(ms), bottom + 18, { align: "center", size: 13 });
  }
  drawText(ctx, "с", right - 13, bottom + 18, { align: "right", size: 13 });
  line(ctx, [[x(study.onsetMs), top], [x(study.onsetMs), bottom]], thresholdColor, 1.2, [4, 4]);
  for (const [values, stroke] of series) {
    const points = values.map((value, i) => [x(study.firstMs + i * study.stepMs), y(value)]);
    line(ctx, points, stroke, 1.8);
  }
  line(ctx, [[x(cursor), top], [x(cursor), bottom]], ink, 1.5);
}

function drawReplay() {
  const index = Math.min(tracePair[0].q.length - 1, Math.round((state.time - study.firstMs) / study.stepMs));
  const [base, loaded] = tracePair;
  el("time").value = state.time;
  const clockValue = display(state.time / 1000) + " с";
  el("clock").textContent = clockValue;
  el("time").setAttribute("aria-valuetext", clockValue);
  limb(el("control-limb"), base.q[index], muted);
  limb(el("loaded-limb"), loaded.q[index], teal);
  traceChart(el("control-force"), [[base.flex, teal], [base.ext, rust]], 0, forceLimit, "Силы в контроле · мод. ед.", state.time);
  traceChart(el("loaded-force"), [[loaded.flex, teal], [loaded.ext, rust]], 0, forceLimit, "Силы с сигналом · мод. ед.", state.time);
  traceChart(el("signal"), [[loaded.surface, violet]], -signalLimit, signalLimit, "Добавка к Ia · мод. ед.", state.time);
}

function render() {
  el("pair").value = state.pair;
  el("wave-description").textContent = descriptions[state.wave];
  for (const [group, active] of [
    ["inertia-controls", state.inertia], ["wave-controls", state.wave], ["dose-controls", state.dose],
  ]) {
    for (const button of el(group).querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.value === active));
    }
  }
  fillSummary();
  renderMap();
  drawSlice();
  drawReplay();
}

function updateInertiaView() {
  const moment = study.inertia ?? datasets.higher?.inertiaReference;
  const precise = new Intl.NumberFormat("ru", { maximumFractionDigits: 3 });
  el("inertia-value").textContent = moment ? "J = " + precise.format(moment) + " кг·м²" : "";
  const media = study.inertiaFactor > 1 ? "media/inertia-" + study.inertiaFactor : "media";
  el("sine-gif").href = media + "/sine.gif";
  el("step-gif").href = media + "/step.gif";
  el("joint-limits-note").textContent = "Суставные упоры ограничивают угол диапазоном " +
    study.jointLimitsDeg.map(display).join("–") +
    "°. Класс прогона рассчитан по мышечным силам на интервале 7–12 с.";
}

function stopPlayback() {
  if (frame !== null) cancelAnimationFrame(frame);
  frame = null;
  lastFrame = null;
  el("play").textContent = "Воспроизвести";
  el("play").setAttribute("aria-pressed", "false");
}

function advance(timestamp) {
  if (lastFrame !== null) state.time = Math.min(study.lastMs, state.time + (timestamp - lastFrame) * state.speed);
  lastFrame = timestamp;
  drawReplay();
  if (state.time < study.lastMs) frame = requestAnimationFrame(advance);
  else stopPlayback();
}

function initialize() {
  if (!study?.nodes || !study.nodes[pairKey(study.reference)]) {
    el("data-error").hidden = false;
    return;
  }
  state.pair = pairKey(study.reference);
  state.time = study.firstMs;
  for (const key of Object.keys(study.nodes)) {
    el("pair").append(new Option(pairName(key), key));
  }
  el("trace-description").textContent = "Одна согласованная реализация на пару токов. Воздействие начинается в " +
    display(study.onsetMs / 1000) + " с. Случайное зерно " + study.traceSeed + ".";
  el("time").min = study.firstMs;
  el("time").max = study.lastMs;
  el("time").step = study.stepMs;
  if (datasets.original && datasets.higher) el("inertia-row").hidden = false;
  if (datasets.higher) el("higher-inertia").textContent = "Увеличенный ×" + display(datasets.higher.inertiaFactor);
  el("inertia-controls").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button || !datasets[button.value] || button.value === state.inertia) return;
    state.inertia = button.value;
    study = datasets[state.inertia];
    updateInertiaView();
    render();
  });
  updateInertiaView();
  for (const [group, key] of [["wave-controls", "wave"], ["dose-controls", "dose"]]) {
    el(group).addEventListener("click", event => {
      const button = event.target.closest("button");
      if (!button) return;
      state[key] = button.value;
      render();
    });
  }
  el("pair").addEventListener("change", event => selectPair(event.target.value));
  el("reference").addEventListener("click", () => selectPair(pairKey(study.reference)));
  el("map-mode").addEventListener("change", event => {
    state.mode = event.target.value;
    renderMap();
  });
  el("grid").addEventListener("click", event => {
    const button = event.target.closest(".cell");
    if (button) selectPair(button.dataset.pair);
  });
  el("slice").addEventListener("click", event => {
    const canvas = el("slice");
    const rect = canvas.getBoundingClientRect();
    const position = (event.clientX - rect.left) / rect.width * canvas.width;
    const { left, right, x } = sliceLayout(canvas);
    if (position < left - 12 || position > right + 12) return;
    const closest = study.slicePoints.reduce((best, point) =>
      Math.abs(x(point[1]) - position) < Math.abs(x(best[1]) - position) ? point : best);
    selectPair(pairKey(closest));
  });
  el("time").addEventListener("input", event => {
    stopPlayback();
    state.time = Number(event.target.value);
    drawReplay();
  });
  el("speed").addEventListener("change", event => {
    state.speed = Number(event.target.value);
  });
  el("play").addEventListener("click", () => {
    if (frame !== null) {
      stopPlayback();
      return;
    }
    if (state.time >= study.lastMs) state.time = study.firstMs;
    el("play").textContent = "Пауза";
    el("play").setAttribute("aria-pressed", "true");
    frame = requestAnimationFrame(advance);
  });
  el("explorer").hidden = false;
  render();
}

initialize();
