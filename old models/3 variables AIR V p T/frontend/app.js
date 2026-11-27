// Dashboard for the ignition back end (server.py): logistic regression, ODE2 and Bayesian data support. It only collects inputs, calls the API and draws
// the answer. Every number comes from the back end.

const form = document.getElementById("inputs");
const SVG_NS = "http://www.w3.org/2000/svg";
const CHART = { width: 640, height: 340, left: 56, right: 16, top: 16, bottom: 44 };
const LINE_CHART = { width: 640, height: 360, left: 60, right: 16, top: 16, bottom: 44 };
const PANEL = { width: 420, height: 320, left: 52, right: 14, top: 14, bottom: 44 };
const KPA_PER_PSI = 6.894757;
const FT_PER_M = 1 / 0.3048;
// Axis limits of Zu's plot_three_variables.py, shown as two flat views of its 3D plot.
const CONDITIONS_X = [-0.2, 3.7];
const PROJECTIONS = [
  { id: "conditions-pressure", key: "pressure_kPa", input: "air_pressure_kPa_abs", domain: [30, 145], start: 40, step: 20, label: "Air pressure (kPa abs)" },
  { id: "conditions-air", key: "air_temp_C", input: "air_temperature_C", domain: [10, 320], start: 50, step: 50, label: "Air temperature (°C)" },
];
// Series whose label positions fall this close (in chart units) share one label; labels that would still overlap
// move up by one line. Character width is an estimate for 11 px text.
const LABEL_MERGE_X = 30;
const LABEL_MERGE_Y = 10;
const LABEL_LINE = 13;
const LABEL_CHAR_WIDTH = 6.5;
const RIGHT_ANCHOR_SHARE = 0.72;
const VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"];
const REFERENCE_COLOURS = ["var(--ref-0)", "var(--ref-1)", "var(--ref-2)"];

let meta = null;

function celsiusToFahrenheit(value) {
  return value * 9 / 5 + 32;
}

function formatPercent(probability) {
  if (probability === null || probability === undefined) return "–";
  const percent = probability * 100;
  if (percent < 0.1) return "<0.1%";
  return `${percent < 10 ? percent.toFixed(1) : Math.round(percent)}%`;
}

// Imperial equivalents under each input, so the numbers can be compared with the GAMM tool.
const HINTS = {
  pressure_kPa: (value) => `= ${(value / KPA_PER_PSI).toFixed(2)} psia`,
  velocity_ms: (value) => `= ${(value * FT_PER_M).toFixed(2)} ft/s`,
  air_temp_C: (value) => `= ${Math.round(celsiusToFahrenheit(value))} °F`,
  surface_temp_C: (value) => `= ${Math.round(celsiusToFahrenheit(value))} °F`,
};

function trimNumber(value) {
  return value.toFixed(3).replace(/\.?0+$/, "");
}

function updateHints() {
  for (const [name, convert] of Object.entries(HINTS)) {
    const value = Number(form.elements[name].value);
    const range = meta ? ` · tested ${trimNumber(meta.ranges[name][0])} to ${trimNumber(meta.ranges[name][1])}` : "";
    document.querySelector(`.hint[data-for="${name}"]`).textContent = `${Number.isFinite(value) ? convert(value) : ""}${range}`;
  }
}

function hexToRgb(hex) {
  const value = parseInt(hex.slice(1), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

// Colour for a probability on the viridis scale used in Zu's 3D plot.
function viridis(probability) {
  const position = Math.min(Math.max(probability, 0), 1) * (VIRIDIS.length - 1);
  const index = Math.min(Math.floor(position), VIRIDIS.length - 2);
  const fraction = position - index;
  const [start, end] = [hexToRgb(VIRIDIS[index]), hexToRgb(VIRIDIS[index + 1])];
  const mixed = start.map((channel, position2) => Math.round(channel + (end[position2] - channel) * fraction));
  return `rgb(${mixed.join(",")})`;
}

function svgElement(name, attributes, parent) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent.appendChild(element);
  return element;
}

function scales(layout, xDomain, yDomain) {
  const plotWidth = layout.width - layout.left - layout.right;
  const plotHeight = layout.height - layout.top - layout.bottom;
  return {
    plotWidth, plotHeight,
    x: (value) => layout.left + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * plotWidth,
    y: (value) => layout.top + (1 - (value - yDomain[0]) / (yDomain[1] - yDomain[0])) * plotHeight,
  };
}

function axisLabels(svg, layout, scale, xLabel, yLabel) {
  svgElement("text", { x: layout.left + scale.plotWidth / 2, y: layout.height - 6, "text-anchor": "middle" }, svg).textContent = xLabel;
  const middle = layout.top + scale.plotHeight / 2;
  svgElement("text", { x: 13, y: middle, transform: `rotate(-90 13 ${middle})`, "text-anchor": "middle" }, svg).textContent = yLabel;
}

async function loadMeta() {
  const response = await fetch("/api/meta");
  meta = await response.json();
  for (const [name, value] of Object.entries(meta.defaults)) form.elements[name].value = value;
  updateHints();
  document.getElementById("source-badge").textContent = `${meta.meta.n_trials} injections, ${meta.meta.n_series} test series`;
  document.getElementById("model-note").textContent =
    `Model: scikit-learn logistic regression (L2 penalty, C = ${meta.meta.penalty_C}) on pressure, velocity, air temperature and ` +
    `surface temperature, fitted to ${meta.meta.n_trials} JP-4 injections (${meta.meta.n_fires} fires) from ${meta.meta.n_series} test ` +
    `series. Leave-one-series-out Brier score ${meta.meta.brier.toFixed(3)} (surface temperature alone: ` +
    `${meta.meta.brier_surface_only.toFixed(3)}). Applies only to JP-4 stream leaks at location 5 on the high-realism rig. ` +
    odeNote();
  const legend = document.getElementById("curve-legend");
  meta.reference_velocities.forEach((velocity, index) => {
    const item = document.createElement("span");
    item.innerHTML = `<i class="swatch ref-${index}"></i>${velocity} m/s`;
    legend.appendChild(item);
  });
  document.getElementById("support-percentile").textContent = meta.bayes.percentile;
  showFolds();
  drawCalibration();
}

function odeNote() {
  const ode = meta.ode.summary;
  const bound = ode.on_bound.length ? ` Parameters on a fitting limit: ${ode.on_bound.join(", ")}.` : "";
  return `ODE2 model (ODE2/ode2_model.py): Will's heating equation dT/dt = k1(Ts − T) − k2(v)(T − Ta) and Zu's induction ` +
    `equation dI/dt = (p/p0)^${ode.n_pressure} exp(−E/RT)/f, with ignition when I reaches 1 within the residence time ` +
    `L/√(v² + u0²), L = ${ode.L_eff_m.toFixed(3)} m. ${ode.fuel} kinetics fixed from the report's Table C-1 ` +
    `(E = ${ode.E_kcal_mol} kcal/mol, f = ${ode.f_ms_atm2} ms·atm²). Fitted to the same injections: k1 = ${ode.k1_per_s.toFixed(2)} /s, ` +
    `k2 at 1 m/s = ${ode.k2_ref_per_s.toFixed(2)} /s, velocity exponent ${ode.m_velocity.toFixed(2)}, ` +
    `u0 = ${ode.u0_m_s.toFixed(2)} m/s, trial-to-trial scatter ${ode.sigma_K.toFixed(0)} K.${bound} ` +
    `Leave-one-series-out Brier score ${meta.ode.brier.toFixed(3)}, against ${meta.ode.brier_constant.toFixed(3)} for a ` +
    `constant fire rate. Bayesian logistic regression (ODE/bayesian_logistic.py, Sam's engine): prior sd ${meta.bayes.prior_sd} ` +
    `on each standardised coefficient, Laplace posterior.`;
}

const SUPPORT_LOW = "#eef2f7";
const SUPPORT_MID = "#7b93c4";
const SUPPORT_HIGH = "#c0392b";

function mixColour(start, end, fraction) {
  const [a, b] = [hexToRgb(start), hexToRgb(end)];
  const t = Math.min(Math.max(fraction, 0), 1);
  return `rgb(${a.map((channel, index) => Math.round(channel + (b[index] - channel) * t)).join(",")})`;
}

// Supported cells run from light to blue up to the threshold, sparse cells from orange to red beyond it.
function supportColour(sd, threshold, top) {
  if (sd <= threshold) return mixColour(SUPPORT_LOW, SUPPORT_MID, sd / threshold);
  return mixColour("#e8a33d", SUPPORT_HIGH, (sd - threshold) / Math.max(top - threshold, 1e-9));
}

function drawSupport(result) {
  const bayes = result.bayes;
  const allSd = bayes.fields.flatMap((field) => field.sd_logit.flat());
  const top = Math.max(...allSd, bayes.sd_threshold * 1.01);
  bayes.fields.forEach((field) => {
    const projection = PROJECTIONS.find((item) => item.key === field.key);
    const svg = document.getElementById(field.key === "pressure_kPa" ? "support-pressure" : "support-air");
    svg.innerHTML = "";
    const scale = scales(PANEL, CONDITIONS_X, projection.domain);
    const v = field.velocity_ms;
    const levels = field.levels;
    const halfX = (v[1] - v[0]) / 2;
    const halfY = (levels[1] - levels[0]) / 2;
    field.sd_logit.forEach((row, j) => row.forEach((sd, i) => {
      const x0 = scale.x(v[i] - halfX);
      const y0 = scale.y(levels[j] + halfY);
      svgElement("rect", { x: x0, y: y0, width: scale.x(v[i] + halfX) - x0 + 0.5, height: scale.y(levels[j] - halfY) - y0 + 0.5,
        fill: supportColour(sd, bayes.sd_threshold, top) }, svg);
    }));
    for (let tick = projection.start; tick <= projection.domain[1]; tick += projection.step) {
      svgElement("text", { x: PANEL.left - 6, y: scale.y(tick) + 4, "text-anchor": "end" }, svg).textContent = tick;
    }
    for (let tick = 0; tick <= 3.5; tick += 0.5) {
      svgElement("text", { x: scale.x(tick), y: PANEL.height - PANEL.bottom + 18, "text-anchor": "middle" }, svg).textContent = tick;
    }
    axisLabels(svg, PANEL, scale, "Air velocity (m/s)", projection.label);
    for (const trial of meta.trials) {
      svgElement("circle", { cx: scale.x(trial.velocity_ms), cy: scale.y(trial[projection.key]), r: 2.6, fill: "var(--ink)", "fill-opacity": 0.8 }, svg);
    }
    const clamp = (value, [low, high]) => Math.min(Math.max(value, low), high);
    const pointX = scale.x(clamp(result.inputs.air_velocity_m_s, CONDITIONS_X));
    const pointY = scale.y(clamp(result.inputs[projection.input], projection.domain));
    svgElement("rect", { x: pointX - 6, y: pointY - 6, width: 12, height: 12, fill: "var(--star)", stroke: "#ffffff", "stroke-width": 1.5,
      transform: `rotate(45 ${pointX} ${pointY})` }, svg);
  });
}

function showBayes(result) {
  const bayes = result.bayes;
  const value = document.getElementById("bayes-probability");
  const note = document.getElementById("bayes-interval");
  const support = `Data support: posterior sd of log-odds ${bayes.sd_logit.toFixed(2)} ` +
    `(${bayes.support === "sparse" ? "above" : "within"} the ${meta.bayes.percentile}th percentile of tested injections, ${bayes.sd_threshold.toFixed(2)}).`;
  if (bayes.probability === undefined) {
    value.textContent = "–";
    note.textContent = support;
    return;
  }
  value.textContent = formatPercent(bayes.probability);
  note.textContent = `95% credible interval ${formatPercent(bayes.interval[0])} to ${formatPercent(bayes.interval[1])}. ${support}`;
}

function formatTemperature(value) {
  if (value === null || value === undefined) return "–";
  return `${Math.round(value)} °C <span class="small">(${Math.round(celsiusToFahrenheit(value))} °F)</span>`;
}

function readInputs() {
  const values = Object.fromEntries(new FormData(form).entries());
  for (const name of Object.keys(values)) values[name] = Number(values[name]);
  return values;
}

function showResult(result) {
  const box = document.getElementById("status");
  const rows = document.getElementById("threshold-rows");
  rows.innerHTML = "";
  document.getElementById("chart").innerHTML = "";
  drawConditions(result);
  drawSupport(result);
  showBayes(result);
  if (result.withheld) {
    box.className = "card status withheld";
    box.innerHTML = `Prediction withheld: at least one input is outside the tested range, so no model is extrapolated.` +
      `<ul>${result.reasons.map((reason) => `<li>${reason}</li>`).join("")}</ul>`;
    document.getElementById("probability").textContent = "–";
    clearOde();
    return;
  }
  if (result.bayes.support === "sparse") {
    box.className = "card status weak";
    box.textContent = "Every input is inside its tested range, but this combination is sparsely tested: the Bayesian model is " +
      `less certain here than at ${meta.bayes.percentile}% of the tested injections. Treat all three estimates with caution.`;
  } else {
    box.className = "card status ok";
    box.textContent = "Every input is inside its tested range and the combination is within the well-supported region of the data.";
  }
  document.getElementById("probability").textContent = formatPercent(result.probability);
  const cell = (row) => `${formatTemperature(row.temperature_C)}${row.within_tested_surface ? "" : ' <span class="small">extrapolated</span>'}`;
  result.thresholds.forEach((row, index) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${formatPercent(row.q)}</td><td>${cell(row)}</td><td>${cell(result.ode.thresholds[index])}</td>`;
    rows.appendChild(tr);
  });
  showOde(result);
  drawChart(result);
  drawThresholdLine(result);
}

function clearOde() {
  document.getElementById("ode-probability").textContent = "–";
  document.getElementById("ode-mhsit").textContent = "–";
  document.getElementById("ode-margin").textContent = "";
  document.getElementById("ode-residence").textContent = "Spread comes from the fitted trial-to-trial scatter.";
  document.getElementById("threshold-line").innerHTML = "";
}

function showOde(result) {
  const ode = result.ode;
  document.getElementById("ode-probability").textContent = formatPercent(ode.probability);
  const mhsit = document.getElementById("ode-mhsit");
  const margin = document.getElementById("ode-margin");
  if (ode.mhsit_C === null) {
    mhsit.textContent = "none";
    margin.textContent = "The fitted model never ignites at these air conditions.";
    return;
  }
  if (ode.residence_s !== null) {
    document.getElementById("ode-residence").textContent =
      `Residence time next to the duct ${ode.residence_s.toFixed(2)} s. Spread comes from the fitted trial-to-trial scatter.`;
  }
  mhsit.innerHTML = formatTemperature(ode.mhsit_C);
  const difference = result.inputs.duct_temperature_C - ode.mhsit_C;
  margin.textContent = `Your surface temperature is ${Math.abs(difference).toFixed(0)} °C ${difference >= 0 ? "above" : "below"} it.`;
}

function drawChart(result) {
  const svg = document.getElementById("chart");
  const temperatures = result.curve.surface_temp_C;
  const scale = scales(CHART, [temperatures[0], temperatures[temperatures.length - 1]], [0, 1]);
  const [testedLow, testedHigh] = result.tested_surface_C;
  svgElement("rect", { x: scale.x(temperatures[0]), y: CHART.top, width: scale.x(testedLow) - scale.x(temperatures[0]), height: scale.plotHeight, fill: "var(--shade)" }, svg);
  svgElement("rect", { x: scale.x(testedHigh), y: CHART.top, width: scale.x(temperatures[temperatures.length - 1]) - scale.x(testedHigh), height: scale.plotHeight, fill: "var(--shade)" }, svg);

  for (let tick = 0; tick <= 1.0001; tick += 0.25) {
    svgElement("line", { x1: CHART.left, x2: CHART.width - CHART.right, y1: scale.y(tick), y2: scale.y(tick), class: "grid" }, svg);
    svgElement("text", { x: CHART.left - 8, y: scale.y(tick) + 4, "text-anchor": "end" }, svg).textContent = `${Math.round(tick * 100)}%`;
  }
  for (let tick = Math.ceil(temperatures[0] / 50) * 50; tick <= temperatures[temperatures.length - 1]; tick += 50) {
    svgElement("text", { x: scale.x(tick), y: CHART.height - CHART.bottom + 18, "text-anchor": "middle" }, svg).textContent = tick;
  }
  svgElement("line", { x1: CHART.left, x2: CHART.width - CHART.right, y1: scale.y(0), y2: scale.y(0), class: "axis" }, svg);
  axisLabels(svg, CHART, scale, "Surface temperature (°C)", "Chance of ignition");

  const line = (values, colour, width) => svgElement("polyline", {
    points: temperatures.map((value, index) => `${scale.x(value)},${scale.y(values[index])}`).join(" "),
    fill: "none", stroke: colour, "stroke-width": width }, svg);
  Object.values(result.reference_curves).forEach((values, index) => line(values, REFERENCE_COLOURS[index], 1.3));
  line(result.curve.probability, "var(--t50)", 3);
  line(result.ode.curve_probability, "var(--ode)", 2.5).setAttribute("stroke-dasharray", "7 4");

  const pointX = scale.x(result.inputs.duct_temperature_C);
  const pointY = scale.y(result.probability);
  svgElement("circle", { cx: pointX, cy: pointY, r: 6, fill: "var(--ink)", stroke: "var(--card)", "stroke-width": 2 }, svg);
  svgElement("text", { x: pointX + 9, y: pointY - 8 }, svg).textContent = "operating point";
}

// Splits a series with gaps (null values) into separate polyline point strings.
function segments(xs, ys, scale) {
  const parts = [];
  let current = [];
  xs.forEach((x, index) => {
    if (ys[index] === null) {
      if (current.length) parts.push(current);
      current = [];
    } else {
      current.push(`${scale.x(x)},${scale.y(ys[index])}`);
    }
  });
  if (current.length) parts.push(current);
  return parts;
}

function drawThresholdLine(result) {
  const svg = document.getElementById("threshold-line");
  svg.innerHTML = "";
  const line = result.ode.threshold_line;
  const velocities = line.velocity_ms;
  const operating = { x: result.inputs.air_velocity_m_s, y: result.inputs.duct_temperature_C };

  const table9 = meta.ode.table9;
  const allY = [...line.t10_C, ...line.t90_C, ...line.logistic_t50_C, ...meta.trials.map((trial) => trial.surface_temp_C),
    ...table9.map((row) => row.table9_C), operating.y].filter((value) => value !== null);
  const yLow = Math.floor((Math.min(...allY) - 10) / 25) * 25;
  const yHigh = Math.ceil((Math.max(...allY) + 10) / 25) * 25;
  const xHigh = Math.max(velocities[velocities.length - 1], operating.x) + 0.2;
  const scale = scales(LINE_CHART, [-0.15, xHigh], [yLow, yHigh]);

  const yStep = yHigh - yLow > 300 ? 50 : 25;
  for (let tick = yLow; tick <= yHigh; tick += yStep) {
    svgElement("line", { x1: LINE_CHART.left, x2: LINE_CHART.width - LINE_CHART.right, y1: scale.y(tick), y2: scale.y(tick), class: "grid" }, svg);
    svgElement("text", { x: LINE_CHART.left - 8, y: scale.y(tick) + 4, "text-anchor": "end" }, svg).textContent = tick;
  }
  for (let tick = 0; tick <= xHigh; tick += 0.5) {
    svgElement("text", { x: scale.x(tick), y: LINE_CHART.height - LINE_CHART.bottom + 18, "text-anchor": "middle" }, svg).textContent = tick;
  }
  svgElement("line", { x1: LINE_CHART.left, x2: LINE_CHART.width - LINE_CHART.right, y1: LINE_CHART.top + scale.plotHeight,
    y2: LINE_CHART.top + scale.plotHeight, class: "axis" }, svg);
  axisLabels(svg, LINE_CHART, scale, "Air velocity (m/s)", "Surface temperature (°C)");

  // 10% to 90% band, then the lines.
  const lowParts = segments(velocities, line.t10_C, scale);
  const highParts = segments(velocities, line.t90_C, scale);
  if (lowParts.length === 1 && highParts.length === 1) {
    svgElement("polygon", { points: [...lowParts[0], ...[...highParts[0]].reverse()].join(" "), fill: "var(--ode-band)" }, svg);
  }
  for (const part of segments(velocities, line.logistic_t50_C, scale)) {
    svgElement("polyline", { points: part.join(" "), fill: "none", stroke: "var(--t50)", "stroke-width": 1.6 }, svg);
  }
  for (const part of segments(velocities, line.t50_C, scale)) {
    svgElement("polyline", { points: part.join(" "), fill: "none", stroke: "var(--ode)", "stroke-width": 3 }, svg);
  }

  // Tested injections.
  for (const trial of meta.trials) {
    const cx = scale.x(trial.velocity_ms);
    const cy = scale.y(trial.surface_temp_C);
    if (trial.ignition) {
      const size = 4;
      svgElement("path", { d: `M${cx - size},${cy - size}L${cx + size},${cy + size}M${cx - size},${cy + size}L${cx + size},${cy - size}`,
        stroke: "var(--fire)", "stroke-width": 1.8 }, svg);
    } else {
      svgElement("circle", { cx, cy, r: 4, fill: "none", stroke: "var(--muted)", "stroke-width": 1.4 }, svg);
    }
  }

  for (const row of table9) {
    if (row.velocity_ms > xHigh) continue;
    svgElement("rect", { x: scale.x(row.velocity_ms) - 4.5, y: scale.y(row.table9_C) - 4.5, width: 9, height: 9, fill: "none",
      stroke: "var(--table9)", "stroke-width": 1.8 }, svg);
  }

  const pointX = scale.x(operating.x);
  const pointY = scale.y(operating.y);
  svgElement("rect", { x: pointX - 7, y: pointY - 7, width: 14, height: 14, fill: "var(--star)", stroke: "var(--card)", "stroke-width": 1.5,
    transform: `rotate(45 ${pointX} ${pointY})` }, svg);
  const nearRight = pointX > LINE_CHART.width * RIGHT_ANCHOR_SHARE;
  svgElement("text", { x: nearRight ? pointX - 12 : pointX + 12, y: pointY + 22, "text-anchor": nearRight ? "end" : "start",
    "font-weight": 600 }, svg).textContent = "operating point";
}

function drawConditions(result) {
  for (const projection of PROJECTIONS) drawProjection(result, projection);
}

// Horizontal extent of a label placed right of a point, or left of it near the right edge so it is not cut off.
function labelBox(x, y, text) {
  const width = text.length * LABEL_CHAR_WIDTH;
  const nearRight = x > PANEL.width * RIGHT_ANCHOR_SHARE;
  const left = nearRight ? x - 9 - width : x + 9;
  return { left, right: left + width, y, nearRight, anchorX: nearRight ? x - 9 : x + 9, text };
}

function placeLabels(svg, boxes) {
  const placed = [];
  for (const box of boxes) {
    while (placed.some((other) => box.left < other.right && other.left < box.right && Math.abs(box.y - other.y) < LABEL_LINE)) {
      box.y -= LABEL_LINE;
    }
    placed.push(box);
    svgElement("text", { x: box.anchorX, y: box.y, "text-anchor": box.nearRight ? "end" : "start", "font-size": 11 }, svg).textContent = box.text;
  }
}

function median(values) {
  const sorted = [...values].sort((first, second) => first - second);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function drawProjection(result, projection) {
  const svg = document.getElementById(projection.id);
  svg.innerHTML = "";
  const scale = scales(PANEL, CONDITIONS_X, projection.domain);
  for (let tick = projection.start; tick <= projection.domain[1]; tick += projection.step) {
    svgElement("line", { x1: PANEL.left, x2: PANEL.width - PANEL.right, y1: scale.y(tick), y2: scale.y(tick), class: "grid" }, svg);
    svgElement("text", { x: PANEL.left - 6, y: scale.y(tick) + 4, "text-anchor": "end" }, svg).textContent = tick;
  }
  for (let tick = 0; tick <= 3.5; tick += 0.5) {
    svgElement("text", { x: scale.x(tick), y: PANEL.height - PANEL.bottom + 18, "text-anchor": "middle" }, svg).textContent = tick;
  }
  svgElement("line", { x1: PANEL.left, x2: PANEL.width - PANEL.right, y1: PANEL.top + scale.plotHeight, y2: PANEL.top + scale.plotHeight, class: "axis" }, svg);
  axisLabels(svg, PANEL, scale, "Air velocity (m/s)", projection.label);

  const probabilities = result.trial_probabilities;
  meta.trials.forEach((trial, index) => {
    svgElement("circle", { cx: scale.x(trial.velocity_ms), cy: scale.y(trial[projection.key]), r: 4.5,
      fill: probabilities ? viridis(probabilities[index]) : "var(--muted)", stroke: "var(--ink)", "stroke-opacity": 0.45, "stroke-width": 0.7 }, svg);
  });

  // One label per test series at its median point, which sits on a real cluster even when a series spans two
  // levels. Series that land on top of each other share a label.
  const bySeries = {};
  for (const trial of meta.trials) (bySeries[trial.series] ??= []).push(trial);
  const labels = [];
  for (const [name, trials] of Object.entries(bySeries).sort()) {
    const x = scale.x(median(trials.map((trial) => trial.velocity_ms)));
    const y = scale.y(median(trials.map((trial) => trial[projection.key]))) - 8;
    const shared = labels.find((label) => Math.abs(label.x - x) < LABEL_MERGE_X && Math.abs(label.y - y) < LABEL_MERGE_Y);
    if (shared) shared.names.push(name);
    else labels.push({ x, y, names: [name] });
  }

  const clamp = (value, [low, high]) => Math.min(Math.max(value, low), high);
  const pointX = scale.x(clamp(result.inputs.air_velocity_m_s, CONDITIONS_X));
  const pointY = scale.y(clamp(result.inputs[projection.input], projection.domain));
  svgElement("rect", { x: pointX - 6, y: pointY - 6, width: 12, height: 12, fill: "var(--star)", stroke: "var(--card)", "stroke-width": 1.5,
    transform: `rotate(45 ${pointX} ${pointY})` }, svg);
  placeLabels(svg, [labelBox(pointX, pointY + 18, "you"), ...labels.map((label) => labelBox(label.x, label.y, label.names.join(", ")))]);
}

function drawCalibration() {
  const svg = document.getElementById("calibration");
  svg.innerHTML = "";
  const scale = scales(PANEL, [0, 1], [0, 1]);
  for (let tick = 0; tick <= 1.0001; tick += 0.25) {
    svgElement("line", { x1: PANEL.left, x2: PANEL.width - PANEL.right, y1: scale.y(tick), y2: scale.y(tick), class: "grid" }, svg);
    svgElement("text", { x: PANEL.left - 6, y: scale.y(tick) + 4, "text-anchor": "end" }, svg).textContent = `${Math.round(tick * 100)}%`;
    svgElement("text", { x: scale.x(tick), y: PANEL.height - PANEL.bottom + 18, "text-anchor": "middle" }, svg).textContent = `${Math.round(tick * 100)}%`;
  }
  svgElement("line", { x1: scale.x(0), y1: scale.y(0), x2: scale.x(1), y2: scale.y(1), stroke: "var(--muted)", "stroke-dasharray": "5 4" }, svg);
  axisLabels(svg, PANEL, scale, "Mean predicted chance (held out)", "Observed fraction igniting");
  const sets = [[meta.calibration, "var(--t50)", -8], [meta.ode.calibration, "var(--ode)", 16]];
  for (const [bins, colour, labelOffset] of sets) {
    for (const bin of bins) {
      const cx = scale.x(bin.mean_predicted);
      const cy = scale.y(bin.observed_fraction);
      svgElement("circle", { cx, cy, r: 4 + Math.sqrt(bin.n) * 1.6, fill: colour, "fill-opacity": 0.75, stroke: "var(--card)", "stroke-width": 1.5 }, svg);
      svgElement("text", { x: cx + 10, y: cy + labelOffset, "font-size": 11 }, svg).textContent = bin.n;
    }
  }
}

function showFolds() {
  const body = document.getElementById("fold-rows");
  body.innerHTML = "";
  for (const fold of meta.folds) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${fold.series}</td><td>${fold.n}</td><td>${fold.fires}</td><td>${fold.brier.toFixed(3)}</td>
      <td>${fold.brier_surface_only.toFixed(3)}</td><td>${fold.brier_ode.toFixed(3)}</td><td>${fold.brier_constant.toFixed(3)}</td>`;
    body.appendChild(tr);
  }
}

async function calculate(event) {
  if (event) event.preventDefault();
  const button = form.querySelector("button");
  const errorBox = document.getElementById("form-error");
  button.disabled = true;
  errorBox.hidden = true;
  try {
    const response = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readInputs()) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Request failed");
    showResult(result);
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
  }
}

form.addEventListener("submit", calculate);
form.addEventListener("input", updateHints);
loadMeta().then(() => calculate());
