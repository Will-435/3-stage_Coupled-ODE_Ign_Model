// Front end for the GAMM back end (server.py). It only collects inputs, calls the API and draws the answer;
// every number comes from the back end.

const form = document.getElementById("inputs");
const SVG_NS = "http://www.w3.org/2000/svg";
const CHART = { width: 640, height: 360, left: 56, right: 16, top: 16, bottom: 44 };
const STATUS_TEXT = {
  interpolation: "Well supported: close to several tested runs.",
  weak: "Weakly supported: only loosely covered by tested runs. Treat with caution.",
  extrapolation: "Extrapolation: no tested runs near these conditions. Do not rely on these numbers.",
  refused: "Refused: the model cannot give a reliable threshold here.",
};

function fahrenheitToCelsius(value) {
  return (value - 32) * 5 / 9;
}

function formatTemperature(fahrenheit) {
  if (fahrenheit === null || fahrenheit === undefined) return "–";
  return `${Math.round(fahrenheit)} °F <span class="small">(${Math.round(fahrenheitToCelsius(fahrenheit))} °C)</span>`;
}

function formatPercent(probability) {
  if (probability === null || probability === undefined) return "–";
  const percent = probability * 100;
  if (percent < 0.1) return "<0.1%";
  return `${percent < 10 ? percent.toFixed(1) : Math.round(percent)}%`;
}

function fillSelect(select, options) {
  select.innerHTML = "";
  for (const option of options) {
    const element = document.createElement("option");
    element.value = option.value ?? option;
    element.textContent = option.label ?? option;
    select.appendChild(element);
  }
}

async function loadMeta() {
  const response = await fetch("/api/meta");
  const meta = await response.json();
  fillSelect(document.getElementById("fluid"), meta.fluids);
  fillSelect(document.getElementById("mode"), meta.modes);
  fillSelect(document.getElementById("article"), meta.articles);
  for (const [name, value] of Object.entries(meta.defaults)) {
    form.elements[name].value = value;
  }
  const badge = document.getElementById("source-badge");
  if (meta.meta.synthetic) {
    badge.textContent = "Synthetic data: demo numbers, not real thresholds";
    badge.classList.add("warn");
  } else {
    badge.textContent = `Data: ${meta.meta.input_csv}`;
  }
  const weights = Object.entries(meta.weights).map(([link, weight]) => `${link} ${Math.round(weight * 100)}%`).join(", ");
  document.getElementById("model-note").textContent =
    `Model: ${meta.meta.model}, ${meta.meta.effect_scale} scale, fitted to ${meta.meta.n_injections} injections in ` +
    `${meta.meta.n_runs} runs (${meta.meta.input_csv}). Links averaged by stacking weight: ${weights}. ` +
    `Exported ${meta.meta.exported}.`;
}

function readInputs() {
  const values = Object.fromEntries(new FormData(form).entries());
  for (const name of ["vel_fts", "air_press_psia", "air_temp_F", "fluid_temp_F", "surface_temp_F"]) {
    values[name] = Number(values[name]);
  }
  return values;
}

function showStatus(result) {
  const box = document.getElementById("status");
  const state = result.refused ? "refused" : result.support_label;
  box.className = `card status ${state}`;
  const distance = result.support_nearest_dist === null ? "no tested runs for this fluid and leak type"
    : `nearest tested run at scaled distance ${result.support_nearest_dist.toFixed(2)}, ${result.support_runs_within_1} run(s) within 1`;
  const messages = result.messages.length ? `<ul>${result.messages.map((message) => `<li>${message}</li>`).join("")}</ul>` : "";
  box.innerHTML = `${STATUS_TEXT[state]} <span class="small">(${distance})</span>${messages}`;
}

function showMetrics(result) {
  document.getElementById("p-ign").textContent = formatPercent(result.p_ign_med);
  document.getElementById("p-ign-note").textContent =
    `Median estimate. Could be as high as ${formatPercent(result.p_ign_ub95)} (95% upper bound).`;
  const margin = result.lowest_lower_bound_F === null ? null : result.lowest_lower_bound_F - result.query.surface_temp_F;
  const marginElement = document.getElementById("margin");
  marginElement.textContent = margin === null ? "–" : `${margin >= 0 ? "" : "−"}${Math.abs(Math.round(margin))} °F`;
  document.getElementById("margin-note").textContent = margin === null ? ""
    : margin >= 0 ? "Surface is below every lower bound in the table."
    : "Surface is hotter than at least one lower bound.";
}

function showTable(result) {
  const body = document.getElementById("threshold-rows");
  body.innerHTML = "";
  for (const row of result.thresholds) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>T<sub>${row.label.slice(1)}</sub> <span class="small">(${formatPercent(row.q)} chance)</span></td>
      <td>${formatTemperature(row.med_F)}</td><td>${formatTemperature(row.lb95_F)}</td>
      <td class="small">${row.status}</td>`;
    body.appendChild(tr);
  }
}

function svgElement(name, attributes, parent) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent.appendChild(element);
  return element;
}

function drawChart(result) {
  const svg = document.getElementById("chart");
  svg.innerHTML = "";
  const curve = result.curve;
  const series = [
    { values: curve.T50_med_F, colour: "var(--t50)", width: 2, dash: "" },
    { values: curve.T10_med_F, colour: "var(--t10)", width: 2, dash: "6 4" },
    { values: curve.T01_lb95_F, colour: "var(--t01)", width: 3, dash: "" },
  ];
  const all = series.flatMap((line) => line.values).filter((value) => value !== null).concat([result.query.surface_temp_F]);
  const yMin = Math.floor((Math.min(...all) - 25) / 50) * 50;
  const yMax = Math.ceil((Math.max(...all) + 25) / 50) * 50;
  const xMax = curve.vel_fts[curve.vel_fts.length - 1];
  const plotWidth = CHART.width - CHART.left - CHART.right;
  const plotHeight = CHART.height - CHART.top - CHART.bottom;
  const x = (value) => CHART.left + (value / xMax) * plotWidth;
  const y = (value) => CHART.top + (1 - (value - yMin) / (yMax - yMin)) * plotHeight;

  // Shade velocities where the support label is extrapolation.
  const step = curve.vel_fts[1] - curve.vel_fts[0];
  curve.support.forEach((label, index) => {
    if (label !== "extrapolation") return;
    const start = Math.max(0, curve.vel_fts[index] - step / 2);
    const end = Math.min(xMax, curve.vel_fts[index] + step / 2);
    svgElement("rect", { x: x(start), y: CHART.top, width: x(end) - x(start), height: plotHeight, fill: "var(--shade)" }, svg);
  });

  for (let tick = yMin; tick <= yMax; tick += 50) {
    svgElement("line", { x1: CHART.left, x2: CHART.width - CHART.right, y1: y(tick), y2: y(tick), class: "grid" }, svg);
    svgElement("text", { x: CHART.left - 8, y: y(tick) + 4, "text-anchor": "end" }, svg).textContent = tick;
  }
  for (let tick = 0; tick <= xMax; tick += 3) {
    svgElement("text", { x: x(tick), y: CHART.height - CHART.bottom + 18, "text-anchor": "middle" }, svg).textContent = tick;
  }
  svgElement("line", { x1: CHART.left, x2: CHART.width - CHART.right, y1: CHART.top + plotHeight, y2: CHART.top + plotHeight, class: "axis" }, svg);
  svgElement("text", { x: CHART.left + plotWidth / 2, y: CHART.height - 6, "text-anchor": "middle" }, svg).textContent = "Air velocity (ft/s)";
  svgElement("text", { x: 14, y: CHART.top + plotHeight / 2, transform: `rotate(-90 14 ${CHART.top + plotHeight / 2})`, "text-anchor": "middle" }, svg)
    .textContent = "Surface temperature (°F)";

  for (const line of series) {
    const points = curve.vel_fts.map((velocity, index) => [velocity, line.values[index]]).filter(([, value]) => value !== null);
    svgElement("polyline", { points: points.map(([velocity, value]) => `${x(velocity)},${y(value)}`).join(" "), fill: "none",
      stroke: line.colour, "stroke-width": line.width, "stroke-dasharray": line.dash }, svg);
  }

  const above = result.lowest_lower_bound_F !== null && result.query.surface_temp_F >= result.lowest_lower_bound_F;
  const pointX = x(Math.min(result.query.vel_fts, xMax));
  const pointY = y(result.query.surface_temp_F);
  svgElement("circle", { cx: pointX, cy: pointY, r: 6, fill: above ? "var(--t01)" : "var(--ink)", stroke: "var(--card)", "stroke-width": 2 }, svg);
  svgElement("text", { x: pointX + 9, y: pointY - 8 }, svg).textContent = "operating point";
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
    showStatus(result);
    showMetrics(result);
    showTable(result);
    drawChart(result);
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
  }
}

form.addEventListener("submit", calculate);
loadMeta().then(() => calculate());
