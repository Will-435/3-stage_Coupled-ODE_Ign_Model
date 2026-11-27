// Comparison charts from the final-optimisation dashboard, rebuilt with ODE3 as the physical model and with the
// Bayesian 95% credible bands drawn on them:
//   A  boundaries: surface temperature against air speed (ODE3 and logistic at 50%, Table 9, fixed 200 C screen)
//   B  screening: missed fires and false flags on held-out groups, for each screening policy
//   C  probability: ignition probability against surface temperature at the selected air conditions
// Plain SVG strings with a hover layer. Colours come from CSS tokens (validated in css/styles.css).

(function (root) {
  'use strict';

  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const fmt = (x, d) => Number.isFinite(x) ? x.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }) : '–';
  const pct = x => Number.isFinite(x) ? fmt(100 * x, 1) + '%' : '–';

  function linear(d0, d1, r0, r1) { return v => r0 + (v - d0) * (r1 - r0) / (d1 - d0); }

  function niceTicks(lo, hi, count) {
    const raw = (hi - lo) / count;
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const unit = raw / power;
    const step = (unit < 1.5 ? 1 : unit < 3.5 ? 2 : unit < 7.5 ? 5 : 10) * power;
    const ticks = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) { ticks.push(Number(v.toFixed(10))); }
    return ticks;
  }

  function linePath(xs, ys, X, Y) {
    let d = '', open = false;
    xs.forEach((x, i) => {
      const y = ys[i];
      if (!Number.isFinite(x) || !Number.isFinite(y)) { open = false; return; }
      d += `${open ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)} `;
      open = true;
    });
    return d;
  }

  // Closed band between two curves sampled at the same points (skips points where either edge is missing)
  function bandPath(xLo, yLo, xHi, yHi, X, Y) {
    const keep = [];
    for (let i = 0; i < xLo.length; i++) {
      if ([xLo[i], yLo[i], xHi[i], yHi[i]].every(Number.isFinite)) { keep.push(i); }
    }
    if (keep.length < 2) { return ''; }
    let d = '';
    keep.forEach((i, k) => { d += `${k ? 'L' : 'M'}${X(xLo[i]).toFixed(1)} ${Y(yLo[i]).toFixed(1)} `; });
    keep.slice().reverse().forEach(i => { d += `L${X(xHi[i]).toFixed(1)} ${Y(yHi[i]).toFixed(1)} `; });
    return d + 'Z';
  }

  function axes(svgParts, opts) {
    const { X, Y, xTicks, yTicks, left, right, top, bottom, xLabel, yLabel, xFormat, yFormat } = opts;
    svgParts.push('<g class="axis">');
    for (const t of yTicks) {
      svgParts.push(`<line x1="${left}" x2="${right}" y1="${Y(t)}" y2="${Y(t)}"></line>`);
      svgParts.push(`<text x="${left - 7}" y="${Y(t) + 4}" text-anchor="end">${yFormat(t)}</text>`);
    }
    for (const t of xTicks) {
      svgParts.push(`<text x="${X(t)}" y="${bottom + 16}" text-anchor="middle">${xFormat(t)}</text>`);
    }
    svgParts.push(`<text x="${(left + right) / 2}" y="${bottom + 34}" text-anchor="middle" class="axis-title">${xLabel}</text>`);
    svgParts.push(`<text transform="translate(14 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle" class="axis-title">${yLabel}</text>`);
    svgParts.push('</g>');
  }

  function attachTip(container, svgSelector, onMove) {
    const tip = container.querySelector('.tooltip');
    const svg = container.querySelector(svgSelector);
    svg.addEventListener('mousemove', event => {
      const rect = svg.getBoundingClientRect();
      const html = onMove(event, rect);
      if (!html) { tip.hidden = true; return; }
      tip.innerHTML = html;
      tip.hidden = false;
      const mx = event.clientX - rect.left, my = event.clientY - rect.top;
      const leftPos = mx + 16 + tip.offsetWidth > rect.width ? mx - tip.offsetWidth - 16 : mx + 16;
      tip.style.left = Math.max(0, Math.min(leftPos, rect.width - tip.offsetWidth)) + 'px';
      tip.style.top = Math.max(0, Math.min(my - tip.offsetHeight / 2, rect.height - tip.offsetHeight)) + 'px';
    });
    svg.addEventListener('mouseleave', () => { tip.hidden = true; const c = svg.querySelector('.cursor'); if (c) { c.setAttribute('visibility', 'hidden'); } });
  }

  const row = (k, v) => `<div class="row"><span class="key">${k}</span><span>${v}</span></div>`;

  // ---------------------------------------------------------------- A: boundaries

  function boundaryChart(container, data) {
    const { bounds, cond, table9, table9Valid, maxTestedU } = data;
    const W = Math.max(360, container.clientWidth), H = 360;
    const left = 52, right = W - 16, top = 14, bottom = H - 46;
    const v = bounds.velocities;
    const allT = [200, cond.T_s_C, ...bounds.ode.lo, ...bounds.ode.hi, ...bounds.logistic.lo, ...bounds.logistic.hi,
      ...(table9Valid ? table9.map(t => t.mhsit_C) : [])].filter(Number.isFinite);
    const xLo = Math.floor((Math.min(...allT) - 30) / 50) * 50, xHi = Math.ceil((Math.max(...allT) + 30) / 50) * 50;
    const yHi = v[v.length - 1];
    const X = linear(xLo, xHi, left, right), Y = linear(0, yHi, bottom, top);
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Ignition boundaries: surface temperature against air speed">`];
    // beyond the tested air speeds
    if (maxTestedU < yHi) {
      parts.push(`<rect x="${left}" y="${Y(yHi)}" width="${right - left}" height="${Y(maxTestedU) - Y(yHi)}" class="beyond"></rect>`);
      parts.push(`<text x="${right - 6}" y="${Y(yHi) + 14}" text-anchor="end" class="beyond-label">Beyond the tested air speeds (no trials)</text>`);
    }
    axes(parts, { X, Y, xTicks: niceTicks(xLo, xHi, 7), yTicks: niceTicks(0, yHi, 5), left, right, top, bottom,
      xLabel: 'Surface temperature (°C)', yLabel: 'Air velocity (m/s)', xFormat: t => fmt(t, 0), yFormat: t => fmt(t, 1) });
    parts.push(`<line x1="${X(200)}" x2="${X(200)}" y1="${top}" y2="${bottom}" stroke="${css('--muted-line')}" stroke-width="2" stroke-dasharray="2 4"></line>`);
    // credible bands, then the 50% lines
    parts.push(`<path d="${bandPath(bounds.logistic.lo, v, bounds.logistic.hi, v, X, Y)}" fill="${css('--logistic')}" opacity="0.16"></path>`);
    parts.push(`<path d="${bandPath(bounds.ode.lo, v, bounds.ode.hi, v, X, Y)}" fill="${css('--ode')}" opacity="0.2"></path>`);
    parts.push(`<path d="${linePath(bounds.logistic.med, v, X, Y)}" fill="none" stroke="${css('--logistic')}" stroke-width="2.2" stroke-dasharray="7 5"></path>`);
    parts.push(`<path d="${linePath(bounds.ode.med, v, X, Y)}" fill="none" stroke="${css('--ode')}" stroke-width="2.6"></path>`);
    if (table9Valid) {
      parts.push(`<path d="${linePath(table9.map(t => t.mhsit_C), table9.map(t => t.velocity_m_s), X, Y)}" fill="none" stroke="${css('--table9')}" stroke-width="2"></path>`);
      for (const t of table9) {
        parts.push(`<circle cx="${X(t.mhsit_C)}" cy="${Y(t.velocity_m_s)}" r="4.5" fill="${css('--table9')}" stroke="${css('--surface-1')}" stroke-width="1.5"></circle>`);
      }
    }
    const ox = X(cond.T_s_C), oy = Y(Math.min(cond.U, yHi));
    parts.push(`<rect x="${ox - 6}" y="${oy - 6}" width="12" height="12" transform="rotate(45 ${ox} ${oy})" fill="${css('--text-primary')}" stroke="${css('--surface-1')}" stroke-width="1.5"></rect>`);
    parts.push(`<line class="cursor" x1="${left}" x2="${right}" y1="0" y2="0" visibility="hidden"></line>`);
    parts.push(`<rect class="hover-area" x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" fill="transparent"></rect></svg>`);
    container.innerHTML = parts.join('') + '<div class="tooltip" hidden></div>';
    attachTip(container, 'svg', (event, rect) => {
      const vy = (event.clientY - rect.top) * H / rect.height;
      if (vy < top || vy > bottom) { return null; }
      const query = (bottom - vy) / (bottom - top) * yHi;
      let i = 0;
      for (let k = 1; k < v.length; k++) { if (Math.abs(v[k] - query) < Math.abs(v[i] - query)) { i = k; } }
      const cursor = container.querySelector('.cursor');
      cursor.setAttribute('y1', Y(v[i])); cursor.setAttribute('y2', Y(v[i])); cursor.setAttribute('visibility', 'visible');
      let html = row('Air velocity', `${fmt(v[i], 2)} m/s`) +
        row('ODE3, P = 50%', `${fmt(bounds.ode.med[i], 0)} °C (95%: ${fmt(bounds.ode.lo[i], 0)}–${fmt(bounds.ode.hi[i], 0)})`) +
        row('Logistic, P = 50%', `${fmt(bounds.logistic.med[i], 0)} °C (95%: ${fmt(bounds.logistic.lo[i], 0)}–${fmt(bounds.logistic.hi[i], 0)})`);
      if (v[i] > maxTestedU) { html += row('Data', 'beyond the tested air speeds'); }
      return html;
    });
  }

  // ---------------------------------------------------------------- B: screening

  function screeningChart(container, screening) {
    const rows = screening.rows;
    const W = Math.max(340, container.clientWidth), H = 46 * rows.length + 56;
    const left = 168, right = W - 40, top = 10, bottom = H - 40;
    const xMax = Math.max(...rows.map(r => Math.max(r.missed, r.false_flags))) * 1.08 + 1;
    const X = linear(0, xMax, left, right);
    const rowH = (bottom - top) / rows.length;
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Missed fires and false flags for each screening policy">`];
    parts.push('<g class="axis">');
    for (const t of niceTicks(0, xMax, 6)) {
      parts.push(`<line x1="${X(t)}" x2="${X(t)}" y1="${top}" y2="${bottom}"></line>`);
      parts.push(`<text x="${X(t)}" y="${bottom + 16}" text-anchor="middle">${fmt(t, 0)}</text>`);
    }
    parts.push(`<text x="${(left + right) / 2}" y="${bottom + 34}" text-anchor="middle" class="axis-title">Number of trials (held out)</text>`);
    parts.push('</g>');
    rows.forEach((r, i) => {
      const y0 = top + i * rowH;
      parts.push(`<text x="${left - 10}" y="${y0 + rowH / 2 + 4}" text-anchor="end" class="bar-label">${r.label}</text>`);
      [['missed', '--bar-missed', 0.16], ['false_flags', '--bar-false', 0.52]].forEach(([key, color, offset]) => {
        const y = y0 + rowH * offset, h = rowH * 0.32, value = r[key];
        parts.push(`<rect x="${left}" y="${y}" width="${Math.max(0, X(value) - left - 1)}" height="${h}" rx="2" fill="${css(color)}" data-i="${i}"></rect>`);
        parts.push(`<text x="${X(value) + 5}" y="${y + h / 2 + 4}" class="bar-value">${value}</text>`);
      });
    });
    parts.push('</svg>');
    container.innerHTML = parts.join('') + '<div class="tooltip" hidden></div>';
    attachTip(container, 'svg', event => {
      const target = event.target.closest('rect[data-i]');
      if (!target) { return null; }
      const r = rows[Number(target.dataset.i)];
      return `<div class="tip-title">${r.label}</div>` + row('Fires detected', `${r.detected} of ${r.detected + r.missed}`) +
        row('Missed fires', r.missed) + row('False flags', r.false_flags);
    });
  }

  // ---------------------------------------------------------------- C: probability

  function probabilityChart(container, data) {
    const { sweep, cond, trials } = data;
    const W = Math.max(340, container.clientWidth), H = 330;
    const left = 52, right = W - 16, top = 14, bottom = H - 46;
    const t = sweep.temps;
    const X = linear(t[0], t[t.length - 1], left, right), Y = linear(0, 1, bottom, top);
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Ignition probability against surface temperature">`];
    axes(parts, { X, Y, xTicks: niceTicks(t[0], t[t.length - 1], 8), yTicks: [0, 0.25, 0.5, 0.75, 1], left, right, top, bottom,
      xLabel: 'Surface temperature (°C)', yLabel: 'Ignition probability', xFormat: v => fmt(v, 0), yFormat: v => fmt(100 * v, 0) + '%' });
    parts.push(`<path d="${bandPath(t, sweep.logistic.lo, t, sweep.logistic.hi, X, Y)}" fill="${css('--logistic')}" opacity="0.16"></path>`);
    parts.push(`<path d="${bandPath(t, sweep.ode.lo, t, sweep.ode.hi, X, Y)}" fill="${css('--ode')}" opacity="0.2"></path>`);
    parts.push(`<path d="${linePath(t, sweep.logistic.med, X, Y)}" fill="none" stroke="${css('--logistic')}" stroke-width="2.2" stroke-dasharray="7 5"></path>`);
    parts.push(`<path d="${linePath(t, sweep.ode.med, X, Y)}" fill="none" stroke="${css('--ode')}" stroke-width="2.6"></path>`);
    // trials near the selected air speed: fires along the top, non-fires along the bottom
    for (const tr of trials) {
      if (tr.T_s_C < t[0] || tr.T_s_C > t[t.length - 1]) { continue; }
      const y = tr.fire ? Y(1) + 7 : Y(0) - 7;
      parts.push(`<circle cx="${X(tr.T_s_C)}" cy="${y}" r="3.4" fill="${tr.fire ? css('--text-primary') : 'none'}" stroke="${css('--text-primary')}" stroke-width="1.2" opacity="0.75"></circle>`);
    }
    if (cond.T_s_C >= t[0] && cond.T_s_C <= t[t.length - 1]) {
      parts.push(`<line x1="${X(cond.T_s_C)}" x2="${X(cond.T_s_C)}" y1="${top}" y2="${bottom}" stroke="${css('--text-secondary')}" stroke-width="1.5" stroke-dasharray="4 4"></line>`);
      parts.push(`<text x="${X(cond.T_s_C) + 5}" y="${top + 26}" class="marker-label">Your surface ${fmt(cond.T_s_C, 0)} °C</text>`);
    }
    parts.push(`<line class="cursor" x1="0" x2="0" y1="${top}" y2="${bottom}" visibility="hidden"></line>`);
    parts.push(`<rect class="hover-area" x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" fill="transparent"></rect></svg>`);
    container.innerHTML = parts.join('') + '<div class="tooltip" hidden></div>';
    attachTip(container, 'svg', (event, rect) => {
      const vx = (event.clientX - rect.left) * W / rect.width;
      if (vx < left || vx > right) { return null; }
      const query = t[0] + (vx - left) / (right - left) * (t[t.length - 1] - t[0]);
      let i = 0;
      for (let k = 1; k < t.length; k++) { if (Math.abs(t[k] - query) < Math.abs(t[i] - query)) { i = k; } }
      const cursor = container.querySelector('.cursor');
      cursor.setAttribute('x1', X(t[i])); cursor.setAttribute('x2', X(t[i])); cursor.setAttribute('visibility', 'visible');
      return row('Surface', `${fmt(t[i], 0)} °C`) +
        row('ODE3', `${pct(sweep.ode.med[i])} (95%: ${pct(sweep.ode.lo[i])}–${pct(sweep.ode.hi[i])})`) +
        row('Logistic', `${pct(sweep.logistic.med[i])} (95%: ${pct(sweep.logistic.lo[i])}–${pct(sweep.logistic.hi[i])})`);
    });
  }

  // ---------------------------------------------------------------- Bayesian: ignition temperature at P = 50%, 10%, 1%

  function ignitionLinesChart(container, data) {
    const { lines, maxTestedU } = data;
    const v = lines.velocities;
    const W = Math.max(600, container.clientWidth), H = 330;
    const left = 56, gap = 26, top = 30, bottom = H - 46, rightEdge = W - 12;
    const panelW = (rightEdge - left - 2 * gap) / 3;
    const allT = [200, ...lines.lines.flatMap(l => [...l.lo, ...l.hi])].filter(Number.isFinite);
    const yLo = 0, yHi = Math.ceil((Math.max(...allT) + 40) / 200) * 200;
    const Y = linear(yLo, yHi, bottom, top);
    const uTop = v[v.length - 1];
    const parts = [`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Surface temperature for ignition probabilities of 50%, 10% and 1%, against air speed">`];
    // shared y axis labels on the left
    parts.push('<g class="axis">');
    for (const t of niceTicks(yLo, yHi, 6)) {
      parts.push(`<text x="${left - 7}" y="${Y(t) + 4}" text-anchor="end">${fmt(t, 0)}</text>`);
    }
    parts.push(`<text transform="translate(14 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle" class="axis-title">Surface temperature (°C)</text>`);
    parts.push('</g>');
    const panels = [];
    lines.lines.forEach((line, k) => {
      const x0 = left + k * (panelW + gap), x1 = x0 + panelW;
      const X = linear(0, uTop, x0, x1);
      panels.push({ x0, x1, X, line });
      parts.push(`<text x="${x0}" y="${top - 12}" class="panel-title">Surface temperature for P = ${fmt(100 * line.p, 0)}%</text>`);
      if (maxTestedU < uTop) {
        parts.push(`<rect x="${X(maxTestedU)}" y="${top}" width="${x1 - X(maxTestedU)}" height="${bottom - top}" class="beyond"></rect>`);
      }
      parts.push('<g class="axis">');
      for (const t of niceTicks(yLo, yHi, 6)) { parts.push(`<line x1="${x0}" x2="${x1}" y1="${Y(t)}" y2="${Y(t)}"></line>`); }
      for (const t of niceTicks(0, uTop, 4)) {
        parts.push(`<line x1="${X(t)}" x2="${X(t)}" y1="${top}" y2="${bottom}"></line>`);
        parts.push(`<text x="${X(t)}" y="${bottom + 16}" text-anchor="middle">${fmt(t, 1)}</text>`);
      }
      parts.push(`<text x="${(x0 + x1) / 2}" y="${bottom + 34}" text-anchor="middle" class="axis-title">Air velocity (m/s)</text>`);
      parts.push('</g>');
      parts.push(`<line x1="${x0}" x2="${x1}" y1="${Y(200)}" y2="${Y(200)}" stroke="${css('--muted-line')}" stroke-width="1.6" stroke-dasharray="6 4"></line>`);
      if (k === 0) { parts.push(`<text x="${x0 + 6}" y="${Y(200) - 6}" class="marker-label">Fixed 200 °C screen</text>`); }
      parts.push(`<path d="${bandPath(v, line.lo, v, line.hi, X, Y)}" fill="${css('--ode')}" opacity="0.22"></path>`);
      parts.push(`<path d="${linePath(v, line.med, X, Y)}" fill="none" stroke="${css('--ode')}" stroke-width="2.6"></path>`);
      parts.push(`<line class="cursor" data-panel="${k}" x1="0" x2="0" y1="${top}" y2="${bottom}" visibility="hidden"></line>`);
    });
    parts.push(`<rect class="hover-area" x="${left}" y="${top}" width="${rightEdge - left}" height="${bottom - top}" fill="transparent"></rect></svg>`);
    container.innerHTML = parts.join('') + '<div class="tooltip" hidden></div>';
    attachTip(container, 'svg', (event, rect) => {
      const vx = (event.clientX - rect.left) * W / rect.width;
      const panel = panels.find(pn => vx >= pn.x0 && vx <= pn.x1);
      container.querySelectorAll('.cursor').forEach(c => c.setAttribute('visibility', 'hidden'));
      if (!panel) { return null; }
      const query = (vx - panel.x0) / (panel.x1 - panel.x0) * uTop;
      let i = 0;
      for (let k = 1; k < v.length; k++) { if (Math.abs(v[k] - query) < Math.abs(v[i] - query)) { i = k; } }
      const cursor = container.querySelector(`.cursor[data-panel="${panels.indexOf(panel)}"]`);
      cursor.setAttribute('x1', panel.X(v[i])); cursor.setAttribute('x2', panel.X(v[i])); cursor.setAttribute('visibility', 'visible');
      const l = panel.line;
      return `<div class="tip-title">P = ${fmt(100 * l.p, 0)}%</div>` + row('Air velocity', `${fmt(v[i], 2)} m/s`) +
        row('Median', `${fmt(l.med[i], 0)} °C`) + row('95% band', `${fmt(l.lo[i], 0)}–${fmt(l.hi[i], 0)} °C`) +
        (v[i] > maxTestedU ? row('Data', 'beyond the tested air speeds') : '');
    });
  }

  root.MCICharts = { boundaryChart, screeningChart, probabilityChart, ignitionLinesChart };
})(typeof window !== 'undefined' ? window : globalThis);
