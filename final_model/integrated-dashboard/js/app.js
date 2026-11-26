// Dashboard wiring: read the inputs, run the Monte Carlo rig, and draw the flow lines, size histogram and tables.

(function () {
  'use strict';

  const sim = window.MCISim;
  const model = window.MCIModel;
  const bayes = window.MCIBayes;
  const charts = window.MCICharts;
  const DATA = window.MCI_DATA;
  const P = window.MCI_PARAMS;
  const OUT = sim.OUTCOMES;
  const form = document.getElementById('controls');
  const runButton = document.getElementById('run');
  const statusLine = document.getElementById('status');
  const progressBar = document.getElementById('progress-bar');
  const canvas = document.getElementById('flow');
  const tip = document.getElementById('flow-tip');
  const Z_5 = 1.6448536269514722;

  // Outcome groups: the two that matter get hues (validated), every kind of miss is the recessive grey.
  const GROUPS = [
    { key: 'ignited', label: 'Hit and ignited', members: [OUT.IGNITED], colorVar: '--ignited', dashed: false, width: 1.7 },
    { key: 'hit', label: 'Hit, did not ignite', members: [OUT.HIT], colorVar: '--hit', dashed: false, width: 1.2 },
    { key: 'missed', label: 'Missed the surface', members: [OUT.PASSED, OUT.STUCK, OUT.AIRBORNE, OUT.EVAPORATED],
      colorVar: '--missed', dashed: true, width: 1.0 },
  ];
  const groupOf = outcome => GROUPS.find(g => g.members.includes(outcome));

  let lastResult = null;
  let lastBayes = null;          // credible intervals and comparison-chart data for the last run
  let drawn = [];          // [{parcel, px: Float32Array}] in canvas pixels, for hover
  let overlay = null;
  let smdEdited = false;

  // ------------------------------------------------------------------ helpers

  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const fmt = (x, digits) => Number.isFinite(x) ? x.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits }) : '–';
  const pct = x => Number.isFinite(x) ? (x >= 0.995 || x < 0.005 ? fmt(100 * x, 1) : fmt(100 * x, 1)) + '%' : '–';
  const toC = K => K - P.constants.ZERO_C_IN_K;

  function readConfig() {
    const data = new FormData(form);
    const num = name => Number(data.get(name));
    return {
      fuel: data.get('fuel'), U: num('U'), p_kPa: num('p_kPa'), T_a_C: num('T_a_C'), T_f_C: num('T_f_C'),
      T_s_C: num('T_s_C'), L: num('L'), h: num('h'), y_leak: num('y_leak'),
      launch_speed: num('launch_speed'), half_angle_deg: num('half_angle_deg'), distribution: data.get('distribution'),
      smd_um: num('smd_um'), rr_a: num('rr_a'), rr_b: num('rr_b'), G: num('G'),
      turbulence_intensity: num('turbulence_intensity'), eddy_length: num('eddy_length'), scatter: data.get('scatter'),
      n: Math.round(num('n')), n_draw: Math.round(num('n_draw')), seed: Math.round(num('seed')),
    };
  }

  const defaults = {};
  for (const element of form.elements) { if (element.name) { defaults[element.name] = element.value; } }

  function showDistributionFields() {
    const kind = form.elements.distribution.value;
    for (const element of form.querySelectorAll('[data-show]')) { element.hidden = element.dataset.show !== kind; }
  }

  // ------------------------------------------------------------------ run

  async function runSimulation(event) {
    if (event) { event.preventDefault(); }
    if (!form.reportValidity()) { return; }
    const cfg = readConfig();
    runButton.disabled = true;
    statusLine.textContent = 'Running…';
    const started = performance.now();
    try {
      const result = await sim.run(cfg, fraction => { progressBar.style.width = (100 * fraction).toFixed(1) + '%'; });
      lastResult = result;
      lastBayes = null;
      render(result);
      statusLine.textContent = 'Working out the Bayesian uncertainty…';
      await new Promise(resolve => setTimeout(resolve, 20));
      lastBayes = computeBayes(result);
      render(result);
      statusLine.textContent = `${cfg.n.toLocaleString()} droplets and ${lastBayes.interval.draws} posterior draws in ` +
        `${((performance.now() - started) / 1000).toFixed(2)} s`;
    } catch (error) {
      statusLine.textContent = 'Simulation failed: ' + error.message;
      console.error(error);
    } finally {
      runButton.disabled = false;
    }
  }

  // ------------------------------------------------------------------ summary tiles, legend and table

  function render(result) {
    renderTiles(result);
    renderLegend(result);
    drawFlow(result);
    renderHistogram(result);
    renderTable(result);
    if (lastBayes) { renderBayes(lastBayes); renderComparisons(lastBayes); }
    const fit = result.fit;
    document.getElementById('model-note').textContent =
      `ODE3 ${result.cfg.fuel} fit: k_s = ${fmt(fit.k_s, 2)} 1/s, k_g = ${fmt(fit.k_g, 3)} 1/s, t_g0 = ${fmt(fit.t_g0, 2)} s, ` +
      `b = ${fmt(fit.b_g, 3)}, σ = ${fmt(fit.sigma, 1)} K (${fit.source}, held-out Brier ${fmt(fit.held_out_brier, 3)}).`;
  }

  function renderTiles(result) {
    const cfg = result.cfg;
    const ignited = result.counts[OUT.IGNITED];
    const minC = result.minMHSIT_C;
    const tiles = [
      { label: 'Leak event ignites', value: pct(result.pEvent), tone: 'red',
        sub: lastBayes
          ? `Fitted value. 95% credible ${pct(lastBayes.interval.pEvent.lo)}–${pct(lastBayes.interval.pEvent.hi)}, median ${pct(lastBayes.interval.pEvent.med)} · ${lastBayes.support.sparse ? 'sparse data here' : 'supported by the data'}`
          : 'ODE3 probability for the most ignitable droplet. Any ignition counts as failure' },
      { label: 'Droplets ignited', value: ignited.toLocaleString(), tone: 'orange',
        sub: `of ${cfg.n.toLocaleString()} · expected ${fmt(result.expectedIgnitions, 1)} · ${result.ignitedViaFloor.toLocaleString()} arrived along the floor` },
      { label: 'Reached the hot surface', value: pct(result.hits / cfg.n), tone: 'blue',
        sub: `${result.hits.toLocaleString()} droplets, ${result.hitsViaFloor.toLocaleString()} of them slid along the floor` },
      { label: 'Lowest droplet MHSIT', value: minC === null ? '–' : `${fmt(minC, 0)} °C`, tone: 'violet',
        sub: minC === null ? 'No droplet reached the surface' : `5% point ${fmt(minC - Z_5 * result.sigma, 0)} °C · σ ${fmt(result.sigma, 1)} K` },
      { label: 'Gas time next to the wall', value: `${fmt(result.gasTime, 2)} s`, tone: 'aqua',
        sub: `t_g0 / (1 + b ln(1 + U / 1 ft/s)) at ${fmt(cfg.U, 2)} m/s` },
    ];
    document.getElementById('tiles').innerHTML = tiles.map(t =>
      `<div class="tile tone-${t.tone}"><div class="label">${t.label}</div><div class="value">${t.value}</div><div class="sub">${t.sub}</div></div>`).join('');
  }

  function groupCounts(result) {
    const out = {};
    for (const g of GROUPS) { out[g.key] = g.members.reduce((sum, m) => sum + result.counts[m], 0); }
    return out;
  }

  function swatch(g, cls) {
    return `<span class="${cls}${g.dashed ? ' dashed' : ''}" style="border-color:${css(g.colorVar)}"></span>`;
  }

  function renderLegend(result) {
    const counts = groupCounts(result);
    document.getElementById('legend').innerHTML = GROUPS.map(g =>
      `<li>${swatch(g, 'swatch')}${g.label} (${counts[g.key].toLocaleString()})</li>`).join('') +
      `<li class="hover-key"><span class="swatch" style="border-color:${css('--highlight')}"></span>Hovered line</li>`;
  }

  function renderTable(result) {
    const n = result.cfg.n;
    const rows = [
      [GROUPS[0], OUT.IGNITED, 'Hit and ignited'],
      [GROUPS[1], OUT.HIT, 'Hit, did not ignite'],
      [GROUPS[2], OUT.PASSED, 'Missed: passed over the surface'],
      [GROUPS[2], OUT.STUCK, 'Missed: stopped on the floor (no air to push it)'],
      [GROUPS[2], OUT.AIRBORNE, 'Missed: still airborne after 10 s'],
      [GROUPS[2], OUT.EVAPORATED, 'Missed: evaporated in flight'],
    ];
    let body = rows.map(([g, key, label]) =>
      `<tr><td>${swatch(g, 'swatch')}${label}</td><td class="num">${result.counts[key].toLocaleString()}</td><td class="num">${pct(result.counts[key] / n)}</td></tr>`).join('');
    body += `<tr class="sub-row"><td>Of the hits, slid along the floor to the surface</td><td class="num">${result.hitsViaFloor.toLocaleString()}</td>` +
      `<td class="num">${pct(result.hitsViaFloor / n)}</td></tr>`;
    document.getElementById('outcomes').innerHTML =
      `<thead><tr><th>Outcome</th><th class="num">Droplets</th><th class="num">Share of fuel</th></tr></thead><tbody>${body}` +
      `<tr><td><strong>Total</strong></td><td class="num"><strong>${n.toLocaleString()}</strong></td><td class="num">100%</td></tr></tbody>`;
  }

  // ------------------------------------------------------------------ flow lines

  function pickDrawn(result) {
    const limit = Math.min(result.cfg.n_draw, result.parcels.length);
    const byGroup = {};
    for (const g of GROUPS) { byGroup[g.key] = []; }
    for (const parcel of result.parcels) { byGroup[groupOf(parcel.outcome).key].push(parcel); }
    // proportional shares, so the picture shows the real mix, with at least a few lines for any group that occurs
    const chosen = [];
    for (const g of GROUPS) {
      const list = byGroup[g.key];
      const share = Math.round(limit * list.length / result.parcels.length);
      const quota = Math.min(list.length, Math.max(share, Math.min(15, Math.floor(limit / 20))));
      chosen.push(...list.slice(0, quota));
    }
    return chosen.slice(0, Math.max(limit, chosen.length));
  }

  function worldBounds(cfg, parcels) {
    let yMax = Math.max(cfg.h, cfg.y_leak) + 0.03;
    for (const parcel of parcels) {
      for (let i = 1; i < parcel.path.length; i += 2) { yMax = Math.max(yMax, parcel.path[i]); }
    }
    yMax = Math.min(yMax + 0.02, Math.max(cfg.h, cfg.y_leak) + cfg.L);
    const top = Math.max(cfg.h, cfg.y_leak);
    return { xMin: -0.08 * cfg.L, xMax: 1.1 * cfg.L, yMin: -0.12 * Math.max(yMax, top), yMax };
  }

  function drawFlow(result) {
    const cfg = result.cfg;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const parcels = pickDrawn(result);
    const b = worldBounds(cfg, parcels);
    const pad = { left: 46, right: 16, top: 16, bottom: 34 };
    // x and y are scaled separately so the rig fills the panel. The axes give true distances.
    const scaleX = (width - pad.left - pad.right) / (b.xMax - b.xMin);
    const scaleY = (height - pad.top - pad.bottom) / (b.yMax - b.yMin);
    const X = x => pad.left + (x - b.xMin) * scaleX;
    const Y = y => pad.top + (b.yMax - y) * scaleY;

    // sky: a soft gradient behind the rig, so the airflow reads as air
    const sky = ctx.createLinearGradient(0, Y(b.yMax), 0, Y(0));
    sky.addColorStop(0, css('--sky-top'));
    sky.addColorStop(1, css('--sky-bottom'));
    ctx.fillStyle = sky;
    ctx.fillRect(X(b.xMin), Y(b.yMax), X(b.xMax) - X(b.xMin), Y(0) - Y(b.yMax));

    // grid and axes (recessive)
    ctx.strokeStyle = css('--grid');
    ctx.fillStyle = css('--text-secondary');
    ctx.lineWidth = 1;
    ctx.font = '11px ' + getComputedStyle(document.body).fontFamily;
    const stepX = niceStep((b.xMax - b.xMin) / 8), stepY = niceStep((b.yMax - 0) / 6);
    ctx.textAlign = 'center';
    for (let x = Math.ceil(b.xMin / stepX) * stepX; x <= b.xMax + 1e-9; x += stepX) {
      ctx.beginPath(); ctx.moveTo(X(x), Y(0)); ctx.lineTo(X(x), Y(b.yMax)); ctx.stroke();
      ctx.fillText(fmt(x, stepX < 0.1 ? 2 : 1), X(x), Y(b.yMin) + 14);
    }
    ctx.textAlign = 'right';
    for (let y = 0; y <= b.yMax + 1e-9; y += stepY) {
      ctx.beginPath(); ctx.moveTo(X(b.xMin), Y(y)); ctx.lineTo(X(b.xMax), Y(y)); ctx.stroke();
      ctx.fillText(fmt(y, stepY < 0.1 ? 2 : 1), X(b.xMin) - 6, Y(y) + 4);
    }
    ctx.textAlign = 'center';
    ctx.fillText('Distance from the leak (m)', (X(b.xMin) + X(b.xMax)) / 2, Y(b.yMin) + 28);
    ctx.save();
    ctx.translate(12, (Y(0) + Y(b.yMax)) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Height above the floor (m)', 0, 0);
    ctx.restore();

    // airflow arrows along the top
    ctx.strokeStyle = css('--air');
    ctx.fillStyle = css('--air');
    ctx.lineWidth = 1.5;
    const arrowY = Y(b.yMax) + 10;
    for (let k = 0; k < 6; k++) {
      const x0 = X(b.xMin) + 70 + k * (X(b.xMax) - X(b.xMin) - 90) / 6;
      ctx.beginPath(); ctx.moveTo(x0, arrowY); ctx.lineTo(x0 + 26, arrowY); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x0 + 30, arrowY); ctx.lineTo(x0 + 24, arrowY - 3.5); ctx.lineTo(x0 + 24, arrowY + 3.5); ctx.fill();
    }
    ctx.font = '600 12px ' + getComputedStyle(document.body).fontFamily;
    label(ctx, `Air ${fmt(cfg.U, 2)} m/s`, X(b.xMin) + 4, arrowY + 4, 'left', css('--air'));

    // floor: a solid band below y = 0 with hatching
    const floorTop = Y(0), floorBottom = Y(b.yMin);
    ctx.fillStyle = css('--floor');
    ctx.fillRect(X(b.xMin), floorTop, X(b.xMax) - X(b.xMin), floorBottom - floorTop);
    ctx.save();
    ctx.beginPath(); ctx.rect(X(b.xMin), floorTop, X(b.xMax) - X(b.xMin), floorBottom - floorTop); ctx.clip();
    ctx.strokeStyle = css('--floor-hatch');
    ctx.lineWidth = 1;
    for (let hx = X(b.xMin) - (floorBottom - floorTop); hx < X(b.xMax); hx += 9) {
      ctx.beginPath(); ctx.moveTo(hx, floorBottom); ctx.lineTo(hx + (floorBottom - floorTop), floorTop); ctx.stroke();
    }
    ctx.restore();
    ctx.strokeStyle = css('--floor-edge');
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(b.xMin), floorTop); ctx.lineTo(X(cfg.L), floorTop); ctx.stroke();
    ctx.font = '600 11px ' + getComputedStyle(document.body).fontFamily;
    ctx.fillStyle = css('--floor-text');
    ctx.textAlign = 'left';
    ctx.fillText('Smooth floor', X(b.xMin) + 6, floorTop + Math.min(14, (floorBottom - floorTop) - 3));

    // flow lines: misses first, ignitions last (on top)
    drawn = [];
    const order = ['missed', 'hit', 'ignited'];
    for (const key of order) {
      const g = GROUPS.find(x => x.key === key);
      ctx.strokeStyle = css(g.colorVar);
      ctx.lineWidth = g.width;
      ctx.globalAlpha = key === 'missed' ? 0.45 : key === 'hit' ? 0.7 : 0.9;
      ctx.setLineDash(g.dashed ? [4, 3] : []);
      for (const parcel of parcels) {
        if (groupOf(parcel.outcome) !== g) { continue; }
        const path = parcel.path;
        const px = new Float32Array(path.length);
        ctx.beginPath();
        for (let i = 0; i < path.length; i += 2) {
          px[i] = X(path[i]);
          px[i + 1] = Y(path[i + 1]);
          if (i === 0) { ctx.moveTo(px[i], px[i + 1]); } else { ctx.lineTo(px[i], px[i + 1]); }
        }
        ctx.stroke();
        drawn.push({ parcel, px, group: g });
      }
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // ignition points on the surface
    ctx.fillStyle = css('--ignited');
    for (const item of drawn) {
      if (item.group.key !== 'ignited') { continue; }
      const n = item.px.length;
      ctx.beginPath(); ctx.arc(item.px[n - 2], item.px[n - 1], 2.6, 0, 2 * Math.PI); ctx.fill();
    }

    // hot surface: a glowing block from the floor to height h
    const plateWidth = Math.max(9, 0.014 * cfg.L * scaleX);
    const plateTop = Y(cfg.h), plateBottom = Y(0);
    ctx.save();
    ctx.shadowColor = css('--hot-glow');
    ctx.shadowBlur = 18;
    const heat = ctx.createLinearGradient(0, plateTop, 0, plateBottom);
    heat.addColorStop(0, css('--hot-1'));
    heat.addColorStop(0.5, css('--hot-2'));
    heat.addColorStop(1, css('--hot-3'));
    ctx.fillStyle = heat;
    ctx.fillRect(X(cfg.L), plateTop, plateWidth, Math.max(2, plateBottom - plateTop));
    ctx.restore();
    ctx.font = '600 12px ' + getComputedStyle(document.body).fontFamily;
    label(ctx, `Hot surface ${fmt(cfg.T_s_C, 0)} °C`, X(cfg.L) + plateWidth, plateTop - 10, 'right', css('--hot-text'));

    // leak: a nozzle with a faint spray fan
    const fan = cfg.half_angle_deg * Math.PI / 180;
    const reach = 0.06 * cfg.L;
    ctx.fillStyle = css('--fan');
    ctx.beginPath();
    ctx.moveTo(X(0), Y(cfg.y_leak));
    ctx.lineTo(X(reach * Math.cos(fan)), Y(cfg.y_leak + reach * Math.sin(fan)));
    ctx.lineTo(X(reach * Math.cos(fan)), Y(Math.max(0, cfg.y_leak - reach * Math.sin(fan))));
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = css('--leak');
    ctx.beginPath();
    ctx.roundRect(X(0) - 16, Y(cfg.y_leak) - 5, 14, 10, 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(X(0) - 3, Y(cfg.y_leak) - 4); ctx.lineTo(X(0) + 3, Y(cfg.y_leak)); ctx.lineTo(X(0) - 3, Y(cfg.y_leak) + 4);
    ctx.closePath(); ctx.fill();
    label(ctx, 'Leak', X(0) - 16, Y(cfg.y_leak) - 12, 'left');

    document.getElementById('flow-note').textContent =
      `Showing ${drawn.length.toLocaleString()} of ${cfg.n.toLocaleString()} flow lines, in proportion to the outcomes (at least a few of each). ` +
      'Misses are dashed grey. Hover over a line to light it up green and see that droplet’s details.';
    ensureOverlay();
  }

  // Text on a small surface-coloured box, so it stays readable over the flow lines
  function label(ctx, text, x, y, align, color) {
    const w = ctx.measureText(text).width;
    const left = align === 'right' ? x - w : x;
    ctx.fillStyle = css('--surface-1');
    ctx.globalAlpha = 0.88;
    ctx.beginPath();
    ctx.roundRect(left - 5, y - 13, w + 10, 18, 4);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = color || css('--text-primary');
    ctx.textAlign = 'left';
    ctx.fillText(text, left, y);
  }

  function niceStep(raw) {
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const unit = raw / power;
    return (unit < 1.5 ? 1 : unit < 3.5 ? 2 : unit < 7.5 ? 5 : 10) * power;
  }

  // ------------------------------------------------------------------ hover on the flow lines

  function ensureOverlay() {
    if (!overlay) {
      overlay = document.createElement('canvas');
      overlay.style.position = 'absolute';
      overlay.style.inset = '0';
      overlay.style.pointerEvents = 'none';
      canvas.parentElement.appendChild(overlay);
    }
    const ratio = window.devicePixelRatio || 1;
    overlay.width = canvas.width;
    overlay.height = canvas.height;
    overlay.style.width = canvas.clientWidth + 'px';
    overlay.style.height = canvas.clientHeight + 'px';
    overlay.getContext('2d').setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  function nearest(mx, my) {
    let best = null, bestDistance = 64;       // within 8 px
    for (const item of drawn) {
      const px = item.px;
      for (let i = 0; i < px.length; i += 2) {
        const dx = px[i] - mx, dy = px[i + 1] - my;
        const d = dx * dx + dy * dy;
        if (d < bestDistance) { bestDistance = d; best = item; }
      }
    }
    return best;
  }

  function onHover(event) {
    if (!lastResult || !overlay) { return; }
    const rect = canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left, my = event.clientY - rect.top;
    const item = nearest(mx, my);
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (!item) { tip.hidden = true; return; }
    // the hovered line lights up green, with a glow, so it stands out from every other line
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < item.px.length; i += 2) {
      if (i === 0) { ctx.moveTo(item.px[i], item.px[i + 1]); } else { ctx.lineTo(item.px[i], item.px[i + 1]); }
    }
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.shadowColor = css('--highlight-glow');
    ctx.shadowBlur = 12;
    ctx.strokeStyle = css('--highlight-glow');
    ctx.lineWidth = 7;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = css('--highlight');
    ctx.lineWidth = 3;
    ctx.stroke();
    const n = item.px.length;
    ctx.fillStyle = css('--highlight');
    ctx.beginPath(); ctx.arc(item.px[n - 2], item.px[n - 1], 4.5, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
    const p = item.parcel;
    const rows = [
      ['Outcome', p.outcome],
      ['Diameter', `${fmt(p.D * 1e6, 1)} µm`],
      ['Flight time', `${fmt(p.t, 3)} s`],
      ['Path', p.viaFloor ? `landed on the floor at ${fmt(p.floorFrom, 3)} m, slid ${fmt(p.floorTime, 2)} s` : 'flew without touching the floor'],
      ['Temperature at end', `${fmt(toC(p.T_c), 1)} °C`],
    ];
    if (p.MHSIT !== undefined) {
      rows.push(['Route at the wall', p.mode === 'spray' ? 'evaporates in hot layer' : 'lands, film boils']);
      rows.push(['MHSIT', `${fmt(toC(p.MHSIT), 0)} °C`]);
      rows.push(['P(ignites)', pct(p.P)]);
    }
    tip.innerHTML = rows.map(([k, v]) => `<div class="row"><span class="key">${k}</span><span>${v}</span></div>`).join('');
    tip.hidden = false;
    const tipWidth = tip.offsetWidth, tipHeight = tip.offsetHeight;
    const left = mx + 14 + tipWidth > rect.width ? mx - tipWidth - 14 : mx + 14;
    const top = Math.min(Math.max(my - tipHeight / 2, 0), rect.height - tipHeight);
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }

  // ------------------------------------------------------------------ diameter histogram (SVG, stacked by outcome)

  function renderHistogram(result) {
    const container = document.getElementById('histogram');
    const diameters = result.parcels.map(p => p.D * 1e6);
    const lo = Math.max(1, Math.min(...diameters)), hi = Math.max(...diameters) * 1.0001;
    const bins = 22;
    const edges = Array.from({ length: bins + 1 }, (_, i) => lo * Math.pow(hi / lo, i / bins));
    const counts = Array.from({ length: bins }, () => ({ ignited: 0, hit: 0, missed: 0 }));
    for (const parcel of result.parcels) {
      const d = parcel.D * 1e6;
      const i = Math.min(bins - 1, Math.max(0, Math.floor(bins * Math.log(d / lo) / Math.log(hi / lo))));
      counts[i][groupOf(parcel.outcome).key] += 1;
    }
    const maxCount = Math.max(1, ...counts.map(c => c.ignited + c.hit + c.missed));
    const W = Math.max(320, container.clientWidth), H = 260;
    const pad = { left: 44, right: 10, top: 10, bottom: 36 };
    const innerW = W - pad.left - pad.right, innerH = H - pad.top - pad.bottom;
    const xOf = d => pad.left + innerW * Math.log(d / lo) / Math.log(hi / lo);
    const yStep = niceStep(maxCount / 4);
    const yTop = Math.ceil(maxCount / yStep) * yStep;
    const yOf = c => pad.top + innerH * (1 - c / yTop);
    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of droplet diameters by outcome">`;
    svg += '<g class="axis">';
    for (let c = 0; c <= yTop + 1e-9; c += yStep) {
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${yOf(c)}" y2="${yOf(c)}"></line>`;
      svg += `<text x="${pad.left - 6}" y="${yOf(c) + 4}" text-anchor="end">${c.toLocaleString()}</text>`;
    }
    for (const tick of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]) {
      if (tick < lo || tick > hi) { continue; }
      svg += `<text x="${xOf(tick)}" y="${H - pad.bottom + 16}" text-anchor="middle">${tick}</text>`;
    }
    svg += `<text x="${pad.left + innerW / 2}" y="${H - 4}" text-anchor="middle">Droplet diameter (µm, log scale)</text>`;
    svg += '</g>';
    const order = ['missed', 'hit', 'ignited'];
    counts.forEach((c, i) => {
      const x0 = xOf(edges[i]) + 1, x1 = xOf(edges[i + 1]) - 1;
      let base = 0;
      for (const key of order) {
        if (!c[key]) { continue; }
        const g = GROUPS.find(x => x.key === key);
        const yA = yOf(base), yB = yOf(base + c[key]);
        svg += `<rect x="${x0}" y="${yB}" width="${Math.max(1, x1 - x0)}" height="${Math.max(0, yA - yB - 1.5)}" rx="1.5" fill="${css(g.colorVar)}" ` +
          `data-bin="${i}" data-key="${key}"></rect>`;
        base += c[key];
      }
    });
    svg += '</svg>';
    container.innerHTML = svg + '<div class="tooltip" hidden></div>';
    const histTip = container.querySelector('.tooltip');
    container.querySelector('svg').addEventListener('mousemove', event => {
      const target = event.target.closest('rect');
      if (!target) { histTip.hidden = true; return; }
      const i = Number(target.dataset.bin);
      const c = counts[i];
      histTip.innerHTML = `<div class="row"><span class="key">Diameter</span><span>${fmt(edges[i], 0)}–${fmt(edges[i + 1], 0)} µm</span></div>` +
        GROUPS.map(g => `<div class="row"><span class="key">${g.label}</span><span>${c[g.key].toLocaleString()}</span></div>`).join('');
      histTip.hidden = false;
      const rect = container.getBoundingClientRect();
      const mx = event.clientX - rect.left, my = event.clientY - rect.top;
      histTip.style.left = (mx + 14 + histTip.offsetWidth > rect.width ? mx - histTip.offsetWidth - 14 : mx + 14) + 'px';
      histTip.style.top = Math.max(0, my - histTip.offsetHeight - 8) + 'px';
    });
    container.querySelector('svg').addEventListener('mouseleave', () => { histTip.hidden = true; });
  }

  // ------------------------------------------------------------------ Bayesian uncertainty and comparisons

  function conditions(cfg) {
    return { fuel: cfg.fuel, U: cfg.U, p_kPa: cfg.p_kPa, T_a_C: cfg.T_a_C, T_f_C: cfg.T_f_C, T_s_C: cfg.T_s_C };
  }

  function computeBayes(result) {
    const cfg = result.cfg;
    const cond = conditions(cfg);
    const fuelData = DATA[cfg.fuel];
    const trials = fuelData.trials;
    const maxTestedU = Math.max(...trials.U);
    const tLo = Math.min(500, cfg.T_s_C - 40), tHi = Math.max(800, cfg.T_s_C + 40);
    const temps = Array.from({ length: 121 }, (_, i) => tLo + (tHi - tLo) * i / 120);
    const uTop = Math.max(1.35 * maxTestedU, 1.1 * cfg.U, 1.0);
    const velocities = Array.from({ length: 27 }, (_, i) => uTop * i / 26);
    const near = trials.U.map((u, i) => ({ u, i })).filter(t => Math.abs(t.u - cfg.U) <= 0.35)
      .map(t => ({ T_s_C: trials.T_s_C[t.i], fire: trials.fire[t.i] }));
    return {
      cfg, cond, maxTestedU,
      interval: bayes.rigInterval(result, 150, 40),
      support: bayes.support(cfg.fuel, cond),
      sweep: bayes.probabilitySweep(cfg.fuel, cond, temps),
      bounds: bayes.boundary(cfg.fuel, cond, velocities, 120),
      table9: fuelData.table9,
      table9Valid: Math.abs(cfg.T_a_C - 48.9) <= 3 && Math.abs(cfg.p_kPa - 99.3) <= 2,
      near,
    };
  }

  function renderBayes(b) {
    const fuelData = DATA[b.cfg.fuel];
    const d = fuelData.posterior.diagnostics;
    const worstRhat = Math.max(...Object.values(d.rhat));
    const minEss = Math.min(...Object.values(d.ess));
    const trials = fuelData.trials.fire.length, fires = fuelData.trials.fire.reduce((a, c) => a + c, 0);
    document.getElementById('bayes-trials').textContent = `${trials} ${b.cfg.fuel} (${fires} fires)`;
    const facts = [
      ['Leak event ignites (the rig)', `${pct(lastResult.pEvent)}`,
        `Fitted value. 95% credible ${pct(b.interval.pEvent.lo)}–${pct(b.interval.pEvent.hi)}, median ${pct(b.interval.pEvent.med)} · ${b.interval.draws} draws × ${b.interval.sampled} landed droplets`],
      ['Droplets expected to ignite', fmt(lastResult.expectedIgnitions, 0),
        `95% credible ${fmt(b.interval.expected.lo, 0)}–${fmt(b.interval.expected.hi, 0)}, median ${fmt(b.interval.expected.med, 0)}, of ${lastResult.hits.toLocaleString()} that landed`],
      ['50% ignition temperature for a trial here', `${fmt(b.sweep.mhsitMap, 0)} °C`,
        `95% credible ${fmt(b.sweep.mhsit.lo, 0)}–${fmt(b.sweep.mhsit.hi, 0)} °C, median ${fmt(b.sweep.mhsit.med, 0)} °C (stream, as fitted)`],
      ['Data support at your conditions',
        `<span class="badge ${b.support.sparse ? 'sparse' : 'supported'}">${b.support.sparse ? 'Sparse data' : 'Supported'}</span>`,
        `95% band on the 50% ignition temperature is ${fmt(b.support.width, 0)} K wide here, against up to ${fmt(b.support.threshold, 0)} K at 95% of the trials`],
      ['Sampler', `${d.chains} chains`,
        `${(d.iterations - d.burn_in).toLocaleString()} kept each · worst R-hat ${fmt(worstRhat, 3)} · smallest ESS ${fmt(minEss, 0)}`],
    ];
    document.getElementById('bayes-facts').innerHTML = facts.map(([k, v, sub]) =>
      `<div><dt>${k}</dt><dd>${v}<small>${sub}</small></dd></div>`).join('');
  }

  function legendItems(items) {
    return items.map(item => {
      const color = css(item.color);
      let mark;
      if (item.kind === 'band') {
        mark = `<span class="band-swatch${item.dashed ? ' dashed' : ''}" style="background:${color}33;--line-color:${color}"></span>`;
      } else if (item.kind === 'point') {
        mark = `<span class="point" style="background:${color}"></span>`;
      } else if (item.kind === 'diamond') {
        mark = `<span class="diamond" style="background:${color}"></span>`;
      } else if (item.kind === 'dotted') {
        mark = `<span class="dotted" style="border-color:${color}"></span>`;
      } else {
        mark = `<span class="bar" style="background:${color}"></span>`;
      }
      return `<li>${mark}${item.label}</li>`;
    }).join('');
  }

  function renderComparisons(b) {
    const cfg = b.cfg;
    const screening = DATA[cfg.fuel].screening;
    // A: boundaries
    const legendA = [{ kind: 'band', color: '--ode', label: 'ODE3, P = 50% (95% band)' },
      { kind: 'band', color: '--logistic', dashed: true, label: 'Logistic, P = 50% (95% band)' }];
    if (b.table9Valid) { legendA.push({ kind: 'point', color: '--table9', label: 'Table 9 MHSIT' }); }
    legendA.push({ kind: 'dotted', color: '--muted-line', label: 'Fixed 200 °C screen' },
      { kind: 'diamond', color: '--text-primary', label: 'Your conditions' });
    document.getElementById('legend-a').innerHTML = legendItems(legendA);
    charts.boundaryChart(document.getElementById('chart-a'),
      { bounds: b.bounds, cond: b.cond, table9: b.table9, table9Valid: b.table9Valid, maxTestedU: b.maxTestedU });
    document.getElementById('note-a').textContent =
      `${cfg.fuel} streams at location 5, at your air temperature (${fmt(cfg.T_a_C, 1)} °C) and pressure (${fmt(cfg.p_kPa, 1)} kPa). ` +
      'Shaded: 95% credible bands. They widen where there are no trials, such as in the grey region above the fastest test. ' +
      (b.table9Valid ? 'Table 9 is the report’s summary at 120 °F and 14.4 psia, and may share trials with the fit.'
        : 'Table 9 is hidden because it applies only at 120 °F (48.9 °C) and 14.4 psia (99.3 kPa).');
    // B: screening
    document.getElementById('legend-b').innerHTML = legendItems([
      { kind: 'bar', color: '--bar-missed', label: 'Missed fires' }, { kind: 'bar', color: '--bar-false', label: 'False flags' }]);
    charts.screeningChart(document.getElementById('chart-b'), screening);
    const kind = screening.group_kind, one = kind === 'test dates' ? 'date' : 'series';
    document.getElementById('note-b').textContent =
      `${cfg.fuel}: ${screening.trials} trials, ${screening.fires} fires, ${screening.groups} ${kind}. Each ${one} is left out in turn ` +
      `and the models are refitted on the rest. The 95% target sets the cutoff inside the training ${kind} only. Held-out Brier: ` +
      `ODE3 ${fmt(screening.held_out_brier.ode, 3)}, logistic ${fmt(screening.held_out_brier.logistic, 3)}, ` +
      `200 °C screen ${fmt(screening.held_out_brier.fixed_200c, 3)} (lower is better).`;
    // C: probability
    document.getElementById('legend-c').innerHTML = legendItems([
      { kind: 'band', color: '--ode', label: 'ODE3 (95% band)' },
      { kind: 'band', color: '--logistic', dashed: true, label: 'Logistic (95% band)' },
      { kind: 'point', color: '--text-primary', label: 'Trials within 0.35 m/s' }]);
    charts.probabilityChart(document.getElementById('chart-c'), { sweep: b.sweep, cond: b.cond, trials: b.near });
    document.getElementById('note-c').textContent =
      `At your air speed (${fmt(cfg.U, 2)} m/s), temperature and pressure. Points along the top are fires and along the bottom ` +
      `non-fires, from the ${b.near.length} trials within 0.35 m/s of your speed. The bands are narrowest where those trials are.`;
  }

  // ------------------------------------------------------------------ events

  form.addEventListener('submit', runSimulation);
  document.getElementById('reset').addEventListener('click', () => {
    for (const element of form.elements) { if (element.name && element.name in defaults) { element.value = defaults[element.name]; } }
    smdEdited = false;
    showDistributionFields();
    runSimulation();
  });
  form.elements.distribution.addEventListener('change', showDistributionFields);
  form.elements.smd_um.addEventListener('input', () => { smdEdited = true; });
  form.elements.fuel.addEventListener('change', () => {
    if (!smdEdited) { form.elements.smd_um.value = P.droplets.smd_um[form.elements.fuel.value]; }
  });
  canvas.addEventListener('mousemove', onHover);
  canvas.addEventListener('mouseleave', () => {
    tip.hidden = true;
    if (overlay) { overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height); }
  });
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (lastResult) { render(lastResult); } }, 150);
  });

  // theme: follows the system unless the button has been used (remembered when the browser allows it)
  const root = document.documentElement;
  try {
    const saved = localStorage.getItem('mci-theme');
    if (saved === 'light' || saved === 'dark') { root.dataset.theme = saved; }
  } catch (error) { /* storage unavailable: follow the system */ }
  document.getElementById('theme-toggle').addEventListener('click', () => {
    const current = root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    root.dataset.theme = current === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('mci-theme', root.dataset.theme); } catch (error) { /* ignore */ }
    if (lastResult) { render(lastResult); }
  });

  showDistributionFields();
  runSimulation();
})();
