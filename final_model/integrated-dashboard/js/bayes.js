// Bayesian uncertainty for the physical model (ODE3) and the logistic regression, in the browser.
//
// export_dashboard_data.py samples ODE3's posterior (MCMC) and fits the Bayesian logistic regression (Laplace), and
// writes the draws and covariances to js/data.js. Here each posterior draw is pushed through the same ODE3 port the rig
// uses (js/model.js), and the 2.5%, 50% and 97.5% points of the results give the median and 95% credible band.

(function (root) {
  'use strict';

  const model = root.MCIModel;
  const DATA = root.MCI_DATA;
  for (const fuel of Object.keys(DATA)) {
    const posterior = DATA[fuel].posterior;
    if (!posterior.model || JSON.stringify(posterior.model) !== JSON.stringify(model.PARAMS.bayesian_model)) {
      throw new Error('Bayesian model files differ. Rebuild the dashboard data with export_dashboard_data.py.');
    }
    for (const name of ['k_s', 'k_g', 'k_a', 't_g0', 'b_g', 'sigma']) {
      if (posterior.map[name] !== model.PARAMS.fits[fuel][name]) {
        throw new Error('Dashboard fit and posterior differ. Rebuild the dashboard data.');
      }
    }
  }
  const ZERO_C = model.PARAMS.constants.ZERO_C_IN_K;
  const Z975 = 1.959963984540054;
  const kinCache = {};

  // ODE3 kinetics objects, one per posterior draw (limit: how many draws to use)
  function drawKinetics(fuel, limit) {
    if (!kinCache[fuel]) { kinCache[fuel] = DATA[fuel].posterior.draws.map(d => model.kinetics(fuel, d)); }
    return limit ? kinCache[fuel].slice(0, limit) : kinCache[fuel];
  }

  function quantile(sorted, q) {
    if (!sorted.length) { return NaN; }
    const position = (sorted.length - 1) * q;
    const low = Math.floor(position), high = Math.ceil(position);
    return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
  }

  function band(values) {
    const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
    return { lo: quantile(sorted, 0.025), med: quantile(sorted, 0.5), hi: quantile(sorted, 0.975) };
  }

  // ---------------------------------------------------------------- ODE3 at trial conditions (stream, as fitted)

  function streamMHSIT(kin, cond) {
    const T_c = Math.min(cond.T_f_C + ZERO_C, model.boilingK(kin));
    return model.threshold(cond.T_a_C + ZERO_C, cond.U, cond.p_kPa, kin, 'stream', 3e-3, T_c).MHSIT;
  }

  // ---------------------------------------------------------------- logistic regression (Laplace posterior)

  function logisticPhi(lr, p_kPa, U, T_a_C, T_s_C) {
    const x = [p_kPa * 1e3, U, T_a_C + ZERO_C, T_s_C + ZERO_C];
    return [1].concat(x.map((v, i) => (v - lr.mean[i]) / lr.scale[i]));
  }

  function logisticLogit(lr, phi) {
    let mu = 0, variance = 0;
    for (let i = 0; i < phi.length; i++) {
      mu += lr.w[i] * phi[i];
      for (let j = 0; j < phi.length; j++) { variance += phi[i] * lr.cov[i][j] * phi[j]; }
    }
    return { mu, sd: Math.sqrt(Math.max(variance, 0)) };
  }

  const sigmoid = x => 1 / (1 + Math.exp(-x));

  // Cholesky factor of the logistic covariance, and fixed standard-normal draws, for the boundary band
  let logisticDrawCache = {};
  function logisticDraws(fuel) {
    if (logisticDrawCache[fuel]) { return logisticDrawCache[fuel]; }
    const lr = DATA[fuel].logistic;
    const n = lr.w.length;
    const L = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = lr.cov[i][j];
        for (let k = 0; k < j; k++) { sum -= L[i][k] * L[j][k]; }
        L[i][j] = i === j ? Math.sqrt(Math.max(sum, 1e-300)) : sum / L[j][j];
      }
    }
    const uniform = root.MCISim.mulberry32(7);
    const gaussian = root.MCISim.gaussianSource(uniform);
    const draws = [];
    for (let s = 0; s < 300; s++) {
      const z = Array.from({ length: n }, () => gaussian());
      draws.push(lr.w.map((w, i) => w + L[i].reduce((acc, l, k) => acc + l * z[k], 0)));
    }
    logisticDrawCache[fuel] = draws;
    return draws;
  }

  // Surface temperature (deg C) where the logistic log-odds is zero, for coefficients w
  function logisticT50(lr, w, p_kPa, U, T_a_C) {
    const base = logisticPhi(lr, p_kPa, U, T_a_C, 0);
    let rest = w[0];
    for (let i = 1; i <= 3; i++) { rest += w[i] * base[i]; }
    if (!(w[4] > 0)) { return NaN; }
    const standardised = -rest / w[4];
    return standardised * lr.scale[3] + lr.mean[3] - ZERO_C;
  }

  // ---------------------------------------------------------------- chart data

  // Probability against surface temperature at fixed air conditions: ODE3 and logistic, median and 95% band
  function probabilitySweep(fuel, cond, temps) {
    const kins = drawKinetics(fuel);
    const thresholds = kins.map(kin => ({ T: streamMHSIT(kin, cond), sigma: kin.fit.sigma }));
    const mapKin = model.kinetics(fuel);
    const mapT = streamMHSIT(mapKin, cond);
    const lr = DATA[fuel].logistic;
    const ode = { lo: [], med: [], hi: [], map: [] };
    const logistic = { lo: [], med: [], hi: [] };
    for (const T_C of temps) {
      const T = T_C + ZERO_C;
      const b = band(thresholds.map(t => model.normalCdf((T - t.T) / t.sigma)));
      ode.lo.push(b.lo); ode.med.push(b.med); ode.hi.push(b.hi);
      ode.map.push(model.normalCdf((T - mapT) / mapKin.fit.sigma));
      const g = logisticLogit(lr, logisticPhi(lr, cond.p_kPa, cond.U, cond.T_a_C, T_C));
      logistic.lo.push(sigmoid(g.mu - Z975 * g.sd)); logistic.med.push(sigmoid(g.mu)); logistic.hi.push(sigmoid(g.mu + Z975 * g.sd));
    }
    return { temps, ode, logistic, mhsit: band(thresholds.map(t => t.T - ZERO_C)), mhsitMap: mapT - ZERO_C };
  }

  // 50% boundaries against air speed: ODE3 (MHSIT) and logistic, median and 95% band
  function boundary(fuel, cond, velocities, drawLimit) {
    const kins = drawKinetics(fuel, drawLimit);
    const lr = DATA[fuel].logistic;
    const lrDraws = logisticDraws(fuel);
    const ode = { lo: [], med: [], hi: [] };
    const logistic = { lo: [], med: [], hi: [] };
    for (const U of velocities) {
      const c = Object.assign({}, cond, { U });
      const o = band(kins.map(kin => streamMHSIT(kin, c) - ZERO_C));
      ode.lo.push(o.lo); ode.med.push(o.med); ode.hi.push(o.hi);
      const l = band(lrDraws.map(w => logisticT50(lr, w, cond.p_kPa, U, cond.T_a_C)));
      logistic.lo.push(l.lo); logistic.hi.push(l.hi);
      logistic.med.push(logisticT50(lr, lr.w, cond.p_kPa, U, cond.T_a_C));
    }
    return { velocities, ode, logistic };
  }

  // Surface temperature (deg C) at which ODE3 gives ignition probability P, against air speed, for each P in targets:
  // T_P = MHSIT + sigma * inverse-Phi(P) for every posterior draw, summarised as the median and 95% band
  const Z_OF_P = { 0.5: 0, 0.1: -1.2815515655446004, 0.01: -2.3263478740408408 };
  function ignitionLines(fuel, cond, velocities, targets, drawLimit) {
    const kins = drawKinetics(fuel, drawLimit);
    const lines = targets.map(p => ({ p, lo: [], med: [], hi: [] }));
    for (const U of velocities) {
      const c = Object.assign({}, cond, { U });
      const mh = kins.map(kin => ({ T: streamMHSIT(kin, c) - ZERO_C, sigma: kin.fit.sigma }));
      lines.forEach(line => {
        const b = band(mh.map(m => m.T + m.sigma * Z_OF_P[line.p]));
        line.lo.push(b.lo); line.med.push(b.med); line.hi.push(b.hi);
      });
    }
    return { velocities, lines };
  }

  // How well the data constrain ODE3 at the operating point: the width of the 95% credible band on the 50% ignition
  // temperature (MHSIT) here, compared with its width at the trials' conditions (95th percentile)
  function support(fuel, cond) {
    const b = band(drawKinetics(fuel).map(kin => streamMHSIT(kin, cond)));
    const width = b.hi - b.lo;
    const threshold = DATA[fuel].posterior.support_width_threshold_K;
    return { width, threshold, sparse: width > threshold };
  }

  // ---------------------------------------------------------------- the Monte Carlo rig under the posterior

  // For each draw: the leak-event probability (most ignitable droplet) and the expected number of igniting
  // droplets, from a sample of the droplets that reached the surface (the most ignitable one under the fitted
  // parameters is always included).
  function rigInterval(result, drawLimit, sampleSize) {
    const cfg = result.cfg;
    const hits = result.parcels.filter(p => p.MHSIT !== undefined);
    if (!hits.length) {
      return { pEvent: { lo: 0, med: 0, hi: 0 }, expected: { lo: 0, med: 0, hi: 0 }, draws: 0, sampled: 0 };
    }
    const most = hits.reduce((a, b) => (b.MHSIT < a.MHSIT ? b : a));
    const uniform = root.MCISim.mulberry32(cfg.seed + 17);
    const sample = [most];
    const pool = hits.filter(p => p !== most);
    while (sample.length < Math.min(sampleSize || 40, hits.length) && pool.length) {
      sample.push(pool.splice(Math.floor(uniform() * pool.length), 1)[0]);
    }
    const T_a = cfg.T_a_C + ZERO_C, T_s = cfg.T_s_C + ZERO_C;
    const pEvent = [], expected = [];
    for (const kin of drawKinetics(cfg.fuel, drawLimit || 150)) {
      let minT = Infinity, meanP = 0;
      for (const parcel of sample) {
        const r = model.route(T_s, T_a, cfg.U, cfg.p_kPa, kin, parcel.D_impact, parcel.T_c);
        const T = model.threshold(T_a, cfg.U, cfg.p_kPa, kin, r.mode, parcel.D_impact, parcel.T_c).MHSIT;
        minT = Math.min(minT, T);
        meanP += model.normalCdf((T_s - T) / kin.fit.sigma) / sample.length;
      }
      pEvent.push(model.normalCdf((T_s - minT) / kin.fit.sigma));
      expected.push(meanP * hits.length);
    }
    return { pEvent: band(pEvent), expected: band(expected), draws: pEvent.length, sampled: sample.length };
  }

  const api = { probabilitySweep, boundary, ignitionLines, support, rigInterval, band, logisticLogit, logisticPhi };
  root.MCIBayes = api;
})(typeof window !== 'undefined' ? window : globalThis);
