// Monte Carlo rig: droplets fly from a leak to a hot surface, then ODE3 decides whether each one that lands ignites.
//
// Geometry (2D, x along the airflow, y up):
//   leak at (0, y_leak), spraying towards +x in a flat fan of half-angle theta
//   hot surface: a vertical face at x = L from y = 0 to y = h
//   floor: flat and smooth at y = 0, level with the base of the surface, so nothing can pass underneath. A droplet
//   that lands on it slides along it, pushed by the air (no friction, no random step), until it reaches the base of
//   the hot surface, or stops if there is no air to push it.
// Each simulated droplet is a "parcel" that carries an equal volume of fuel. Its diameter is drawn from the
// volume-weighted size distribution (Rosin-Rammler or log-normal, README.md), so the counts are fractions of the fuel.
//
// Flight, per time step dt (implicit Euler for the drag, Euler-Maruyama for the random walk):
//   relaxation time tau = rho_l D^2 / (18 mu_a) / (1 + 0.15 Re^0.687)        Stokes with Schiller-Naumann
//   drift velocity v_inf = (U, 0) + g tau                                     air speed plus settling
//   v <- (v + (dt / tau) v_inf) / (1 + dt / tau)      implicit Euler, tau taken at the start of the step
//   x <- x + v dt + sqrt(2 K dt) * N(0, 1)              with the new v, in both directions
// Implicit Euler stays stable however small tau is compared with dt, so the smallest droplets need no extra steps.
// The last term is the Brownian (Wiener) step. K = K_turb / (1 + St) + D_Brownian, with K_turb = I U_eff l the eddy
// diffusivity of the air and St = tau U_eff / l the droplet's Stokes number. Molecular Brownian motion alone
// (k_B T / (3 pi mu D)) is about 1e-11 m^2/s for a 50 micron droplet, far too small to matter, so the random walk
// stands for turbulent dispersion, as is usual for droplets.
//   droplet temperature: dT/dt = k_ad (T_a - T), Ranz-Marshall at the droplet's speed relative to the air, capped
//   at the boiling point. In-flight evaporation (d^2-law) only when the air is above the boiling point.
// Every run stops each droplet after MAX_TIME = 10 s.

(function (root) {
  'use strict';

  const model = root.MCIModel || (typeof require !== 'undefined' ? require('./model.js') : null);
  const C = model.PARAMS.constants;
  const GRAVITY = 9.81;
  const D_MIN = 2e-6;
  const D_MAX = 3e-3;
  const MAX_PATH_POINTS = 160;
  const MAX_TIME = 10.0;                 // s, the longest a droplet is followed
  const FLOOR_Y = 0.0;                   // the floor is level with the base of the hot surface

  const OUTCOMES = {
    IGNITED: 'ignited',
    HIT: 'hit, no ignition',
    PASSED: 'missed: passed over the surface',
    STUCK: 'missed: stopped on the floor',
    AIRBORNE: 'missed: still airborne',
    EVAPORATED: 'missed: evaporated in flight',
  };

  // ------------------------------------------------------------------ random numbers (seeded, reproducible)

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussianSource(uniform) {
    let spare = null;
    return function () {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0, v = 0;
      while (u <= 1e-300) { u = uniform(); }
      v = uniform();
      const r = Math.sqrt(-2.0 * Math.log(u));
      spare = r * Math.sin(2.0 * Math.PI * v);
      return r * Math.cos(2.0 * Math.PI * v);
    };
  }

  // ------------------------------------------------------------------ droplet sizes

  // Volume-weighted diameter (m). Rosin-Rammler: v(D) = 1 - exp(-a (D / SMD)^b). SMD is the true Sauter mean only when
  // a = Gamma(1 - 1/b)^(-b), which is 1/pi for b = 2 (the default a = 0.3183). Log-normal: ln(D / D_v50) ~ N(0,
  // ln G), with D_v50 = SMD exp(sigma^2 / 2) so that its Sauter mean equals SMD.
  function sampleDiameter(cfg, uniform, gaussian) {
    const smd = cfg.smd_um * 1e-6;
    let D;
    if (cfg.distribution === 'lognormal') {
      const sigma = Math.log(cfg.G);
      D = smd * Math.exp(0.5 * sigma * sigma) * Math.exp(sigma * gaussian());
    } else {
      const u = uniform();
      D = smd * Math.pow(-Math.log(1.0 - u) / cfg.rr_a, 1.0 / cfg.rr_b);
    }
    return Math.min(Math.max(D, D_MIN), D_MAX);
  }

  // ------------------------------------------------------------------ one droplet's flight

  function fly(cfg, env, D, uniform, gaussian) {
    const kin = env.kin;
    const rho_l = kin.liquid.rho_l;
    const T_b = model.boilingK(kin);
    const halfAngle = cfg.half_angle_deg * Math.PI / 180.0;
    const angle = (2.0 * uniform() - 1.0) * halfAngle;
    let x = 0.0, y = Math.max(cfg.y_leak, FLOOR_Y);
    let vx = cfg.launch_speed * Math.cos(angle), vy = cfg.launch_speed * Math.sin(angle);
    let onFloor = y <= FLOOR_Y;
    if (onFloor) { vy = 0.0; }
    let floorFrom = onFloor ? 0.0 : null, floorTime = 0.0;
    let T_d = Math.min(env.T_f, T_b);
    let d2 = D * D;
    let t = 0.0;
    const path = [x, y];
    let step = 0;
    const finish = (outcome, xEnd, yEnd) => ({ outcome, path, t, T_c: T_d, D_impact: Math.sqrt(d2), x: xEnd, y: yEnd,
      viaFloor: floorFrom !== null, floorFrom, floorTime });
    while (true) {
      const diameter = Math.sqrt(d2);
      const dt = t < 0.02 ? 2.5e-4 : 2e-3;
      const relX = env.U - vx, relY = onFloor ? 0.0 : -vy;
      const relSpeed = Math.hypot(relX, relY);
      const reynolds = env.rho_a * relSpeed * diameter / env.mu_a;
      const tau = rho_l * diameter * diameter / (18.0 * env.mu_a) / (1.0 + 0.15 * Math.pow(reynolds, 0.687));
      const ratio = dt / tau;
      let xNew, yNew;
      if (onFloor) {
        // sliding on the smooth floor: air drag only, the floor carries the weight, eddies are damped at the wall
        vx = (vx + ratio * env.U) / (1.0 + ratio);
        xNew = x + vx * dt;
        yNew = FLOOR_Y;
        floorTime += dt;
      } else {
        const driftX = env.U, driftY = -GRAVITY * tau;
        vx = (vx + ratio * driftX) / (1.0 + ratio);
        vy = (vy + ratio * driftY) / (1.0 + ratio);
        const stokes = tau * env.U_eff / cfg.eddy_length;
        const brownian = model.K_BOLTZMANN * env.T_a / (3.0 * Math.PI * env.mu_a * diameter);
        const K = env.K_turb / (1.0 + stokes) + brownian;
        const spread = Math.sqrt(2.0 * K * dt);
        xNew = x + vx * dt + spread * gaussian();
        yNew = y + vy * dt + spread * gaussian();
      }
      // heating or cooling by the air (the floor is at air temperature), capped at the boiling point
      const rates = model.dropRates(env.T_a, relSpeed, env.p, kin, diameter);
      T_d = Math.min(env.T_a + (T_d - env.T_a) * Math.exp(-rates.k_ad * dt), T_b);
      t += dt;
      step += 1;
      // evaporation, only when the air itself is above the boiling point
      if (env.evapRate > 0) {
        d2 -= env.evapRate * dt;
        if (d2 <= D_MIN * D_MIN) {
          path.push(xNew, yNew);
          d2 = D_MIN * D_MIN;
          return finish(OUTCOMES.EVAPORATED, xNew, yNew);
        }
      }
      if (onFloor) {
        if (xNew >= cfg.L) {
          path.push(cfg.L, FLOOR_Y);
          return finish('hit', cfg.L, FLOOR_Y);
        }
        if (t > MAX_TIME || (env.U <= 0 && Math.abs(vx) < 1e-4)) {
          path.push(xNew, FLOOR_Y);
          return finish(OUTCOMES.STUCK, xNew, FLOOR_Y);
        }
      } else {
        // which comes first inside this step: reaching the surface plane or touching the floor
        const sSurface = xNew >= cfg.L ? (cfg.L - x) / (xNew - x) : Infinity;
        const sFloor = yNew < FLOOR_Y ? (FLOOR_Y - y) / (yNew - y) : Infinity;
        if (sSurface <= sFloor && Number.isFinite(sSurface)) {
          const yCross = y + (yNew - y) * sSurface;
          path.push(cfg.L, yCross);
          return finish(yCross <= cfg.h ? 'hit' : OUTCOMES.PASSED, cfg.L, yCross);
        }
        if (Number.isFinite(sFloor)) {
          xNew = x + (xNew - x) * sFloor;
          yNew = FLOOR_Y;
          vy = 0.0;
          onFloor = true;
          floorFrom = xNew;
          path.push(xNew, yNew);
        }
        if (t > MAX_TIME || xNew < -cfg.L) {
          path.push(xNew, yNew);
          return finish(onFloor ? OUTCOMES.STUCK : OUTCOMES.AIRBORNE, xNew, yNew);
        }
      }
      if (t < 0.02 || step % 4 === 0) { path.push(xNew, yNew); }
      x = xNew;
      y = yNew;
    }
  }

  function thinPath(path) {
    const points = path.length / 2;
    if (points <= MAX_PATH_POINTS) { return Float32Array.from(path); }
    const out = new Float32Array(MAX_PATH_POINTS * 2);
    for (let i = 0; i < MAX_PATH_POINTS; i++) {
      const j = Math.round(i * (points - 1) / (MAX_PATH_POINTS - 1));
      out[2 * i] = path[2 * j];
      out[2 * i + 1] = path[2 * j + 1];
    }
    return out;
  }

  // ------------------------------------------------------------------ the whole run

  // cfg: fuel, U (m/s), p_kPa, T_a_C, T_f_C, T_s_C, L, h, y_leak, launch_speed, half_angle_deg,
  //      distribution ('rosin_rammler' or 'lognormal'), smd_um, rr_a, rr_b, G, turbulence_intensity, eddy_length,
  //      scatter ('independent' or 'shared'), n, seed
  // onProgress(fraction) is called between chunks. Returns a promise of the results.
  async function run(cfg, onProgress) {
    const kin = model.kinetics(cfg.fuel);
    const T_a = cfg.T_a_C + C.ZERO_C_IN_K;
    const T_s = cfg.T_s_C + C.ZERO_C_IN_K;
    const T_b = model.boilingK(kin);
    const U_eff = Math.max(cfg.U, 0.1);
    const env = {
      kin, T_a, T_s, U: cfg.U, p: cfg.p_kPa, T_f: cfg.T_f_C + C.ZERO_C_IN_K, U_eff,
      rho_a: model.airDensity(T_a, cfg.p_kPa), mu_a: model.airViscosity(T_a, cfg.p_kPa),
      K_turb: cfg.turbulence_intensity * U_eff * cfg.eddy_length,
      evapRate: 0,
    };
    if (T_a > T_b) {
      // d^2-law rate in air hotter than the boiling point (as ODE3's evaporation_time, with the air temperature)
      const c_p = model.airHeatCapacity(T_a);
      const transfer = c_p * (T_a - T_b) / (kin.liquid.h_fg + kin.liquid.c_l * (T_b - Math.min(env.T_f, T_b)));
      env.evapRate = 8.0 * model.airConductivity(T_a) * Math.log1p(transfer) / (kin.liquid.rho_l * c_p);
    }
    const uniform = mulberry32(cfg.seed);
    const gaussian = gaussianSource(uniform);
    const parcels = [];
    const chunk = 100;
    for (let i = 0; i < cfg.n; i++) {
      const D = sampleDiameter(cfg, uniform, gaussian);
      const flight = fly(cfg, env, D, uniform, gaussian);
      const parcel = { id: i, D, outcome: flight.outcome, t: flight.t, T_c: flight.T_c, D_impact: flight.D_impact,
        end: [flight.x, flight.y], path: thinPath(flight.path), viaFloor: flight.viaFloor, floorFrom: flight.floorFrom,
        floorTime: flight.floorTime };
      if (flight.outcome === 'hit') {
        const r = model.route(T_s, T_a, cfg.U, cfg.p_kPa, kin, parcel.D_impact, parcel.T_c);
        const th = model.threshold(T_a, cfg.U, cfg.p_kPa, kin, r.mode, parcel.D_impact, parcel.T_c);
        parcel.mode = r.mode;
        parcel.t_evap = r.t_evap;
        parcel.MHSIT = th.MHSIT;
        parcel.T_film = th.T_film;
        parcel.T_chem = th.T_chem;
        parcel.P = model.normalCdf((T_s - th.MHSIT) / kin.fit.sigma);
      }
      parcels.push(parcel);
      if (onProgress && (i + 1) % chunk === 0) {
        onProgress((i + 1) / cfg.n);
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }
    // Ignition of each droplet that lands. "independent" (default): each droplet draws its own outcome with
    // probability P. "shared": one scatter draw for the whole leak event (sigma was fitted per trial, so every droplet
    // in a trial shares it), which makes the droplets ignite together.
    // The leak-event probability pEvent = Phi((T_s - min MHSIT) / sigma) is the one consistent with how ODE3 was
    // fitted (one probability per trial). pAnyIndependent = 1 - prod(1 - P) treats droplets as separate trials and
    // overstates the risk when many droplets land.
    const sigma = kin.fit.sigma;
    const sharedOffset = sigma * gaussian();
    let logNone = 0.0, expected = 0.0, minMHSIT = Infinity;
    for (const parcel of parcels) {
      if (parcel.outcome !== 'hit') { continue; }
      const ignites = cfg.scatter === 'independent' ? uniform() < parcel.P : (T_s - parcel.MHSIT) > sharedOffset;
      parcel.outcome = ignites ? OUTCOMES.IGNITED : OUTCOMES.HIT;
      expected += parcel.P;
      logNone += Math.log1p(-Math.min(parcel.P, 1 - 1e-16));
      minMHSIT = Math.min(minMHSIT, parcel.MHSIT);
    }
    const counts = {};
    for (const name of Object.values(OUTCOMES)) { counts[name] = 0; }
    for (const parcel of parcels) { counts[parcel.outcome] += 1; }
    const hits = counts[OUTCOMES.IGNITED] + counts[OUTCOMES.HIT];
    const hitsViaFloor = parcels.filter(p => (p.outcome === OUTCOMES.IGNITED || p.outcome === OUTCOMES.HIT) && p.viaFloor).length;
    const ignitedViaFloor = parcels.filter(p => p.outcome === OUTCOMES.IGNITED && p.viaFloor).length;
    const pEvent = hits ? model.normalCdf((T_s - minMHSIT) / sigma) : 0.0;
    const pAnyIndependent = 1.0 - Math.exp(logNone);
    if (onProgress) { onProgress(1); }
    return {
      cfg, parcels, counts, hits, hitsViaFloor, ignitedViaFloor, OUTCOMES, sigma, sharedOffset, expectedIgnitions: expected,
      pEvent, pAnyIndependent, maxTime: MAX_TIME,
      minMHSIT_C: Number.isFinite(minMHSIT) ? minMHSIT - C.ZERO_C_IN_K : null,
      gasTime: model.gasTime(cfg.U, kin), fit: kin.fit, T_b_C: kin.liquid.T_b_C,
    };
  }

  const api = { run, OUTCOMES, MAX_TIME, sampleDiameter, mulberry32, gaussianSource };
  root.MCISim = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof window !== 'undefined' ? window : globalThis);
