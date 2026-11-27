// ODE3 ignition model, ported from ../ODE3/ode3_model.py (default log1p gas time).
//
// For one droplet that reaches the hot surface, this gives its minimum hot-surface ignition temperature (MHSIT) and
// its probability of igniting, P = Phi((T_s - MHSIT) / sigma). Two routes, as in ODE3:
//   drop  : the drop lands, heats on its vapour film to T_L (the boiling point) before air removes it (the film
//           gate), then the vapour-air gas next to the wall heats and Zu's induction clock runs for t_g.
//           The gas is heated by the surface and cooled by the droplet (at T_L) and by the ventilation air:
//           dT/dt = k_s (T_s - T) + k_g (T_L - T) + k_a (T_a - T).   MHSIT = max(T_film, T_chem).
//   spray : the droplet evaporates in the hot layer next to the wall (d^2-law) before touching it, and the clock
//           runs from t_evap to t_g. No liquid is left, so only the air cools the gas:
//           dT/dt = k_s (T_s - T) + k_a (T_a - T).   MHSIT = T_chem.
// A fit without k_a (an air-only ODE3 fit) uses the old gas stage, dT/dt = k_s (T_s - T) + k_g (T_a - T).
//   stream: ODE3 exactly as fitted to the trials (a 10 s injection, 3 mm drop size for the film gate), used by the
//           comparison charts. Any fit (for example a posterior draw) can be passed to kinetics(fuel, fit).
// The numbers (fitted parameters, kinetics, fuel properties, quadrature nodes) come from js/params.js, written by
// export_dashboard_data.py. test/parity.js checks this port against ODE3 itself.

(function (root) {
  'use strict';

  const P = root.MCI_PARAMS || (typeof require !== 'undefined' ? require('./params.js') : null);
  const C = P.constants;
  const NODES = P.gauss_legendre.nodes;
  const LOG_WEIGHTS = P.gauss_legendre.weights.map(Math.log);
  const K_BOLTZMANN = 1.380649e-23;
  const STREAM_RESIDENCE_S = 10.0;       // ODE3 default t_res0 for a stream (the report's 10 s injection)
  const STREAM_DROP_M = 3e-3;            // ODE3 default drop_diameter_m

  // ------------------------------------------------------------------ set-up

  function kinetics(fuel, fit) {
    const k = P.kinetics[fuel];
    return {
      fuel: fuel,
      logF: Math.log(k.f_ms_atm2 * 1e-3),
      EoverR: k.E_kcal_mol / C.R_KCAL,
      n: k.n_pressure,
      liquid: P.fuel[fuel],
      fit: fit || P.fits[fuel],
    };
  }

  function boilingK(kin) {
    return kin.liquid.T_b_C + C.ZERO_C_IN_K;
  }

  // ------------------------------------------------------------------ air properties (ODE3's fits to Incropera A.4)

  function airConductivity(T) { return 2.414e-2 * Math.pow(T / C.ZERO_C_IN_K, 0.82); }
  function airKinematicViscosity(T, pKPa) { return 1.33e-5 * Math.pow(T / C.ZERO_C_IN_K, 1.76) * (C.P0_KPA / pKPa); }
  function airHeatCapacity(T) { return 1007.0 + 3.7e-4 * (T - 300.0) * (T - 300.0); }
  function airDensity(T, pKPa) { return pKPa * 1e3 / (C.R_AIR * T); }
  function airViscosity(T, pKPa) { return airKinematicViscosity(T, pKPa) * airDensity(T, pKPa); }

  // ------------------------------------------------------------------ the drop (ODE3 stages 0 and 1)

  // k_d = 3 h_d / (2 rho_l c_l D), k_ad = 3 h_ad / (rho_l c_l D), h_ad from Ranz-Marshall at the film temperature.
  // speed is the air speed past the drop (ODE3 uses the ventilation speed U).
  function dropRates(T_a, speed, pKPa, kin, D) {
    const liquid = kin.liquid;
    const heatCapacity = liquid.rho_l * liquid.c_l * D;
    const T_film = 0.5 * (T_a + boilingK(kin));
    const reynolds = speed * D / airKinematicViscosity(T_film, pKPa);
    const h_ad = airConductivity(T_film) / D * (2.0 + 0.6 * Math.sqrt(reynolds) * Math.pow(C.AIR_PRANDTL, 1.0 / 3.0));
    return { k_d: 1.5 * C.FILM_COEFFICIENT / heatCapacity, k_ad: 3.0 * h_ad / heatCapacity };
  }

  // Time for drag to push a frictionless drop a distance L_d from rest (ODE3 drag_residence_estimate)
  function dragResidence(T_a, U, pKPa, kin, D) {
    if (U <= 0) { return Infinity; }
    const rho_a = airDensity(T_a, pKPa);
    const reynolds = Math.max(U * D / airKinematicViscosity(T_a, pKPa), 1e-12);
    const drag = 24.0 / reynolds * (1.0 + 0.15 * Math.pow(reynolds, 0.687));
    return Math.sqrt(8.0 / 3.0 * C.DROP_PATH_M * D * kin.liquid.rho_l / (rho_a * drag)) / U;
  }

  // t_res(U) for a single drop: log1p form with a = 1 and t_res(U_ref) equal to the drag estimate (ODE3 default)
  function fuelResidence(T_a, U, pKPa, kin, D) {
    const coef = 1.0;
    const t0 = dragResidence(T_a, C.U_REF, pKPa, kin, D) * (1.0 + coef * Math.log(2.0));
    return t0 / (1.0 + coef * Math.log1p(U / C.U_REF));
  }

  // T_film: lowest surface temperature at which the film forms before the drop leaves (ODE3 film_threshold).
  // A stream stays for the 10 s injection (ODE3's default for streams).
  function filmThreshold(T_a, U, pKPa, kin, D, T_c, mode) {
    const T_L = boilingK(kin);
    if (T_c >= T_L) { return -Infinity; }
    const r = dropRates(T_a, U, pKPa, kin, D);
    const rate = r.k_d + r.k_ad;
    const tRes = mode === 'stream' ? STREAM_RESIDENCE_S : fuelResidence(T_a, U, pKPa, kin, D);
    const T_inf = T_L + (T_L - T_c) / Math.expm1(rate * tRes);
    return (rate * T_inf - r.k_ad * T_a) / r.k_d;
  }

  // d^2-law evaporation time in the hot layer next to the wall (ODE3 evaporation_time)
  function evaporationTime(T_s, T_a, pKPa, kin, D0, T_d0) {
    const liquid = kin.liquid;
    const T_b = boilingK(kin);
    const T_start = Math.min(T_d0, T_b);
    const T_m = 0.5 * (T_s + T_a);
    if (T_m <= T_b) { return Infinity; }
    const c_p = airHeatCapacity(T_m);
    const transfer = c_p * (T_m - T_b) / (liquid.h_fg + liquid.c_l * (T_b - T_start));
    const rate = 8.0 * airConductivity(T_m) * Math.log1p(transfer) / (liquid.rho_l * c_p);
    return D0 * D0 / rate;
  }

  // ------------------------------------------------------------------ the gas and the clock (ODE3 stage 2)

  function gasTime(U, kin) {
    const fit = kin.fit;
    return fit.t_g0 / (1.0 + fit.b_g * Math.log1p(U / C.U_REF));
  }

  // The gas stage as dT/dt = rate (T_eq - T): its total rate and the temperature it heads towards (ODE3 gas_balance)
  function gasBalance(T_s, T_a, kin, mode) {
    const fit = kin.fit;
    if (!Number.isFinite(fit.k_a)) {
      const rate = fit.k_s + fit.k_g;
      return { rate, T_eq: (fit.k_s * T_s + fit.k_g * T_a) / rate };
    }
    if (mode === 'spray') {
      const rate = fit.k_s + fit.k_a;
      return { rate, T_eq: (fit.k_s * T_s + fit.k_a * T_a) / rate };
    }
    const rate = fit.k_s + fit.k_g + fit.k_a;
    return { rate, T_eq: (fit.k_s * T_s + fit.k_g * boilingK(kin) + fit.k_a * T_a) / rate };
  }

  // log I at the end of the clock window (ODE3 log_progress)
  function logProgress(T_s, T_a, U, pKPa, kin, mode, D, T_c) {
    const tG = gasTime(U, kin);
    const { rate, T_eq } = gasBalance(T_s, T_a, kin, mode);
    let start, T_start;
    if (mode === 'spray') {
      start = evaporationTime(T_s, T_a, pKPa, kin, D, T_c);
      T_start = T_a;
    } else {
      start = 0.0;
      T_start = boilingK(kin);
    }
    const width = tG - start;
    if (!(width > 0)) { return -Infinity; }
    const logPressure = kin.n * Math.log(pKPa / C.P0_KPA) - kin.logF;
    let maximum = -Infinity;
    const terms = new Array(NODES.length);
    for (let i = 0; i < NODES.length; i++) {
      const t = start + width * (NODES[i] + 1.0) / 2.0;
      const T = T_eq + (T_start - T_eq) * Math.exp(-rate * t);
      terms[i] = logPressure - kin.EoverR / T + LOG_WEIGHTS[i];
      if (terms[i] > maximum) { maximum = terms[i]; }
    }
    let sum = 0.0;
    for (let i = 0; i < terms.length; i++) { sum += Math.exp(terms[i] - maximum); }
    return Math.log(width / 2.0) + maximum + Math.log(sum);
  }

  // T_chem: surface temperature at which I = 1, by bisection (ODE3 chemistry_threshold)
  function chemistryThreshold(T_a, U, pKPa, kin, mode, D, T_c) {
    let low = T_a;
    let high = C.T_SEARCH_HIGH_K;
    if (logProgress(high, T_a, U, pKPa, kin, mode, D, T_c) < 0.0) { return Infinity; }
    if (logProgress(low, T_a, U, pKPa, kin, mode, D, T_c) >= 0.0) { return T_a; }
    for (let i = 0; i < C.BISECTION_STEPS; i++) {
      const middle = 0.5 * (low + high);
      if (logProgress(middle, T_a, U, pKPa, kin, mode, D, T_c) < 0.0) { low = middle; } else { high = middle; }
    }
    return 0.5 * (low + high);
  }

  // MHSIT (K) for one droplet. mode "drop" or "spray". T_c is the droplet's temperature on reaching the wall (K).
  function threshold(T_a, U, pKPa, kin, mode, D, T_c) {
    if (mode === 'stream') { D = STREAM_DROP_M; }
    const chem = chemistryThreshold(T_a, U, pKPa, kin, mode, D, T_c);
    const film = mode === 'spray' ? -Infinity : filmThreshold(T_a, U, pKPa, kin, D, T_c, mode);
    return { MHSIT: Math.max(chem, film), T_chem: chem, T_film: film };
  }

  // Route for a droplet at the wall: it evaporates in the hot layer (spray) if that takes less than the gas time,
  // otherwise it lands and film-boils (drop).
  function route(T_s, T_a, U, pKPa, kin, D, T_c) {
    const tEvap = evaporationTime(T_s, T_a, pKPa, kin, D, T_c);
    const tG = gasTime(U, kin);
    return { mode: tEvap < tG ? 'spray' : 'drop', t_evap: tEvap, t_g: tG };
  }

  // ------------------------------------------------------------------ statistics

  // Standard normal CDF, via erfc (Numerical Recipes Chebyshev fit, relative error below 1.2e-7)
  function erfc(x) {
    const z = Math.abs(x);
    const t = 1.0 / (1.0 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2.0 - r;
  }

  function normalCdf(z) {
    if (z === Infinity) { return 1.0; }
    if (z === -Infinity) { return 0.0; }
    return 0.5 * erfc(-z / Math.SQRT2);
  }

  const api = {
    kinetics, boilingK, airDensity, airViscosity, airKinematicViscosity, airConductivity, airHeatCapacity,
    dropRates, dragResidence, fuelResidence, filmThreshold, evaporationTime, gasTime, gasBalance, logProgress,
    chemistryThreshold, threshold, route, normalCdf, K_BOLTZMANN, PARAMS: P,
  };
  root.MCIModel = api;
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; }
})(typeof window !== 'undefined' ? window : globalThis);
