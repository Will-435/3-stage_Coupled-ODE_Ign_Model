// Run the dashboard's own Monte Carlo engine (js/sim.js, with js/model.js and js/bayes.js) outside the browser, so
// make_figures.py draws exactly the droplets the dashboard shows for the same inputs and seed.
//
//     node tools/run_rig.js '<config JSON>'
//
// Prints one JSON object: the run's counts and probabilities, the credible interval from the posterior, the data-support
// check, and every droplet (diameter, outcome, path, temperature, route, MHSIT and P). With "summary_only": true in the
// config the droplets are left out, which keeps sweeps over many runs fast.

'use strict';

const path = require('path');
const js = path.join(__dirname, '..', 'js');
// params.js and data.js, for example from a run with rows left out (a relative folder is taken from the working folder)
const dataDir = process.env.MCI_DATA_DIR ? path.resolve(process.env.MCI_DATA_DIR) : js;
require(path.join(dataDir, 'params.js'));
require(path.join(dataDir, 'data.js'));
require(path.join(js, 'model.js'));
require(path.join(js, 'sim.js'));
require(path.join(js, 'bayes.js'));

const cfg = JSON.parse(process.argv[2]);
const summaryOnly = Boolean(cfg.summary_only);

(async () => {
  const result = await globalThis.MCISim.run(cfg);
  const interval = globalThis.MCIBayes.rigInterval(result, 150, 40);
  const support = globalThis.MCIBayes.support(cfg.fuel,
    { fuel: cfg.fuel, U: cfg.U, p_kPa: cfg.p_kPa, T_a_C: cfg.T_a_C, T_f_C: cfg.T_f_C, T_s_C: cfg.T_s_C });
  const out = {
    counts: result.counts, hits: result.hits, hitsViaFloor: result.hitsViaFloor, ignitedViaFloor: result.ignitedViaFloor,
    pEvent: result.pEvent, pAnyIndependent: result.pAnyIndependent, expectedIgnitions: result.expectedIgnitions,
    minMHSIT_C: result.minMHSIT_C, gasTime: result.gasTime, sigma: result.sigma, fit: result.fit, interval, support,
    outcomes: result.OUTCOMES,
  };
  if (!summaryOnly) {
    out.parcels = result.parcels.map(p => ({
      D: p.D, outcome: p.outcome, t: p.t, T_c: p.T_c, viaFloor: p.viaFloor,
      MHSIT: p.MHSIT === undefined ? null : p.MHSIT, P: p.P === undefined ? null : p.P, mode: p.mode || null,
      path: Array.from(p.path, v => Math.round(v * 1e5) / 1e5),
    }));
  }
  process.stdout.write(JSON.stringify(out));
})().catch(error => { console.error(error); process.exit(1); });
