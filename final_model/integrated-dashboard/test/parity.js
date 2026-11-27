// Parity test: the JavaScript port (js/model.js) against ODE3 itself (test/reference_cases.json, written by
// export_dashboard_data.py). Run from the integrated-dashboard folder:
//     node test/parity.js

'use strict';

const path = require('path');
const fs = require('fs');

require(path.join(__dirname, '..', 'js', 'params.js'));
const model = require(path.join(__dirname, '..', 'js', 'model.js'));

// Python writes Infinity and -Infinity, which JSON does not allow: map them to numbers that overflow to Infinity
const text = fs.readFileSync(path.join(__dirname, 'reference_cases.json'), 'utf8');
const cases = JSON.parse(text.replace(/-Infinity/g, '-1e999').replace(/Infinity/g, '1e999'));
let worst = 0;
let failures = 0;
for (const c of cases) {
  const kin = model.kinetics(c.fuel);
  const D = c.D;
  const got = model.threshold(c.T_a, c.U, c.p, kin, c.mode, D, c.T_c);
  const checks = [['MHSIT', got.MHSIT, c.MHSIT], ['T_chem', got.T_chem, c.T_chem], ['T_film', got.T_film, c.T_film],
    ['t_g', model.gasTime(c.U, kin), c.t_g],
    ['t_evap', model.evaporationTime(c.T_s, c.T_a, c.p, kin, D, c.T_c), c.t_evap]];
  for (const [name, a, b] of checks) {
    const bothInfinite = !Number.isFinite(a) && !Number.isFinite(b) && Math.sign(a) === Math.sign(b);
    const error = bothInfinite ? 0 : Math.abs(a - b) / Math.max(1, Math.abs(b));
    worst = Math.max(worst, error);
    if (!(error < 1e-6)) {
      failures += 1;
      console.log(`FAIL ${c.fuel} ${c.mode} ${name}: js ${a} python ${b}`);
    }
  }
}
console.log(`${cases.length} cases, worst relative difference ${worst.toExponential(2)}, ${failures} failures`);
process.exit(failures ? 1 : 0);
