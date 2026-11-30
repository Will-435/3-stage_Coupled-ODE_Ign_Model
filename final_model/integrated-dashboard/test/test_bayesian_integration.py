"""Check the shared Bayesian fit and Python/JavaScript posterior predictions.

Run after export_dashboard_data.py with the project venv.
"""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import make_figures as figures
import export_dashboard_data as exporter
import bayes_uncertainty_ode3 as bayes
import ode3_model as ode3


class BayesianIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = figures.read_js_object(HERE / "js/data.js", "DATA")["JP-8"]
        cls.params = figures.read_js_object(HERE / "js/params.js", "PARAMS")

    def test_recommended_priors_apply_to_all_six_parameters(self):
        # No observations: the objective must equal Sam's six explicit prior penalties.
        empty = {key: np.array([], dtype=float) for key in ("T_s", "T_a", "v", "p", "y")}
        empty["mode"] = np.array([], dtype=str)
        theta = np.array([1.0, -2.0, 0.75, np.log(30) + 0.5, 1.0, 2.0])
        expected = 0.5 * ((1 / 2)**2 + (-2 / 2)**2 + (0.75 / 1.5)**2 + 0.5**2 + (1 / 2)**2 + (2 / 2)**2)
        self.assertAlmostEqual(-bayes.log_post(theta, empty, ode3.kinetics("JP-8")), expected)
        theta[4] = -0.1
        self.assertEqual(bayes.log_post(theta, empty, ode3.kinetics("JP-8")), -np.inf)

    def test_standalone_and_exporter_select_identical_trials(self):
        direct, direct_dates, _ = bayes.load_trials()
        exported, exported_dates, _ = exporter.load()
        self.assertEqual(len(direct["y"]), 77)
        self.assertEqual(int(sum(direct["y"])), 32)
        for key in direct:
            np.testing.assert_array_equal(direct[key], exported[key])
        np.testing.assert_array_equal(direct_dates, exported_dates)
        self.assertEqual(len(bayes.load_trials(excluded_rows=())[0]["y"]), 89)

    def test_saved_fit_and_exports_share_model_and_map(self):
        exporter.validate_export(self.block, self.params)
        params, _, saved = ode3.load_saved_fit()
        self.assertEqual(saved["bayesian_model"], self.block["posterior"]["model"])
        for key in ("k_s", "k_g", "k_a", "t_g0", "b_g", "sigma"):
            self.assertEqual(params[key], self.params["fits"]["JP-8"][key])
        np.testing.assert_array_equal(saved["theta"], self.block["posterior"]["map"]["theta"])

    def test_stale_or_mixed_exports_are_rejected(self):
        stale = copy.deepcopy(self.block)
        stale["posterior"]["model"]["data_sha256"] = "same row count, different observations"
        with self.assertRaisesRegex(ValueError, "training rows changed"):
            exporter.validate_export(stale, self.params)
        mixed = copy.deepcopy(self.params)
        mixed["fits"]["JP-8"]["k_a"] *= 2
        with self.assertRaisesRegex(ValueError, "different ODE3 fits"):
            exporter.validate_export(self.block, mixed)
        # The browser must also refuse mixed parameter/posterior files.
        script = """
          require('./js/params.js'); require('./js/data.js'); require('./js/model.js');
          globalThis.MCI_PARAMS.fits['JP-8'].k_a *= 2;
          try { require('./js/bayes.js'); process.exit(1); }
          catch (error) { if (!error.message.includes('fit and posterior differ')) throw error; }
        """
        subprocess.run(["node", "-e", script], cwd=HERE, check=True)
        with tempfile.TemporaryDirectory() as folder:
            stale_fit = Path(folder) / "fit.json"
            stale_fit.write_text(json.dumps({"bayesian_model": {"implementation_sha256": "old"}}))
            with self.assertRaisesRegex(ValueError, "older Bayesian model"):
                ode3.load_saved_fit(stale_fit)
        # Cached fits must change when the shared priors/sampler change, even if ode3_model.py does not.
        with patch.object(ode3, "implementation_fingerprint", return_value="first"):
            first = ode3.fingerprint(ode3.TRIALS_DEFAULT, "JP-8")
        with patch.object(ode3, "implementation_fingerprint", return_value="second"):
            second = ode3.fingerprint(ode3.TRIALS_DEFAULT, "JP-8")
        self.assertNotEqual(first, second)

    def test_dashboard_and_report_posterior_curves_match(self):
        conditions = figures.DEFAULT_CONDITIONS
        speeds = np.array([0.0, 0.61, 1.22, 3.35, 5.0])
        temperatures = np.array([550.0, 650.0, 750.0])
        script = """
          require('./js/params.js'); require('./js/data.js'); require('./js/model.js');
          require('./js/sim.js'); require('./js/bayes.js');
          const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
          const b = globalThis.MCIBayes, c = input.conditions;
          process.stdout.write(JSON.stringify({
            boundary: b.boundary('JP-8', c, input.speeds),
            lines: b.ignitionLines('JP-8', c, input.speeds, [0.5, 0.1, 0.01]),
            probability: b.probabilitySweep('JP-8', c, input.temperatures),
            support: b.support('JP-8', c)
          }));
        """
        result = subprocess.run(["node", "-e", script], cwd=HERE, check=True, text=True,
                                input=json.dumps({"conditions": conditions, "speeds": speeds.tolist(),
                                                  "temperatures": temperatures.tolist()}), capture_output=True)
        js = json.loads(result.stdout)
        draws = self.block["posterior"]["draws"]
        parameters = [figures.ode3_parameters(d) for d in draws]
        sigmas = np.array([d["sigma"] for d in draws])
        kin = ode3.kinetics("JP-8")
        matrix = figures.posterior_mhsit_matrix(parameters, kin, conditions, speeds)
        theta_draws = np.array([np.r_[np.log([d["k_s"], d["k_g"], d["t_g0"], d["sigma"]]),
                                      d["b_g"], np.log(d["k_a"])] for d in draws])
        for target, line in zip([0.5, 0.1, 0.01], js["lines"]["lines"]):
            expected = figures.credible_band(matrix + sigmas[:, None] * norm.ppf(target))
            np.testing.assert_allclose(bayes.threshold_band(theta_draws, target, conditions["T_a_C"], speeds,
                                                           conditions["p_kPa"]), expected, atol=1e-7)
            for key, band in zip(["lo", "med", "hi"], expected):
                np.testing.assert_allclose(line[key], band, atol=1e-6)
        for key, band in zip(["lo", "med", "hi"], figures.credible_band(matrix)):
            np.testing.assert_allclose(js["boundary"]["ode"][key], band, atol=1e-6)
        logistic = self.block["logistic"]
        logistic_draws = figures.logistic_weight_draws(logistic)
        logistic_boundary = np.array([figures.logistic_t50_c(logistic, w, conditions["p_kPa"], speeds,
                                                            conditions["T_a_C"]) for w in logistic_draws])
        low, _, high = figures.credible_band(logistic_boundary)
        np.testing.assert_allclose(js["boundary"]["logistic"]["lo"], low, atol=1e-6)
        np.testing.assert_allclose(js["boundary"]["logistic"]["hi"], high, atol=1e-6)
        at_point = figures.posterior_mhsit_matrix(parameters, kin, conditions, [conditions["U"]])[:, 0]
        probabilities = norm.cdf((temperatures[None, :] - at_point[:, None]) / sigmas[:, None])
        for key, band in zip(["lo", "med", "hi"], figures.credible_band(probabilities)):
            np.testing.assert_allclose(js["probability"]["ode"][key], band, atol=1e-6)
        self.assertAlmostEqual(js["support"]["width"], np.percentile(at_point, 97.5) - np.percentile(at_point, 2.5), places=5)
        self.assertEqual(js["support"]["threshold"], self.block["posterior"]["support_width_threshold_K"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
