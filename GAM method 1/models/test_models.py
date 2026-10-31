"""Small numerical/data integrity tests. Run: python -m unittest test_models.py"""
import unittest
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scipy.special import expit
from clean_data import clean_table
from model_common import penalised_objective, load_and_split, arguments, Design, RESULTS, TRANSCRIPTION


class IntegrityTests(unittest.TestCase):
    def test_likelihood_gradient(self):
        rng = np.random.default_rng(19)
        X = np.column_stack([np.ones(23), rng.normal(size=(23, 4))])
        y = rng.integers(0, 2, 23)
        P = np.diag([0, 2, 2, 2, 2])
        beta = rng.normal(size=5)
        error = check_grad(lambda b: penalised_objective(b, X, y, P)[0],
                           lambda b: penalised_objective(b, X, y, P)[1], beta)
        self.assertLess(error, 1e-5)

    def test_repeats_units_and_invalid_outcomes(self):
        raw = pd.read_csv(TRANSCRIPTION / "insanedoc_input.csv").iloc[:1].copy()
        repeat = raw.copy()
        repeat["trial_id"] = "genuine_second_injection"
        invalid = raw.copy()
        invalid["trial_id"] = "invalid_outcome"
        invalid["ignition"] = 3
        good, bad = clean_table(pd.concat([raw, repeat, invalid], ignore_index=True))
        self.assertEqual(len(good), 2)
        self.assertEqual(len(bad), 1)
        self.assertAlmostEqual(good.iloc[0].surface_temp_C, (1352 - 32) * 5 / 9)
        self.assertAlmostEqual(good.iloc[0].air_velocity_m_s, .91 * .3048)

    def test_source_coverage_and_manual_check(self):
        raw = pd.read_csv(TRANSCRIPTION / "insanedoc_input.csv")
        self.assertEqual(set(raw.pdf_page), set(range(143, 196)))
        self.assertFalse(raw.trial_id.duplicated().any())
        verified = raw[raw.pdf_page == 144]
        self.assertEqual(len(verified), 37)
        self.assertEqual(verified.extraction_status.unique().tolist(), ["page_visually_transcribed_and_checked"])
        self.assertAlmostEqual(verified.iloc[6].air_velocity_ft_s, 1.12)

    def test_clean_partition_and_group_split(self):
        raw = pd.read_csv(TRANSCRIPTION / "insanedoc_input.csv")
        good, bad = clean_table(raw)
        self.assertEqual(len(good) + len(bad), len(raw))
        self.assertEqual(good.fluid_type.nunique(), 5)
        args = arguments("test", "test").parse_args([])
        _, train, test, _ = load_and_split(args)
        self.assertTrue(set(train.test_group).isdisjoint(test.test_group))
        self.assertTrue(set(test.scenario) <= set(train.scenario))

    def test_saved_probability_bounds_and_common_holdout(self):
        identities = []
        for method in ["logistic", "gam", "bayesian"]:
            folder = RESULTS / method
            if not (folder / "heldout_predictions.csv").exists():
                self.skipTest("Run the three models to check their saved outputs.")
            meta = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(meta["data_sha256"], hashlib.sha256((TRANSCRIPTION / "cleaned/all_fluids.csv").read_bytes()).hexdigest())
            pred = pd.read_csv(folder / "heldout_predictions.csv").sort_values("trial_id")
            self.assertTrue(pred.predicted_probability.between(0, 1).all())
            identities.append(list(zip(pred.trial_id, pred.ignition)))
            curve = pd.read_csv(folder / "probability_curves.csv")
            for _, group in curve.groupby("curve_id"):
                self.assertTrue(np.all(np.diff(group.probability) >= -1e-10))
        self.assertEqual(identities[0], identities[1])
        self.assertEqual(identities[1], identities[2])


if __name__ == "__main__":
    unittest.main()
