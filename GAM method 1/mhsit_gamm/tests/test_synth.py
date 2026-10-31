"""
Checks the step-down simulator obeys its rules and that generated data match the input schema.
"""

from pathlib import Path

import numpy as np

from mhsit.config import load_config
from mhsit.io import REQUIRED_COLUMNS
from mhsit.synth import OUTPUT_COLUMNS, StepDownRules, generate_synthetic, simulate_run


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
N_SIMULATED_RUNS = 400
SIMULATION_SEED = 7
THRESHOLD_F = 1000.0
SCALE_F = 22.0
NOISE_SD_LIMIT = 5.0


def simulated_runs(start_offsets_F) -> list:
    """
    Simulates many runs with the default rules and no thermocouple noise.

    INPUTS:
        * start_offsets_F: start temperatures above threshold, one per run

    OUTPUTS:
        * list of (injections DataFrame, stop reason)
    """
    rng = np.random.default_rng(SIMULATION_SEED)
    return [simulate_run(THRESHOLD_F, SCALE_F, THRESHOLD_F + offset, rng) for offset in start_offsets_F]


def test_step_after_ignition_is_about_minus_50():
    """After an ignition the next true temperature is 50 F lower, give or take the 4 F step noise."""
    rules = StepDownRules()
    offsets = np.random.default_rng(1).uniform(-60.0, 250.0, N_SIMULATED_RUNS)
    steps = []
    for injections, stop_reason in simulated_runs(offsets):
        changes = np.diff(injections["duct_true_F"].to_numpy())
        steps.extend(changes[injections["ignited"].to_numpy()[:-1] == 1])
    steps = np.array(steps)
    assert len(steps) > 100
    limit = NOISE_SD_LIMIT * rules.step_down_sd_F
    assert np.all(np.abs(steps + rules.step_down_F) < limit)
    assert abs(np.median(steps) + rules.step_down_F) < 1.0


def test_reinject_after_noignition():
    """After a no-ignition (other than the first injection) the duct is held within the 3 F re-inject noise."""
    rules = StepDownRules()
    offsets = np.random.default_rng(2).uniform(-60.0, 250.0, N_SIMULATED_RUNS)
    for injections, stop_reason in simulated_runs(offsets):
        temps = injections["duct_true_F"].to_numpy()
        outcomes = injections["ignited"].to_numpy()
        for position in range(1, len(injections) - 1):
            if outcomes[position] == 0:
                assert abs(temps[position + 1] - temps[position]) < NOISE_SD_LIMIT * rules.reinject_sd_F
        if len(injections) > 1 and outcomes[0] == 0:
            assert np.isclose(temps[1] - temps[0], rules.step_up_F)


def test_stop_rules():
    """Every run ends for a stated reason and that reason matches its last injections."""
    rules = StepDownRules()
    offsets = np.random.default_rng(3).uniform(-60.0, 450.0, N_SIMULATED_RUNS)
    reasons = set()
    for injections, stop_reason in simulated_runs(offsets):
        outcomes = injections["ignited"].to_numpy()
        reasons.add(stop_reason)
        assert len(injections) <= rules.max_injections
        if stop_reason == "three misses":
            # The last three injections are misses with no ignition between them.
            assert np.all(outcomes[-rules.noignitions_to_stop:] == 0)
        elif stop_reason == "ignition streak":
            assert np.all(outcomes[-rules.max_consecutive_ignitions:] == 1)
        elif stop_reason == "first miss":
            assert len(injections) == 1 and outcomes[0] == 0
        elif stop_reason == "max injections":
            assert len(injections) == rules.max_injections
        else:
            raise AssertionError(f"Unexpected stop reason {stop_reason}")
        # No run may continue past three misses at a level.
        misses_in_a_row = 0
        for position, outcome in enumerate(outcomes):
            if outcome == 0 and position > 0:
                misses_in_a_row += 1
            elif outcome == 1:
                misses_in_a_row = 0
            if misses_in_a_row >= rules.noignitions_to_stop:
                assert position == len(outcomes) - 1
    assert {"three misses", "ignition streak", "first miss"} <= reasons


def test_generated_schema_matches_required_columns():
    """The synthetic table carries exactly the required columns, in the documented order."""
    frame, truth = generate_synthetic(load_config(CONFIG_PATH))
    assert list(frame.columns) == OUTPUT_COLUMNS
    assert set(frame.columns) == set(REQUIRED_COLUMNS)
    assert set(frame["ignited"].unique()) == {0, 1}
    assert frame.loc[frame["ignited"] == 0, "delay_s"].isna().all()
    assert len(truth["runs"]) == frame["run_id"].nunique()
