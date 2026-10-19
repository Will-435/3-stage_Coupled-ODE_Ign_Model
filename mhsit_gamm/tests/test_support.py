"""
Support labels: a query equal to a tested condition is interpolation, a query at 30 psia is extrapolation.
Also checks the refusal rule.
"""

import numpy as np
import pandas as pd

from mhsit.support import (EXTRAPOLATION, INTERPOLATION, REFUSED, WEAK, assign_status, run_conditions,
                           support_scores)


SCALES = {"V_fts": 2.0, "P_psia": 3.0, "Ta_F": 100.0}
CONFIG = {"refusal_width_F": 100.0, "sdt_F": {"JP-8": 700.0, "5606": None}}


def make_tested_runs() -> pd.DataFrame:
    """
    Four JP-8 spray runs near 1 ft/s, 14.4 psia, 120 F and one 5606 stream run.

    INPUTS:
        * none

    OUTPUTS:
        * run table from run_conditions
    """
    injections = pd.DataFrame({
        "run_id": [1, 1, 2, 3, 4, 5],
        "date": ["8/26/87", "8/26/87", "8/26/87", "8/27/87", "8/27/87", "8/28/87"],
        "fluid": ["JP-8"] * 5 + ["5606"],
        "mode": ["spray"] * 5 + ["stream"],
        "article": ["high realism"] * 6,
        "vel_fts": [1.0, 1.02, 0.95, 1.1, 2.0, 6.0],
        "air_press_psia": [14.4, 14.4, 14.3, 14.5, 14.4, 14.4],
        "air_temp_F": [125.0, 127.0, 118.0, 130.0, 122.0, 300.0],
    })
    return run_conditions(injections)


def test_tested_condition_is_interpolation():
    """A query on top of several tested JP-8 spray runs."""
    query = pd.DataFrame({"fluid": ["JP-8"], "mode": ["spray"], "vel_fts": [1.0], "air_press_psia": [14.4],
                          "air_temp_F": [125.0]})
    assert support_scores(query, make_tested_runs(), SCALES)["support_label"].iloc[0] == INTERPOLATION


def test_thirty_psia_is_extrapolation():
    """30 psia is 5.2 scaled units above the highest tested pressure."""
    query = pd.DataFrame({"fluid": ["JP-8"], "mode": ["spray"], "vel_fts": [1.0], "air_press_psia": [30.0],
                          "air_temp_F": [125.0]})
    assert support_scores(query, make_tested_runs(), SCALES)["support_label"].iloc[0] == EXTRAPOLATION


def test_single_nearby_run_is_weak_and_untested_mode_is_extrapolation():
    """One 5606 stream run nearby gives weak support, and JP-8 drip was never tested."""
    queries = pd.DataFrame({"fluid": ["5606", "JP-8"], "mode": ["stream", "drip"], "vel_fts": [6.0, 1.0],
                            "air_press_psia": [14.4, 14.4], "air_temp_F": [300.0, 125.0]})
    labels = support_scores(queries, make_tested_runs(), SCALES)["support_label"].tolist()
    assert labels == [WEAK, EXTRAPOLATION]


def test_refusal_rules():
    """Wide T50 interval, lower bound below the SDT, out-of-range value and the fluid temperature hook."""
    table = pd.DataFrame({
        "fluid": ["JP-8", "JP-8", "JP-8", "5606", "5606"],
        "support_label": [INTERPOLATION] * 5,
        "T50_width_F": [60.0, 150.0, 60.0, 60.0, 60.0],
        "T01_lb95_F": [900.0, 900.0, 650.0, -20.0, 900.0],
        "fluid_temp_F": [np.nan, np.nan, np.nan, np.nan, 200.0],
    })
    result = assign_status(table, CONFIG, "T50_width_F", ["T01_lb95_F"], ["T01_lb95_F"])
    assert result["status"].tolist() == [INTERPOLATION, REFUSED, REFUSED, REFUSED, EXTRAPOLATION]
    assert "fluid temperature not varied" in result["status_message"].iloc[4]
