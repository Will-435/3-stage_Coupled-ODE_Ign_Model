"""
Checks load_injections accepts the synthetic file and a minimal file with unknown columns,
and rejects a file missing a required column with a message naming it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mhsit.config import load_config
from mhsit.io import load_injections, nominal_air_temp_F, nominal_pressure_psia, nominal_velocity_fts
from mhsit.synth import generate_synthetic


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
MINIMAL_ROWS = """order,run_id,seq_in_run,date,article,fluid,mode,spray_dir,location,flow,vel_fts,air_temp_F,air_press_psia,duct_temp_F,ignited,delay_s,flag,page,mystery
1,1,1,8/26/87,simple duct,5606,spray,upstream,,,0.91,133,14.13,1352,1,6.1,,143,a
2,1,2,8/26/87,simple duct,5606,spray,upstream,,,0.95,131,14.15,1301,0,,,143,b
3,2,1,8/27/87,high realism,JP-8,stream,,3,2,6.1,320,10.2,1180,1,3.3,,144,c
4,2,2,8/27/87,high realism,JP-8,stream,,3,2,5.9,318,10.1,1130,0,,bad reading,144,d
"""


def write_minimal(tmp_path: Path, text: str = MINIMAL_ROWS) -> Path:
    """
    Writes the hand-made CSV to a temporary folder.

    INPUTS:
        * tmp_path: pytest temporary folder
        * text: CSV text

    OUTPUTS:
        * path to the written file
    """
    path = tmp_path / "minimal.csv"
    path.write_text(text)
    return path


def test_loads_synthetic_file(tmp_path):
    """The generator output loads, flagged rows go and the derived columns appear."""
    frame, truth = generate_synthetic(load_config(CONFIG_PATH))
    path = tmp_path / "synthetic.csv"
    frame.to_csv(path, index = False)
    loaded = load_injections(path)
    assert len(loaded) == int((frame["flag"] == "").sum())
    for name in ["vel_nominal_fts", "press_nominal_psia", "air_temp_nominal_F", "vel_ms",
                 "air_temp_C", "duct_temp_C", "air_press_kPa", "ts_scaled", "lnv", "ta_scaled", "p_scaled"]:
        assert name in loaded.columns
    assert loaded["fluid"].isin(["5606", "83282", "7808", "JP-4", "JP-8"]).all()


def test_loads_minimal_file_with_unknown_columns(tmp_path):
    """Unknown columns are ignored, fluid stays a string and the flagged row is dropped."""
    loaded = load_injections(write_minimal(tmp_path))
    assert "mystery" not in loaded.columns and "page" not in loaded.columns
    assert len(loaded) == 3
    assert loaded["fluid"].tolist() == ["5606", "5606", "JP-8"]
    assert loaded["location"].tolist() == ["", "", "3"]
    assert loaded["press_nominal_psia"].tolist() == [14.4, 14.4, 10.0]
    assert loaded["air_temp_nominal_F"].tolist() == [120.0, 120.0, 300.0]
    kept = load_injections(write_minimal(tmp_path), exclude_flagged = False)
    assert len(kept) == 4


def test_rejects_missing_required_column(tmp_path):
    """Dropping duct_temp_F gives an error that names it."""
    frame = pd.read_csv(write_minimal(tmp_path)).drop(columns = ["duct_temp_F"])
    path = tmp_path / "missing.csv"
    frame.to_csv(path, index = False)
    with pytest.raises(ValueError, match = "duct_temp_F"):
        load_injections(path)


def test_nominal_level_rules():
    """Nominal levels follow the brief's rules, including the 20 ft/s bucket and bin edges."""
    assert nominal_velocity_fts(np.array([0.04, 1.4, 1.6, 9.4, 9.6, 14.9, 15.0, 26.0])).tolist() == \
        [0.0, 1.0, 2.0, 8.0, 11.0, 11.0, 20.0, 20.0]
    assert nominal_pressure_psia(np.array([5.1, 7.5, 7.6, 12.0, 14.4, 17.1, 20.6])).tolist() == \
        [5.0, 5.0, 10.0, 10.0, 14.4, 20.0, 20.0]
    assert nominal_air_temp_F(np.array([68.0, 230.0, 231.0, 450.0, 451.0, 671.0])).tolist() == \
        [120.0, 120.0, 300.0, 300.0, 600.0, 600.0]
    with pytest.raises(ValueError):
        nominal_pressure_psia(np.array([30.0]))
