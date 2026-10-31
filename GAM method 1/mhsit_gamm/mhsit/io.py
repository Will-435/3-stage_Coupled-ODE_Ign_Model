"""
Reads the injection CSV, checks it has the required columns and derives every extra column the
models need. Real and synthetic files go through exactly the same steps, so unknown columns in
the real file are dropped and nominal levels and SI units are always recomputed here.
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)

# Required input columns and the type each must convert to.
REQUIRED_COLUMNS = {
    "order": "int",
    "run_id": "int",
    "seq_in_run": "int",
    "date": "str",
    "article": "str",
    "fluid": "str",
    "mode": "str",
    "spray_dir": "str",
    "location": "str",
    "flow": "str",
    "vel_fts": "float",
    "air_temp_F": "float",
    "air_press_psia": "float",
    "duct_temp_F": "float",
    "ignited": "int",
    "delay_s": "float",
    "flag": "str",
}
STRING_COLUMNS = [name for name, kind in REQUIRED_COLUMNS.items() if kind == "str"]
# Columns that may never be empty once flagged rows are removed. delay_s is empty for no-ignitions.
NON_EMPTY_COLUMNS = ["order", "run_id", "seq_in_run", "date", "article", "fluid", "mode",
                     "vel_fts", "air_temp_F", "air_press_psia", "duct_temp_F", "ignited"]
DATE_FORMAT = "%m/%d/%y"

# Nominal level rules.
VELOCITY_LEVELS_FTS = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 11.0])
VELOCITY_HIGH_CUTOFF_FTS = 15.0
VELOCITY_HIGH_LEVEL_FTS = 20.0
PRESSURE_BIN_EDGES_PSIA = [0.0, 7.5, 12.0, 17.0, 25.0]
PRESSURE_LEVELS_PSIA = [5.0, 10.0, 14.4, 20.0]
AIR_TEMP_BIN_EDGES_F = [0.0, 230.0, 450.0, 800.0]
AIR_TEMP_LEVELS_F = [120.0, 300.0, 600.0]

# Scaling of model inputs. These definitions must not change, thresholds are converted back with them.
DUCT_TEMP_CENTRE_F = 1000.0
DUCT_TEMP_SCALE_F = 100.0
AIR_TEMP_CENTRE_F = 120.0
AIR_TEMP_SCALE_F = 100.0
PRESSURE_CENTRE_PSIA = 14.4

# Unit conversions.
FTS_TO_MS = 0.3048
PSIA_TO_KPA = 6.894757293168
FAHRENHEIT_OFFSET = 32.0
FAHRENHEIT_PER_CELSIUS = 1.8


def fahrenheit_to_celsius(values_F):
    """
    Converts degrees Fahrenheit to degrees Celsius.

    INPUTS:
        * values_F: scalar or array in F

    OUTPUTS:
        * same shape in C
    """
    return (np.asarray(values_F, dtype = float) - FAHRENHEIT_OFFSET) / FAHRENHEIT_PER_CELSIUS


def scale_duct_temp(duct_temp_F):
    """
    Model scaling of duct temperature, Ts = (T - 1000) / 100.

    INPUTS:
        * duct_temp_F: scalar or array in F

    OUTPUTS:
        * scaled duct temperature Ts
    """
    return (np.asarray(duct_temp_F, dtype = float) - DUCT_TEMP_CENTRE_F) / DUCT_TEMP_SCALE_F


def unscale_duct_temp(scaled_temp):
    """
    Inverse of scale_duct_temp, turns Ts back into F.

    INPUTS:
        * scaled_temp: scalar or array of Ts

    OUTPUTS:
        * duct temperature in F
    """
    return DUCT_TEMP_CENTRE_F + DUCT_TEMP_SCALE_F * np.asarray(scaled_temp, dtype = float)


def scale_velocity(vel_fts):
    """
    Model scaling of ventilation velocity, lnv = log1p(V).

    INPUTS:
        * vel_fts: scalar or array in ft/s

    OUTPUTS:
        * lnv
    """
    return np.log1p(np.asarray(vel_fts, dtype = float))


def scale_air_temp(air_temp_F):
    """
    Model scaling of air temperature, Ta = (T_air - 120) / 100.

    INPUTS:
        * air_temp_F: scalar or array in F

    OUTPUTS:
        * scaled air temperature Ta
    """
    return (np.asarray(air_temp_F, dtype = float) - AIR_TEMP_CENTRE_F) / AIR_TEMP_SCALE_F


def scale_pressure(air_press_psia):
    """
    Model scaling of air pressure, P = p - 14.4.

    INPUTS:
        * air_press_psia: scalar or array in psia

    OUTPUTS:
        * scaled pressure P
    """
    return np.asarray(air_press_psia, dtype = float) - PRESSURE_CENTRE_PSIA


def nominal_velocity_fts(vel_fts):
    """
    Snaps velocity to the nearest nominal level below 15 ft/s, and to 20 ft/s above it.

    INPUTS:
        * vel_fts: array of measured velocity in ft/s

    OUTPUTS:
        * array of nominal velocity in ft/s
    """
    velocity = np.asarray(vel_fts, dtype = float)
    nearest_index = np.abs(velocity[:, None] - VELOCITY_LEVELS_FTS[None, :]).argmin(axis = 1)
    nominal = VELOCITY_LEVELS_FTS[nearest_index]
    return np.where(velocity < VELOCITY_HIGH_CUTOFF_FTS, nominal, VELOCITY_HIGH_LEVEL_FTS)


def nominal_from_bins(values, edges, levels, name):
    """
    Maps values to nominal levels with right-closed bins, raising if any value falls outside every bin.

    INPUTS:
        * values: array of measured values
        * edges: bin edges, bins are (edge_i, edge_i+1]
        * levels: nominal level for each bin
        * name: column name used in the error message

    OUTPUTS:
        * array of nominal levels
    """
    binned = pd.cut(np.asarray(values, dtype = float), bins = edges, labels = False, right = True)
    outside = np.isnan(binned)
    if outside.any():
        bad_values = np.unique(np.asarray(values, dtype = float)[outside])
        raise ValueError(f"{name} has values outside the nominal bins {edges}: {bad_values[:10]}")
    return np.asarray(levels)[binned.astype(int)]


def nominal_pressure_psia(air_press_psia):
    """
    Nominal pressure level from the bins (0, 7.5] 5, (7.5, 12] 10, (12, 17] 14.4, (17, 25] 20.

    INPUTS:
        * air_press_psia: array of measured pressure in psia

    OUTPUTS:
        * array of nominal pressure in psia
    """
    return nominal_from_bins(air_press_psia, PRESSURE_BIN_EDGES_PSIA, PRESSURE_LEVELS_PSIA, "air_press_psia")


def nominal_air_temp_F(air_temp_F):
    """
    Nominal air temperature band from the bins (0, 230] 120, (230, 450] 300, (450, 800] 600.

    INPUTS:
        * air_temp_F: array of measured air temperature in F

    OUTPUTS:
        * array of nominal air temperature in F
    """
    return nominal_from_bins(air_temp_F, AIR_TEMP_BIN_EDGES_F, AIR_TEMP_LEVELS_F, "air_temp_F")


def check_schema(frame: pd.DataFrame, source: str = "input") -> None:
    """
    Raises a ValueError naming every required column the frame lacks.

    INPUTS:
        * frame: raw injection table
        * source: label for the error message, usually the file path

    OUTPUTS:
        * none, raises on failure
    """
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required column(s): {', '.join(missing)}")


def coerce_types(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Keeps only the required columns and converts each to its declared type. Empty strings stay empty.

    INPUTS:
        * frame: raw injection table that passed check_schema

    OUTPUTS:
        * typed copy holding only the required columns
    """
    typed = frame[list(REQUIRED_COLUMNS)].copy()
    for name, kind in REQUIRED_COLUMNS.items():
        if kind == "str":
            typed[name] = typed[name].fillna("").astype(str).str.strip()
        elif kind == "float":
            typed[name] = pd.to_numeric(typed[name], errors = "raise").astype(float)
        else:
            typed[name] = pd.to_numeric(typed[name], errors = "raise")
    return typed


def derive_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Adds nominal levels, SI columns and the scaled model inputs Ts, lnv, Ta and P.

    INPUTS:
        * frame: typed injection table

    OUTPUTS:
        * copy with the derived columns appended
    """
    derived = frame.copy()
    derived["vel_nominal_fts"] = nominal_velocity_fts(derived["vel_fts"])
    derived["press_nominal_psia"] = nominal_pressure_psia(derived["air_press_psia"])
    derived["air_temp_nominal_F"] = nominal_air_temp_F(derived["air_temp_F"])

    derived["vel_ms"] = derived["vel_fts"] * FTS_TO_MS
    derived["air_temp_C"] = fahrenheit_to_celsius(derived["air_temp_F"])
    derived["duct_temp_C"] = fahrenheit_to_celsius(derived["duct_temp_F"])
    derived["air_press_kPa"] = derived["air_press_psia"] * PSIA_TO_KPA

    derived["ts_scaled"] = scale_duct_temp(derived["duct_temp_F"])
    derived["lnv"] = scale_velocity(derived["vel_fts"])
    derived["ta_scaled"] = scale_air_temp(derived["air_temp_F"])
    derived["p_scaled"] = scale_pressure(derived["air_press_psia"])

    derived["date_parsed"] = pd.to_datetime(derived["date"], format = DATE_FORMAT)
    return derived


def load_injections(path: str | Path, exclude_flagged: bool = True) -> pd.DataFrame:
    """
    Loads an injection CSV (real or synthetic), checks the schema, drops flagged rows and derives columns.

    The file must contain every column in REQUIRED_COLUMNS. Any other column is ignored.
    Rows with a non-empty flag are removed when exclude_flagged is true, and the count is logged.

    INPUTS:
        * path: CSV file, one row per injection
        * exclude_flagged: drop rows whose flag column is not empty

    OUTPUTS:
        * DataFrame sorted by order, holding required, nominal, SI and scaled columns
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Injection file not found: {csv_path}")
    raw = pd.read_csv(csv_path, dtype = {name: str for name in STRING_COLUMNS})
    check_schema(raw, str(csv_path))

    unknown = [name for name in raw.columns if name not in REQUIRED_COLUMNS]
    if unknown:
        LOGGER.info("Ignoring %d unknown column(s) in %s: %s", len(unknown), csv_path.name, ", ".join(unknown))

    typed = coerce_types(raw)
    if exclude_flagged:
        flagged = typed["flag"] != ""
        if flagged.any():
            reasons = typed.loc[flagged, "flag"].value_counts().to_dict()
            LOGGER.info("Dropped %d flagged row(s) from %s: %s", int(flagged.sum()), csv_path.name, reasons)
        typed = typed.loc[~flagged].copy()

    # No silent drops. Any empty required value stops the load and names the column.
    empty_counts = {}
    for name in NON_EMPTY_COLUMNS:
        if REQUIRED_COLUMNS[name] == "str":
            count = int((typed[name] == "").sum())
        else:
            count = int(typed[name].isna().sum())
        if count:
            empty_counts[name] = count
    if empty_counts:
        raise ValueError(f"{csv_path} has empty values in required fields: {empty_counts}")

    bad_outcomes = sorted(set(typed["ignited"].unique()) - {0, 1})
    if bad_outcomes:
        raise ValueError(f"ignited must be 0 or 1, found {bad_outcomes}")

    for name in ["order", "run_id", "seq_in_run", "ignited"]:
        typed[name] = typed[name].astype(int)

    runs_per_condition = typed.groupby("run_id")[["date", "fluid", "mode", "article"]].nunique()
    mixed_runs = runs_per_condition.index[(runs_per_condition > 1).any(axis = 1)].tolist()
    if mixed_runs:
        raise ValueError(f"Runs must have one date, fluid, mode and article. Mixed runs: {mixed_runs[:10]}")

    derived = derive_columns(typed)
    LOGGER.info("Loaded %d injections in %d runs over %d days from %s",
                len(derived), derived["run_id"].nunique(), derived["date"].nunique(), csv_path.name)
    return derived.sort_values("order").reset_index(drop = True)
