"""Validate velocity/air temperature and list observed nominal-setting combinations."""
from pathlib import Path
import math
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "high realism/data/input/App_A.xlsx"
sys.path.insert(0, str(ROOT / "high realism/data/plot_corr_cov_files"))
from nominal_settings import assign_nominal_settings


def get_measured_velocity_range(data=None):
    """Measured ventilation velocities across both experimental phases, in m/s."""
    if data is None:
        data = pd.read_excel(WORKBOOK, sheet_name="data")
    values = pd.to_numeric(data["vent_air_velocity_ftps"], errors="coerce")
    values = values.loc[values.ge(0) & values.map(math.isfinite)] * 0.3048
    if values.empty:
        raise ValueError("The workbook contains no valid measured velocities.")
    return float(values.min()), float(values.max())


def get_measured_air_temperature_range(data=None):
    """Measured ventilation air temperatures across both phases, in °C."""
    if data is None:
        data = pd.read_excel(WORKBOOK, sheet_name="data")
    values = pd.to_numeric(data["vent_air_temp_f"], errors="coerce")
    values = (values.loc[values.map(math.isfinite)] - 32) * 5 / 9
    if values.empty:
        raise ValueError("The workbook contains no valid measured air temperatures.")
    return float(values.min()), float(values.max())


def validate_number(value, minimum, maximum, unit):
    """Reject non-numeric, non-finite and out-of-range inputs; endpoints are valid."""
    lower = f"{minimum:.6f}".rstrip("0").rstrip(".")
    upper = f"{maximum:.6f}".rstrip("0").rstrip(".")
    invalid_message = f"Not a valid input. Please choose a number between {lower} and {upper} {unit}"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return invalid_message
    if not math.isfinite(number) or not minimum <= number <= maximum:
        return invalid_message
    return "Valid input."


def validate_velocity(value, minimum, maximum):
    return validate_number(value, minimum, maximum, "m/s")


def validate_air_temperature(value, minimum, maximum):
    return validate_number(value, minimum, maximum, "°C")


def get_nominal_combinations(data, input_velocity_m_s, input_air_temp_c):
    """List recorded combinations, without inventing a Cartesian product or matching inputs."""
    df = assign_nominal_settings(data.copy())
    df["fuel"] = df["fuel"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["nominal_status"] = df["test_article"].map({
        "simple duct": "report-guided", "high realism": "provisional"
    })
    unresolved = df[["nominal_velocity_ftps", "nominal_air_temp_f", "nominal_pressure_psia"]].isna().any(axis=1)
    df.loc[unresolved, "nominal_status"] = "unassigned setting(s)"
    conflict = df["nominal_velocity_status"].str.contains("conflict", na=False)
    df.loc[conflict, "nominal_status"] = "heading/measurement conflict"

    # Categorical conditions and reconstructed nominal values; no measured surface
    # temperature or outcome is used to manufacture additional input combinations.
    columns = [
        "test_article", "fuel", "release_method", "spray_direction", "location",
        "duct_config", "duct_heating", "impingement", "special_condition",
        "nominal_velocity_m_s", "nominal_air_temp_c", "nominal_pressure_kpa",
        "nominal_flow_rate_ml_s", "nominal_injection_time_s", "nominal_status",
    ]
    combinations = df[columns].drop_duplicates().reset_index(drop=True)
    combinations.insert(0, "input_velocity_m_s", float(input_velocity_m_s))
    combinations.insert(1, "input_air_temp_c", float(input_air_temp_c))
    return combinations


def main():
    data = pd.read_excel(WORKBOOK, sheet_name="data")
    velocity_minimum, velocity_maximum = get_measured_velocity_range(data)
    value = sys.argv[1] if len(sys.argv) > 1 else input("Enter inlet air velocity (m/s): ")
    message = validate_velocity(value, velocity_minimum, velocity_maximum)
    if message != "Valid input.":
        print(message)
        return

    temperature_minimum, temperature_maximum = get_measured_air_temperature_range(data)
    temperature = sys.argv[2] if len(sys.argv) > 2 else input("Enter air temperature (°C): ")
    message = validate_air_temperature(temperature, temperature_minimum, temperature_maximum)
    if message != "Valid input.":
        print(message)
        return

    combinations = get_nominal_combinations(data, float(value), float(temperature))
    print(f"Input velocity: {float(value):g} m/s (valid range: {velocity_minimum:.9g}–{velocity_maximum:.9g} m/s) | Input air temperature: {float(temperature):g} °C (valid range: {temperature_minimum:.9g}–{temperature_maximum:.9g} °C)")
    print(f"Observed nominal-setting combinations: {len(combinations)}")
    print("These combinations are not yet filtered or matched to the inputs. High-realism nominal settings are provisional.")
    print(combinations.to_string(index=False, na_rep="not recorded / unassigned", float_format=lambda number: f"{number:.9g}"))


if __name__ == "__main__":
    main()
