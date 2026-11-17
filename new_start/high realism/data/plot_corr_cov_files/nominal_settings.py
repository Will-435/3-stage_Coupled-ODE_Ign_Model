"""Report-guided target reconstruction; measured columns are never overwritten.

The simple-duct rules are supported by Section 4.1 / Table 4 (PDF 67, 73).
High-realism levels come from Tables 7--9 (PDF 87--89). Those levels alone
do not identify every trial's series: their assignments remain candidates.
"""
import numpy as np
import pandas as pd

NOMINAL_VELOCITY = "nominal_velocity_ftps"
NOMINAL_AIR_TEMP = "nominal_air_temp_f"
NOMINAL_PRESSURE = "nominal_pressure_psia"


def nearest_setting(values, settings, maximum_distance):
    """Return unique nearest targets; ties/far readings stay unassigned.

    maximum_distance is an analyst review rule, not instrument uncertainty.
    """
    targets = np.asarray(settings, dtype=float)
    distance = np.abs(values.to_numpy(dtype=float)[:, None] - targets)
    closest = distance.argmin(axis=1)
    offset = distance[np.arange(len(values)), closest]
    tied = np.isclose(distance, offset[:, None], atol=1e-10, rtol=0).sum(axis=1) > 1
    candidate = pd.Series(targets[closest], index=values.index)
    nominal = candidate.mask(tied | (offset > maximum_distance))
    status = pd.Series("inferred_nearest_report_level", index=values.index)
    status.loc[offset > maximum_distance] = "unassigned_outside_review_limit"
    status.loc[tied] = "unassigned_ambiguous_nearest_level"
    return nominal, candidate, status


def assign_nominal_settings(frame):
    df = frame.copy()
    simple = df["test_article"].eq("simple duct")
    high = df["test_article"].eq("high realism")
    for column in [NOMINAL_VELOCITY, NOMINAL_AIR_TEMP, NOMINAL_PRESSURE,
                   "nominal_surface_temp_f", "nominal_fluid_temp_f",
                   "nominal_flow_rate_ml_s", "nominal_injection_time_s"]:
        df[column] = np.nan

    # Reconstruct the target, not a rounded version of the measured reading.
    velocity, candidate, status = nearest_setting(df["vent_air_velocity_ftps"], [1, 2, 4, 6, 8], 0.5)
    df.loc[simple, NOMINAL_VELOCITY] = velocity.loc[simple]
    df["nominal_velocity_candidate_ftps"] = candidate
    df["nominal_velocity_status"] = "unassigned_unknown_test_article"
    df.loc[simple, "nominal_velocity_status"] = status.loc[simple]
    df["nominal_velocity_basis"] = "unresolved"
    df.loc[simple, "nominal_velocity_basis"] = "Table 4 / PDF 73; targets 1,2,4,6,8 ft/s; analyst maximum offset 0.5 ft/s"

    # All simple-duct trials target the same air temperature/pressure. Drift is
    # recorded, not reinterpreted as deliberate extra experimental levels.
    df.loc[simple, NOMINAL_AIR_TEMP] = 120.0
    df.loc[simple, NOMINAL_PRESSURE] = 14.4
    df["nominal_air_temp_status"] = "unassigned_unknown_test_article"
    df["nominal_pressure_status"] = "unassigned_unknown_test_article"
    df.loc[simple, ["nominal_air_temp_status", "nominal_pressure_status"]] = "documented_simple_duct_series"
    df["nominal_air_temp_basis"] = "unresolved"
    df["nominal_pressure_basis"] = "unresolved"
    df.loc[simple, ["nominal_air_temp_basis", "nominal_pressure_basis"]] = "Section 4.1 / PDF 67 and Table 4 / PDF 73"

    # The entire workbook receives columns, but unreviewed high-realism
    # assignments must not be presented as independently verified setpoints.
    hv, hc, hs = nearest_setting(df["vent_air_velocity_ftps"], [0, 1, 2, 4, 6, 8, 11], 0.5)
    ht, htc, hts = nearest_setting(df["vent_air_temp_f"], [120, 300, 600], 50.0)
    hp, hpc, hps = nearest_setting(df["vent_air_press_psia"], [5, 10, 14.4, 20], 1.0)
    for nominal, candidates, statuses, value, guess, flags in [
        (NOMINAL_VELOCITY, "nominal_velocity_candidate_ftps", "nominal_velocity_status", hv, hc, hs),
        (NOMINAL_AIR_TEMP, "nominal_air_temp_candidate_f", "nominal_air_temp_status", ht, htc, hts),
        (NOMINAL_PRESSURE, "nominal_pressure_candidate_psia", "nominal_pressure_status", hp, hpc, hps),
    ]:
        if candidates not in df:
            df[candidates] = np.nan
        df.loc[high, nominal] = value.loc[high]
        df.loc[high, candidates] = guess.loc[high]
        df.loc[high, statuses] = flags.loc[high].replace("inferred_nearest_report_level", "candidate_requires_series_review")
    df.loc[simple, "nominal_air_temp_candidate_f"] = 120.0
    df.loc[simple, "nominal_pressure_candidate_psia"] = 14.4
    df.loc[high, "nominal_velocity_basis"] = "Table 9 / PDF 89; nearest reported level; experimental-series membership not verified"
    df.loc[high, "nominal_air_temp_basis"] = "Table 8 / PDF 88; nearest 120/300/600 F; maximum candidate offset 50 F; series review required"
    df.loc[high, "nominal_pressure_basis"] = "Table 7 / PDF 87; nearest 5/10/14.4/20 psia; maximum candidate offset 1 psia; series review required"

    headings = df["test_condition"].fillna("") + " " + df["sub_heading"].fillna("") + " " + df["special_condition"].fillna("")
    explicit20 = high & headings.str.contains(r"20\s*(?:fps|ft\s*/\s*s)", case=False, regex=True)
    df.loc[explicit20, NOMINAL_VELOCITY] = 20.0
    df.loc[explicit20, "nominal_velocity_candidate_ftps"] = 20.0
    df.loc[explicit20, "nominal_velocity_status"] = "documented_heading_measurement_conflict"
    df.loc[explicit20, "nominal_velocity_basis"] = "20 fps in source heading; recorded velocity conflicts; review before use"
    sweep = high & df["special_condition"].fillna("").str.contains("no bleed air flow", case=False)
    df.loc[sweep, NOMINAL_AIR_TEMP] = np.nan
    df.loc[sweep, "nominal_air_temp_status"] = "unassigned_temperature_sweep_no_verified_setpoints"
    df.loc[sweep, "nominal_air_temp_basis"] = "PDF 91: incremental hot-air sweep; 120/300/600 F main-study targets do not apply"

    # Preserve printed injection settings; fill only the documented simple-
    # duct programme defaults, never invent missing high-realism settings.
    df["nominal_flow_rate_ml_s"] = df["flow_rate_ml_s"]
    df["nominal_injection_time_s"] = df["injection_time_s"]
    df["nominal_flow_rate_status"] = np.where(df["flow_rate_ml_s"].notna(), "documented_heading", "unavailable")
    df["nominal_injection_time_status"] = np.where(df["injection_time_s"].notna(), "documented_heading", "unavailable")
    df.loc[simple, "nominal_flow_rate_ml_s"] = 8.0
    df.loc[simple, "nominal_injection_time_s"] = 5.0
    df.loc[simple, ["nominal_flow_rate_status", "nominal_injection_time_status"]] = "documented_simple_duct_series_PDF_67"
    df["nominal_surface_temp_status"] = "unavailable_absolute_setpoint_not_given_by_50F_step"
    df["surface_temperature_protocol_step_f"] = 50.0
    df["nominal_fluid_temp_status"] = "unavailable_not_recorded"
    df["nominal_velocity_offset_ftps"] = df["vent_air_velocity_ftps"] - df[NOMINAL_VELOCITY]
    df["nominal_air_temp_offset_f"] = df["vent_air_temp_f"] - df[NOMINAL_AIR_TEMP]
    df["nominal_pressure_offset_psia"] = df["vent_air_press_psia"] - df[NOMINAL_PRESSURE]
    df["nominal_velocity_m_s"] = df[NOMINAL_VELOCITY] * 0.3048
    df["nominal_air_temp_c"] = (df[NOMINAL_AIR_TEMP] - 32) * 5 / 9
    df["nominal_pressure_kpa"] = df[NOMINAL_PRESSURE] * 6.894757293168
    df["nominal_review_flag"] = ((df["nominal_air_temp_offset_f"].abs() > 25)
                                 | df["nominal_velocity_status"].str.contains("unassigned|conflict")
                                 | ~simple)
    # This explicit eligibility prevents high-realism candidates from silently
    # becoming verified groups in the present simple-duct analysis.
    df["nominal_group_eligible"] = simple & df[[NOMINAL_VELOCITY, NOMINAL_AIR_TEMP, NOMINAL_PRESSURE]].notna().all(axis=1)
    df["nominal_assignment_status"] = np.where(df["nominal_group_eligible"], "reconstructed_simple_duct_series", "requires_review_before_nominal_grouping")
    return df
