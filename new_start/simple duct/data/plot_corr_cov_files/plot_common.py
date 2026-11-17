"""Shared data preparation and metadata only; plotting lives in individual fuel files."""
from pathlib import Path
import json
import textwrap

import numpy as np
import pandas as pd
from nominal_settings import (assign_nominal_settings, NOMINAL_VELOCITY, NOMINAL_AIR_TEMP, NOMINAL_PRESSURE)

DATA = Path(__file__).resolve().parents[1]
JSON_OUTPUT = DATA / "output" / "json"
INPUT_WORKBOOK = DATA / "input" / "App_A.xlsx"
AIR_TEMP = "vent_air_temp_f"
PRESSURE = "vent_air_press_psia"
VELOCITY = "vent_air_velocity_ftps"
SURFACE_TEMP = "duct_temp_f"
MEASUREMENTS = [SURFACE_TEMP, VELOCITY, AIR_TEMP, PRESSURE]
RAW_CONTEXT = ["test_article", "release_method", "spray_direction", "location",
           "flow_rate_ml_s", "injection_time_s", "impingement", "duct_heating",
           "special_condition"]
KEEP = ["row_id", "appendix_page", "pdf_page", "test_date", "fuel", "duct_config",
        *RAW_CONTEXT, *MEASUREMENTS, "fire_ignite", "notes", "test_condition", "sub_heading", "ignition_delay_s"]
CONTEXT = [column for column in RAW_CONTEXT if column not in ["flow_rate_ml_s", "injection_time_s"]] + ["nominal_flow_rate_ml_s", "nominal_injection_time_s"]
CONFIGS = {"bare": "duct_config_bare", "with clamp": "duct_config_with_clamp",
           "with clamp (vertical)": "duct_config_with_clamp_vertical"}
DISPLAY = {"surface_temp_c": "Hot surface temperature (°C)",
           "air_velocity_m_s": "Air velocity (m/s)",
           "air_temp_c": "Air temperature (°C)", "pressure_kpa": "Tunnel pressure (kPa abs)"}


def save_json(path, value):
    """Use pandas for consistent Timestamp, missing-value and numpy serialization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json.loads(pd.Series([value]).to_json(date_format="iso"))["0"],
                               indent=2, allow_nan=False) + "\n")


def clean_trials(raw):
    """Retain source values/IDs, exclude unusable measurements, add display units."""
    missing = set(KEEP) - set(raw.columns)
    if missing:
        raise ValueError(f"Workbook is missing columns: {sorted(missing)}")
    df = raw.loc[:, KEEP].copy()
    df["fuel"] = df["fuel"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["duct_config"] = df["duct_config"].astype("string").str.strip().str.lower()
    for column in MEASUREMENTS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["fire_ignite"] = df["fire_ignite"].astype("string").str.strip().str.upper()
    valid = (np.isfinite(df[MEASUREMENTS]).all(axis=1)
             & df["fire_ignite"].isin(["F", "N"])
             & df[VELOCITY].ge(0) & df[PRESSURE].gt(0))
    excluded = df.loc[~valid].copy()
    df = df.loc[valid].copy()
    df["surface_temp_c"] = (df[SURFACE_TEMP] - 32) * 5 / 9
    df["air_temp_c"] = (df[AIR_TEMP] - 32) * 5 / 9
    df["air_velocity_m_s"] = df[VELOCITY] * 0.3048
    df["pressure_kpa"] = df[PRESSURE] * 6.894757293168
    df = assign_nominal_settings(df)
    df["plot_velocity_m_s"] = df["nominal_velocity_m_s"]
    return df, excluded


def context_groups(df):
    """Keep different apparatus, release and nominal injection conditions separate."""
    for key, group in df.groupby(CONTEXT, dropna=False, sort=True):
        yield dict(zip(CONTEXT, key)), group.copy()


def build_panels(df, varied):
    """Pool by reconstructed nominal settings; no kNN or measured-value bins."""
    fixed = AIR_TEMP if varied == PRESSURE else PRESSURE
    nominal_fixed = NOMINAL_AIR_TEMP if varied == PRESSURE else NOMINAL_PRESSURE
    nominal_varied = NOMINAL_PRESSURE if varied == PRESSURE else NOMINAL_AIR_TEMP
    panels, boundaries, audit = [], [], []
    eligible = df.loc[df["nominal_group_eligible"]].copy()
    for context, stratum in context_groups(eligible):
        for fixed_reference, matched in stratum.groupby(nominal_fixed, sort=True):
            panel_id = len(panels) + 1
            lines = []
            for condition_id, (reference, condition) in enumerate(matched.groupby(nominal_varied, sort=True)):
                points = []
                for velocity_reference, trials in condition.groupby(NOMINAL_VELOCITY, sort=True):
                    fires = trials.loc[trials["fire_ignite"] == "F"]
                    row = None if fires.empty else fires.sort_values([SURFACE_TEMP, "row_id"]).iloc[0]
                    record = {"matching_method": "report_guided_nominal_settings",
                              "panel": panel_id, "condition_group": condition_id,
                              "context": context, "varied": varied, "fixed": fixed,
                              "fixed_reference_source": fixed_reference,
                              "fixed_min_source": matched[fixed].min(),
                              "fixed_max_source": matched[fixed].max(),
                              "condition_reference_source": reference,
                              "condition_min_source": condition[varied].min(),
                              "condition_max_source": condition[varied].max(),
                              "nominal_velocity_ftps": velocity_reference,
                              "velocity_group": velocity_reference,
                              "nominal_air_temp_f": trials[NOMINAL_AIR_TEMP].iloc[0],
                              "nominal_pressure_psia": trials[NOMINAL_PRESSURE].iloc[0],
                              "velocity_min_ftps": trials[VELOCITY].min(),
                              "velocity_max_ftps": trials[VELOCITY].max(),
                              "trial_row_ids": trials["row_id"].tolist(),
                              "fire_count": len(fires), "no_fire_count": len(trials) - len(fires),
                              "boundary_row_id": None if row is None else int(row["row_id"]),
                              "status": "no matching data: no observed ignition" if row is None else "observed minimum ignition"}
                    audit.append(record)
                    if row is not None:
                        point = {**record, "surface_temp_c": row["surface_temp_c"],
                                 "air_velocity_m_s": row["air_velocity_m_s"],
                                 "plot_velocity_m_s": velocity_reference * 0.3048,
                                 "nominal_velocity_m_s": velocity_reference * 0.3048,
                                 "boundary_velocity_ftps": row[VELOCITY],
                                 "boundary_surface_temp_f": row[SURFACE_TEMP]}
                        points.append(point)
                        boundaries.append(point)
                lines.append({"reference": reference, "trials": condition.copy(), "points": points})
            panels.append({"id": panel_id, "context": context, "fixed": fixed,
                           "fixed_reference": fixed_reference,
                           "fixed_min": matched[fixed].min(), "fixed_max": matched[fixed].max(),
                           "matching": {"matching_method": "report_guided_nominal_settings"}, "lines": lines})
    return panels, boundaries, audit


def curve_segments(points):
    """Piecewise linear T_min(V_nominal); descriptive, never a safety limit."""
    ordered = sorted(points, key=lambda point: point["nominal_velocity_ftps"])
    segments = []
    for first, second in zip(ordered[:-1], ordered[1:]):
        x1, x2 = first["nominal_velocity_ftps"], second["nominal_velocity_ftps"]
        slope = (second["surface_temp_c"] - first["surface_temp_c"]) / (x2 - x1)
        segments.append({"velocity_start_ftps": x1, "velocity_end_ftps": x2,
                         "slope_c_per_ftps": slope,
                         "intercept_c": first["surface_temp_c"] - slope * x1,
                         "source_boundary_row_ids": [first["boundary_row_id"], second["boundary_row_id"]]})
    return segments


def evaluate_observed_minimum(points, velocity_ftps):
    """Evaluate a connected-minima curve only inside its observed domain."""
    ordered = sorted(points, key=lambda point: point["nominal_velocity_ftps"])
    if len(ordered) < 2:
        raise ValueError("At least two observed minima are needed for interpolation")
    velocity = np.array([point["nominal_velocity_ftps"] for point in ordered])
    if np.any(np.asarray(velocity_ftps) < velocity.min()) or np.any(np.asarray(velocity_ftps) > velocity.max()):
        raise ValueError("Extrapolation beyond observed nominal velocities is not supported")
    return np.interp(velocity_ftps, velocity, [point["surface_temp_c"] for point in ordered])


def json_output_folder(folder):
    """Mirror a figure directory underneath data/output/json/."""
    return JSON_OUTPUT / folder.relative_to(DATA / "output")


def prepare_output(folder):
    """Remove only files listed in our previous manifest; preserve user files."""
    folder.mkdir(parents=True, exist_ok=True)
    json_folder = json_output_folder(folder)
    json_folder.mkdir(parents=True, exist_ok=True)
    manifest = json_folder / "generated_files.json"
    if manifest.exists():
        for name in json.loads(manifest.read_text()):
            target = (json_folder if Path(name).suffix == ".json" else folder) / name
            if Path(name).name == name and target.is_file():
                target.unlink()


def finish_output(folder, files):
    save_json(json_output_folder(folder) / "generated_files.json", sorted(files))


def require_layout(panels, expected_line_counts):
    """Guard explicit plotting code against silently omitting newly added data."""
    actual = tuple(len(panel["lines"]) for panel in panels)
    if actual != expected_line_counts:
        raise ValueError(
            f"Data grouping changed: expected panel line counts {expected_line_counts}, got {actual}. "
            "Update the explicit plotting functions and data/output/json/figure_functions.json for the new layout."
        )


def comparison_gaps(panels):
    """Inspect data coverage only. This function never draws a graph."""
    gaps = []
    for panel in panels:
        reasons = []
        if len(panel["lines"]) < 2:
            reasons.append("only one nominal condition tested")
        supported_lines = sum(len(line["points"]) >= 2 for line in panel["lines"])
        if supported_lines == 0:
            reasons.append("no line has two boundary points")
        elif supported_lines < 2 and len(panel["lines"]) >= 2:
            reasons.append("fewer than two lines have two boundary points")
        if reasons:
            gaps.append(f"Panel {panel['id']}: no matching data for a supported multi-line comparison ({'; '.join(reasons)}).")
    return gaps


def prepare_plot_data(panels, varied, colour_map):
    """Prepare small DataFrames and labels once, before the plotting blocks.

    No figures or artists are created here. Matching remains in build_panels.
    The plot files retain explicit drawing commands for every graph and series.
    """
    if not panels:
        return []
    prepared = []
    for panel in panels:
        references = sorted({line["reference"] for line in panel["lines"]})
        lines = []
        for line in panel["lines"]:
            trials = line["trials"]
            boundary = pd.DataFrame(line["points"]).reindex(
                columns=["nominal_velocity_ftps", "boundary_velocity_ftps", "surface_temp_c", "air_velocity_m_s", "plot_velocity_m_s"]
            ).sort_values("nominal_velocity_ftps")
            value = line["reference"]
            minimum_ids = [point["boundary_row_id"] for point in line["points"]]
            rank = references.index(value)
            shade = 0.85 if len(references) == 1 else 0.25 + 0.75 * rank / (len(references) - 1)
            label = f"{value * 6.894757293168:.2f} kPa" if varied == PRESSURE else f"{(value - 32) * 5 / 9:.2f} °C"
            lines.append({"fires": trials.loc[(trials["fire_ignite"] == "F") & ~trials["row_id"].isin(minimum_ids)],
                          "no_fires": trials.loc[trials["fire_ignite"] == "N"],
                          "boundary": boundary, "colour": colour_map(shade),
                          "label": label + (" (no ignition)" if boundary.empty else ""),
                          "marker": "x" if boundary.empty else "o",
                          "linestyle": "none" if boundary.empty else ("-", "--", "-.", ":")[rank % 4],
                          "markersize": 5 if boundary.empty else 7})
        a = panel["fixed_reference"]
        fixed_label = (f"Nominal air temperature {(a-32)*5/9:.1f} °C ({a:g}°F)"
                       if panel["fixed"] == AIR_TEMP else f"Nominal pressure {a*6.894757293168:.2f} kPa")
        descriptor = str(panel["context"]["duct_heating"]) + ", " + str(panel["context"]["release_method"])
        supported = sum(len(line["boundary"]) >= 2 for line in lines)
        reasons = []
        if len(lines) < 2:
            reasons.append("only one nominal condition tested")
        if supported == 0:
            reasons.append("no line has two boundary points")
        elif supported < 2 and len(lines) >= 2:
            reasons.append("fewer than two lines have two boundary points")
        method_label = " · nominal groups"
        prepared.append({"title": f"Panel {panel['id']}: {descriptor}{method_label}\n{fixed_label}",
                         "note": textwrap.fill("; ".join(reasons), 55), "lines": lines})
    return prepared


def prepare_comparison_grid(df, colour_by, colour_map):
    """Prepare pressure columns / exact heating-context rows, without drawing."""
    panels, _, _ = build_panels(df, AIR_TEMP)
    prepared = prepare_plot_data(panels, AIR_TEMP, colour_map)
    pressures = sorted({panel["fixed_reference"] for panel in panels})
    row_keys, row_conditions, cells = [], [], {}
    for panel, plot in zip(panels, prepared):
        key = tuple(None if pd.isna(panel["context"][name]) else str(panel["context"][name]) for name in CONTEXT)
        if key not in row_keys:
            row_keys.append(key)
            row_conditions.append(panel["context"])
        row, column = row_keys.index(key), pressures.index(panel["fixed_reference"])
        pressure = panel["fixed_reference"]
        if colour_by == PRESSURE:
            rank = pressures.index(pressure)
            shade = .85 if len(pressures) == 1 else .25 + .75 * rank / (len(pressures)-1)
            for line in plot["lines"]:
                line["colour"] = colour_map(shade)
        plot["title"] = (f"Nominal P = {pressure:g} psia ({pressure*6.894757293168:.2f} kPa)\n"
                         f"{panel['context']['duct_heating']} heating · {panel['context']['release_method']}")
        plot["note"] = "No ignition observed" if not any(line["points"] for line in panel["lines"]) else ""
        plot["source_row_ids"] = sorted({int(i) for line in panel["lines"] for i in line["trials"]["row_id"]})
        cells[(row,column)] = plot
    eligible = df.loc[df["nominal_group_eligible"]]
    velocities = sorted(eligible["nominal_velocity_ftps"].unique().tolist())
    if eligible.empty:
        x_limits, y_limits = None, None
    else:
        low, high = eligible["surface_temp_c"].min(), eligible["surface_temp_c"].max()
        padding = max((high-low)*.06, 5.)
        x_limits = (low-padding, high+padding)
        y_limits = (0., max(velocities)*.3048 + .18)
    return {"panels": panels, "pressures_psia": pressures, "row_conditions": row_conditions,
            "cells": cells, "nrows": len(row_keys), "ncols": len(pressures),
            "velocities_ftps": velocities, "velocity_ticks_m_s": np.asarray(velocities)*.3048,
            "velocity_tick_labels": [f"{value*.3048:.2f}" for value in velocities],
            "x_limits": x_limits, "y_limits": y_limits}


def run_configuration(df, excluded, fuel, config, figure_names):
    """Write data records and READMEs only; callers draw each figure explicitly."""
    folder = DATA / "output" / f"fuel_{fuel}" / CONFIGS[config]
    prepare_output(folder)
    json_folder = json_output_folder(folder)
    files, notes, summary = list(figure_names), [], {}
    if df.empty:
        notes.append(f"no matching data: fuel {fuel}, duct_config = {config!r}.")
    else:
        for varied in [PRESSURE, AIR_TEMP]:
            panels, boundaries, audit = build_panels(df, varied)
            gaps = comparison_gaps(panels)
            notes.extend([f"{varied}: {gap}" for gap in gaps])
            for group in audit:
                if group["boundary_row_id"] is None:
                    notes.append(f"{varied}, panel {group['panel']}, condition {group['condition_group']}, airflow group {group['velocity_group']}: no matching data with an observed ignition.")
            summary[varied] = {"panels": len(panels), "boundary_points": len(boundaries),
                               "multi_condition_panels": sum(len(p["lines"]) >= 2 for p in panels),
                               "multi_line_panels": sum(sum(len(line["points"]) >= 2 for line in p["lines"]) >= 2 for p in panels)}
            name = ("pressure" if varied == PRESSURE else "air_temperature") + "_groups.json"
            curves = [{"panel": p["id"], "context": p["context"], "condition_reference_source": line["reference"],
                       "knots": line["points"], "segments": curve_segments(line["points"]),
                       "interpretation": "Piecewise linear observed minima; not a calibrated ignition threshold"}
                      for p in panels for line in p["lines"]]
            save_json(json_folder / name, {"groups": audit, "boundaries": boundaries, "curves": curves})
            files.append(name)
    name = "filtered_trials.json"
    save_json(json_folder / name, {"trials": df.to_dict("records"), "excluded_row_ids": excluded["row_id"].tolist()})
    files.append(name)
    summary.update({"fuel": fuel, "duct_config": config, "retained_trials": len(df),
                    "excluded_trials": len(excluded), "grouping_method": "report_guided_nominal_settings",
                    "nominal_group_eligible_trials": int(df["nominal_group_eligible"].sum()),
                    "unassigned_nominal_row_ids": df.loc[~df["nominal_group_eligible"], "row_id"].tolist()})
    save_json(json_folder / "summary.json", summary)
    files.append("summary.json")
    import matplotlib
    grid = prepare_comparison_grid(df, AIR_TEMP, matplotlib.colormaps["Reds"])
    save_json(json_folder / "comparison_layout.json", {
        "columns": "nominal pressure", "rows": "heating method and other exact held conditions",
        "nominal_pressures_psia": grid["pressures_psia"], "row_conditions": grid["row_conditions"],
        "nominal_velocities_ftps": grid["velocities_ftps"],
        "x_limits_c": grid["x_limits"], "y_limits_m_s": grid["y_limits"],
        "cells": [{"row": row, "column": col, "source_row_ids": cell["source_row_ids"]}
                  for (row,col), cell in grid["cells"].items()]})
    files.append("comparison_layout.json")
    note_text = "\n".join("- " + note for note in notes) if notes else "All plotted combinations have matching data."
    (folder / "readme.md").write_text(f"# {fuel}: {config}\n\nRetained trials: {len(df)}. Excluded invalid trials: {len(excluded)}.\n\n"
        "Source: data/input/App_A.xlsx, data sheet. Units shown: °C, m/s and kPa absolute.\n\n"
        "Groups use report-guided nominal velocity, air temperature and pressure, replacing kNN and ±1 measured-value bins. "
        "Simple-duct targets are 1,2,4,6,8 ft/s, 120°F and 14.4 psia (Table 4). Unique nearest velocity assignment requires an offset no greater than 0.5 ft/s; ambiguous/far readings are retained but flagged. "
        "Recorded values and assignment provenance remain in the DataFrames. Heating, duct and release conditions remain separate; test days are pooled.\n\n"
        "Both raw points and hollow-circle minima are displayed at NOMINAL velocity; actual measured velocities are retained in JSON. "
        "The minimum is selected using MEASURED surface temperature, not a rounded or invented nominal surface setpoint. "
        "All minima in the same nominal condition are connected in nominal-velocity order. No-fire-only groups have no minimum. "
        "The exported curves contain knots and piecewise-linear segments; they are descriptive observed minima, not probability-calibrated safety limits or reconstructed stopping-rule MHSIT.\n\n"
        "Each named PNG is one combined image: available nominal pressures across columns, heating/held conditions down rows, all nominal velocities within each cell. "
        "Shared axis limits and velocity ticks allow direct comparison. The present simple-duct subset has only one pressure column. Layout provenance is in comparison_layout.json under the JSON directory.\n\n"
        f"The JSON files preserve source row IDs, group ranges, counts and selected boundary observations. They are stored in `{json_folder.relative_to(DATA.parent)}/`.\n\n## Missing comparisons\n\n" + note_text + "\n")
    files.append("readme.md")
    finish_output(folder, files)
    print(f"{fuel} / {config}: {len(df)} trials; outputs: {folder.relative_to(DATA.parent)}")
    return summary


def prepare_matrices(df, fuel):
    """Write pooled numeric matrices/README; drawing is explicit in corr_cov.py."""
    folder = DATA / "output" / f"fuel_{fuel}" / "pooled_matrices"
    prepare_output(folder)
    json_folder = json_output_folder(folder)
    columns = list(DISPLAY)
    values = df[columns]
    corr, cov = values.corr(method="pearson"), values.cov(ddof=1)
    files = ["correlation.png", "covariance.png"]
    save_json(json_folder / "matrices.json", {"n": len(df), "columns": DISPLAY,
              "correlation": corr.to_dict(), "sample_covariance": cov.to_dict(),
              "trial_row_ids": df["row_id"].tolist(),
              "duct_config_counts": df["duct_config"].fillna("<not stated>").value_counts().to_dict()})
    (folder / "readme.md").write_text(f"# {fuel}: pooled matrices\n\nAll {len(df)} valid trials for this fuel are pooled, including unspecified duct configurations, restricted to simple-duct trials. "
        "The matrices are not averages of separate configuration matrices. Four variables are included: surface temperature (°C), air velocity (m/s), air temperature (°C), "
        "and absolute tunnel pressure (kPa). Identifiers, fluid temperature and ignition-delay values are not matrix variables.\n\n"
        "Correlation is Pearson's r. Covariance is the sample covariance (n−1). Pooled associations can reflect differences in configurations and test conditions; "
        f"they do not isolate causal effects or account for dependence between repeated trials. Numeric matrices and row IDs are in `{json_folder.relative_to(DATA.parent)}/matrices.json`.\n")
    files.extend(["matrices.json", "readme.md"])
    finish_output(folder, files)
    print(f"{fuel}: pooled matrices, n={len(df)}")
