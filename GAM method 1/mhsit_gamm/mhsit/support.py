"""
Data-support score, support labels and the refusal rule.

For a query (fluid, mode, V, P, Ta) the scaled distance to every tested run of the same fluid and mode is
    dist = sqrt(((V - V_r) / 2.0)^2 + ((P - P_r) / 3.0)^2 + ((Ta - Ta_r) / 100.0)^2)
with the scales taken from config (an engineering judgement that the report must state). Labels:
    interpolation: nearest distance <= 1 and at least 3 runs within distance 1
    weak: nearest distance <= 2
    extrapolation: otherwise
A result is refused when the T50 interval is wider than refusal_width_F, when a lower bound falls below
the fluid's Safe Design Temperature, or when a printed threshold falls outside 0 to 2000 F.
"""

import numpy as np
import pandas as pd


INTERPOLATION = "interpolation"
WEAK = "weak"
EXTRAPOLATION = "extrapolation"
REFUSED = "refused"
INTERPOLATION_RADIUS = 1.0
MIN_RUNS_FOR_INTERPOLATION = 3
WEAK_RADIUS = 2.0
FLUID_TEMP_REFERENCE_F = 80.0
FLUID_TEMP_TOLERANCE_F = 20.0
FLUID_TEMP_MESSAGE = "fluid temperature not varied in source data"
MIN_PRINTABLE_F = 0.0
MAX_PRINTABLE_F = 2000.0
MESSAGE_SEPARATOR = ". "


def run_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Mean measured conditions of every tested run, the reference points for the support score.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * DataFrame, one row per run, with date, fluid, mode, article, vel_fts, air_press_psia, air_temp_F
    """
    return (frame.groupby("run_id")
            .agg(date = ("date", "first"), fluid = ("fluid", "first"), mode = ("mode", "first"), article = ("article", "first"),
                 vel_fts = ("vel_fts", "mean"), air_press_psia = ("air_press_psia", "mean"),
                 air_temp_F = ("air_temp_F", "mean"))
            .reset_index())


def support_scores(queries: pd.DataFrame, runs: pd.DataFrame, scales: dict) -> pd.DataFrame:
    """
    Nearest scaled distance, number of runs within distance 1 and the support label for each query.

    INPUTS:
        * queries: rows with fluid, mode, vel_fts, air_press_psia, air_temp_F
        * runs: output of run_conditions
        * scales: dict with V_fts, P_psia and Ta_F

    OUTPUTS:
        * DataFrame aligned with queries: support_nearest_dist, support_runs_within_1, support_label
    """
    nearest = np.full(len(queries), np.inf)
    within = np.zeros(len(queries), dtype = int)
    grouped = {key: group for key, group in runs.groupby(["fluid", "mode"])}
    for position, query in enumerate(queries.itertuples(index = False)):
        tested = grouped.get((query.fluid, query.mode))
        if tested is None:
            continue
        distance = np.sqrt(((query.vel_fts - tested["vel_fts"].to_numpy()) / scales["V_fts"]) ** 2
                           + ((query.air_press_psia - tested["air_press_psia"].to_numpy()) / scales["P_psia"]) ** 2
                           + ((query.air_temp_F - tested["air_temp_F"].to_numpy()) / scales["Ta_F"]) ** 2)
        nearest[position] = distance.min()
        within[position] = int((distance <= INTERPOLATION_RADIUS).sum())
    labels = np.where((nearest <= INTERPOLATION_RADIUS) & (within >= MIN_RUNS_FOR_INTERPOLATION), INTERPOLATION,
                      np.where(nearest <= WEAK_RADIUS, WEAK, EXTRAPOLATION))
    return pd.DataFrame({"support_nearest_dist": nearest, "support_runs_within_1": within,
                         "support_label": labels}, index = queries.index)


def assign_status(table: pd.DataFrame, config: dict, width_column: str, lower_bound_columns: list,
                  printed_columns: list) -> pd.DataFrame:
    """
    Final status and message for each row, combining the support label with the refusal rule.

    Status is "refused" when the T50 interval width exceeds refusal_width_F, when any lower bound is below the
    fluid's sdt_F (if set), or when any printed threshold is outside 0 to 2000 F. Otherwise it is the support
    label, except that a fluid temperature more than 20 F from 80 F forces "extrapolation".

    INPUTS:
        * table: rows with fluid, support_label, the width column and threshold columns, optionally fluid_temp_F
        * config: loaded config (refusal_width_F, sdt_F)
        * width_column: column holding the T50 interval width in F
        * lower_bound_columns: columns holding one-sided lower bounds in F
        * printed_columns: every threshold column that will be shown

    OUTPUTS:
        * copy of table with status and status_message columns
    """
    result = table.copy()
    statuses, messages = [], []
    sdt_by_fluid = config.get("sdt_F", {})
    for row in result.to_dict(orient = "records"):
        reasons = []
        status = row["support_label"]
        fluid_temp = row.get("fluid_temp_F", np.nan)
        if fluid_temp is not None and np.isfinite(fluid_temp) and abs(fluid_temp - FLUID_TEMP_REFERENCE_F) > FLUID_TEMP_TOLERANCE_F:
            status = EXTRAPOLATION
            reasons.append(FLUID_TEMP_MESSAGE)

        width = row[width_column]
        if not np.isfinite(width) or width > config["refusal_width_F"]:
            reasons.append(f"T50 interval {width:.0f} F wider than {config['refusal_width_F']:.0f} F")
        sdt = sdt_by_fluid.get(str(row["fluid"]))
        if sdt is not None:
            below = [name for name in lower_bound_columns if np.isfinite(row[name]) and row[name] < sdt]
            if below:
                reasons.append(f"lower bound below Safe Design Temperature {sdt:.0f} F ({', '.join(below)})")
        outside = [name for name in printed_columns
                   if not np.isfinite(row[name]) or row[name] < MIN_PRINTABLE_F or row[name] > MAX_PRINTABLE_F]
        if outside:
            reasons.append(f"threshold outside {MIN_PRINTABLE_F:.0f} to {MAX_PRINTABLE_F:.0f} F ({', '.join(outside)})")

        refusal_reasons = [reason for reason in reasons if reason != FLUID_TEMP_MESSAGE]
        if refusal_reasons:
            status = REFUSED
        statuses.append(status)
        messages.append(MESSAGE_SEPARATOR.join(reasons))
    result["status"] = statuses
    result["status_message"] = messages
    return result
