"""
Synthetic injection generator with the same schema as appendixA_clean.csv.

Each run has a latent 50% threshold T_star built from the truth parameters in config.yaml,
plus a run effect and a day effect. Each run is then searched with the AFWAL step-down rule:
start hot, step down about 50 F after an ignition, re-inject after a no-ignition and stop after
three no-ignitions at one temperature. The true parameters are written to a JSON file so the
fitted model can be checked against them.

Run as a script: python -m mhsit.synth --config config.yaml
"""

from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import logging

import numpy as np
import pandas as pd
from scipy.special import expit

from mhsit.config import load_config, resolve_path
from mhsit.io import nominal_air_temp_F, nominal_pressure_psia, nominal_velocity_fts


LOGGER = logging.getLogger(__name__)

# Run design. Fluid shares are the real injection shares.
FLUIDS = ("5606", "JP-4", "83282", "JP-8", "7808")
FLUID_SHARES = (0.36, 0.21, 0.17, 0.17, 0.09)
SIMPLE_DUCT_RUN_SHARE = 0.13
SIMPLE_DUCT_FLUIDS = ("5606", "JP-4")
DRIP_FLUID = "5606"
DRIP_RUN_SHARE = 0.10
# Probability of spray rather than stream for high realism runs, from the real run counts.
SPRAY_SHARE_HIGH_REALISM = {"5606": 0.55, "JP-4": 0.30, "83282": 0.52, "JP-8": 0.39, "7808": 0.36}
SPRAY_DIRECTIONS = ("upstream", "downstream")
STREAM_LOCATIONS = ("1", "2", "3", "4", "5", "6")
STREAM_LOCATION_WEIGHTS = (0.17, 0.06, 0.40, 0.05, 0.27, 0.05)
DRIP_LOCATIONS = ("1", "2", "3", "5", "6")
STREAM_FLOW_STATED_SHARE = 0.10
STREAM_FLOW_VALUES = ("1", "2", "3", "4", "5")
DRIP_FLOW_STATED_SHARE = 0.30
DRIP_FLOW_VALUE = "2"
HIGH_REALISM = "high realism"
SIMPLE_DUCT = "simple duct"

# Ventilation set-points. Centres are the measured band centres, not the nominal labels.
VELOCITY_LEVELS_FTS = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 11.0)
VELOCITY_WEIGHTS = (0.04, 0.32, 0.29, 0.07, 0.07, 0.09, 0.11)
VELOCITY_HIGH_LEVEL_FTS = 20.0
VELOCITY_HIGH_SHARE = 0.005
VELOCITY_JITTER_SD_FTS = {0.0: 0.0, 1.0: 0.07, 2.0: 0.10, 4.0: 0.15, 6.0: 0.20, 8.0: 0.23, 11.0: 0.88, 20.0: 2.0}
PRESSURE_BASELINE_PSIA = 14.4
PRESSURE_BASELINE_SHARE = 0.92
PRESSURE_OTHER_LEVELS_PSIA = (5.0, 10.0, 20.0)
PRESSURE_CENTRES_PSIA = {5.0: 5.1, 10.0: 10.1, 14.4: 14.4, 20.0: 20.0}
PRESSURE_JITTER_SD_PSIA = {5.0: 0.12, 10.0: 0.10, 14.4: 0.13, 20.0: 0.17}
AIR_TEMP_BASELINE_F = 120.0
AIR_TEMP_BASELINE_SHARE = 0.82
AIR_TEMP_OTHER_LEVELS_F = (300.0, 600.0)
AIR_TEMP_CENTRES_F = {120.0: 125.0, 300.0: 314.0, 600.0: 578.0}
AIR_TEMP_RUN_SD_F = {120.0: 25.0, 300.0: 37.0, 600.0: 30.0}
AIR_TEMP_WITHIN_RUN_SD_F = 7.7
# Split of velocity and pressure jitter into a run-level offset and injection-level noise.
RUN_SHARE_OF_JITTER = 0.9
WITHIN_SHARE_OF_JITTER = 0.45
VELOCITY_DECIMALS = 2
PRESSURE_DECIMALS = 2

# Truth model reference points, matching the brief.
VELOCITY_REFERENCE_FTS = 1.0
AIR_TEMP_REFERENCE_F = 120.0
PRESSURE_REFERENCE_PSIA = 14.4

# Step-down search. Start offset defaults are the brief's literal rule, config realism settings override them.
START_OFFSET_MIN_F = 60.0
START_OFFSET_MAX_F = 200.0

# Ignition delay, recorded only for ignitions.
DELAY_OFFSET_S = 0.8
DELAY_LOG_MEDIAN_S = 3.5
DELAY_LOG_SD = 0.5
DELAY_MAX_STRETCH = 2.0
DELAY_DECIMALS = 1

# Corrupted rows that test the flag-exclusion path.
OUTLIER_ROW_SHARE = 0.005
OUTLIER_FLAG = "synthetic outlier"
OUTLIER_AIR_TEMP_SHIFT_MIN_F = 80.0
OUTLIER_AIR_TEMP_SHIFT_MAX_F = 150.0
OUTLIER_AIR_TEMP_CAP_F = 790.0

OUTPUT_COLUMNS = ["order", "run_id", "seq_in_run", "date", "article", "fluid", "mode", "spray_dir",
                  "location", "flow", "vel_fts", "air_temp_F", "air_press_psia", "duct_temp_F",
                  "ignited", "delay_s", "flag"]

# Facts about the real Appendix A data, used for the printed comparison.
REAL_FACTS = {
    "injections": 1861,
    "runs": 331,
    "days": 52,
    "ignition_rate": 0.42,
    "median_run_length": 5,
    "max_run_length": 20,
    "never_ignited_runs": 58,
    "always_ignited_runs": 50,
    "one_sided_share": 108 / 331,
    "distinct_cells": 133,
    "step_after_ignition_median_F": -49,
    "step_after_noignition_median_F": 0,
    "corr_ignited_duct_overall": 0.05,
    "corr_ignited_duct_within_run_median": 0.80,
}
TARGETS = {
    "injections": (1800, 2000),
    "runs": (300, 360),
    "ignition_rate": (0.35, 0.50),
    "median_run_length": (4, 6),
    "one_sided_share": (0.15, 0.35),
}


@dataclass(frozen = True)
class StepDownRules:
    """
    Constants of the step-down search, held together so tests can build a simulator with known rules.
    """
    step_down_F: float = 50.0
    step_down_sd_F: float = 4.0
    reinject_sd_F: float = 3.0
    noignitions_to_stop: int = 3
    max_injections: int = 20
    first_miss_step_up_prob: float = 0.5
    step_up_F: float = 50.0
    max_consecutive_ignitions: int = 8
    abandon_prob: float = 0.0


def format_date(day: pd.Timestamp) -> str:
    """
    Formats a date as m/d/yy without leading zeros, matching the real file.

    INPUTS:
        * day: timestamp

    OUTPUTS:
        * string such as 8/26/87
    """
    return f"{day.month}/{day.day}/{day.year % 100:02d}"


def pick_test_days(first_day: str, last_day: str, n_days: int, rng: np.random.Generator) -> list:
    """
    Picks n_days working days between first_day and last_day, always including first_day.

    INPUTS:
        * first_day: ISO date of the first test day
        * last_day: ISO date of the latest allowed test day
        * n_days: number of test days
        * rng: random generator

    OUTPUTS:
        * sorted list of timestamps
    """
    working_days = pd.bdate_range(first_day, last_day)
    if len(working_days) < n_days:
        raise ValueError(f"Only {len(working_days)} working days between {first_day} and {last_day}")
    later_days = rng.choice(np.arange(1, len(working_days)), size = n_days - 1, replace = False)
    chosen = np.sort(np.concatenate([[0], later_days]))
    return [working_days[index] for index in chosen]


def simulate_run(t_star_F: float, scale_F: float, start_temp_F: float, rng: np.random.Generator,
                 rules: StepDownRules = StepDownRules(), thermocouple_sd_F: float = 0.0) -> tuple[pd.DataFrame, str]:
    """
    Runs one step-down search against a logistic ignition curve.

    Each injection ignites with probability logistic((T_true - T_star) / s). After an ignition the duct
    steps down about 50 F. After a no-ignition it is re-injected at about the same temperature. If the very
    first injection does not ignite the duct steps up 50 F with probability 0.5, otherwise the run stops.
    The run also stops after three no-ignitions at one level, eight ignitions in a row or 20 injections.
    With rules.abandon_prob above zero the operator may also end the run after any injection.

    INPUTS:
        * t_star_F: latent 50% threshold of the run in F
        * scale_F: logistic scale s in F
        * start_temp_F: true duct temperature of the first injection in F
        * rng: random generator
        * rules: step-down constants
        * thermocouple_sd_F: SD of noise added to the recorded duct temperature

    OUTPUTS:
        * DataFrame with seq_in_run, duct_true_F, duct_temp_F (recorded) and ignited
        * stop reason string
    """
    true_temp = float(start_temp_F)
    records = []
    noignitions_at_level = 0
    consecutive_ignitions = 0
    stop_reason = ""
    while not stop_reason:
        ignition_prob = expit((true_temp - t_star_F) / scale_F)
        ignited = int(rng.random() < ignition_prob)
        noise = rng.normal(0.0, thermocouple_sd_F) if thermocouple_sd_F > 0 else 0.0
        recorded = float(np.round(true_temp + noise))
        records.append({"seq_in_run": len(records) + 1, "duct_true_F": true_temp,
                        "duct_temp_F": recorded, "ignited": ignited})
        n_done = len(records)

        if rules.abandon_prob > 0 and rng.random() < rules.abandon_prob:
            stop_reason = "abandoned"
            continue

        if ignited:
            consecutive_ignitions += 1
            noignitions_at_level = 0
            if consecutive_ignitions >= rules.max_consecutive_ignitions:
                stop_reason = "ignition streak"
            elif n_done >= rules.max_injections:
                stop_reason = "max injections"
            else:
                true_temp -= rules.step_down_F + rng.normal(0.0, rules.step_down_sd_F)
            continue

        consecutive_ignitions = 0
        if n_done == 1:
            # First injection missed. Either try one step hotter or give up on the condition.
            if rng.random() < rules.first_miss_step_up_prob:
                true_temp += rules.step_up_F
            else:
                stop_reason = "first miss"
            continue

        noignitions_at_level += 1
        if noignitions_at_level >= rules.noignitions_to_stop:
            stop_reason = "three misses"
        elif n_done >= rules.max_injections:
            stop_reason = "max injections"
        else:
            true_temp += rng.normal(0.0, rules.reinject_sd_F)
    return pd.DataFrame(records), stop_reason


def sample_run_design(rng: np.random.Generator) -> dict:
    """
    Draws the fixed conditions of one run: article, fluid, mode, injection details and nominal set-points.

    INPUTS:
        * rng: random generator

    OUTPUTS:
        * dictionary of run-level design values
    """
    if rng.random() < SIMPLE_DUCT_RUN_SHARE:
        article = SIMPLE_DUCT
        simple_shares = np.array([FLUID_SHARES[FLUIDS.index(fluid)] for fluid in SIMPLE_DUCT_FLUIDS])
        fluid = str(rng.choice(SIMPLE_DUCT_FLUIDS, p = simple_shares / simple_shares.sum()))
        mode = "spray"
    else:
        article = HIGH_REALISM
        fluid = str(rng.choice(FLUIDS, p = np.array(FLUID_SHARES) / sum(FLUID_SHARES)))
        if fluid == DRIP_FLUID and rng.random() < DRIP_RUN_SHARE:
            mode = "drip"
        elif rng.random() < SPRAY_SHARE_HIGH_REALISM[fluid]:
            mode = "spray"
        else:
            mode = "stream"

    spray_dir, location, flow = "", "", ""
    if mode == "spray":
        spray_dir = str(rng.choice(SPRAY_DIRECTIONS))
    elif mode == "stream":
        location = str(rng.choice(STREAM_LOCATIONS, p = STREAM_LOCATION_WEIGHTS))
        if rng.random() < STREAM_FLOW_STATED_SHARE:
            flow = str(rng.choice(STREAM_FLOW_VALUES))
    else:
        location = str(rng.choice(DRIP_LOCATIONS))
        if rng.random() < DRIP_FLOW_STATED_SHARE:
            flow = DRIP_FLOW_VALUE

    velocity_weights = np.array(VELOCITY_WEIGHTS + (VELOCITY_HIGH_SHARE,))
    velocity_levels = VELOCITY_LEVELS_FTS + (VELOCITY_HIGH_LEVEL_FTS,)
    vel_nominal = float(rng.choice(velocity_levels, p = velocity_weights / velocity_weights.sum()))

    if rng.random() < PRESSURE_BASELINE_SHARE:
        press_nominal = PRESSURE_BASELINE_PSIA
    else:
        press_nominal = float(rng.choice(PRESSURE_OTHER_LEVELS_PSIA))

    if rng.random() < AIR_TEMP_BASELINE_SHARE:
        air_temp_nominal = AIR_TEMP_BASELINE_F
    else:
        air_temp_nominal = float(rng.choice(AIR_TEMP_OTHER_LEVELS_F))

    # Run-level actual set-points: nominal centre plus a run offset.
    vel_run = max(0.0, vel_nominal + rng.normal(0.0, RUN_SHARE_OF_JITTER * VELOCITY_JITTER_SD_FTS[vel_nominal]))
    press_run = PRESSURE_CENTRES_PSIA[press_nominal] + rng.normal(0.0, RUN_SHARE_OF_JITTER * PRESSURE_JITTER_SD_PSIA[press_nominal])
    air_temp_run = AIR_TEMP_CENTRES_F[air_temp_nominal] + rng.normal(0.0, AIR_TEMP_RUN_SD_F[air_temp_nominal])

    return {"article": article, "fluid": fluid, "mode": mode, "spray_dir": spray_dir,
            "location": location, "flow": flow, "vel_nominal_fts": vel_nominal,
            "press_nominal_psia": press_nominal, "air_temp_nominal_F": air_temp_nominal,
            "vel_run_fts": vel_run, "press_run_psia": press_run, "air_temp_run_F": air_temp_run}


def true_threshold_F(design: dict, truth: dict) -> float:
    """
    Fixed part of the true 50% threshold for a run, before run and day effects.

    INPUTS:
        * design: run design from sample_run_design
        * truth: truth parameter block from config["synthetic"]["truth"]

    OUTPUTS:
        * threshold in F
    """
    return (truth["base_F"][design["fluid"]]
            + truth["mode_shift_F"][design["mode"]]
            + truth["article_shift_F"][design["article"]]
            + truth["velocity_coef_F"] * (np.log1p(design["vel_run_fts"]) - np.log1p(VELOCITY_REFERENCE_FTS))
            + truth["air_temp_coef_F_per_F"] * (design["air_temp_run_F"] - AIR_TEMP_REFERENCE_F)
            + truth["pressure_coef_F_per_psia"] * (design["press_run_psia"] - PRESSURE_REFERENCE_PSIA))


def ignition_delay_s(true_temp_F: float, t_star_F: float, scale_F: float, rng: np.random.Generator) -> float:
    """
    Draws an ignition delay, 0.8 + LogNormal(log 3.5, 0.5), stretched by up to 2x within one scale of threshold.

    INPUTS:
        * true_temp_F: true duct temperature of the injection
        * t_star_F: run threshold
        * scale_F: logistic scale s
        * rng: random generator

    OUTPUTS:
        * delay in seconds
    """
    closeness = max(0.0, 1.0 - abs(true_temp_F - t_star_F) / scale_F)
    stretch = 1.0 + (DELAY_MAX_STRETCH - 1.0) * closeness
    base_delay = rng.lognormal(np.log(DELAY_LOG_MEDIAN_S), DELAY_LOG_SD)
    return round(DELAY_OFFSET_S + base_delay * stretch, DELAY_DECIMALS)


def generate_synthetic(config: dict) -> tuple[pd.DataFrame, dict]:
    """
    Builds the synthetic injection table and the matching truth record.

    INPUTS:
        * config: loaded config dictionary with a "synthetic" block

    OUTPUTS:
        * DataFrame with exactly the required input columns
        * truth dictionary with parameters, run thresholds, run effects and day effects
    """
    settings = config["synthetic"]
    truth = settings["truth"]
    rng = np.random.default_rng(config["seed"])
    realism = settings.get("realism", {})
    rules = StepDownRules(abandon_prob = float(realism.get("abandon_prob", 0.0)))
    start_error_sd_F = float(realism.get("start_error_sd_F", 0.0))
    start_offset_min_F, start_offset_max_F = realism.get("start_offset_F", [START_OFFSET_MIN_F, START_OFFSET_MAX_F])
    start_reference = realism.get("start_reference", "true")
    if start_reference not in ("true", "conditions"):
        raise ValueError(f"start_reference must be 'true' or 'conditions', got {start_reference}")

    test_days = pick_test_days(settings["first_day"], settings["last_day"], settings["n_days"], rng)
    day_effects = {format_date(day): float(rng.normal(0.0, truth["sigma_day_F"])) for day in test_days}

    rows = []
    run_truth = {}
    run_id = 0
    for day in test_days:
        date_label = format_date(day)
        n_runs = max(1, int(rng.poisson(settings["runs_per_day_mean"])))
        for run_number in range(n_runs):
            run_id += 1
            design = sample_run_design(rng)
            scale_F = float(truth["scale_F"][design["fluid"]])
            run_effect = float(rng.normal(0.0, truth["sigma_run_F"]))
            fixed_part = float(true_threshold_F(design, truth))
            t_star = fixed_part + run_effect + day_effects[date_label]
            # The operator aims above the threshold. With start_reference "conditions" the aim is the
            # threshold implied by the test conditions only, because the run and day effects are unknowable.
            # With "true" the aim includes them, which leaks the latent run effect into the design.
            aim_F = fixed_part if start_reference == "conditions" else t_star
            start_error = rng.normal(0.0, start_error_sd_F) if start_error_sd_F > 0 else 0.0
            start_offset = rng.uniform(start_offset_min_F, start_offset_max_F) + start_error
            start_temp = float(np.round(aim_F + start_offset))
            injections, stop_reason = simulate_run(t_star, scale_F, start_temp, rng, rules,
                                                   truth["thermocouple_sd_F"])

            run_truth[str(run_id)] = {"date": date_label, "fluid": design["fluid"], "mode": design["mode"],
                                      "article": design["article"], "T_star_F": t_star,
                                      "T_star_fixed_F": fixed_part, "u_run_F": run_effect,
                                      "stop_reason": stop_reason, "vel_run_fts": design["vel_run_fts"],
                                      "press_run_psia": design["press_run_psia"],
                                      "air_temp_run_F": design["air_temp_run_F"]}

            vel_within_sd = WITHIN_SHARE_OF_JITTER * VELOCITY_JITTER_SD_FTS[design["vel_nominal_fts"]]
            press_within_sd = WITHIN_SHARE_OF_JITTER * PRESSURE_JITTER_SD_PSIA[design["press_nominal_psia"]]
            for injection in injections.itertuples(index = False):
                delay = np.nan
                if injection.ignited:
                    delay = ignition_delay_s(injection.duct_true_F, t_star, scale_F, rng)
                rows.append({
                    "run_id": run_id,
                    "seq_in_run": injection.seq_in_run,
                    "date": date_label,
                    "article": design["article"],
                    "fluid": design["fluid"],
                    "mode": design["mode"],
                    "spray_dir": design["spray_dir"],
                    "location": design["location"],
                    "flow": design["flow"],
                    "vel_fts": round(max(0.0, design["vel_run_fts"] + rng.normal(0.0, vel_within_sd)), VELOCITY_DECIMALS),
                    "air_temp_F": float(np.round(design["air_temp_run_F"] + rng.normal(0.0, AIR_TEMP_WITHIN_RUN_SD_F))),
                    "air_press_psia": round(design["press_run_psia"] + rng.normal(0.0, press_within_sd), PRESSURE_DECIMALS),
                    "duct_temp_F": injection.duct_temp_F,
                    "ignited": injection.ignited,
                    "delay_s": delay,
                    "flag": "",
                })

    frame = pd.DataFrame(rows)
    frame.insert(0, "order", np.arange(1, len(frame) + 1))

    # Corrupt a few air temperatures and flag them, so the exclusion path is exercised.
    n_outliers = max(1, int(round(OUTLIER_ROW_SHARE * len(frame))))
    outlier_rows = rng.choice(frame.index.to_numpy(), size = n_outliers, replace = False)
    shifts = rng.uniform(OUTLIER_AIR_TEMP_SHIFT_MIN_F, OUTLIER_AIR_TEMP_SHIFT_MAX_F, size = n_outliers)
    frame.loc[outlier_rows, "air_temp_F"] = np.minimum(frame.loc[outlier_rows, "air_temp_F"] + np.round(shifts),
                                                       OUTLIER_AIR_TEMP_CAP_F)
    frame.loc[outlier_rows, "flag"] = OUTLIER_FLAG

    truth_record = {
        "description": "True parameters of the synthetic MHSIT data. Thresholds in F.",
        "seed": config["seed"],
        "parameters": truth,
        "realism": {"start_reference": start_reference, "start_offset_F": [start_offset_min_F, start_offset_max_F],
                    "start_error_sd_F": start_error_sd_F, "abandon_prob": rules.abandon_prob},
        "reference_points": {"velocity_fts": VELOCITY_REFERENCE_FTS, "air_temp_F": AIR_TEMP_REFERENCE_F,
                             "pressure_psia": PRESSURE_REFERENCE_PSIA},
        "days": {date_label: {"w_day_F": effect} for date_label, effect in day_effects.items()},
        "runs": run_truth,
    }
    return frame[OUTPUT_COLUMNS], truth_record


def make_synthetic(config: dict) -> pd.DataFrame:
    """
    Synthetic injection table with the real file's schema. Use generate_synthetic to also get the truth.

    INPUTS:
        * config: loaded config dictionary

    OUTPUTS:
        * DataFrame of injections
    """
    return generate_synthetic(config)[0]


def run_level_facts(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Per-run counts used by the comparison table: length, ignitions and bracket type.

    INPUTS:
        * frame: injection table with run_id and ignited

    OUTPUTS:
        * DataFrame indexed by run_id with n_inj and n_ign
    """
    return frame.groupby("run_id").agg(n_inj = ("ignited", "size"), n_ign = ("ignited", "sum"))


def step_changes(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Duct temperature change to the next injection in the same run, labelled by the earlier outcome.

    INPUTS:
        * frame: injection table sorted by order

    OUTPUTS:
        * DataFrame with columns previous_ignited and step_F
    """
    ordered = frame.sort_values(["run_id", "seq_in_run"])
    next_temp = ordered.groupby("run_id")["duct_temp_F"].shift(-1)
    steps = pd.DataFrame({"previous_ignited": ordered["ignited"], "step_F": next_temp - ordered["duct_temp_F"]})
    return steps.dropna()


def within_run_correlation(frame: pd.DataFrame) -> float:
    """
    Median over runs of the correlation between ignited and duct temperature, for runs with both outcomes.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * median within-run correlation
    """
    correlations = []
    for run_key, run in frame.groupby("run_id"):
        if run["ignited"].nunique() == 2 and run["duct_temp_F"].nunique() > 1:
            correlations.append(np.corrcoef(run["ignited"], run["duct_temp_F"])[0, 1])
    return float(np.median(correlations)) if correlations else float("nan")


def compare_to_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Compares summary facts of a generated table with the real Appendix A facts and the brief's targets.

    INPUTS:
        * frame: synthetic injection table (flagged rows included)

    OUTPUTS:
        * DataFrame with quantity, synthetic, real, target_low, target_high and within_target
    """
    runs = run_level_facts(frame)
    steps = step_changes(frame)
    cells = pd.DataFrame({"fluid": frame["fluid"], "mode": frame["mode"],
                          "velocity": nominal_velocity_fts(frame["vel_fts"]),
                          "pressure": nominal_pressure_psia(frame["air_press_psia"]),
                          "air_temp": nominal_air_temp_F(frame["air_temp_F"])})
    never = int((runs["n_ign"] == 0).sum())
    always = int((runs["n_ign"] == runs["n_inj"]).sum())
    synthetic = {
        "injections": len(frame),
        "runs": len(runs),
        "days": frame["date"].nunique(),
        "ignition_rate": frame["ignited"].mean(),
        "median_run_length": runs["n_inj"].median(),
        "max_run_length": runs["n_inj"].max(),
        "never_ignited_runs": never,
        "always_ignited_runs": always,
        "one_sided_share": (never + always) / len(runs),
        "distinct_cells": len(cells.drop_duplicates()),
        "step_after_ignition_median_F": steps.loc[steps["previous_ignited"] == 1, "step_F"].median(),
        "step_after_noignition_median_F": steps.loc[steps["previous_ignited"] == 0, "step_F"].median(),
        "corr_ignited_duct_overall": np.corrcoef(frame["ignited"], frame["duct_temp_F"])[0, 1],
        "corr_ignited_duct_within_run_median": within_run_correlation(frame),
    }
    table = pd.DataFrame({"quantity": list(synthetic), "synthetic": list(synthetic.values()),
                          "real": [REAL_FACTS[name] for name in synthetic]})
    table["target_low"] = [TARGETS.get(name, (np.nan, np.nan))[0] for name in synthetic]
    table["target_high"] = [TARGETS.get(name, (np.nan, np.nan))[1] for name in synthetic]
    has_target = table["target_low"].notna()
    table["within_target"] = ""
    table.loc[has_target, "within_target"] = np.where(
        (table.loc[has_target, "synthetic"] >= table.loc[has_target, "target_low"])
        & (table.loc[has_target, "synthetic"] <= table.loc[has_target, "target_high"]), "yes", "NO")
    return table


def file_sha256(path: Path) -> str:
    """
    SHA-256 of a file, used to tie the truth record to the exact CSV it describes.

    INPUTS:
        * path: file path

    OUTPUTS:
        * hex digest string
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    """
    Command line entry point. Writes the synthetic CSV and truth JSON and prints the comparison table.
    """
    parser = argparse.ArgumentParser(description = "Generate synthetic MHSIT injections.")
    parser.add_argument("--config", default = "config.yaml", help = "path to config.yaml")
    arguments = parser.parse_args()
    logging.basicConfig(level = logging.INFO, format = "%(levelname)s %(name)s: %(message)s")

    config = load_config(arguments.config)
    frame, truth = generate_synthetic(config)

    csv_path = resolve_path(config, config["synthetic"]["output_csv"])
    truth_path = resolve_path(config, config["truth_json"])
    csv_path.parent.mkdir(parents = True, exist_ok = True)
    frame.to_csv(csv_path, index = False)
    truth["data_sha256"] = file_sha256(csv_path)
    truth["data_file"] = csv_path.name
    with open(truth_path, "w") as handle:
        json.dump(truth, handle, indent = 2)

    LOGGER.info("Wrote %d rows to %s and truth to %s", len(frame), csv_path, truth_path)
    with pd.option_context("display.width", 140, "display.max_columns", 10):
        print(compare_to_targets(frame).to_string(index = False, float_format = lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
