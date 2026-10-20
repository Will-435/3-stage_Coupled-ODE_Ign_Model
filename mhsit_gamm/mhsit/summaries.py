"""
Per-run and per-day tables, the only two places tabular data outputs go.

per_run.csv (in output_dirs.per_run) holds one row per run: conditions, bracket, fitted run effect, thresholds at the
run's conditions, support, status and cross-validation results. per_day.csv (in output_dirs.per_day) holds one
row per test day: counts, fitted day effect and cross-validation results. Synthetic runs also carry the truth.
"""

import numpy as np
import pandas as pd

from mhsit.models import EFFECT_LOGIT, EFFECT_THRESHOLD, FitResult, random_effects
from mhsit.support import assign_status, run_conditions, support_scores
from mhsit.thresholds import AVERAGE_LINK, quantile_label, summarise_draws, threshold_draws
from mhsit.validate import COVERAGE_QUANTILES, CrossValidation, log_loss_per_row, prediction_column


TEMPERATURE_SCALE_F = 100.0
TWO_SIDED = "two-sided"
NEVER_IGNITED = "never-ignited"
ALWAYS_IGNITED = "always-ignited"
CONDITIONAL_QUANTILES = (0.5, 0.1, 0.01)
MARGINAL_LOWER_QUANTILES = (0.1, 0.01, 0.001)
MEDIAN_QUANTILE = 0.5
LIST_SEPARATOR = ", "
THRESHOLD_UNIT = "Ts"


def run_brackets(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Raw bracket of each run: counts, lowest ignition, highest no-ignition, bracket type and inversions.

    An inversion is a no-ignition hotter than the run's lowest ignition.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * DataFrame indexed by run_id
    """
    rows = []
    for run_id, run in frame.groupby("run_id"):
        ignited = run.loc[run["ignited"] == 1, "duct_temp_F"]
        missed = run.loc[run["ignited"] == 0, "duct_temp_F"]
        lowest = ignited.min() if len(ignited) else np.nan
        if len(ignited) == 0:
            bracket = NEVER_IGNITED
        elif len(missed) == 0:
            bracket = ALWAYS_IGNITED
        else:
            bracket = TWO_SIDED
        rows.append({"run_id": run_id, "n_inj": len(run), "n_ign": len(ignited), "lowest_ign_F": lowest,
                     "highest_noign_F": missed.max() if len(missed) else np.nan, "bracket_type": bracket,
                     "n_inversions": int((missed > lowest).sum()) if len(ignited) else 0})
    return pd.DataFrame(rows).set_index("run_id")


def run_design_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Run-level descriptors: date, article, fluid, mode, injection details, nominal and mean conditions.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * DataFrame indexed by run_id
    """
    return frame.groupby("run_id").agg(
        date = ("date", "first"), article = ("article", "first"), fluid = ("fluid", "first"),
        mode = ("mode", "first"), spray_dir = ("spray_dir", "first"), location = ("location", "first"),
        flow = ("flow", "first"), vel_nominal_fts = ("vel_nominal_fts", "first"),
        press_nominal_psia = ("press_nominal_psia", "first"), air_temp_nominal_F = ("air_temp_nominal_F", "first"),
        vel_mean_fts = ("vel_fts", "mean"), press_mean_psia = ("air_press_psia", "mean"),
        air_temp_mean_F = ("air_temp_F", "mean"))


def effect_in_F(effect_draws: np.ndarray, beta_draws: np.ndarray, effect_scale: str = EFFECT_LOGIT) -> np.ndarray:
    """
    Converts random effects to threshold shifts in F. On the logit scale shift = -100 * effect / beta. On the
    threshold scale the effect is already a shift in Ts units, so shift = 100 * effect and beta is not used.
    A positive shift means the run (or day) needed a hotter duct to ignite.

    INPUTS:
        * effect_draws: array (n_draws, n_effects) in logit or probit units, or Ts units on the threshold scale
        * beta_draws: array (n_draws, n_effects) or (n_draws, 1) of the matching slope
        * effect_scale: logit or threshold, from FitResult.effect_scale

    OUTPUTS:
        * array (n_draws, n_effects) in F
    """
    if effect_scale == EFFECT_THRESHOLD:
        return TEMPERATURE_SCALE_F * effect_draws
    return -TEMPERATURE_SCALE_F * effect_draws / beta_draws


def per_run_table(frame: pd.DataFrame, fits_by_link: dict, link_weights: dict, config: dict,
                  cross_validation: CrossValidation | None = None, reported_model: str = "",
                  truth: dict | None = None) -> pd.DataFrame:
    """
    Builds per_run.csv.

    Thresholds are evaluated at each run's mean measured conditions. The conditional ones include this run's
    own fitted run and day effects. The marginal ones integrate over run and day effects and are averaged
    over links with the stacking weights. Run effects in F use the first link's fit and the fluid's beta.

    INPUTS:
        * frame: injection table
        * fits_by_link: link -> FitResult of the reported model
        * link_weights: link -> stacking weight
        * config: loaded config
        * cross_validation: optional CrossValidation for the cv_ columns
        * reported_model: name of the reported model, used to pick CV columns
        * truth: optional synthetic truth record

    OUTPUTS:
        * DataFrame, one row per run
    """
    table = run_design_columns(frame).join(run_brackets(frame))
    runs = run_conditions(frame).set_index("run_id").loc[table.index].reset_index()

    first_fit: FitResult = next(iter(fits_by_link.values()))
    run_codes = first_fit.design.run_index(runs)
    fluid_codes = first_fit.design.fluid_index(runs)
    shifts = effect_in_F(first_fit.draws["u_run"][:, run_codes], first_fit.draws["beta"][:, fluid_codes],
                         first_fit.effect_scale)
    table["u_run_mean_F"] = shifts.mean(axis = 0)
    table["u_run_sd_F"] = shifts.std(axis = 0)
    table["u_run_link"] = first_fit.link

    for probability in CONDITIONAL_QUANTILES:
        draws_by_link = {}
        for link, fit in fits_by_link.items():
            draws_by_link[link] = threshold_draws(fit, runs, probability, "conditional", random_effects(fit, runs))
        table[f"{quantile_label(probability)}_cond_med_F"] = summarise_draws(draws_by_link, link_weights)[AVERAGE_LINK]["med"]

    marginal_quantiles = sorted(set((MEDIAN_QUANTILE,) + MARGINAL_LOWER_QUANTILES), reverse = True)
    for probability in marginal_quantiles:
        draws_by_link = {link: threshold_draws(fit, runs, probability, "marginal") for link, fit in fits_by_link.items()}
        summary = summarise_draws(draws_by_link, link_weights)[AVERAGE_LINK]
        label = quantile_label(probability)
        if probability == MEDIAN_QUANTILE:
            table[f"{label}_marg_med_F"] = summary["med"]
            table[f"{label}_marg_width_F"] = summary["ub95"] - summary["lb95"]
        if probability in MARGINAL_LOWER_QUANTILES:
            table[f"{label}_marg_lb95_F"] = summary["lb95"]

    support = support_scores(runs, runs, config["support_scales"])
    table["support_nearest_dist"] = support["support_nearest_dist"].to_numpy()
    table["support_label"] = support["support_label"].to_numpy()
    lower_columns = [f"{quantile_label(probability)}_marg_lb95_F" for probability in MARGINAL_LOWER_QUANTILES]
    printed_columns = [f"{quantile_label(MEDIAN_QUANTILE)}_marg_med_F"] + lower_columns
    status = assign_status(table.reset_index(), config, f"{quantile_label(MEDIAN_QUANTILE)}_marg_width_F",
                           lower_columns, printed_columns)
    table["status"] = status["status"].to_numpy()
    table["status_message"] = status["status_message"].to_numpy()
    table["reported_model"] = reported_model

    if cross_validation is not None:
        table = table.join(cv_run_columns(cross_validation, reported_model))
    if truth is not None:
        table["true_T_star_F"] = [truth["runs"][str(run_id)]["T_star_F"] for run_id in table.index]
        table["true_u_run_F"] = [truth["runs"][str(run_id)]["u_run_F"] for run_id in table.index]
    return table.reset_index()


def cv_run_columns(cross_validation: CrossValidation, model_name: str) -> pd.DataFrame:
    """
    Cross-validation columns for per_run.csv, from the reported model's link average.

    INPUTS:
        * cross_validation: CrossValidation
        * model_name: reported model

    OUTPUTS:
        * DataFrame indexed by run_id with cv_fold, cv_logloss and the two coverage flags
    """
    predictions = cross_validation.injection_predictions
    column = prediction_column(model_name, AVERAGE_LINK)
    losses = predictions.assign(loss = log_loss_per_row(predictions["ignited"], predictions[column]))
    by_run = losses.groupby("run_id").agg(cv_fold = ("cv_fold", "first"), cv_logloss = ("loss", "mean"))
    coverage = cross_validation.run_coverage
    chosen = coverage[(coverage["model"] == model_name) & (coverage["link"] == AVERAGE_LINK)].set_index("run_id")
    for probability in COVERAGE_QUANTILES:
        label = quantile_label(probability)
        by_run[f"cv_lowest_ign_above_{label}_lb"] = chosen[f"lowest_ign_above_{label}_lb"]
    return by_run


def per_day_table(frame: pd.DataFrame, fits_by_link: dict, cross_validation: CrossValidation | None = None,
                  reported_model: str = "", truth: dict | None = None) -> pd.DataFrame:
    """
    Builds per_day.csv. Day effects are given in link units and as F at each draw's median beta over fluids.
    On the threshold scale they are given in Ts units (columns suffixed _Ts) and as F, the same for every fluid.

    INPUTS:
        * frame: injection table
        * fits_by_link: link -> FitResult of the reported model (the first link is used for day effects)
        * cross_validation: optional CrossValidation for the cv_ columns
        * reported_model: name of the reported model
        * truth: optional synthetic truth record

    OUTPUTS:
        * DataFrame, one row per test day
    """
    table = frame.groupby("date").agg(
        date_parsed = ("date_parsed", "first"), n_runs = ("run_id", "nunique"), n_inj = ("ignited", "size"),
        n_ign = ("ignited", "sum"), fluids = ("fluid", lambda values: LIST_SEPARATOR.join(sorted(set(values)))))
    table["ign_rate"] = table["n_ign"] / table["n_inj"]

    first_fit: FitResult = next(iter(fits_by_link.values()))
    day_codes = first_fit.design.day_index(table.reset_index())
    effects = first_fit.draws["w_day"][:, day_codes]
    median_beta = np.median(first_fit.draws["beta"], axis = 1, keepdims = True)
    shifts = effect_in_F(effects, median_beta, first_fit.effect_scale)
    unit = THRESHOLD_UNIT if first_fit.effect_scale == EFFECT_THRESHOLD else first_fit.link
    table[f"w_day_mean_{unit}"] = effects.mean(axis = 0)
    table[f"w_day_sd_{unit}"] = effects.std(axis = 0)
    table["w_day_mean_F"] = shifts.mean(axis = 0)
    table["w_day_sd_F"] = shifts.std(axis = 0)

    if cross_validation is not None:
        table = table.join(cv_day_columns(cross_validation, reported_model))
    if truth is not None:
        table["true_w_day_F"] = [truth["days"][date]["w_day_F"] for date in table.index]
    return table.sort_values("date_parsed").drop(columns = ["date_parsed"]).reset_index()


def cv_day_columns(cross_validation: CrossValidation, model_name: str) -> pd.DataFrame:
    """
    Cross-validation columns for per_day.csv, from the reported model's link average.

    INPUTS:
        * cross_validation: CrossValidation
        * model_name: reported model

    OUTPUTS:
        * DataFrame indexed by date
    """
    predictions = cross_validation.injection_predictions
    column = prediction_column(model_name, AVERAGE_LINK)
    scored = predictions.assign(loss = log_loss_per_row(predictions["ignited"], predictions[column]),
                                squared = (predictions[column] - predictions["ignited"]) ** 2)
    by_day = scored.groupby("date").agg(cv_fold = ("cv_fold", "first"), cv_logloss = ("loss", "mean"),
                                        cv_brier = ("squared", "mean"), cv_mean_pred = (column, "mean"),
                                        cv_obs_rate = ("ignited", "mean"))
    coverage = cross_validation.run_coverage
    chosen = coverage[(coverage["model"] == model_name) & (coverage["link"] == AVERAGE_LINK)].dropna(subset = ["lowest_ign_F"])
    run_days = predictions[["run_id", "date"]].drop_duplicates()
    label = quantile_label(min(COVERAGE_QUANTILES))
    covered = chosen.merge(run_days, on = "run_id").groupby("date")[f"lowest_ign_above_{label}_lb"].mean()
    by_day[f"cv_frac_runs_covered_{label}"] = covered
    return by_day
