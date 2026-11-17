"""
End-to-end pipeline: python -m mhsit.run_all --config config.yaml

Stages:
1. Load the injections named by input_csv, and the synthetic truth if its data hash matches.
2. Fit pooled GLM, mixed GLM and GAMM under every link on all data. Stop if R-hat exceeds max_rhat.
3. LOO and stacking weights across links for each Bayesian model.
4. Grouped K-fold cross-validation by day and the decision rule.
5. Thresholds, support and status for every run, an example query set and the effect grids.
6. Per-run and per-day tables, model artefacts, parameter recovery (synthetic only) and figures.

Fits and cross-validation results are cached in cache/ inside the model output folder so --reuse-cache can redraw outputs quickly.
"""

from pathlib import Path
import argparse
import copy
import hashlib
import json
import logging
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from mhsit.config import (DEFAULT_EFFECT_SCALE, load_config, model_effect_scale, model_priors, output_dir,
                          resolve_path, save_resolved_config)
from mhsit.io import load_injections
from mhsit.models import (BAYESIAN_MODELS, MODEL_GAMM, MODEL_MIXED, MODEL_POOLED, build_design, fit_bayesian,
                          fit_pooled_glm, slim_fit)
from mhsit.summaries import per_day_table, per_run_table
from mhsit.support import assign_status, run_conditions, support_scores
from mhsit.thresholds import (AVERAGE_LINK, BASELINE_VELOCITY_FTS, baseline_query, ignition_probability,
                              partial_effect_queries, quantile_label, threshold_table, velocity_effect_draws,
                              velocity_monotone_probability)
from mhsit.validate import (comparison_summary, cross_validate, day_metrics, decision_rule, fold_metrics,
                            loo_stacking, model_link_pairs, parameter_recovery)


LOGGER = logging.getLogger("mhsit.run_all")

CACHE_FOLDER = "cache"
FIT_CACHE = "fits.pkl"
CV_CACHE = "cv.pkl"
QUICK_SAMPLER = {"chains": 2, "tune": 300, "draws": 300, "target_accept": 0.9}
QUICK_CV_SAMPLER = {"chains": 2, "tune": 200, "draws": 200}
QUICK_CV_FOLDS = 3
GRID_POINTS = 61
VELOCITY_GRID_MAX_FTS = 15.0
PRESSURE_GRID_PSIA = (3.0, 24.0)
AIR_TEMP_GRID_F = (60.0, 700.0)
PARTIAL_QUANTILES = [0.5, 0.01]
OPERATING_QUANTILES = [0.5, 0.1, 0.01]
EXTRAPOLATION_PRESSURE_PSIA = 30.0
HIGH_VELOCITY_FTS = 20.0
HOT_AIR_F = 600.0
HOT_FLUID_F = 200.0
COMPARISON_FLUID = "JP-8"
TAIL_QUANTILE = 0.01
PERCENTILES = [5.0, 50.0, 95.0]


def file_sha256(path: Path) -> str:
    """
    SHA-256 of a file.

    INPUTS:
        * path: file path

    OUTPUTS:
        * hex digest
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_truth(config: dict, csv_path: Path) -> dict | None:
    """
    Loads the synthetic truth only when it was written for exactly this input file.

    INPUTS:
        * config: loaded config
        * csv_path: resolved input CSV

    OUTPUTS:
        * truth dict, or None for real data
    """
    truth_path = resolve_path(config, config.get("truth_json", "../data/input/numerical/synthetic/synthetic_truth.json"))
    if not truth_path.exists():
        LOGGER.info("No truth file, truth-recovery checks skipped")
        return None
    with open(truth_path) as handle:
        truth = json.load(handle)
    if truth.get("data_sha256") != file_sha256(csv_path):
        LOGGER.info("Truth file does not match %s, truth-recovery checks skipped", csv_path.name)
        return None
    LOGGER.info("Synthetic truth loaded, recovery checks enabled")
    return truth


def cache_key(config: dict, csv_path: Path) -> str:
    """
    Hash of the input data and every config entry that changes a fit, used to validate the cache.

    INPUTS:
        * config: loaded config
        * csv_path: resolved input CSV

    OUTPUTS:
        * hex digest
    """
    relevant = {key: config.get(key) for key in ["seed", "exclude_flagged", "links", "spline_knots_fts",
                                                  "sign_constraints", "sampler", "cv_sampler", "cv_folds",
                                                  "priors", "random_forest"]}
    # Added only off the default, so caches made before effect_scale existed stay valid.
    if model_effect_scale(config) != DEFAULT_EFFECT_SCALE:
        relevant.update({"effect_scale": model_effect_scale(config), "threshold_priors": config.get("threshold_priors")})
    payload = json.dumps(relevant, sort_keys = True, default = str) + file_sha256(csv_path)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_cache(path: Path, key: str):
    """
    Returns the cached object if it exists and was made with the same key, else None.

    INPUTS:
        * path: pickle file
        * key: expected cache key

    OUTPUTS:
        * cached object or None
    """
    if not path.exists():
        return None
    with open(path, "rb") as handle:
        stored = pickle.load(handle)
    if stored.get("key") != key:
        LOGGER.info("Cache %s is stale, refitting", path.name)
        return None
    LOGGER.info("Reusing cache %s", path.name)
    return stored["value"]


def write_cache(path: Path, key: str, value) -> None:
    """
    Pickles an object with its cache key.

    INPUTS:
        * path: pickle file
        * key: cache key
        * value: object to store

    OUTPUTS:
        * none
    """
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "wb") as handle:
        pickle.dump({"key": key, "value": value}, handle)


def fit_all_models(frame: pd.DataFrame, config: dict) -> dict:
    """
    Fits every model and link on all data. Bayesian fits store log-likelihood for LOO and must pass the
    R-hat check. They use the effect_scale and matching priors from config. The pooled GLM is always logit.

    INPUTS:
        * frame: injection table
        * config: loaded config

    OUTPUTS:
        * dict (model, link) -> FitResult
    """
    design = build_design(frame, config["spline_knots_fts"])
    fits = {}
    for link in config["links"]:
        fits[(MODEL_POOLED, link)] = fit_pooled_glm(frame, design, link, int(config["seed"]))
    for model_name in BAYESIAN_MODELS:
        for link in config["links"]:
            fits[(model_name, link)] = fit_bayesian(frame, design, model_name, link, config["sampler"],
                                                    int(config["seed"]), config["sign_constraints"],
                                                    model_priors(config), log_likelihood = True,
                                                    max_rhat = config.get("max_rhat"),
                                                    effect_scale = model_effect_scale(config))
    return fits


def finite_median(values: np.ndarray) -> float:
    """
    Median of the finite values, nan when there are none (tau for models without a spline).

    INPUTS:
        * values: array

    OUTPUTS:
        * float
    """
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def fits_for(fits: dict, model_name: str, links: list) -> dict:
    """
    The fits of one model keyed by link.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * model_name: model
        * links: links

    OUTPUTS:
        * dict link -> FitResult
    """
    return {link: fits[(model_name, link)] for link in links}


def choose_reported_model(config: dict, decision: dict | None) -> str:
    """
    Model used for thresholds and figures: forced by config, or the decision-rule winner when auto.

    INPUTS:
        * config: loaded config
        * decision: decision rule output, None when cross-validation was skipped

    OUTPUTS:
        * model name
    """
    choice = config.get("report_model", "auto")
    if choice != "auto":
        return choice
    if decision is None:
        LOGGER.warning("report_model is auto but cross-validation was skipped, reporting the GAMM")
        return MODEL_GAMM
    return decision["preferred_model"]


def example_queries(config: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """
    Example query set: every tested fluid and mode at baseline, the operating point and a few deliberate
    edge cases (30 psia, 20 ft/s, 600 F air, simple duct, hot fluid).

    INPUTS:
        * config: loaded config
        * frame: injection table

    OUTPUTS:
        * DataFrame of queries with a description column
    """
    rows = []
    for (fluid, mode), block in frame.groupby(["fluid", "mode"]):
        rows.append({"description": f"{fluid} {mode} at baseline", **baseline_query(fluid, mode = mode)})
    point = config["operating_point"]
    rows.append({"description": "operating point from config", "surface_temp_F": point["Ts_F"],
                 **baseline_query(point["fluid"], mode = point["mode"], vel_fts = point["V_fts"],
                                  air_press_psia = point["P_psia"], air_temp_F = point["Ta_F"])})
    rows.append({"description": f"{COMPARISON_FLUID} spray at {EXTRAPOLATION_PRESSURE_PSIA:g} psia",
                 **baseline_query(COMPARISON_FLUID, air_press_psia = EXTRAPOLATION_PRESSURE_PSIA)})
    rows.append({"description": f"{COMPARISON_FLUID} spray at {HIGH_VELOCITY_FTS:g} ft/s",
                 **baseline_query(COMPARISON_FLUID, vel_fts = HIGH_VELOCITY_FTS)})
    rows.append({"description": f"{COMPARISON_FLUID} spray with {HOT_AIR_F:g} F air",
                 **baseline_query(COMPARISON_FLUID, air_temp_F = HOT_AIR_F)})
    simple_fluid = frame.loc[frame["article"] == "simple duct", "fluid"]
    if len(simple_fluid):
        rows.append({"description": f"{simple_fluid.mode().iloc[0]} spray on the simple duct",
                     **baseline_query(simple_fluid.mode().iloc[0], article = "simple duct")})
    rows.append({"description": f"{COMPARISON_FLUID} spray with fluid at {HOT_FLUID_F:g} F",
                 "fluid_temp_F": HOT_FLUID_F, **baseline_query(COMPARISON_FLUID)})
    queries = pd.DataFrame(rows)
    for column in ["surface_temp_F", "fluid_temp_F"]:
        if column not in queries.columns:
            queries[column] = np.nan
    queries.insert(0, "query_id", np.arange(1, len(queries) + 1))
    return queries


def add_support_and_status(table: pd.DataFrame, runs: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Adds support scores and the refusal status to a long threshold table (one row per query and q).
    The T50 interval width of each query decides the width rule for all of its rows.

    INPUTS:
        * table: output of threshold_table, possibly with query_id
        * runs: run_conditions of the data
        * config: loaded config

    OUTPUTS:
        * table with support columns, T50_width_F, status and status_message
    """
    support = support_scores(table, runs, config["support_scales"])
    result = pd.concat([table, support], axis = 1)
    key_columns = [name for name in ["model", "kind", "query_id", "varied", "value", "fluid", "mode", "article",
                                     "vel_fts", "air_temp_F", "air_press_psia"] if name in result]
    median_rows = result.loc[result["quantity"] == quantile_label(0.5), key_columns + ["T_width_F"]]
    median_rows = median_rows.drop_duplicates(subset = key_columns).rename(columns = {"T_width_F": "T50_width_F"})
    result = result.merge(median_rows, on = key_columns, how = "left")
    return assign_status(result, config, "T50_width_F", ["T_lb95_F"], ["T_med_F", "T_lb95_F"])


def query_outputs(fits: dict, weights: dict, reported: str, config: dict, frame: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """
    threshold_queries.csv: marginal T_q for the example queries from the reported model, the same queries
    conditional on zero random effects, and the pooled GLM for the baseline comparison query.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * weights: dict model -> dict link -> stacking weight
        * reported: reported model name
        * config: loaded config
        * frame: injection table
        * runs: run_conditions of the data

    OUTPUTS:
        * DataFrame with every output field
    """
    queries = example_queries(config, frame)
    links = config["links"]
    blocks = []
    for kind in ["marginal", "conditional"]:
        table = threshold_table(fits_for(fits, reported, links), weights[reported], queries, config["quantiles"], kind)
        table.insert(0, "kind", kind)
        table.insert(0, "model", reported)
        blocks.append(table)
    comparison = queries[queries["description"] == f"{COMPARISON_FLUID} spray at baseline"]
    if len(comparison):
        pooled_weights = {link: 1.0 / len(links) for link in links}
        table = threshold_table(fits_for(fits, MODEL_POOLED, links), pooled_weights, comparison, config["quantiles"], "marginal")
        table.insert(0, "kind", "no random effects")
        table.insert(0, "model", MODEL_POOLED)
        blocks.append(table)
    combined = add_support_and_status(pd.concat(blocks, ignore_index = True), runs, config)

    with_surface = queries.dropna(subset = ["surface_temp_F"])
    if len(with_surface):
        probabilities = ignition_probability(fits_for(fits, reported, links), weights[reported], with_surface)
        probabilities["query_id"] = with_surface["query_id"].to_numpy()
        combined = combined.merge(probabilities, on = "query_id", how = "left")
        not_marginal = (combined["model"] != reported) | (combined["kind"] != "marginal")
        combined.loc[not_marginal, ["p_ign_med", "p_ign_ub95"]] = np.nan
    return combined


def velocity_grid_output(fits: dict, config: dict, truth: dict | None) -> tuple[pd.DataFrame, dict]:
    """
    velocity_effect_grid.csv for the GAMM and the mixed GLM under every link, plus the monotonicity check.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * config: loaded config
        * truth: synthetic truth or None

    OUTPUTS:
        * long DataFrame of effect percentiles on a velocity grid
        * dict (model, link) -> posterior probability that the effect is monotone
    """
    grid = np.linspace(0.0, VELOCITY_GRID_MAX_FTS, GRID_POINTS)
    tested_max = max(config["spline_knots_fts"])
    rows, monotone = [], {}
    for model_name in BAYESIAN_MODELS:
        for link in config["links"]:
            fit = fits[(model_name, link)]
            total, linear = velocity_effect_draws(fit, grid)
            total_pct = np.percentile(total, PERCENTILES, axis = 0)
            linear_pct = np.percentile(linear, PERCENTILES, axis = 0)
            monotone[(model_name, link)] = velocity_monotone_probability(fit, grid[grid <= tested_max])
            block = pd.DataFrame({"model": model_name, "link": link, "effect_scale": fit.effect_scale, "V_fts": grid,
                                  "total_lb05_F": total_pct[0], "total_med_F": total_pct[1], "total_ub95_F": total_pct[2],
                                  "linear_lb05_F": linear_pct[0], "linear_med_F": linear_pct[1], "linear_ub95_F": linear_pct[2],
                                  "tau_median": finite_median(fit.draws["tau"]),
                                  "prob_monotone_to_max_knot": monotone[(model_name, link)]})
            if truth is not None:
                block["truth_F"] = truth["parameters"]["velocity_coef_F"] * (np.log1p(grid) - np.log1p(BASELINE_VELOCITY_FTS))
            rows.append(block)
    return pd.concat(rows, ignore_index = True), monotone


def partial_effects_output(fits: dict, weights: dict, reported: str, config: dict, frame: pd.DataFrame,
                           runs: pd.DataFrame) -> pd.DataFrame:
    """
    partial_effects_grid.csv: marginal T50 and T01 for each fluid as one condition varies from baseline.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * weights: dict model -> dict link -> stacking weight
        * reported: reported model name
        * config: loaded config
        * frame: injection table
        * runs: run_conditions of the data

    OUTPUTS:
        * long DataFrame with varied, value, fluid, quantity, thresholds, support and status
    """
    grids = {"vel_fts": np.linspace(0.0, VELOCITY_GRID_MAX_FTS, GRID_POINTS),
             "air_press_psia": np.linspace(*PRESSURE_GRID_PSIA, GRID_POINTS),
             "air_temp_F": np.linspace(*AIR_TEMP_GRID_F, GRID_POINTS)}
    queries = partial_effect_queries(sorted(frame["fluid"].unique()), grids)
    table = threshold_table(fits_for(fits, reported, config["links"]), weights[reported], queries, PARTIAL_QUANTILES)
    table.insert(0, "model", reported)
    return add_support_and_status(table, runs, config)


def operating_curve_output(fits: dict, weights: dict, reported: str, config: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """
    Threshold curves against velocity at the operating point's fluid, mode, pressure and air temperature,
    for figure 8.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * weights: dict model -> dict link -> stacking weight
        * reported: reported model name
        * config: loaded config
        * runs: run_conditions of the data

    OUTPUTS:
        * long DataFrame of T50, T10 and T01 against velocity, with support and status
    """
    point = config["operating_point"]
    velocities = np.linspace(0.0, VELOCITY_GRID_MAX_FTS, GRID_POINTS)
    queries = pd.DataFrame([baseline_query(point["fluid"], mode = point["mode"], vel_fts = velocity,
                                           air_press_psia = point["P_psia"], air_temp_F = point["Ta_F"])
                            for velocity in velocities])
    table = threshold_table(fits_for(fits, reported, config["links"]), weights[reported], queries, OPERATING_QUANTILES)
    table.insert(0, "model", reported)
    return add_support_and_status(table, runs, config)


def posterior_summaries(fits: dict, folder: Path) -> None:
    """
    Writes summary_<model>_<link>.csv: ArviZ summaries for Bayesian fits, MLE table for the pooled GLM.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * folder: model output folder

    OUTPUTS:
        * none, writes files
    """
    import arviz

    for (model_name, link), fit in fits.items():
        path = folder / f"summary_{model_name}_{link}.csv"
        if fit.idata is not None:
            arviz.summary(fit.idata, ci_prob = 0.9, ci_kind = "hdi").to_csv(path)
        else:
            result = fit.estimator
            pd.DataFrame({"estimate": result.params, "se_naive": result.bse, "z": result.tvalues},
                         index = pooled_names(fit)).to_csv(path)


def pooled_names(fit) -> list:
    """
    Parameter names of a pooled GLM fit in design-matrix order.

    INPUTS:
        * fit: pooled GLM FitResult

    OUTPUTS:
        * list of names
    """
    design = fit.design
    return ([f"alpha[{fluid}]" for fluid in design.fluids] + [f"beta[{fluid}]" for fluid in design.fluids]
            + [f"gamma[{mode}]" for mode in design.modes[1:]] + [f"kappa[{article}]" for article in design.articles[1:]]
            + ["delta_v", "delta_ta", "delta_p"])


def model_comparison_output(fits: dict, loo_tables: dict, summary: pd.DataFrame | None, decision: dict | None,
                            monotone: dict, reported: str, config: dict) -> pd.DataFrame:
    """
    model_comparison.csv: CV metrics, LOO, stacking weights, sampler diagnostics and the decision verdict.

    INPUTS:
        * fits: dict (model, link) -> FitResult
        * loo_tables: dict model -> LOO table
        * summary: CV comparison summary or None
        * decision: decision rule output or None
        * monotone: dict (model, link) -> probability that the velocity effect is monotone
        * reported: reported model name
        * config: loaded config

    OUTPUTS:
        * DataFrame, one row per model and link
    """
    rows = []
    for (model_name, link), fit in fits.items():
        row = {"model": model_name, "link": link, "effect_scale": fit.effect_scale,
               "max_rhat": fit.diagnostics.get("max_rhat"),
               "max_rhat_variable": fit.diagnostics.get("max_rhat_variable", ""),
               "min_ess_bulk": fit.diagnostics.get("min_ess_bulk"), "divergences": fit.diagnostics.get("divergences"),
               "fit_seconds": fit.seconds, "sampler": json.dumps(fit.sampler),
               "tau_median": finite_median(fit.draws["tau"]),
               "prob_velocity_monotone": monotone.get((model_name, link), np.nan)}
        if model_name in loo_tables:
            loo = loo_tables[model_name].set_index("link").loc[link]
            row.update({"elpd_loo": loo["elpd_loo"], "elpd_loo_se": loo["elpd_loo_se"], "p_loo": loo["p_loo"],
                        "stacking_weight": loo["stacking_weight"], "loo_warning": loo["loo_warning"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    if summary is not None:
        table = summary.merge(table, on = ["model", "link"], how = "outer")
        table["cv_sampler"] = json.dumps(config["cv_sampler"])
    if decision is not None:
        for key, value in decision.items():
            table[f"decision_{key}"] = value
    table["reported_model"] = reported
    return table


def main() -> None:
    """
    Command line entry point for the whole pipeline.
    """
    parser = argparse.ArgumentParser(description = "Fit the MHSIT models and write every output.")
    parser.add_argument("--config", default = "config.yaml", help = "path to config.yaml")
    parser.add_argument("--reuse-cache", action = "store_true", help = "reuse cached fits and CV when inputs match")
    parser.add_argument("--skip-cv", action = "store_true", help = "skip cross-validation (cv_ columns left out)")
    parser.add_argument("--skip-figures", action = "store_true", help = "write tables only")
    parser.add_argument("--quick", action = "store_true", help = "smoke test: tiny sampler, 3 folds, no R-hat stop")
    arguments = parser.parse_args()

    logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt = "%H:%M:%S")
    for noisy in ["pymc", "pytensor", "arviz", "numba", "nutpie"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", category = FutureWarning)
    start = time.time()

    config = load_config(arguments.config)
    if arguments.quick:
        config = copy.deepcopy(config)
        config.update({"sampler": QUICK_SAMPLER, "cv_sampler": QUICK_CV_SAMPLER, "cv_folds": QUICK_CV_FOLDS, "max_rhat": None})
        LOGGER.warning("Quick mode: results are for smoke testing only")

    LOGGER.info("Bayesian models on the %s effect scale", model_effect_scale(config))
    csv_path = resolve_path(config, config["input_csv"])
    frame = load_injections(csv_path, config["exclude_flagged"])
    truth = load_truth(config, csv_path)
    model_folder = output_dir(config, "model")
    key = cache_key(config, csv_path)

    cached = read_cache(model_folder / CACHE_FOLDER / FIT_CACHE, key) if arguments.reuse_cache else None
    if cached is None:
        fits = fit_all_models(frame, config)
        weights, loo_tables = {}, {}
        for model_name in BAYESIAN_MODELS:
            weights[model_name], loo_tables[model_name] = loo_stacking(fits_for(fits, model_name, config["links"]))
        for fit in fits.values():
            slim_fit(fit)
        write_cache(model_folder / CACHE_FOLDER / FIT_CACHE, key, {"fits": fits, "weights": weights, "loo": loo_tables})
    else:
        fits, weights, loo_tables = cached["fits"], cached["weights"], cached["loo"]
    for model_name in BAYESIAN_MODELS:
        LOGGER.info("%s stacking weights: %s", model_name, {link: round(value, 3) for link, value in weights[model_name].items()})

    cross_validation, summary, decision, folds = None, None, None, None
    if not arguments.skip_cv:
        cross_validation = read_cache(model_folder / CACHE_FOLDER / CV_CACHE, key) if arguments.reuse_cache else None
        if cross_validation is None:
            cross_validation = cross_validate(frame, config)
            write_cache(model_folder / CACHE_FOLDER / CV_CACHE, key, cross_validation)
        pairs = model_link_pairs(config)
        folds = fold_metrics(cross_validation, pairs)
        summary = comparison_summary(folds, cross_validation.run_coverage)
        decision = decision_rule(summary, folds)
        LOGGER.info("Decision: %s", decision["verdict"])
        folds.to_csv(model_folder / "cv_fold_metrics.csv", index = False)
        day_metrics(cross_validation, pairs).to_csv(model_folder / "cv_day_metrics.csv", index = False)
        cross_validation.fold_diagnostics.to_csv(model_folder / "cv_fit_diagnostics.csv", index = False)

    reported = choose_reported_model(config, decision)
    LOGGER.info("Reported model: %s", reported)
    reported_fits = fits_for(fits, reported, config["links"])
    runs = run_conditions(frame)

    per_run = per_run_table(frame, reported_fits, weights[reported], config, cross_validation, reported, truth)
    per_day = per_day_table(frame, reported_fits, cross_validation, reported, truth)
    per_run.to_csv(output_dir(config, "per_run") / "per_run.csv", index = False)
    per_day.to_csv(output_dir(config, "per_day") / "per_day.csv", index = False)
    if cross_validation is not None:
        cross_validation.injection_predictions.to_csv(output_dir(config, "per_run") / "injection_predictions.csv", index = False)

    queries = query_outputs(fits, weights, reported, config, frame, runs)
    queries.to_csv(model_folder / "threshold_queries.csv", index = False)
    velocity_grid, monotone = velocity_grid_output(fits, config, truth)
    velocity_grid.to_csv(model_folder / "velocity_effect_grid.csv", index = False)
    partial = partial_effects_output(fits, weights, reported, config, frame, runs)
    partial.to_csv(model_folder / "partial_effects_grid.csv", index = False)
    operating = operating_curve_output(fits, weights, reported, config, runs)
    operating.to_csv(model_folder / "operating_point_curves.csv", index = False)
    comparison = model_comparison_output(fits, loo_tables, summary, decision, monotone, reported, config)
    comparison.to_csv(model_folder / "model_comparison.csv", index = False)
    posterior_summaries(fits, model_folder)
    save_resolved_config(config, model_folder / "config_resolved.yaml")

    recovery = None
    if truth is not None:
        recovery = parameter_recovery(fits[(reported, "logit")] if "logit" in config["links"] else reported_fits[config["links"][0]], truth)
        recovery.to_csv(model_folder / "parameter_recovery.csv", index = False)
        scale_rows = recovery[recovery["parameter"].str.startswith("s[")]
        LOGGER.info("Recovery: true s inside 90%% interval for %d of %d fluids, sigma_day inside: %s",
                    int(scale_rows["inside_90"].sum()), len(scale_rows),
                    bool(recovery.loc[recovery["parameter"] == "sigma_day", "inside_90"].iloc[0]))

    tail = queries[(queries["description"] == f"{COMPARISON_FLUID} spray at baseline") & (queries["q"] == TAIL_QUANTILE)]
    for row in tail.itertuples():
        LOGGER.info("%s %s T01 median %.0f F, lower bound %.0f F, status %s", row.model, row.kind, row.T_med_F,
                    row.T_lb95_F, row.status)

    if not arguments.skip_figures:
        from mhsit.figures import make_all_figures

        make_all_figures(frame, config, fits, weights, reported, per_run, cross_validation, summary, decision,
                         velocity_grid, partial, operating, queries, recovery)
    LOGGER.info("Finished in %.1f min", (time.time() - start) / 60.0)


if __name__ == "__main__":
    main()
