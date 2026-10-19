"""
Group K-fold cross-validation by test day, held-out metrics and the model decision rule.

Whole test days are held out, so every held-out run and day is new to the model. Held-out injections are
therefore predicted with the marginal probability, integrating over both random effects. Bayesian fits in
the folds use the reduced cv_sampler settings from config, recorded in the outputs.

For each fold the models are pooled GLM, mixed GLM and GAMM under both links, plus an equal-weight link
average for the two Bayesian models, plus an optional random forest benchmark.

Decision rule, fixed before looking at results: prefer the mixed GLM unless the GAMM's mean held-out log
loss (link-averaged) is lower by more than one standard error of the GAMM's fold losses.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import logging
import time

import numpy as np
import pandas as pd

from mhsit.config import model_effect_scale, model_priors
from mhsit.models import (BAYESIAN_MODELS, EFFECT_THRESHOLD, MODEL_FOREST, MODEL_GAMM, MODEL_MIXED, MODEL_POOLED,
                          build_design, fit_bayesian, fit_pooled_glm, fit_random_forest, fixed_predictor,
                          forest_features, linear_predictor, shared_effect_in_F)
from mhsit.support import run_conditions
from mhsit.thresholds import (AVERAGE_LINK, LOWER_PERCENTILE, marginal_probability, quantile_label,
                              random_effect_sd, threshold_draws, weighted_percentiles)


LOGGER = logging.getLogger(__name__)

PROBABILITY_FLOOR = 1e-12
PERCENT_SCALE = 100.0
DEFAULT_MAX_RHAT = 1.01
COVERAGE_QUANTILES = (0.1, 0.01)
NO_LINK = "none"
FOLD_SEED_STRIDE = 1000


@dataclass
class CrossValidation:
    """
    Everything the cross-validation produces, before it is summarised.
    """
    injection_predictions: pd.DataFrame
    run_coverage: pd.DataFrame
    fold_diagnostics: pd.DataFrame
    settings: dict = field(default_factory = dict)


def model_link_pairs(config: dict) -> list:
    """
    The (model, link) combinations evaluated in every fold.

    INPUTS:
        * config: loaded config

    OUTPUTS:
        * list of (model name, link) tuples
    """
    pairs = [(MODEL_POOLED, link) for link in config["links"]]
    for model_name in BAYESIAN_MODELS:
        pairs += [(model_name, link) for link in config["links"]]
        if len(config["links"]) > 1:
            pairs.append((model_name, AVERAGE_LINK))
    if config.get("random_forest", False):
        pairs.append((MODEL_FOREST, NO_LINK))
    return pairs


def prediction_column(model_name: str, link: str) -> str:
    """
    Column name of a held-out prediction, such as p_gamm_average.

    INPUTS:
        * model_name: model
        * link: link, average or none

    OUTPUTS:
        * column name
    """
    return f"p_{model_name}" if link == NO_LINK else f"p_{model_name}_{link}"


def assign_day_folds(frame: pd.DataFrame, n_folds: int, seed: int) -> dict:
    """
    Shuffles the test days and deals them into n_folds groups. n_folds equal to the number of days is
    leave-one-day-out.

    INPUTS:
        * frame: injection table
        * n_folds: number of folds
        * seed: random seed

    OUTPUTS:
        * dict date -> fold number (0 based)
    """
    days = sorted(frame["date"].unique())
    if n_folds > len(days):
        raise ValueError(f"cv_folds = {n_folds} exceeds the {len(days)} test days")
    shuffled = np.random.default_rng(seed).permutation(days)
    return {day: position % n_folds for position, day in enumerate(shuffled)}


def log_loss_per_row(outcomes, probabilities) -> np.ndarray:
    """
    Per-injection log loss with probabilities clipped away from 0 and 1.

    INPUTS:
        * outcomes: 0/1 array
        * probabilities: predicted ignition probabilities

    OUTPUTS:
        * array of -log p(observed)
    """
    clipped = np.clip(np.asarray(probabilities, dtype = float), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    outcome_array = np.asarray(outcomes, dtype = float)
    return -(outcome_array * np.log(clipped) + (1.0 - outcome_array) * np.log1p(-clipped))


def marginal_draws(fit, frame: pd.DataFrame) -> np.ndarray:
    """
    Marginal ignition probability for each draw and row, integrating over run and day effects.

    INPUTS:
        * fit: FitResult
        * frame: rows with conditions and duct_temp_F

    OUTPUTS:
        * array (n_draws, n_rows)
    """
    return marginal_probability(linear_predictor(fit, frame), random_effect_sd(fit, frame), fit.link)


def lowest_ignitions(frame: pd.DataFrame) -> pd.Series:
    """
    Lowest duct temperature that ignited in each run, nan for runs with no ignition.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * Series indexed by run_id
    """
    ignitions = frame.loc[frame["ignited"] == 1]
    return ignitions.groupby("run_id")["duct_temp_F"].min().reindex(frame["run_id"].unique())


def run_lower_bounds(fits_by_link: dict, runs: pd.DataFrame, quantiles) -> dict:
    """
    One-sided 95% lower bound of the marginal T_q at each run's mean conditions, per link and averaged
    with equal weights.

    INPUTS:
        * fits_by_link: link -> FitResult
        * runs: run table from run_conditions
        * quantiles: q values

    OUTPUTS:
        * dict link -> dict q -> array of lower bounds
    """
    bounds = {}
    links = list(fits_by_link)
    for probability in quantiles:
        draws = {link: threshold_draws(fit, runs, probability, "marginal") for link, fit in fits_by_link.items()}
        for link in links:
            bounds.setdefault(link, {})[probability] = np.nanpercentile(draws[link], LOWER_PERCENTILE, axis = 0)
        if len(links) > 1:
            equal = [1.0 / len(links)] * len(links)
            pooled = weighted_percentiles([draws[link] for link in links], equal, [LOWER_PERCENTILE])[0]
            bounds.setdefault(AVERAGE_LINK, {})[probability] = pooled
    return bounds


def run_fold(fold: int, frame: pd.DataFrame, fold_days: list, config: dict) -> dict:
    """
    Fits every model on the training days of one fold and predicts the held-out days.

    INPUTS:
        * fold: fold number
        * frame: full injection table
        * fold_days: dates held out in this fold
        * config: loaded config

    OUTPUTS:
        * dict with predictions, coverage and diagnostics DataFrames for this fold
    """
    start = time.time()
    test_mask = frame["date"].isin(fold_days)
    train, test = frame.loc[~test_mask], frame.loc[test_mask]
    design = build_design(train, config["spline_knots_fts"], full = frame)
    seed = int(config["seed"]) + FOLD_SEED_STRIDE * (fold + 1)

    predictions = test[["run_id", "seq_in_run", "date", "fluid", "mode", "ignited", "duct_temp_F"]].copy()
    predictions.insert(0, "cv_fold", fold)
    test_runs = run_conditions(test)
    lowest = lowest_ignitions(test).reindex(test_runs["run_id"]).to_numpy()
    coverage_blocks, diagnostics = [], []

    def record(model_name: str, fits_by_link: dict) -> None:
        """
        Stores held-out probabilities and run lower bounds for one model, all links and their average.

        INPUTS:
            * model_name: model
            * fits_by_link: link -> FitResult

        OUTPUTS:
            * none, appends to the enclosing fold tables
        """
        probability_by_link = {}
        for link, fit in fits_by_link.items():
            probability_by_link[link] = marginal_draws(fit, test).mean(axis = 0)
            predictions[prediction_column(model_name, link)] = probability_by_link[link]
            diagnostics.append({"cv_fold": fold, "model": model_name, "link": link,
                                "max_rhat": fit.diagnostics.get("max_rhat", np.nan),
                                "divergences": fit.diagnostics.get("divergences", 0),
                                "seconds": fit.seconds})
        if model_name in BAYESIAN_MODELS and len(fits_by_link) > 1:
            predictions[prediction_column(model_name, AVERAGE_LINK)] = np.mean(list(probability_by_link.values()), axis = 0)
        bounds = run_lower_bounds(fits_by_link, test_runs, COVERAGE_QUANTILES)
        if model_name == MODEL_POOLED:
            bounds.pop(AVERAGE_LINK, None)
        for link, by_quantile in bounds.items():
            block = pd.DataFrame({"cv_fold": fold, "model": model_name, "link": link,
                                  "run_id": test_runs["run_id"].to_numpy(), "lowest_ign_F": lowest})
            for probability, values in by_quantile.items():
                label = quantile_label(probability)
                block[f"{label}_lb95_F"] = values
                block[f"lowest_ign_above_{label}_lb"] = np.where(np.isnan(lowest), np.nan, lowest >= values)
            coverage_blocks.append(block)

    record(MODEL_POOLED, {link: fit_pooled_glm(train, design, link, seed) for link in config["links"]})
    for model_name in BAYESIAN_MODELS:
        fits = {}
        for link in config["links"]:
            fit = fit_bayesian(train, design, model_name, link, config["cv_sampler"], seed,
                               config["sign_constraints"], model_priors(config),
                               effect_scale = model_effect_scale(config))
            rhat_limit = config.get("max_rhat") or DEFAULT_MAX_RHAT
            if fit.diagnostics["max_rhat"] > rhat_limit:
                LOGGER.warning("Fold %d %s %s: R-hat %.3f above %.2f with the reduced CV sampler. Recorded.",
                               fold, model_name, link, fit.diagnostics["max_rhat"], rhat_limit)
            fits[link] = fit
        record(model_name, fits)

    if config.get("random_forest", False):
        forest = fit_random_forest(train, design, seed)
        predictions[prediction_column(MODEL_FOREST, NO_LINK)] = forest.predict_proba(forest_features(test, design))[:, 1]

    LOGGER.info("CV fold %d: %d training and %d held-out injections, %d held-out days, %.0f s",
                fold, len(train), len(test), len(fold_days), time.time() - start)
    return {"predictions": predictions, "coverage": pd.concat(coverage_blocks, ignore_index = True),
            "diagnostics": pd.DataFrame(diagnostics)}


def configure_worker_logging() -> None:
    """
    Gives worker processes the same log format as the main process.

    INPUTS:
        * none

    OUTPUTS:
        * none
    """
    logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt = "%H:%M:%S")
    for noisy in ["pymc", "pytensor", "arviz", "numba", "nutpie"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cross_validate(frame: pd.DataFrame, config: dict) -> CrossValidation:
    """
    Runs grouped K-fold cross-validation by day for every model and link.

    INPUTS:
        * frame: injection table
        * config: loaded config (cv_folds, cv_sampler, cv_workers, seed)

    OUTPUTS:
        * CrossValidation with injection predictions, run coverage and fold diagnostics
    """
    fold_of_day = assign_day_folds(frame, int(config["cv_folds"]), int(config["seed"]))
    n_folds = int(config["cv_folds"])
    days_by_fold = {fold: [day for day, assigned in fold_of_day.items() if assigned == fold] for fold in range(n_folds)}
    workers = max(1, int(config.get("cv_workers", 1)))
    LOGGER.info("Cross-validation: %d folds by day, %d worker(s), CV sampler %s", n_folds, workers, config["cv_sampler"])

    if workers == 1:
        results = [run_fold(fold, frame, days_by_fold[fold], config) for fold in range(n_folds)]
    else:
        with ProcessPoolExecutor(max_workers = workers, initializer = configure_worker_logging) as executor:
            futures = [executor.submit(run_fold, fold, frame, days_by_fold[fold], config) for fold in range(n_folds)]
            results = [future.result() for future in futures]

    predictions = pd.concat([result["predictions"] for result in results]).sort_values(["run_id", "seq_in_run"])
    coverage = pd.concat([result["coverage"] for result in results], ignore_index = True)
    diagnostics = pd.concat([result["diagnostics"] for result in results], ignore_index = True)
    settings = {"cv_folds": n_folds, "cv_sampler": dict(config["cv_sampler"]), "grouping": "test day",
                "link_average": "equal weights in CV folds", "effect_scale": model_effect_scale(config)}
    return CrossValidation(predictions.reset_index(drop = True), coverage, diagnostics, settings)


def fold_metrics(cross_validation: CrossValidation, pairs: list) -> pd.DataFrame:
    """
    Mean held-out log loss and Brier score per fold for every model and link.

    INPUTS:
        * cross_validation: CrossValidation
        * pairs: (model, link) combinations

    OUTPUTS:
        * long DataFrame with cv_fold, model, link, n_inj, logloss, brier
    """
    rows = []
    predictions = cross_validation.injection_predictions
    for fold, block in predictions.groupby("cv_fold"):
        for model_name, link in pairs:
            probabilities = block[prediction_column(model_name, link)]
            rows.append({"cv_fold": fold, "model": model_name, "link": link, "n_inj": len(block),
                         "logloss": log_loss_per_row(block["ignited"], probabilities).mean(),
                         "brier": np.mean((probabilities - block["ignited"]) ** 2)})
    return pd.DataFrame(rows)


def day_metrics(cross_validation: CrossValidation, pairs: list) -> pd.DataFrame:
    """
    Held-out metrics per test day for every model and link.

    INPUTS:
        * cross_validation: CrossValidation
        * pairs: (model, link) combinations

    OUTPUTS:
        * long DataFrame with date, cv_fold, model, link, n_inj, logloss, brier, obs_rate, mean_pred
    """
    rows = []
    predictions = cross_validation.injection_predictions
    for date, block in predictions.groupby("date"):
        for model_name, link in pairs:
            probabilities = block[prediction_column(model_name, link)]
            rows.append({"date": date, "cv_fold": int(block["cv_fold"].iloc[0]), "model": model_name, "link": link,
                         "n_inj": len(block), "logloss": log_loss_per_row(block["ignited"], probabilities).mean(),
                         "brier": np.mean((probabilities - block["ignited"]) ** 2),
                         "obs_rate": block["ignited"].mean(), "mean_pred": probabilities.mean()})
    return pd.DataFrame(rows)


def comparison_summary(folds: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """
    Cross-validation summary per model and link: mean fold log loss with its standard error, Brier score
    and the share of held-out runs whose lowest ignition sits at or above the T10 and T01 lower bounds.

    INPUTS:
        * folds: output of fold_metrics
        * coverage: run coverage table

    OUTPUTS:
        * DataFrame, one row per model and link
    """
    grouped = folds.groupby(["model", "link"], sort = False)
    summary = grouped.agg(cv_mean_logloss = ("logloss", "mean"), cv_sd_logloss = ("logloss", "std"),
                          cv_n_folds = ("logloss", "size"), cv_mean_brier = ("brier", "mean")).reset_index()
    summary["cv_se_logloss"] = summary["cv_sd_logloss"] / np.sqrt(summary["cv_n_folds"])
    covered = coverage.dropna(subset = ["lowest_ign_F"])
    shares = (covered.groupby(["model", "link"])[[f"lowest_ign_above_{quantile_label(probability)}_lb" for probability in COVERAGE_QUANTILES]]
              .mean().reset_index())
    shares.columns = ["model", "link"] + [f"cv_frac_runs_above_{quantile_label(probability)}_lb" for probability in COVERAGE_QUANTILES]
    return summary.merge(shares, on = ["model", "link"], how = "left").drop(columns = ["cv_sd_logloss"])


def decision_rule(summary: pd.DataFrame, folds: pd.DataFrame, link: str = AVERAGE_LINK) -> dict:
    """
    Prefers the mixed GLM unless the GAMM lowers mean held-out log loss by more than one standard error
    of the GAMM's fold losses. The paired difference and its standard error are reported as well.

    INPUTS:
        * summary: output of comparison_summary
        * folds: output of fold_metrics
        * link: link used for the decision, the link average by default

    OUTPUTS:
        * dict with preferred model, the numbers used and a one-line verdict
    """
    available = summary["link"].eq(link) & summary["model"].isin([MODEL_MIXED, MODEL_GAMM])
    if available.sum() < 2:
        link = summary.loc[summary["model"] == MODEL_GAMM, "link"].iloc[0]
    row = summary.set_index(["model", "link"])
    mixed_mean = row.loc[(MODEL_MIXED, link), "cv_mean_logloss"]
    gamm_mean = row.loc[(MODEL_GAMM, link), "cv_mean_logloss"]
    gamm_se = row.loc[(MODEL_GAMM, link), "cv_se_logloss"]
    by_fold = folds.pivot_table(index = "cv_fold", columns = ["model", "link"], values = "logloss")
    paired = by_fold[(MODEL_MIXED, link)] - by_fold[(MODEL_GAMM, link)]
    improvement = mixed_mean - gamm_mean
    preferred = MODEL_GAMM if improvement > gamm_se else MODEL_MIXED
    verdict = (f"{'GAMM' if preferred == MODEL_GAMM else 'Mixed GLM'} preferred: GAMM improves mean held-out log loss "
               f"by {improvement:.4f} against a one-SE threshold of {gamm_se:.4f} ({link} link)")
    return {"preferred_model": preferred, "decision_link": link, "mixed_mean_logloss": mixed_mean,
            "gamm_mean_logloss": gamm_mean, "gamm_se_logloss": gamm_se, "improvement": improvement,
            "paired_mean_difference": paired.mean(), "paired_se_difference": paired.std(ddof = 1) / np.sqrt(len(paired)),
            "verdict": verdict}


def loo_stacking(fits_by_link: dict) -> tuple[dict, pd.DataFrame]:
    """
    PSIS-LOO for each link of one model and stacking weights from arviz.compare.

    INPUTS:
        * fits_by_link: link -> FitResult with pointwise log-likelihood stored

    OUTPUTS:
        * dict link -> stacking weight
        * DataFrame with link, elpd_loo, se, p_loo, weight and the Pareto k warning flag
    """
    import arviz

    if len(fits_by_link) == 1:
        link = next(iter(fits_by_link))
        loo = arviz.loo(fits_by_link[link].idata)
        table = pd.DataFrame([{"link": link, "elpd_loo": loo.elpd_loo, "elpd_loo_se": loo.se,
                               "p_loo": loo.p_loo, "stacking_weight": 1.0, "loo_warning": bool(loo.warning)}])
        return {link: 1.0}, table
    compared = arviz.compare({link: fit.idata for link, fit in fits_by_link.items()}, ic = "loo", method = "stacking")
    table = pd.DataFrame({"link": compared.index, "elpd_loo": compared["elpd_loo"].to_numpy(),
                          "elpd_loo_se": compared["se"].to_numpy(), "p_loo": compared["p_loo"].to_numpy(),
                          "stacking_weight": compared["weight"].to_numpy(),
                          "loo_warning": compared["warning"].to_numpy().astype(bool)})
    return dict(zip(table["link"], table["stacking_weight"])), table


def recovery_row(name: str, unit: str, truth_value: float, samples: np.ndarray, note: str = "") -> dict:
    """
    One parameter-recovery row: truth, posterior median and 90% interval.

    INPUTS:
        * name: parameter name
        * unit: unit label
        * truth_value: true value
        * samples: posterior draws of the same quantity
        * note: optional explanation

    OUTPUTS:
        * dict
    """
    lower, median, upper = np.nanpercentile(samples, [LOWER_PERCENTILE, 50.0, 100.0 - LOWER_PERCENTILE])
    return {"parameter": name, "unit": unit, "truth": truth_value, "posterior_median": median,
            "lower_90": lower, "upper_90": upper, "inside_90": bool(lower <= truth_value <= upper), "note": note}


def parameter_recovery(fit, truth: dict) -> pd.DataFrame:
    """
    Truth against posterior for every quantity the synthetic truth defines, all on the F scale.

    On the logit scale the model's covariate and random effects are in logit units shared across fluids,
    while the truth defines them in F. Effects are converted with each draw's mean of 1 / beta over fluids,
    so they read as the shift for a typical fluid. On the threshold scale they are shifts in Ts units shared
    across fluids, as in the truth, and convert to F by 100 alone. The band width s per fluid is 100 / beta
    (logit link) on both scales. Thermocouple noise widens the observable band, so the expected fitted s is
    also given.

    INPUTS:
        * fit: logit-link FitResult of the reported model
        * truth: synthetic truth record

    OUTPUTS:
        * DataFrame, one row per parameter
    """
    from mhsit.thresholds import BASELINE_VELOCITY_FTS, baseline_query, velocity_effect_draws

    parameters = truth["parameters"]
    design = fit.design
    draws = fit.draws
    noise_variance = 3.0 * parameters["thermocouple_sd_F"] ** 2 / np.pi ** 2
    rows = []
    for position, fluid in enumerate(design.fluids):
        true_scale = parameters["scale_F"][fluid]
        rows.append(recovery_row(f"s[{fluid}]", "F", true_scale, PERCENT_SCALE / draws["beta"][:, position],
                                 f"expected about {np.sqrt(true_scale ** 2 + noise_variance):.1f} F after thermocouple noise"))
    # An SD has no direction, so its size in F is the absolute value of the converted shift.
    rows.append(recovery_row("sigma_run", "F", parameters["sigma_run_F"], np.abs(shared_effect_in_F(fit, draws["sigma_run"]))))
    rows.append(recovery_row("sigma_day", "F", parameters["sigma_day_F"], np.abs(shared_effect_in_F(fit, draws["sigma_day"]))))

    top_velocity = max(design.spline.knots_fts)
    total_shift, linear_shift = velocity_effect_draws(fit, [top_velocity], BASELINE_VELOCITY_FTS)
    true_velocity = parameters["velocity_coef_F"] * (np.log1p(top_velocity) - np.log1p(BASELINE_VELOCITY_FTS))
    rows.append(recovery_row(f"velocity_shift_{BASELINE_VELOCITY_FTS:g}_to_{top_velocity:g}_fts", "F",
                             true_velocity, total_shift[:, 0]))
    rows.append(recovery_row("air_temp_effect_per_100F", "F", parameters["air_temp_coef_F_per_F"] * PERCENT_SCALE,
                             shared_effect_in_F(fit, draws["delta_ta"])))
    rows.append(recovery_row("pressure_effect_per_psia", "F", parameters["pressure_coef_F_per_psia"],
                             shared_effect_in_F(fit, draws["delta_p"])))
    for position, mode in enumerate(design.modes[1:], start = 1):
        rows.append(recovery_row(f"mode_shift[{mode}]", "F", parameters["mode_shift_F"][mode],
                                 shared_effect_in_F(fit, draws["gamma"][:, position])))
    for position, article in enumerate(design.articles[1:], start = 1):
        rows.append(recovery_row(f"article_shift[{article}]", "F", parameters["article_shift_F"][article],
                                 shared_effect_in_F(fit, draws["kappa"][:, position])))
    queries = pd.DataFrame([baseline_query(fluid) for fluid in design.fluids])
    baseline = threshold_draws(fit, queries, 0.5, "conditional")
    for position, fluid in enumerate(design.fluids):
        rows.append(recovery_row(f"T50_baseline[{fluid}]", "F", parameters["base_F"][fluid], baseline[:, position],
                                 "spray, high realism, 1 ft/s, 14.4 psia, 120 F, random effects zero"))
    table = pd.DataFrame(rows)
    label = fit.label if fit.effect_scale != EFFECT_THRESHOLD else f"{fit.label}_{EFFECT_THRESHOLD}"
    table.insert(0, "model", label)
    return table
