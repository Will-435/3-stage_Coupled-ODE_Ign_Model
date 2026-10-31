"""
Ignition thresholds T_q(x): the duct temperature at which the probability of ignition equals q.

Write a(x) for every term of the linear predictor except beta * Ts and the random effects.

Conditional on the random effects e (zero, or one run's own u + w):
    T_q = 1000 + 100 * (F_inv(q) - a(x) - e) / beta

Marginal over runs and days, the design version because an engine gets no "good day":
    solve E[F(a(x) + beta * Ts + e)] = q for Ts, with e ~ Normal(0, sigma_run^2 + sigma_day^2).
The expectation depends on a + beta * Ts only through z = a + beta * Ts. So for each posterior draw the
root z* of E[F(z + e)] = q is found once by Brent's method (expectation by 40-node Gauss-Hermite
quadrature), and every query then follows from Ts = (z* - a) / beta.

On the threshold scale (models.EFFECT_THRESHOLD) eta = beta * (Ts - T*(x) - u - w) with u and w in Ts units,
so a = -beta * T*(x) and e = -beta * (u + w) ~ Normal(0, beta^2 (sigma_run^2 + sigma_day^2)). The logit-scale
SD of e now depends on the fluid through beta, so the root z* is found once per draw and fluid.

Each threshold is reported as the posterior median, the one-sided 95% lower bound (5th percentile, the
safety number, as for the EPA BMDL) and the 95th percentile. Links are averaged by pooling draws with
LOO stacking weights.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit, ndtr, ndtri

from mhsit.io import fahrenheit_to_celsius, scale_duct_temp, scale_velocity, unscale_duct_temp
from mhsit.models import EFFECT_THRESHOLD, FitResult, fixed_predictor, shared_effect_in_F


GAUSS_HERMITE_NODES = 40
ROOT_TOLERANCE = 1e-13
BRACKET_BASE = 20.0
BRACKET_PER_SIGMA = 20.0
MAX_BRACKET_DOUBLINGS = 20
LOWER_PERCENTILE = 5.0
MEDIAN_PERCENTILE = 50.0
UPPER_PERCENTILE = 95.0
AVERAGE_LINK = "average"
PERCENT = 100.0
TWO_DIGIT_PERCENT = 10.0

# Baseline conditions for partial effects, matching the truth model's reference point.
BASELINE_MODE = "spray"
BASELINE_ARTICLE = "high realism"
BASELINE_VELOCITY_FTS = 1.0
BASELINE_PRESSURE_PSIA = 14.4
BASELINE_AIR_TEMP_F = 120.0


def link_cdf(values, link: str):
    """
    Inverse link F, the logistic CDF for logit and the standard normal CDF for probit.

    INPUTS:
        * values: linear predictor values
        * link: logit or probit

    OUTPUTS:
        * probabilities, same shape
    """
    if link == "logit":
        return expit(values)
    if link == "probit":
        return ndtr(values)
    raise ValueError(f"Unknown link {link}")


def link_ppf(probability, link: str):
    """
    Link function F_inv(q).

    INPUTS:
        * probability: q in (0, 1)
        * link: logit or probit

    OUTPUTS:
        * F_inv(q)
    """
    if link == "logit":
        return logit(probability)
    if link == "probit":
        return ndtri(probability)
    raise ValueError(f"Unknown link {link}")


def quantile_label(probability: float) -> str:
    """
    Column label for a quantile: 0.5 is T50, 0.1 is T10, 0.01 is T01 and 0.001 is T001.

    INPUTS:
        * probability: q

    OUTPUTS:
        * label string
    """
    percent = probability * PERCENT
    text = f"{percent:g}"
    if percent >= TWO_DIGIT_PERCENT:
        return f"T{text}"
    return "T0" + text.replace(".", "")


def gauss_hermite_rule() -> tuple[np.ndarray, np.ndarray]:
    """
    Nodes and weights such that E[g(e)] for e ~ N(0, 1) is sum(weights * g(nodes)).

    INPUTS:
        * none

    OUTPUTS:
        * nodes, weights (each of length GAUSS_HERMITE_NODES)
    """
    raw_nodes, raw_weights = np.polynomial.hermite.hermgauss(GAUSS_HERMITE_NODES)
    return np.sqrt(2.0) * raw_nodes, raw_weights / np.sqrt(np.pi)


def marginal_probability(eta, sigma_total, link: str) -> np.ndarray:
    """
    E[F(eta + e)] with e ~ Normal(0, sigma_total^2), by Gauss-Hermite quadrature.

    INPUTS:
        * eta: array (n_draws, n_rows) of the linear predictor without random effects
        * sigma_total: array (n_draws,) of sqrt(sigma_run^2 + sigma_day^2), or an array broadcasting
          against eta such as the (n_draws, n_rows) output of random_effect_sd
        * link: logit or probit

    OUTPUTS:
        * array (n_draws, n_rows) of marginal probabilities
    """
    nodes, weights = gauss_hermite_rule()
    eta = np.asarray(eta, dtype = float)
    sigma = np.asarray(sigma_total, dtype = float)
    if sigma.ndim < eta.ndim:
        sigma = sigma.reshape(-1, *([1] * (eta.ndim - 1)))
    shifted = eta[..., None] + sigma[..., None] * nodes
    return link_cdf(shifted, link) @ weights


def marginal_root(probability: float, sigma_total, link: str) -> np.ndarray:
    """
    For each draw, the z solving E[F(z + e)] = q with e ~ Normal(0, sigma^2). Brent's method on a bracket
    that is widened until it changes sign.

    INPUTS:
        * probability: q
        * sigma_total: array (n_draws,) of total random-effect SD
        * link: logit or probit

    OUTPUTS:
        * array (n_draws,) of z
    """
    nodes, weights = gauss_hermite_rule()
    sigmas = np.atleast_1d(np.asarray(sigma_total, dtype = float))
    centre = float(link_ppf(probability, link))
    roots = np.empty_like(sigmas)
    for position, sigma in enumerate(sigmas):
        if sigma == 0:
            roots[position] = centre
            continue

        def excess(z_value: float) -> float:
            """
            Marginal probability at z minus q.

            INPUTS:
                * z_value: candidate z

            OUTPUTS:
                * E[F(z + e)] - q
            """
            return float(link_cdf(z_value + sigma * nodes, link) @ weights) - probability

        half_width = BRACKET_BASE + BRACKET_PER_SIGMA * sigma
        for doubling in range(MAX_BRACKET_DOUBLINGS):
            lower, upper = centre - half_width, centre + half_width
            if excess(lower) < 0 < excess(upper):
                break
            half_width *= 2.0
        else:
            raise RuntimeError(f"Could not bracket the marginal root for q = {probability}, sigma = {sigma}")
        roots[position] = brentq(excess, lower, upper, xtol = ROOT_TOLERANCE, rtol = 4 * np.finfo(float).eps)
    return roots


def threshold_draws(fit: FitResult, frame: pd.DataFrame, probability: float, kind: str = "marginal",
                    run_effects: np.ndarray | None = None) -> np.ndarray:
    """
    Posterior draws of T_q in F for each row of frame.

    INPUTS:
        * fit: fitted model
        * frame: query rows with fluid, mode, article, vel_fts, air_temp_F, air_press_psia
        * probability: q
        * kind: "marginal" integrates over run and day effects, "conditional" sets them to zero or to run_effects
        * run_effects: optional array (n_draws, n_rows) of the logit-scale run and day effect added for the
          conditional kind, as returned by models.random_effects

    OUTPUTS:
        * array (n_draws, n_rows) of T_q in F, nan where a draw has beta <= 0
    """
    fixed_part, beta_rows = fixed_predictor(fit.draws, fit.design, frame, fit.effect_scale)
    if kind == "conditional":
        target = np.full(fit.n_draws, float(link_ppf(probability, fit.link)))[:, None]
        if run_effects is not None:
            fixed_part = fixed_part + run_effects
    elif kind == "marginal":
        target = marginal_target(fit, frame, probability)
    else:
        raise ValueError(f"kind must be marginal or conditional, got {kind}")
    with np.errstate(divide = "ignore", invalid = "ignore"):
        scaled = np.where(beta_rows > 0, (target - fixed_part) / beta_rows, np.nan)
    return unscale_duct_temp(scaled)


def total_sigma(fit: FitResult) -> np.ndarray:
    """
    sqrt(sigma_run^2 + sigma_day^2) for each draw, in the fit's own units (logit units, or Ts units on the
    threshold scale).

    INPUTS:
        * fit: fitted model

    OUTPUTS:
        * array (n_draws,)
    """
    return np.sqrt(fit.draws["sigma_run"] ** 2 + fit.draws["sigma_day"] ** 2)


def random_effect_sd(fit: FitResult, frame: pd.DataFrame) -> np.ndarray:
    """
    SD of the run plus day effect on the logit (link) scale for each draw and row. It is total_sigma on the
    logit scale and beta[fluid] * total_sigma on the threshold scale.

    INPUTS:
        * fit: fitted model
        * frame: rows with a fluid column

    OUTPUTS:
        * array (n_draws, 1) on the logit scale, (n_draws, n_rows) on the threshold scale
    """
    spread = total_sigma(fit)[:, None]
    if fit.effect_scale == EFFECT_THRESHOLD:
        return fit.draws["beta"][:, fit.design.fluid_index(frame)] * spread
    return spread


def marginal_target(fit: FitResult, frame: pd.DataFrame, probability: float) -> np.ndarray:
    """
    Root z* of E[F(z + e)] = q for each draw and row, e the logit-scale run plus day effect. On the logit scale
    it is the same for every row. On the threshold scale it is found once per draw and fluid in frame.

    INPUTS:
        * fit: fitted model
        * frame: query rows with a fluid column
        * probability: q

    OUTPUTS:
        * array (n_draws, 1) on the logit scale, (n_draws, n_rows) on the threshold scale
    """
    if fit.effect_scale != EFFECT_THRESHOLD:
        return marginal_root(probability, total_sigma(fit), fit.link)[:, None]
    present, row_positions = np.unique(fit.design.fluid_index(frame), return_inverse = True)
    sigmas = fit.draws["beta"][:, present] * total_sigma(fit)[:, None]
    roots = marginal_root(probability, sigmas.ravel(), fit.link).reshape(sigmas.shape)
    return roots[:, row_positions]


def weighted_percentiles(samples: list, weights: list, percentiles) -> np.ndarray:
    """
    Percentiles of pooled draws from several links, each link weighted as a whole.

    Draws of link l get weight w_l / (number of finite draws of l in that column), so each link
    contributes its stacking weight regardless of how many draws it has. Non-finite draws get zero weight.

    INPUTS:
        * samples: list of arrays (n_draws_l, n_rows)
        * weights: list of link weights, summing to one
        * percentiles: percentiles in [0, 100]

    OUTPUTS:
        * array (len(percentiles), n_rows)
    """
    stacked = np.vstack(samples)
    draw_weights = []
    for sample, weight in zip(samples, weights):
        finite = np.isfinite(sample)
        counts = np.maximum(finite.sum(axis = 0, keepdims = True), 1)
        draw_weights.append(np.where(finite, weight / counts, 0.0))
    draw_weights = np.vstack(draw_weights)
    targets = np.asarray(percentiles, dtype = float) / PERCENT
    result = np.full((len(targets), stacked.shape[1]), np.nan)
    for column in range(stacked.shape[1]):
        finite = np.isfinite(stacked[:, column]) & (draw_weights[:, column] > 0)
        if not finite.any():
            continue
        values = stacked[finite, column]
        column_weights = draw_weights[finite, column]
        order = np.argsort(values)
        values, column_weights = values[order], column_weights[order]
        cumulative = (np.cumsum(column_weights) - 0.5 * column_weights) / column_weights.sum()
        result[:, column] = np.interp(targets, cumulative, values)
    return result


def summarise_draws(draws_by_link: dict, link_weights: dict) -> dict:
    """
    Median, 5th and 95th percentiles per link and link-averaged.

    INPUTS:
        * draws_by_link: link -> array (n_draws, n_rows)
        * link_weights: link -> stacking weight

    OUTPUTS:
        * dict: (link or "average") -> dict with med, lb95 and ub95 arrays
    """
    percentiles = [MEDIAN_PERCENTILE, LOWER_PERCENTILE, UPPER_PERCENTILE]
    summary = {}
    for link, draws in draws_by_link.items():
        values = np.nanpercentile(draws, percentiles, axis = 0)
        summary[link] = {"med": values[0], "lb95": values[1], "ub95": values[2]}
    links = list(draws_by_link)
    total_weight = sum(link_weights.get(link, 0.0) for link in links)
    weights = [link_weights.get(link, 0.0) / total_weight for link in links]
    pooled = weighted_percentiles([draws_by_link[link] for link in links], weights, percentiles)
    summary[AVERAGE_LINK] = {"med": pooled[0], "lb95": pooled[1], "ub95": pooled[2]}
    return summary


def with_defaults(queries: pd.DataFrame) -> pd.DataFrame:
    """
    Adds the default article (high realism) when a query table has no article column.

    INPUTS:
        * queries: query table

    OUTPUTS:
        * copy with an article column
    """
    filled = queries.copy()
    if "article" not in filled.columns:
        filled["article"] = "high realism"
    filled["article"] = filled["article"].fillna("high realism")
    return filled


def threshold_table(fits_by_link: dict, link_weights: dict, queries: pd.DataFrame, quantiles: list,
                    kind: str = "marginal") -> pd.DataFrame:
    """
    Long table of T_q for every query and q: per-link and link-averaged median, lower and upper bounds.

    INPUTS:
        * fits_by_link: link -> FitResult of one model
        * link_weights: link -> stacking weight
        * queries: rows with fluid, mode, vel_fts, air_temp_F, air_press_psia and optionally article
        * quantiles: list of q
        * kind: marginal or conditional

    OUTPUTS:
        * DataFrame, one row per query and q, with columns T_med_F, T_lb95_F, T_ub95_F (averaged),
          their _C versions, per-link columns suffixed _<link>, and T_width_F = ub95 - lb95
    """
    filled = with_defaults(queries).reset_index(drop = True)
    blocks = []
    for probability in quantiles:
        draws_by_link = {link: threshold_draws(fit, filled, probability, kind) for link, fit in fits_by_link.items()}
        summary = summarise_draws(draws_by_link, link_weights)
        block = filled.copy()
        block.insert(0, "q", probability)
        block.insert(1, "quantity", quantile_label(probability))
        for link, values in summary.items():
            suffix = "" if link == AVERAGE_LINK else f"_{link}"
            block[f"T_med_F{suffix}"] = values["med"]
            block[f"T_lb95_F{suffix}"] = values["lb95"]
            block[f"T_ub95_F{suffix}"] = values["ub95"]
        block["T_width_F"] = block["T_ub95_F"] - block["T_lb95_F"]
        for name in ["T_med", "T_lb95", "T_ub95"]:
            block[f"{name}_C"] = fahrenheit_to_celsius(block[f"{name}_F"])
        blocks.append(block)
    return pd.concat(blocks, ignore_index = True)


def ignition_probability(fits_by_link: dict, link_weights: dict, queries: pd.DataFrame,
                         surface_temp_column: str = "surface_temp_F") -> pd.DataFrame:
    """
    Marginal probability of ignition at a stated surface temperature (the brief's operating point).

    INPUTS:
        * fits_by_link: link -> FitResult
        * link_weights: link -> stacking weight
        * queries: query rows including the surface temperature column
        * surface_temp_column: name of the surface temperature column in F

    OUTPUTS:
        * DataFrame with p_ign_med and p_ign_ub95 (link-averaged), one row per query
    """
    filled = with_defaults(queries).reset_index(drop = True)
    scaled_temp = scale_duct_temp(filled[surface_temp_column])[None, :]
    draws_by_link = {}
    for link, fit in fits_by_link.items():
        fixed_part, beta_rows = fixed_predictor(fit.draws, fit.design, filled, fit.effect_scale)
        draws_by_link[link] = marginal_probability(fixed_part + beta_rows * scaled_temp, random_effect_sd(fit, filled), link)
    summary = summarise_draws(draws_by_link, link_weights)[AVERAGE_LINK]
    return pd.DataFrame({"p_ign_med": summary["med"], "p_ign_ub95": summary["ub95"]})


def velocity_effect_draws(fit: FitResult, velocities_fts, reference_fts: float = BASELINE_VELOCITY_FTS) -> tuple[np.ndarray, np.ndarray]:
    """
    Total and linear-only velocity effect as a threshold shift in F relative to the reference velocity.

    The velocity term is f(lnv) = delta_V * lnv + sum_k theta_k N_k(lnv). On the logit scale its threshold
    shift for a fluid is -100 * (f(lnv) - f(lnv_ref)) / beta, and one curve is shown for a typical fluid,
    using each draw's mean of 1 / beta over fluids. On the threshold scale f is already the shift, in Ts units,
    and the same for every fluid.

    INPUTS:
        * fit: FitResult (mixed GLM or GAMM)
        * velocities_fts: grid of velocities in ft/s
        * reference_fts: velocity where the shift is zero

    OUTPUTS:
        * total shift, array (n_draws, n_grid) in F
        * linear-only shift, array (n_draws, n_grid) in F
    """
    grid_lnv = scale_velocity(np.asarray(velocities_fts, dtype = float))
    reference_lnv = scale_velocity(np.array([reference_fts]))
    linear = fit.draws["delta_v"][:, None] * (grid_lnv - reference_lnv)[None, :]
    total = linear.copy()
    if fit.draws["theta"].shape[1] > 0:
        basis_change = fit.design.spline.transform(grid_lnv) - fit.design.spline.transform(reference_lnv)
        total = total + fit.draws["theta"] @ basis_change.T
    return shared_effect_in_F(fit, total), shared_effect_in_F(fit, linear)


def velocity_monotone_probability(fit: FitResult, velocities_fts) -> float:
    """
    Posterior probability that the velocity effect never raises the ignition probability as velocity
    increases over the grid, which means the threshold never falls with velocity.

    INPUTS:
        * fit: FitResult
        * velocities_fts: increasing grid of velocities in ft/s

    OUTPUTS:
        * share of draws whose effect on eta is non-increasing everywhere on the grid
    """
    total_shift, linear_shift = velocity_effect_draws(fit, velocities_fts)
    return float(np.mean(np.all(np.diff(total_shift, axis = 1) >= 0.0, axis = 1)))


def baseline_query(fluid: str, **overrides) -> dict:
    """
    One query at the baseline conditions (spray, high realism, 1 ft/s, 14.4 psia, 120 F), with overrides.

    INPUTS:
        * fluid: fluid name
        * overrides: any of mode, article, vel_fts, air_press_psia, air_temp_F and other query fields

    OUTPUTS:
        * dict describing the query
    """
    query = {"fluid": fluid, "mode": BASELINE_MODE, "article": BASELINE_ARTICLE, "vel_fts": BASELINE_VELOCITY_FTS,
             "air_press_psia": BASELINE_PRESSURE_PSIA, "air_temp_F": BASELINE_AIR_TEMP_F}
    query.update(overrides)
    return query


def partial_effect_queries(fluids: list, grids: dict) -> pd.DataFrame:
    """
    Query rows that vary one condition at a time from the baseline, for every fluid.

    INPUTS:
        * fluids: fluids to include
        * grids: dict condition column -> array of values

    OUTPUTS:
        * DataFrame with a varied column naming the condition and a value column
    """
    rows = []
    for variable, values in grids.items():
        for fluid in fluids:
            for value in values:
                rows.append({"varied": variable, "value": float(value), **baseline_query(fluid, **{variable: float(value)})})
    return pd.DataFrame(rows)
