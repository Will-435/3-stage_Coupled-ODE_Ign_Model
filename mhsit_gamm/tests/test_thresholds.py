"""
Threshold inversion: plugging T_q back into the model gives probability q, for both links,
conditional and marginal, on the logit and the latent-threshold effect scales. Uses hand-made draws so no
sampling is needed. The last test checks the PyMC likelihood against the numpy predictor on both scales.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_expit, log_ndtr, ndtri

from mhsit.io import scale_air_temp, scale_duct_temp, scale_pressure, scale_velocity, unscale_duct_temp
from mhsit.models import (EFFECT_LOGIT, EFFECT_THRESHOLD, FitResult, build_design, build_pymc_model,
                          draws_from_idata, fixed_predictor, linear_predictor, random_effects, shared_effect_in_F)
from mhsit.summaries import effect_in_F
from mhsit.thresholds import (link_cdf, link_ppf, marginal_probability, marginal_root, quantile_label,
                              random_effect_sd, threshold_draws, total_sigma, weighted_percentiles)


N_DRAWS = 60
TOLERANCE = 1e-6
QUANTILES = [0.5, 0.1, 0.01, 0.001]
KNOTS_FTS = [0, 1, 4, 11]
SEED = 11
TEMPERATURE_SCALE_F = 100.0
PRIOR_DRAWS = 20
TRAINING_ROWS = 60
LIKELIHOOD_TOLERANCE = 1e-5


def toy_design_and_queries():
    """
    Small training table for the design, and query rows covering every fluid, mode and article.

    INPUTS:
        * none

    OUTPUTS:
        * Design, query DataFrame
    """
    rng = np.random.default_rng(SEED)
    rows = 40
    train = pd.DataFrame({
        "run_id": np.repeat(np.arange(8), 5),
        "date": np.repeat(["8/26/87", "8/27/87", "8/28/87", "8/31/87"], 10),
        "fluid": rng.choice(["5606", "JP-8"], rows),
        "mode": rng.choice(["spray", "stream"], rows),
        "article": rng.choice(["high realism", "simple duct"], rows),
        "vel_fts": rng.choice([0.0, 1.0, 2.0, 4.0, 8.0, 11.0], rows),
    })
    design = build_design(train, KNOTS_FTS)
    queries = pd.DataFrame({
        "fluid": ["5606", "JP-8", "JP-8", "5606"],
        "mode": ["spray", "stream", "spray", "stream"],
        "article": ["high realism", "high realism", "simple duct", "simple duct"],
        "vel_fts": [1.0, 3.0, 11.0, 20.0],
        "air_temp_F": [120.0, 300.0, 600.0, 125.0],
        "air_press_psia": [14.4, 5.0, 20.0, 14.4],
    })
    return design, queries


def toy_fit(link: str) -> FitResult:
    """
    FitResult with random but plausible draws for the toy design.

    INPUTS:
        * link: logit or probit

    OUTPUTS:
        * FitResult
    """
    design, queries = toy_design_and_queries()
    rng = np.random.default_rng(SEED)
    n_fluids, n_modes, n_articles = len(design.fluids), len(design.modes), len(design.articles)
    draws = {
        "alpha": rng.normal(-2.0, 1.0, (N_DRAWS, n_fluids)),
        "beta": np.exp(rng.normal(np.log(4.5), 0.2, (N_DRAWS, n_fluids))),
        "gamma": np.hstack([np.zeros((N_DRAWS, 1)), rng.normal(1.0, 0.3, (N_DRAWS, n_modes - 1))]),
        "kappa": np.hstack([np.zeros((N_DRAWS, 1)), rng.normal(-2.0, 0.3, (N_DRAWS, n_articles - 1))]),
        "delta_v": rng.normal(-5.0, 0.5, N_DRAWS),
        "delta_ta": rng.normal(3.5, 0.5, N_DRAWS),
        "delta_p": rng.normal(0.5, 0.1, N_DRAWS),
        "theta": rng.normal(0.0, 0.3, (N_DRAWS, design.spline.n_columns)),
        "tau": np.abs(rng.normal(0.3, 0.1, N_DRAWS)),
        "sigma_run": np.abs(rng.normal(0.9, 0.2, N_DRAWS)),
        "sigma_day": np.abs(rng.normal(1.3, 0.2, N_DRAWS)),
        "u_run": np.zeros((N_DRAWS, len(design.runs))),
        "w_day": np.zeros((N_DRAWS, len(design.days))),
    }
    return FitResult("gamm", link, design, draws)


def toy_threshold_fit(link: str, shared_beta: bool = False) -> FitResult:
    """
    FitResult on the threshold scale: every effect a threshold shift in Ts units, about the synthetic truth.

    INPUTS:
        * link: logit or probit
        * shared_beta: give every fluid the same beta in each draw

    OUTPUTS:
        * FitResult with effect_scale threshold and non-zero run and day effects
    """
    design, queries = toy_design_and_queries()
    rng = np.random.default_rng(SEED)
    n_fluids, n_modes, n_articles = len(design.fluids), len(design.modes), len(design.articles)
    beta = np.exp(rng.normal(np.log(4.5), 0.2, (N_DRAWS, n_fluids)))
    if shared_beta:
        beta = np.repeat(beta[:, :1], n_fluids, axis = 1)
    t_base = rng.normal(0.5, 0.5, (N_DRAWS, n_fluids))
    draws = {
        "alpha": -beta * t_base,
        "beta": beta,
        "gamma": np.hstack([np.zeros((N_DRAWS, 1)), rng.normal(-0.6, 0.1, (N_DRAWS, n_modes - 1))]),
        "kappa": np.hstack([np.zeros((N_DRAWS, 1)), rng.normal(0.8, 0.1, (N_DRAWS, n_articles - 1))]),
        "delta_v": rng.normal(1.2, 0.1, N_DRAWS),
        "delta_ta": rng.normal(-0.8, 0.1, N_DRAWS),
        "delta_p": rng.normal(-0.12, 0.02, N_DRAWS),
        "theta": rng.normal(0.0, 0.1, (N_DRAWS, design.spline.n_columns)),
        "tau": np.abs(rng.normal(0.1, 0.03, N_DRAWS)),
        "sigma_run": np.abs(rng.normal(0.2, 0.05, N_DRAWS)),
        "sigma_day": np.abs(rng.normal(0.3, 0.05, N_DRAWS)),
        "u_run": rng.normal(0.0, 0.2, (N_DRAWS, len(design.runs))),
        "w_day": rng.normal(0.0, 0.3, (N_DRAWS, len(design.days))),
    }
    return FitResult("gamm", link, design, draws, effect_scale = EFFECT_THRESHOLD)


def threshold_by_hand(fit: FitResult, queries: pd.DataFrame) -> np.ndarray:
    """
    T*(x) in Ts units for a threshold-scale fit, written out term by term without fixed_predictor.

    INPUTS:
        * fit: threshold-scale FitResult
        * queries: query rows

    OUTPUTS:
        * array (n_draws, n_rows)
    """
    draws, design = fit.draws, fit.design
    lnv = scale_velocity(queries["vel_fts"])
    t_base = -draws["alpha"] / draws["beta"]
    return (t_base[:, design.fluid_index(queries)] + draws["gamma"][:, design.mode_index(queries)]
            + draws["kappa"][:, design.article_index(queries)] + draws["delta_v"][:, None] * lnv[None, :]
            + draws["theta"] @ design.spline.transform(lnv).T
            + draws["delta_ta"][:, None] * scale_air_temp(queries["air_temp_F"])[None, :]
            + draws["delta_p"][:, None] * scale_pressure(queries["air_press_psia"])[None, :])


def queries_in_runs(fit: FitResult, queries: pd.DataFrame) -> pd.DataFrame:
    """
    The query rows placed in training runs and days, with a duct temperature, for random-effect checks.

    INPUTS:
        * fit: FitResult whose design supplies the runs and days
        * queries: query rows

    OUTPUTS:
        * copy of queries with run_id, date and duct_temp_F
    """
    placed = queries.copy()
    placed["run_id"] = fit.design.runs[:len(placed)]
    placed["date"] = fit.design.days[:len(placed)]
    placed["duct_temp_F"] = np.linspace(900.0, 1300.0, len(placed))
    return placed


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("probability", QUANTILES)
def test_conditional_inversion(link, probability):
    """F(a + beta * Ts(T_q)) equals q exactly when random effects are zero."""
    fit = toy_fit(link)
    design, queries = toy_design_and_queries()
    thresholds = threshold_draws(fit, queries, probability, kind = "conditional")
    fixed_part, beta_rows = fixed_predictor(fit.draws, fit.design, queries)
    recovered = link_cdf(fixed_part + beta_rows * scale_duct_temp(thresholds), link)
    assert np.max(np.abs(recovered - probability)) < TOLERANCE


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("probability", QUANTILES)
def test_marginal_inversion(link, probability):
    """E[F(a + beta * Ts(T_q) + e)] equals q when the run and day effects are integrated out."""
    fit = toy_fit(link)
    design, queries = toy_design_and_queries()
    thresholds = threshold_draws(fit, queries, probability, kind = "marginal")
    fixed_part, beta_rows = fixed_predictor(fit.draws, fit.design, queries)
    eta = fixed_part + beta_rows * scale_duct_temp(thresholds)
    recovered = marginal_probability(eta, total_sigma(fit), link)
    assert np.max(np.abs(recovered - probability)) < TOLERANCE


def test_marginal_probit_matches_closed_form():
    """
    For probit, E[Phi(z + e)] = Phi(z / sqrt(1 + sigma^2)), so the root is Phi_inv(q) sqrt(1 + sigma^2).
    Checked over the realistic range of total SD. 40-node quadrature drifts by about 1e-4 at sigma = 4.
    """
    sigmas = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    for probability in QUANTILES:
        roots = marginal_root(probability, sigmas, "probit")
        assert np.allclose(roots, ndtri(probability) * np.sqrt(1.0 + sigmas ** 2), atol = 1e-5)


def test_marginal_threshold_below_conditional_for_small_q():
    """Run and day spread widens the curve, so the marginal T01 sits below the conditional one."""
    fit = toy_fit("logit")
    design, queries = toy_design_and_queries()
    marginal = threshold_draws(fit, queries, 0.01, kind = "marginal")
    conditional = threshold_draws(fit, queries, 0.01, kind = "conditional")
    assert np.all(marginal < conditional)


def test_quantile_labels():
    """Labels used in column names."""
    assert [quantile_label(probability) for probability in QUANTILES] == ["T50", "T10", "T01", "T001"]


def test_weighted_percentiles_respect_link_weights():
    """With all weight on one link the pooled percentiles equal that link's own."""
    rng = np.random.default_rng(SEED)
    first, second = rng.normal(0, 1, (4000, 3)), rng.normal(10, 1, (4000, 3))
    pooled = weighted_percentiles([first, second], [1.0, 0.0], [5, 50, 95])
    assert np.allclose(pooled, np.percentile(first, [5, 50, 95], axis = 0), atol = 0.02)


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("probability", QUANTILES)
def test_threshold_scale_conditional_inversion(link, probability):
    """
    Threshold scale: F(a + beta * Ts(T_q)) equals q, and T_q = 1000 + 100 * (T*(x) + F_inv(q) / beta) with
    T*(x) written out by hand.
    """
    fit = toy_threshold_fit(link)
    design, queries = toy_design_and_queries()
    thresholds = threshold_draws(fit, queries, probability, kind = "conditional")
    fixed_part, beta_rows = fixed_predictor(fit.draws, fit.design, queries, EFFECT_THRESHOLD)
    recovered = link_cdf(fixed_part + beta_rows * scale_duct_temp(thresholds), link)
    assert np.max(np.abs(recovered - probability)) < TOLERANCE
    expected = unscale_duct_temp(threshold_by_hand(fit, queries) + link_ppf(probability, link) / beta_rows)
    assert np.allclose(thresholds, expected, atol = TOLERANCE)


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("probability", QUANTILES)
def test_threshold_scale_marginal_inversion(link, probability):
    """
    Threshold scale: E[F(beta * (Ts(T_q) - T*(x) - r))] equals q with r ~ N(0, sigma_run^2 + sigma_day^2) in Ts
    units, so the logit-scale SD beta * sqrt(sigma_run^2 + sigma_day^2) differs by fluid.
    """
    fit = toy_threshold_fit(link)
    design, queries = toy_design_and_queries()
    thresholds = threshold_draws(fit, queries, probability, kind = "marginal")
    beta_rows = fit.draws["beta"][:, design.fluid_index(queries)]
    eta = beta_rows * (scale_duct_temp(thresholds) - threshold_by_hand(fit, queries))
    sigma_rows = beta_rows * total_sigma(fit)[:, None]
    assert np.allclose(random_effect_sd(fit, queries), sigma_rows)
    recovered = marginal_probability(eta, sigma_rows, link)
    assert np.max(np.abs(recovered - probability)) < TOLERANCE


def test_threshold_scale_marginal_probit_closed_form():
    """
    Probit on the threshold scale: E[Phi(beta * (Ts - T* - r))] = q gives
    Ts = T* + Phi_inv(q) * sqrt(1 / beta^2 + sigma_run^2 + sigma_day^2), so the marginal band in Ts units is
    the fluid's own band and the run and day spread added in quadrature.
    """
    fit = toy_threshold_fit("probit")
    design, queries = toy_design_and_queries()
    beta_rows = fit.draws["beta"][:, design.fluid_index(queries)]
    for probability in QUANTILES:
        thresholds = threshold_draws(fit, queries, probability, kind = "marginal")
        spread = np.sqrt(1.0 / beta_rows ** 2 + total_sigma(fit)[:, None] ** 2)
        expected = unscale_duct_temp(threshold_by_hand(fit, queries) + ndtri(probability) * spread)
        assert np.allclose(thresholds, expected, atol = 1e-3)


@pytest.mark.parametrize("link", ["logit", "probit"])
@pytest.mark.parametrize("kind", ["conditional", "marginal"])
def test_threshold_scale_matches_logit_scale_when_beta_is_shared(link, kind):
    """
    With one beta per draw shared by every fluid, the threshold form is a reparameterisation of the logit form:
    each logit coefficient is -beta times the threshold shift and each logit SD is beta times the Ts SD.
    The two give the same thresholds.
    """
    threshold_fit = toy_threshold_fit(link, shared_beta = True)
    design, queries = toy_design_and_queries()
    beta = threshold_fit.draws["beta"][:, 0]
    logit_draws = dict(threshold_fit.draws)
    for name in ["gamma", "kappa", "theta", "u_run", "w_day"]:
        logit_draws[name] = -beta[:, None] * threshold_fit.draws[name]
    for name in ["delta_v", "delta_ta", "delta_p"]:
        logit_draws[name] = -beta * threshold_fit.draws[name]
    for name in ["sigma_run", "sigma_day"]:
        logit_draws[name] = beta * threshold_fit.draws[name]
    logit_fit = FitResult("gamm", link, design, logit_draws)
    for probability in QUANTILES:
        expected = threshold_draws(logit_fit, queries, probability, kind)
        assert np.allclose(threshold_draws(threshold_fit, queries, probability, kind), expected, atol = 1e-6)
    placed = queries_in_runs(threshold_fit, queries)
    assert np.allclose(linear_predictor(threshold_fit, placed, include_random = True),
                       linear_predictor(logit_fit, placed, include_random = True))


def test_threshold_scale_random_effects():
    """
    Threshold scale: eta = beta * (Ts - T* - u - w), and a run's own effects move its conditional T_q by
    exactly 100 * (u + w) F whatever the fluid.
    """
    fit = toy_threshold_fit("logit")
    design, queries = toy_design_and_queries()
    placed = queries_in_runs(fit, queries)
    shifts = fit.draws["u_run"][:, design.run_index(placed)] + fit.draws["w_day"][:, design.day_index(placed)]
    beta_rows = fit.draws["beta"][:, design.fluid_index(placed)]
    expected = beta_rows * (scale_duct_temp(placed["duct_temp_F"])[None, :] - threshold_by_hand(fit, placed) - shifts)
    assert np.allclose(linear_predictor(fit, placed, include_random = True), expected)
    own = threshold_draws(fit, placed, 0.1, "conditional", random_effects(fit, placed))
    plain = threshold_draws(fit, placed, 0.1, "conditional")
    assert np.allclose(own - plain, TEMPERATURE_SCALE_F * shifts)


def test_effect_conversions_to_F():
    """
    Logit-scale effects convert with -100 / beta, threshold-scale effects with 100 alone.
    """
    logit_fit, threshold_fit = toy_fit("logit"), toy_threshold_fit("logit")
    effect = np.linspace(-1.0, 1.0, N_DRAWS)
    mean_inverse_beta = np.mean(1.0 / logit_fit.draws["beta"], axis = 1)
    assert np.allclose(shared_effect_in_F(logit_fit, effect), -TEMPERATURE_SCALE_F * effect * mean_inverse_beta)
    assert np.allclose(shared_effect_in_F(threshold_fit, effect), TEMPERATURE_SCALE_F * effect)
    beta = logit_fit.draws["beta"]
    assert np.allclose(effect_in_F(beta, beta), -TEMPERATURE_SCALE_F)
    assert np.allclose(effect_in_F(beta, beta, EFFECT_THRESHOLD), TEMPERATURE_SCALE_F * beta)


def toy_training_rows() -> pd.DataFrame:
    """
    Small injection table with every column the PyMC models read.

    INPUTS:
        * none

    OUTPUTS:
        * DataFrame of TRAINING_ROWS injections in 12 runs on 4 days
    """
    rng = np.random.default_rng(SEED)
    return pd.DataFrame({
        "run_id": np.repeat(np.arange(12), TRAINING_ROWS // 12),
        "date": np.repeat(["8/26/87", "8/27/87", "8/28/87", "8/31/87"], TRAINING_ROWS // 4),
        "fluid": rng.choice(["5606", "JP-8", "JP-4"], TRAINING_ROWS),
        "mode": rng.choice(["spray", "stream", "drip"], TRAINING_ROWS),
        "article": rng.choice(["high realism", "simple duct"], TRAINING_ROWS),
        "vel_fts": rng.choice([0.0, 1.0, 2.0, 4.0, 8.0, 11.0], TRAINING_ROWS),
        "duct_temp_F": rng.uniform(800.0, 1400.0, TRAINING_ROWS),
        "air_temp_F": rng.uniform(60.0, 600.0, TRAINING_ROWS),
        "air_press_psia": rng.uniform(3.0, 24.0, TRAINING_ROWS),
        "ignited": rng.integers(0, 2, TRAINING_ROWS),
    })


@pytest.mark.parametrize("effect_scale", [EFFECT_LOGIT, EFFECT_THRESHOLD])
@pytest.mark.parametrize("link", ["logit", "probit"])
def test_pymc_likelihood_matches_numpy_predictor(effect_scale, link):
    """
    The PyMC GAMM's pointwise log-likelihood at prior draws equals the Bernoulli log-likelihood of the numpy
    predictor built from the same draws, so the sampled model and the threshold code agree on each scale.
    """
    import arviz
    import pymc

    train = toy_training_rows()
    design = build_design(train, KNOTS_FTS)
    priors = {"t_base_sd": 3.0, "log_beta_mean": np.log(4.0), "log_beta_sd": 0.7, "gamma_sd": 1.0, "kappa_sd": 1.0,
              "delta_v_sd": 1.0, "tau_sd": 0.5, "delta_ta_sd": 1.0, "delta_p_sd": 0.2, "sigma_run_sd": 0.5,
              "sigma_day_sd": 0.5}
    model = build_pymc_model(train, design, link, True, False, priors, effect_scale)
    # The probit likelihood is a CustomDist without a random method, so only the parameters are drawn.
    parameters = [variable.name for variable in model.free_RVs + model.deterministics]
    prior = pymc.sample_prior_predictive(draws = PRIOR_DRAWS, model = model, var_names = parameters, random_seed = SEED)
    idata = arviz.InferenceData(posterior = prior.prior)
    pointwise = pymc.compute_log_likelihood(idata, model = model, extend_inferencedata = False, progressbar = False)
    stacked = pointwise["ignited"].stack(sample = ("chain", "draw"))
    model_logp = np.moveaxis(stacked.to_numpy(), -1, 0)

    fit = FitResult("gamm", link, design, draws_from_idata(idata, design, True), effect_scale = effect_scale)
    eta = linear_predictor(fit, train, include_random = True)
    signed = np.where(train["ignited"].to_numpy()[None, :] == 1, eta, -eta)
    numpy_logp = log_expit(signed) if link == "logit" else log_ndtr(signed)
    assert np.allclose(model_logp, numpy_logp, rtol = LIKELIHOOD_TOLERANCE, atol = LIKELIHOOD_TOLERANCE)
