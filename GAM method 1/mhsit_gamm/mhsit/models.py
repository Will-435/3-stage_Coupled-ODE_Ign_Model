"""
The three model families compared in the brief, all exposing posterior (or sampling) draws in one format.

1. pooled_glm: binomial GLM (statsmodels), fixed effects only, velocity linear. Draws come from the
   asymptotic normal distribution of the MLE, so it shares the threshold code with the Bayesian models.
2. mixed_glm: PyMC GLMM with run and day random intercepts, velocity linear.
3. gamm: mixed_glm plus the natural spline columns for velocity, with shrinkage prior theta ~ N(0, tau).

Linear predictor, for injection i in run r on day d, with effect_scale logit (the agreed model):
    eta = alpha[fluid] + beta[fluid] * Ts + gamma[mode] + kappa[article] + delta_V * lnv
          + sum_k theta_k N_k(lnv) + delta_Ta * Ta + delta_P * P + u[run] + w[day]
Spray and high realism are the reference levels with gamma and kappa fixed at zero.

With effect_scale threshold (the latent-threshold form) the Bayesian models use instead
    eta = beta[fluid] * (Ts - T*(x) - u[run] - w[day])
    T*(x) = t_base[fluid] + gamma[mode] + kappa[article] + delta_V * lnv + sum_k theta_k N_k(lnv)
            + delta_Ta * Ta + delta_P * P
Every effect is then a threshold shift in Ts units (100 F) shared across fluids, so a positive value needs a
hotter duct, the opposite sign to the logit-scale coefficient of the same name. The band width s = 100 / beta
no longer scales the effects in F. The draw dictionary keeps the same keys for both scales, alpha is
-beta * t_base in both, and FitResult.effect_scale says how to read the rest. The pooled GLM is always logit.
"""

from dataclasses import dataclass, field
import importlib.util
import logging
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

from mhsit.io import DUCT_TEMP_SCALE_F, scale_air_temp, scale_duct_temp, scale_pressure, scale_velocity
from mhsit.splines import VelocitySpline


LOGGER = logging.getLogger(__name__)

MODEL_POOLED = "pooled_glm"
MODEL_MIXED = "mixed_glm"
MODEL_GAMM = "gamm"
MODEL_FOREST = "random_forest"
BAYESIAN_MODELS = (MODEL_MIXED, MODEL_GAMM)
MODEL_LABELS = {MODEL_POOLED: "Pooled GLM", MODEL_MIXED: "Mixed GLM", MODEL_GAMM: "Semi-linear GAMM",
                MODEL_FOREST: "Random forest"}

EFFECT_LOGIT = "logit"
EFFECT_THRESHOLD = "threshold"
EFFECT_SCALES = (EFFECT_LOGIT, EFFECT_THRESHOLD)

REFERENCE_MODE = "spray"
REFERENCE_ARTICLE = "high realism"
QUERY_COLUMNS = ["fluid", "mode", "article", "vel_fts", "air_temp_F", "air_press_psia"]

POOLED_DRAWS = 4000
SLIMMED_VARIABLES = ["z_run", "z_day", "theta_raw", "u_run", "w_day"]
FOREST_TREES = 500
FOREST_MIN_LEAF = 5

# Stable log of the normal CDF. Below the cutoff an asymptotic series replaces log(erfc), which underflows.
LOG_CDF_CUTOFF = -8.0
SQRT_TWO = np.sqrt(2.0)
HALF_LOG_TWO_PI = 0.5 * np.log(2.0 * np.pi)
SERIES_COEFFICIENTS = (-1.0, 3.0, -15.0)


@dataclass
class Design:
    """
    Index maps and the fitted spline shared by a model's training and prediction steps.

    Category levels come from the full data so cross-validation folds share them. Runs and days
    come from the training rows only, because held-out runs and days are predicted marginally.
    """
    fluids: list
    modes: list
    articles: list
    runs: list
    days: list
    spline: VelocitySpline

    def category_index(self, values: pd.Series, levels: list, name: str) -> np.ndarray:
        """
        Integer codes of values within levels, raising on an unknown level.

        INPUTS:
            * values: column of category labels
            * levels: known levels
            * name: column name for the error message

        OUTPUTS:
            * integer array
        """
        lookup = {level: position for position, level in enumerate(levels)}
        unknown = sorted(set(values) - set(lookup))
        if unknown:
            raise ValueError(f"Unknown {name} level(s) {unknown}. Known: {levels}")
        return np.array([lookup[value] for value in values], dtype = int)

    def fluid_index(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Fluid codes for each row.

        INPUTS:
            * frame: rows with a fluid column

        OUTPUTS:
            * integer array
        """
        return self.category_index(frame["fluid"], self.fluids, "fluid")

    def mode_index(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Mode codes for each row, 0 is spray.

        INPUTS:
            * frame: rows with a mode column

        OUTPUTS:
            * integer array
        """
        return self.category_index(frame["mode"], self.modes, "mode")

    def article_index(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Article codes for each row, 0 is high realism.

        INPUTS:
            * frame: rows with an article column

        OUTPUTS:
            * integer array
        """
        return self.category_index(frame["article"], self.articles, "article")

    def run_index(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Run codes for each training row.

        INPUTS:
            * frame: rows with a run_id column

        OUTPUTS:
            * integer array
        """
        return self.category_index(frame["run_id"], self.runs, "run_id")

    def day_index(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Day codes for each training row.

        INPUTS:
            * frame: rows with a date column

        OUTPUTS:
            * integer array
        """
        return self.category_index(frame["date"], self.days, "date")


@dataclass
class FitResult:
    """
    One fitted model and link. draws holds numpy arrays with the draw dimension first. effect_scale says
    whether the shared effects in draws are logit-scale coefficients or threshold shifts in Ts units.
    """
    model_name: str
    link: str
    design: Design
    draws: dict
    diagnostics: dict = field(default_factory = dict)
    sampler: dict = field(default_factory = dict)
    idata: object = None
    seconds: float = 0.0
    estimator: object = None
    effect_scale: str = EFFECT_LOGIT

    @property
    def label(self) -> str:
        """
        Short name such as gamm_logit.

        INPUTS:
            * none

        OUTPUTS:
            * string
        """
        return f"{self.model_name}_{self.link}"

    @property
    def n_draws(self) -> int:
        """
        Number of draws held.

        INPUTS:
            * none

        OUTPUTS:
            * integer
        """
        return len(self.draws["beta"])


def require_pymc():
    """
    Imports PyMC and PyTensor, stopping with a clear message when they are missing. There is no fallback.

    INPUTS:
        * none

    OUTPUTS:
        * the pymc and pytensor.tensor modules
    """
    try:
        import pymc
        import pytensor.tensor
    except ImportError as error:
        raise ImportError("PyMC 5.x is required for the mixed GLM and GAMM. "
                          "Install it with: pip install -r requirements.txt") from error
    return pymc, pytensor.tensor


def ordered_levels(values, reference: str | None = None) -> list:
    """
    Sorted unique levels with an optional reference level first.

    INPUTS:
        * values: iterable of labels
        * reference: level that must exist and go first

    OUTPUTS:
        * list of levels
    """
    levels = sorted(set(values))
    if reference is None:
        return levels
    if reference not in levels:
        raise ValueError(f"Reference level {reference} not present in data levels {levels}")
    return [reference] + [level for level in levels if level != reference]


def build_design(train: pd.DataFrame, knots_fts: list, full: pd.DataFrame | None = None) -> Design:
    """
    Builds index maps and fits the spline standardisation on the training rows.

    INPUTS:
        * train: training injections
        * knots_fts: velocity knots in ft/s
        * full: optional full data set supplying category levels, so folds share them

    OUTPUTS:
        * Design
    """
    source = train if full is None else full
    spline = VelocitySpline(list(knots_fts)).fit(scale_velocity(train["vel_fts"]))
    return Design(fluids = ordered_levels(source["fluid"]),
                  modes = ordered_levels(source["mode"], REFERENCE_MODE),
                  articles = ordered_levels(source["article"], REFERENCE_ARTICLE),
                  runs = sorted(train["run_id"].unique().tolist()),
                  days = sorted(train["date"].unique().tolist(), key = lambda label: pd.to_datetime(label, format = "%m/%d/%y")),
                  spline = spline)


def fixed_predictor(draws: dict, design: Design, frame: pd.DataFrame,
                    effect_scale: str = EFFECT_LOGIT) -> tuple[np.ndarray, np.ndarray]:
    """
    Fixed-effect part a(x) of the linear predictor and the duct-temperature slope for each row.

    a(x) is every term of eta except beta * Ts and the random effects, so eta = a + beta * Ts + e with e the
    random effects on the logit scale. Write c(x) for the condition terms gamma + kappa + delta_V * lnv + ...
    On the logit scale a = alpha + c. On the threshold scale c is a shift of the threshold, so
    a = alpha - beta * c = -beta * (t_base + c) = -beta * T*(x).

    INPUTS:
        * draws: draw dictionary of a FitResult
        * design: the fit's Design
        * frame: rows with fluid, mode, article, vel_fts, air_temp_F, air_press_psia
        * effect_scale: logit or threshold, from FitResult.effect_scale

    OUTPUTS:
        * a, array (n_draws, n_rows)
        * beta for each row, array (n_draws, n_rows)
    """
    if effect_scale not in EFFECT_SCALES:
        raise ValueError(f"effect_scale must be one of {EFFECT_SCALES}, got {effect_scale}")
    fluid_codes = design.fluid_index(frame)
    mode_codes = design.mode_index(frame)
    article_codes = design.article_index(frame)
    lnv = scale_velocity(frame["vel_fts"])
    air_temp = scale_air_temp(frame["air_temp_F"])
    pressure = scale_pressure(frame["air_press_psia"])

    condition_part = (draws["gamma"][:, mode_codes]
                      + draws["kappa"][:, article_codes]
                      + draws["delta_v"][:, None] * lnv[None, :]
                      + draws["delta_ta"][:, None] * air_temp[None, :]
                      + draws["delta_p"][:, None] * pressure[None, :])
    if draws["theta"].shape[1] > 0:
        spline_columns = design.spline.transform(lnv)
        condition_part = condition_part + draws["theta"] @ spline_columns.T
    beta_rows = draws["beta"][:, fluid_codes]
    if effect_scale == EFFECT_THRESHOLD:
        return draws["alpha"][:, fluid_codes] - beta_rows * condition_part, beta_rows
    return draws["alpha"][:, fluid_codes] + condition_part, beta_rows


def random_effects(fit: FitResult, frame: pd.DataFrame) -> np.ndarray:
    """
    Fitted run plus day effect of each row on the logit (link) scale, the e in eta = a + beta * Ts + e.
    On the threshold scale u and w are threshold shifts in Ts units, so e = -beta * (u + w).

    INPUTS:
        * fit: fitted model
        * frame: rows with fluid, run_id and date (training runs and days only)

    OUTPUTS:
        * array (n_draws, n_rows)
    """
    shared = fit.draws["u_run"][:, fit.design.run_index(frame)] + fit.draws["w_day"][:, fit.design.day_index(frame)]
    if fit.effect_scale == EFFECT_THRESHOLD:
        return -fit.draws["beta"][:, fit.design.fluid_index(frame)] * shared
    return shared


def linear_predictor(fit: FitResult, frame: pd.DataFrame, include_random: bool = False) -> np.ndarray:
    """
    Full linear predictor eta for each draw and row.

    INPUTS:
        * fit: fitted model
        * frame: rows with the query columns and duct_temp_F (and run_id, date when include_random)
        * include_random: add the fitted run and day effects (training runs and days only)

    OUTPUTS:
        * array (n_draws, n_rows)
    """
    fixed_part, beta_rows = fixed_predictor(fit.draws, fit.design, frame, fit.effect_scale)
    eta = fixed_part + beta_rows * scale_duct_temp(frame["duct_temp_F"])[None, :]
    if include_random:
        eta = eta + random_effects(fit, frame)
    return eta


def shared_effect_in_F(fit: FitResult, effect_draws: np.ndarray) -> np.ndarray:
    """
    Threshold shift in F of an effect shared across fluids, positive when it needs a hotter duct.

    On the logit scale the shift is -100 * effect / beta and so differs by fluid. It is given for a typical
    fluid, using each draw's mean of 1 / beta over fluids. On the threshold scale the effect is already a
    shift in Ts units, the same for every fluid, so the shift is 100 * effect. Take the absolute value to
    convert a standard deviation.

    INPUTS:
        * fit: fitted model
        * effect_draws: array (n_draws, ...) of the effect in the fit's own units

    OUTPUTS:
        * array of the same shape in F
    """
    effect_draws = np.asarray(effect_draws, dtype = float)
    if fit.effect_scale == EFFECT_THRESHOLD:
        return DUCT_TEMP_SCALE_F * effect_draws
    mean_inverse_beta = np.mean(1.0 / fit.draws["beta"], axis = 1)
    return -DUCT_TEMP_SCALE_F * effect_draws * mean_inverse_beta.reshape(-1, *([1] * (effect_draws.ndim - 1)))


def pooled_design_matrix(frame: pd.DataFrame, design: Design) -> tuple[np.ndarray, list]:
    """
    Design matrix of the pooled GLM: an intercept and duct slope per fluid, mode and article dummies,
    and linear lnv, Ta and P.

    INPUTS:
        * frame: injections
        * design: Design supplying category levels

    OUTPUTS:
        * matrix (n_rows, n_columns)
        * column names
    """
    fluid_codes = design.fluid_index(frame)
    mode_codes = design.mode_index(frame)
    article_codes = design.article_index(frame)
    scaled_temp = scale_duct_temp(frame["duct_temp_F"])
    columns, names = [], []
    for position, fluid in enumerate(design.fluids):
        columns.append((fluid_codes == position).astype(float))
        names.append(f"alpha[{fluid}]")
    for position, fluid in enumerate(design.fluids):
        columns.append((fluid_codes == position) * scaled_temp)
        names.append(f"beta[{fluid}]")
    for position, mode in enumerate(design.modes[1:], start = 1):
        columns.append((mode_codes == position).astype(float))
        names.append(f"gamma[{mode}]")
    for position, article in enumerate(design.articles[1:], start = 1):
        columns.append((article_codes == position).astype(float))
        names.append(f"kappa[{article}]")
    columns += [scale_velocity(frame["vel_fts"]), scale_air_temp(frame["air_temp_F"]), scale_pressure(frame["air_press_psia"])]
    names += ["delta_v", "delta_ta", "delta_p"]
    return np.column_stack(columns), names


def fit_pooled_glm(train: pd.DataFrame, design: Design, link: str, seed: int, n_draws: int = POOLED_DRAWS) -> FitResult:
    """
    Fits the pooled binomial GLM by maximum likelihood and draws from the asymptotic normal of the MLE.

    INPUTS:
        * train: training injections
        * design: Design (spline unused, velocity is linear)
        * link: logit or probit
        * seed: seed for the normal draws
        * n_draws: number of parameter draws

    OUTPUTS:
        * FitResult with sigma_run = sigma_day = 0
    """
    start = time.time()
    matrix, names = pooled_design_matrix(train, design)
    empty = [name for name, column in zip(names, matrix.T) if not np.any(column)]
    if empty:
        raise ValueError(f"Pooled GLM training data has no rows for {empty}. Use fewer CV folds.")
    link_function = sm.families.links.Logit() if link == "logit" else sm.families.links.Probit()
    family = sm.families.Binomial(link = link_function)
    result = sm.GLM(train["ignited"].to_numpy(), matrix, family = family).fit()

    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(result.params, result.cov_params(), size = n_draws)
    by_name = dict(zip(names, samples.T))
    n_modes, n_articles = len(design.modes), len(design.articles)
    draws = {
        "alpha": np.column_stack([by_name[f"alpha[{fluid}]"] for fluid in design.fluids]),
        "beta": np.column_stack([by_name[f"beta[{fluid}]"] for fluid in design.fluids]),
        "gamma": np.column_stack([np.zeros(n_draws)] + [by_name[f"gamma[{mode}]"] for mode in design.modes[1:]]).reshape(n_draws, n_modes),
        "kappa": np.column_stack([np.zeros(n_draws)] + [by_name[f"kappa[{article}]"] for article in design.articles[1:]]).reshape(n_draws, n_articles),
        "delta_v": by_name["delta_v"],
        "delta_ta": by_name["delta_ta"],
        "delta_p": by_name["delta_p"],
        "theta": np.zeros((n_draws, 0)),
        "tau": np.full(n_draws, np.nan),
        "sigma_run": np.zeros(n_draws),
        "sigma_day": np.zeros(n_draws),
        "u_run": np.zeros((n_draws, len(design.runs))),
        "w_day": np.zeros((n_draws, len(design.days))),
    }
    diagnostics = {"converged": bool(result.converged), "max_rhat": np.nan, "min_ess_bulk": np.nan,
                   "divergences": 0, "aic": float(result.aic),
                   "share_beta_nonpositive": float(np.mean(draws["beta"] <= 0))}
    return FitResult(MODEL_POOLED, link, design, draws, diagnostics, {"method": "MLE + normal draws", "draws": n_draws},
                     None, time.time() - start, result)


def log_normal_cdf(values):
    """
    Numerically stable log Phi(x) for PyTensor graphs.

    Above the cutoff it uses log(0.5 erfc(-x / sqrt 2)). Below, where erfc underflows, it uses
    log phi(x) - log(-x) + log(1 - 1/x^2 + 3/x^4 - 15/x^6). Each branch gets clipped inputs so the
    branch not taken never produces inf or nan gradients.

    INPUTS:
        * values: PyTensor tensor

    OUTPUTS:
        * PyTensor tensor of log Phi(values)
    """
    pymc, tensor = require_pymc()
    upper_input = tensor.maximum(values, LOG_CDF_CUTOFF)
    upper_branch = tensor.log(0.5 * tensor.erfc(-upper_input / SQRT_TWO))
    lower_input = tensor.minimum(values, LOG_CDF_CUTOFF)
    inverse_square = 1.0 / lower_input ** 2
    series = (1.0 + SERIES_COEFFICIENTS[0] * inverse_square + SERIES_COEFFICIENTS[1] * inverse_square ** 2
              + SERIES_COEFFICIENTS[2] * inverse_square ** 3)
    lower_branch = -0.5 * lower_input ** 2 - tensor.log(-lower_input) - HALF_LOG_TWO_PI + tensor.log(series)
    return tensor.switch(values > LOG_CDF_CUTOFF, upper_branch, lower_branch)


def probit_bernoulli_logp(value, eta):
    """
    Bernoulli log-likelihood with a probit link, log Phi(eta) for ignitions and log Phi(-eta) otherwise.

    INPUTS:
        * value: observed 0/1 tensor
        * eta: linear predictor tensor

    OUTPUTS:
        * elementwise log-likelihood tensor
    """
    pymc, tensor = require_pymc()
    signed_eta = tensor.switch(tensor.eq(value, 1), eta, -eta)
    return log_normal_cdf(signed_eta)


def build_pymc_model(train: pd.DataFrame, design: Design, link: str, include_spline: bool,
                     sign_constraints: bool, priors: dict, effect_scale: str = EFFECT_LOGIT):
    """
    Builds the PyMC mixed GLM (include_spline False) or semi-linear GAMM (include_spline True), on the logit
    scale or in the latent-threshold form (see the module docstring).

    Random effects and the spline coefficients are non-centred: u = sigma_run * z_run, w = sigma_day * z_day,
    theta = tau * theta_raw. This avoids the funnel when tau or a sigma shrinks towards zero.
    z_run and z_day are constrained to sum to zero. Without that, the fluid intercepts and the mean of the
    random effects trade off along a ridge the sampler crosses slowly, and R-hat stays above 1.01.
    Both scales sample the same variables under the same names, so only the units of priors differ.

    INPUTS:
        * train: training injections
        * design: Design
        * link: logit or probit
        * include_spline: add the non-linear velocity columns
        * sign_constraints: force ignition to fall with velocity and rise with air temperature and pressure
        * priors: prior scales from config, in logit units (priors) or Ts units (threshold_priors)
        * effect_scale: logit or threshold

    OUTPUTS:
        * pymc.Model
    """
    if effect_scale not in EFFECT_SCALES:
        raise ValueError(f"effect_scale must be one of {EFFECT_SCALES}, got {effect_scale}")
    threshold_form = effect_scale == EFFECT_THRESHOLD
    pymc, tensor = require_pymc()
    coords = {"fluid": design.fluids, "mode_effect": design.modes[1:], "article_effect": design.articles[1:],
              "run": [str(run) for run in design.runs], "day": design.days}
    if include_spline:
        coords["spline_basis"] = [f"N{position + 3}" for position in range(design.spline.n_columns)]

    fluid_codes = design.fluid_index(train)
    mode_codes = design.mode_index(train)
    article_codes = design.article_index(train)
    run_codes = design.run_index(train)
    day_codes = design.day_index(train)
    scaled_temp = scale_duct_temp(train["duct_temp_F"])
    lnv = scale_velocity(train["vel_fts"])
    air_temp = scale_air_temp(train["air_temp_F"])
    pressure = scale_pressure(train["air_press_psia"])
    outcomes = train["ignited"].to_numpy().astype(int)

    with pymc.Model(coords = coords) as model:
        log_beta = pymc.Normal("log_beta", priors["log_beta_mean"], priors["log_beta_sd"], dims = "fluid")
        beta = pymc.Deterministic("beta", tensor.exp(log_beta), dims = "fluid")
        # alpha is sampled through t_base, the Ts at which alpha + beta * Ts = 0. Ts is centred at 1000 F,
        # far from most fluids' thresholds, so alpha and beta are strongly correlated. t_base and beta are not.
        t_base = pymc.Normal("t_base", 0.0, priors["t_base_sd"], dims = "fluid")
        alpha = pymc.Deterministic("alpha", -beta * t_base, dims = "fluid")

        gamma_full = tensor.zeros(1)
        if len(design.modes) > 1:
            gamma = pymc.Normal("gamma", 0.0, priors["gamma_sd"], dims = "mode_effect")
            gamma_full = tensor.concatenate([tensor.zeros(1), gamma])
        kappa_full = tensor.zeros(1)
        if len(design.articles) > 1:
            kappa = pymc.Normal("kappa", 0.0, priors["kappa_sd"], dims = "article_effect")
            kappa_full = tensor.concatenate([tensor.zeros(1), kappa])

        if sign_constraints and threshold_form:
            # The same directions as threshold shifts: the threshold rises with velocity and falls with air
            # temperature and pressure.
            delta_v = pymc.HalfNormal("delta_v", priors["delta_v_sd"])
            delta_ta = pymc.Deterministic("delta_ta", -pymc.HalfNormal("delta_ta_magnitude", priors["delta_ta_sd"]))
            delta_p = pymc.Deterministic("delta_p", -pymc.HalfNormal("delta_p_magnitude", priors["delta_p_sd"]))
        elif sign_constraints:
            # Clodfelter's directions: ignition falls with velocity, rises with air temperature and pressure.
            delta_v = pymc.Deterministic("delta_v", -pymc.HalfNormal("delta_v_magnitude", priors["delta_v_sd"]))
            delta_ta = pymc.HalfNormal("delta_ta", priors["delta_ta_sd"])
            delta_p = pymc.HalfNormal("delta_p", priors["delta_p_sd"])
        else:
            delta_v = pymc.Normal("delta_v", 0.0, priors["delta_v_sd"])
            delta_ta = pymc.Normal("delta_ta", 0.0, priors["delta_ta_sd"])
            delta_p = pymc.Normal("delta_p", 0.0, priors["delta_p_sd"])

        sigma_run = pymc.HalfNormal("sigma_run", priors["sigma_run_sd"])
        sigma_day = pymc.HalfNormal("sigma_day", priors["sigma_day_sd"])
        z_run = pymc.ZeroSumNormal("z_run", 1.0, dims = "run")
        z_day = pymc.ZeroSumNormal("z_day", 1.0, dims = "day")
        u_run = pymc.Deterministic("u_run", sigma_run * z_run, dims = "run")
        w_day = pymc.Deterministic("w_day", sigma_day * z_day, dims = "day")

        # Adding 0.0 is exact, so the mixed GLM's predictor is unchanged.
        spline_term = 0.0
        if include_spline:
            tau = pymc.HalfNormal("tau", priors["tau_sd"])
            theta_raw = pymc.Normal("theta_raw", 0.0, 1.0, dims = "spline_basis")
            theta = pymc.Deterministic("theta", tau * theta_raw, dims = "spline_basis")
            spline_term = tensor.dot(design.spline.transform(lnv), theta)

        if threshold_form:
            # Threshold T*(x) plus the run and day shifts, all in Ts units.
            shift = (t_base[fluid_codes] + gamma_full[mode_codes] + kappa_full[article_codes] + delta_v * lnv
                     + delta_ta * air_temp + delta_p * pressure + u_run[run_codes] + w_day[day_codes] + spline_term)
            eta = beta[fluid_codes] * (scaled_temp - shift)
        else:
            eta = (alpha[fluid_codes] + beta[fluid_codes] * scaled_temp + gamma_full[mode_codes]
                   + kappa_full[article_codes] + delta_v * lnv + delta_ta * air_temp + delta_p * pressure
                   + u_run[run_codes] + w_day[day_codes]) + spline_term

        if link == "logit":
            pymc.Bernoulli("ignited", logit_p = eta, observed = outcomes)
        else:
            pymc.CustomDist("ignited", eta, logp = probit_bernoulli_logp, observed = outcomes)
    return model


def nutpie_available() -> bool:
    """
    True when the nutpie sampler is installed.

    INPUTS:
        * none

    OUTPUTS:
        * boolean
    """
    return importlib.util.find_spec("nutpie") is not None


def posterior_array(idata, name: str) -> np.ndarray:
    """
    Posterior variable with chains and draws flattened into the first axis.

    INPUTS:
        * idata: ArviZ InferenceData
        * name: variable name

    OUTPUTS:
        * numpy array (n_draws, ...)
    """
    variable = idata.posterior[name]
    stacked = variable.stack(sample = ("chain", "draw"))
    return np.moveaxis(stacked.to_numpy(), -1, 0)


def draws_from_idata(idata, design: Design, include_spline: bool) -> dict:
    """
    Converts PyMC output to the shared draw dictionary, adding the zero reference levels.

    INPUTS:
        * idata: ArviZ InferenceData
        * design: Design
        * include_spline: whether theta and tau exist

    OUTPUTS:
        * draw dictionary
    """
    n_draws = idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
    zeros = np.zeros((n_draws, 1))
    gamma = posterior_array(idata, "gamma") if len(design.modes) > 1 else np.zeros((n_draws, 0))
    kappa = posterior_array(idata, "kappa") if len(design.articles) > 1 else np.zeros((n_draws, 0))
    return {
        "alpha": posterior_array(idata, "alpha"),
        "beta": posterior_array(idata, "beta"),
        "gamma": np.hstack([zeros, gamma]),
        "kappa": np.hstack([zeros, kappa]),
        "delta_v": posterior_array(idata, "delta_v"),
        "delta_ta": posterior_array(idata, "delta_ta"),
        "delta_p": posterior_array(idata, "delta_p"),
        "theta": posterior_array(idata, "theta") if include_spline else np.zeros((n_draws, 0)),
        "tau": posterior_array(idata, "tau") if include_spline else np.full(n_draws, np.nan),
        "sigma_run": posterior_array(idata, "sigma_run"),
        "sigma_day": posterior_array(idata, "sigma_day"),
        "u_run": posterior_array(idata, "u_run"),
        "w_day": posterior_array(idata, "w_day"),
    }


def sampler_diagnostics(idata) -> dict:
    """
    Largest R-hat, smallest bulk ESS and number of divergences over every posterior variable.

    INPUTS:
        * idata: ArviZ InferenceData

    OUTPUTS:
        * dictionary of diagnostics and the variable with the worst R-hat
    """
    import arviz

    rhat = arviz.rhat(idata).ds
    ess = arviz.ess(idata, method = "bulk").ds
    worst_name, worst_rhat, smallest_ess = "", 0.0, np.inf
    for name in rhat.data_vars:
        values = np.asarray(rhat[name]).ravel()
        values = values[np.isfinite(values)]
        if values.size and values.max() > worst_rhat:
            worst_rhat, worst_name = float(values.max()), name
        ess_values = np.asarray(ess[name]).ravel()
        ess_values = ess_values[np.isfinite(ess_values)]
        if ess_values.size:
            smallest_ess = min(smallest_ess, float(ess_values.min()))
    divergences = int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else 0
    return {"max_rhat": worst_rhat, "max_rhat_variable": worst_name, "min_ess_bulk": smallest_ess,
            "divergences": divergences}


def fit_bayesian(train: pd.DataFrame, design: Design, model_name: str, link: str, sampler: dict,
                 seed: int, sign_constraints: bool, priors: dict, log_likelihood: bool = False,
                 max_rhat: float | None = None, effect_scale: str = EFFECT_LOGIT) -> FitResult:
    """
    Fits the mixed GLM or GAMM with NUTS (nutpie when installed) and checks convergence.

    INPUTS:
        * train: training injections
        * design: Design
        * model_name: mixed_glm or gamm
        * link: logit or probit
        * sampler: dict with chains, tune, draws and optional target_accept
        * seed: random seed
        * sign_constraints: passed to build_pymc_model
        * priors: prior scales in the units of effect_scale
        * log_likelihood: store pointwise log-likelihood for LOO
        * max_rhat: raise if the largest R-hat exceeds this, None skips the check
        * effect_scale: logit or threshold, passed to build_pymc_model

    OUTPUTS:
        * FitResult with draws, diagnostics and the InferenceData
    """
    pymc, tensor = require_pymc()
    include_spline = model_name == MODEL_GAMM
    model = build_pymc_model(train, design, link, include_spline, sign_constraints, priors, effect_scale)
    use_nutpie = nutpie_available()
    settings = {"chains": int(sampler["chains"]), "tune": int(sampler["tune"]), "draws": int(sampler["draws"]),
                "target_accept": float(sampler.get("target_accept", 0.9)),
                "nuts_sampler": "nutpie" if use_nutpie else "pymc"}
    start = time.time()
    with model:
        idata = pymc.sample(draws = settings["draws"], tune = settings["tune"], chains = settings["chains"],
                            target_accept = settings["target_accept"], random_seed = seed,
                            nuts_sampler = settings["nuts_sampler"], progressbar = False,
                            compute_convergence_checks = False)
        if log_likelihood:
            pymc.compute_log_likelihood(idata, progressbar = False)
    seconds = time.time() - start

    diagnostics = sampler_diagnostics(idata)
    LOGGER.info("%s %s (%s scale): %.0f s, max R-hat %.4f (%s), min bulk ESS %.0f, %d divergences",
                model_name, link, effect_scale, seconds, diagnostics["max_rhat"], diagnostics["max_rhat_variable"],
                diagnostics["min_ess_bulk"], diagnostics["divergences"])
    if max_rhat is not None and diagnostics["max_rhat"] > max_rhat:
        raise RuntimeError(f"{model_name} {link} did not converge: R-hat {diagnostics['max_rhat']:.4f} on "
                           f"{diagnostics['max_rhat_variable']} exceeds {max_rhat}. Increase tune/draws or check the model.")
    draws = draws_from_idata(idata, design, include_spline)
    return FitResult(model_name, link, design, draws, diagnostics, settings, idata, seconds, effect_scale = effect_scale)


def forest_features(frame: pd.DataFrame, design: Design) -> np.ndarray:
    """
    Feature matrix for the random forest benchmark: raw conditions plus one-hot categories.

    INPUTS:
        * frame: injections
        * design: Design supplying category levels

    OUTPUTS:
        * matrix (n_rows, n_features)
    """
    columns = [frame["duct_temp_F"].to_numpy(), frame["vel_fts"].to_numpy(),
               frame["air_temp_F"].to_numpy(), frame["air_press_psia"].to_numpy()]
    for codes, levels in [(design.fluid_index(frame), design.fluids), (design.mode_index(frame), design.modes),
                          (design.article_index(frame), design.articles)]:
        columns += [(codes == position).astype(float) for position in range(len(levels))]
    return np.column_stack(columns)


def fit_random_forest(train: pd.DataFrame, design: Design, seed: int):
    """
    Fits the random forest classifier used only as a held-out benchmark.

    INPUTS:
        * train: training injections
        * design: Design
        * seed: random seed

    OUTPUTS:
        * fitted RandomForestClassifier
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as error:
        raise ImportError("random_forest is true in config but scikit-learn is not installed") from error
    forest = RandomForestClassifier(n_estimators = FOREST_TREES, min_samples_leaf = FOREST_MIN_LEAF,
                                    random_state = seed, n_jobs = -1)
    return forest.fit(forest_features(train, design), train["ignited"].to_numpy())


def slim_fit(fit: FitResult) -> FitResult:
    """
    Drops the bulky parts of the InferenceData once LOO and diagnostics are done, so the cache stays small.
    Removes the pointwise log-likelihood, warm-up draws and per-run and per-day variables. The draw dictionary
    still holds u_run and w_day for the per-run and per-day tables.

    INPUTS:
        * fit: FitResult, changed in place

    OUTPUTS:
        * the same FitResult
    """
    if fit.idata is None:
        return fit
    for group in ["log_likelihood", "warmup_posterior", "warmup_sample_stats"]:
        if group in fit.idata.groups():
            delattr(fit.idata, group)
    fit.idata.posterior = fit.idata.posterior.drop_vars(SLIMMED_VARIABLES, errors = "ignore")
    return fit
