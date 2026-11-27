"""
Parameter study for ODE3 (25 Nov 2026).

Question
--------
ODE3 fits only k_s, k_g, u0 and sigma. Its other constants were fixed: the heated path length L_g (22.5 in, from the
same report's Appendix D spray analysis), the fuel residence time t_res(U), the drop's wall-heating rate k_d, its
air-cooling rate k_ad, the drop diameter D_d and the duct diameter term (D / D_ref)^(-q). Which of these can the data
tune, what are their best values, and does tuning them improve held-out accuracy?

t_res(U) uses the GAMM brief's log1p form, t_res = t_res0 / (1 + a ln(1 + U / U_ref)), with U_ref = 1 ft/s.

Parts
-----
    A  One at a time, frozen.    Each constant moved alone with k_s, k_g, u0, sigma held at the base fit. In-sample.
    B  One at a time, profiled.  Each constant moved alone with k_s, k_g, u0, sigma refitted at every value.
                                 In-sample log-likelihood, and held-out Brier with each test series left out in turn.
    C  Two at a time.            Profiled grids for (t_res0, a), (k_d, t_res0) and (k_d, k_ad). Held-out Brier for
                                 (t_res0, a).
    D  All together.             Nested joint fits with every listed constant fitted alongside k_s, k_g, u0, sigma.
                                 Held-out Brier and log loss, AIC, BIC, Table 9 error, missed fires at 5%.
    E  Identifiability.          Hessian eigenvalues, and profile likelihoods at the all-free optimum.
    F  Diameter.                 Strasser et al. (1971) smooth cylinders of 1, 2 and 4 in: q and a scale on L_g,
                                 with held-out RMSE. The location-5 data have one duct, so they cannot see q.
    G  Transfer to JP-8.         JP-8 streams at location 5: base refit, all-free refit, and JP-4's tuned constants
                                 frozen.

Run from this folder with the project venv (about 30 min on 14 cores; --quick runs a 2 to 3 minute smoke test):
    ../../venv/bin/python parameter_study.py
Writes parameter_study/results.json, CSV tables and figures (made by plot_parameter_study.py).
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ode3_model as ode3  # noqa: E402

# The study was run before the droplet-and-air gas cooling became ODE3's default (27 Nov 2026), so every study
# script (they all import this module) keeps the air-only gas cooling it was run with.
ode3.DEFAULT_SCENARIO["gas_cooling"] = "air"

PROJECT = HERE.parent.parent            # repository root (this file is in final_model/ODE3)
JP8_CSV = PROJECT / "jp8_two_completed_tests" / "jp8_trials_clean.csv"
STRASSER_DIR = PROJECT / "mdFiles" / "smooth_duct_data"
OUT_DIR = HERE / "parameter_study"

INCH = 0.0254
F_TO_K = lambda f: (np.asarray(f, dtype = float) - 32.0) * 5.0 / 9.0 + ode3.ZERO_C_IN_K  # noqa: E731
U_TABLE9 = np.array(ode3.TABLE9_FT_S, dtype = float) * 0.3048
T_A_TABLE9 = float(F_TO_K(120.0))
P_TABLE9 = 14.4 * 6.894757
Z_5 = float(norm.ppf(0.95))                     # 5% point is MHSIT - 1.645 sigma
BASE_NAMES = list(ode3.NAMES)                   # log_k_s, log_k_g, log_u0, log_sigma


def default_k_d() -> float:
    """
    k_d from the film coefficient for the default JP-4 drop, 3 h_d / (2 rho_l c_l D_d), in 1/s.
    """
    k_d, _ = ode3.drop_rates(np.array([T_A_TABLE9]), np.array([1.0]), np.array([P_TABLE9]), ode3.kinetics("JP-4"),
                             ode3.scenario_with_defaults(None))
    return float(k_d[0])


# Each tunable constant: scenario key, whether it is optimised on a log scale, bounds and default (natural units).
EXTRAS = {
    "L_g": {"key": "gas_path_m", "log": True, "bounds": (0.05, 5.0), "default": ode3.L_G_M, "unit": "m",
            "label": "Heated path length L_g"},
    "t_res0": {"key": "t_res0_s", "log": True, "bounds": (0.01, 100.0), "default": 10.0, "unit": "s",
               "label": "Fuel residence at U = 0, t_res0"},
    "a_res": {"key": "t_res_log_coef", "log": False, "bounds": (0.0, 50.0), "default": 0.0, "unit": "-",
              "label": "Log coefficient a in t_res(U)"},
    "k_d": {"key": "k_d", "log": True, "bounds": (1e-3, 100.0), "default": default_k_d(), "unit": "1/s",
            "label": "Drop wall-heating rate k_d"},
    "k_ad_mult": {"key": "k_ad_multiplier", "log": True, "bounds": (1e-2, 1e3), "default": 1.0, "unit": "-",
                  "label": "k_ad multiplier on Ranz-Marshall"},
    "D_drop": {"key": "drop_diameter_m", "log": True, "bounds": (2e-4, 2e-2), "default": 3e-3, "unit": "m",
               "label": "Drop diameter D_d"},
    "q": {"key": "diameter_exponent", "log": False, "bounds": (-2.0, 6.0), "default": 2.1, "unit": "-",
          "label": "Duct diameter exponent q (D = 4 in)"},
    "D_duct": {"key": "duct_diameter_m", "log": True, "bounds": (0.5 * INCH, 8.0 * INCH), "default": 2.0 * INCH,
               "unit": "m", "label": "Duct diameter D (q = 2.1)"},
    "t_g0": {"key": "t_g0_s", "log": True, "bounds": (0.01, 30.0), "default": 0.3, "unit": "s",
             "label": "Gas time at U = 0, t_g0 (log form)"},
    "b_g": {"key": "t_g_log_coef", "log": False, "bounds": (0.0, 50.0), "default": 1.0, "unit": "-",
            "label": "Log coefficient b in t_g(U)"},
}
COMPANIONS = {"q": {"D_duct": 4.0 * INCH}, "D_duct": {"q": 2.1}}   # the diameter term needs both D and q
QUICK = os.environ.get("ODE3_STUDY_QUICK") == "1"                    # smoke test: fewer starts in every fit


# ---------------------------------------------------------------- data -----------------------------------------------

def load_jp4():
    """
    JP-4 streams at location 5 (selected_trials.csv), as model arrays and series labels.

    OUTPUTS:
        * (data dict, groups array)
    """
    frame = pd.read_csv(ode3.TRIALS_DEFAULT)
    return ode3.as_arrays(frame), frame["series_id"].astype(str).to_numpy()


def load_jp8():
    """
    JP-8 streams at location 5, regular set-up (jp8_trials_clean.csv), as model arrays and test-date labels.

    OUTPUTS:
        * (data dict, groups array)
    """
    frame = pd.read_csv(JP8_CSV)
    frame = frame[(frame["mode"] == "stream") & (frame["configuration"] == "location_5") & (frame["setup"] == "regular")]
    data = {"T_s": F_TO_K(frame["duct_temp_F"]), "T_a": F_TO_K(frame["air_temp_F"]),
            "v": frame["air_velocity_ft_s"].to_numpy(dtype = float) * 0.3048,
            "p": frame["air_pressure_psia"].to_numpy(dtype = float) * 6.894757,
            "y": frame["fire"].to_numpy(dtype = int), "mode": np.full(len(frame), "stream")}
    return data, frame["test_date"].astype(str).to_numpy()


_DATASETS = {}


def dataset(name: str):
    """
    Cached (data, groups, kinetics) for "jp4" or "jp8".
    """
    if name not in _DATASETS:
        data, groups = load_jp4() if name == "jp4" else load_jp8()
        _DATASETS[name] = (data, groups, ode3.kinetics("JP-4" if name == "jp4" else "JP-8"))
    return _DATASETS[name]


# ---------------------------------------------------------------- configurations -------------------------------------

def to_opt(name: str, value: float) -> float:
    """
    Natural value to optimiser coordinate (log for log-scale constants and the four base parameters' natural values).
    """
    return float(np.log(value)) if EXTRAS[name]["log"] else float(value)


def from_opt(name: str, x: float) -> float:
    """
    Optimiser coordinate to natural value.
    """
    return float(np.exp(x)) if EXTRAS[name]["log"] else float(x)


def make_config(name: str, free, fixed = None, scenario = None, data_name: str = "jp4", base_theta = None) -> dict:
    """
    A fit configuration: which parameters are free, which constants are fixed and at what natural value.

    INPUTS:
        * name: label
        * free: list of BASE_NAMES and EXTRAS keys to fit
        * fixed: dict EXTRAS key -> natural value (companions added automatically)
        * scenario: extra scenario entries (for example t_g_form)
        * data_name: "jp4" or "jp8"
        * base_theta: values for base parameters that are not free (defaults to the base fit)

    OUTPUTS:
        * dict
    """
    fixed = dict(fixed or {})
    for key in list(fixed) + [f for f in free if f in EXTRAS]:
        for companion, value in COMPANIONS.get(key, {}).items():
            if companion not in fixed and companion not in free:
                fixed[companion] = value
    scenario = {"t_g_form": "hypot", **(scenario or {})}     # the study's base form, whatever ODE3's default is
    return {"name": name, "free": list(free), "fixed": fixed, "scenario": scenario, "dataset": data_name,
            "base_theta": list(base_theta) if base_theta is not None else None}


def decode(theta, cfg: dict):
    """
    Optimiser vector to (params, scenario, natural values of the constants in play).

    INPUTS:
        * theta: values of cfg["free"] in optimiser coordinates
        * cfg: output of make_config

    OUTPUTS:
        * (params dict from ode3.unpack, scenario dict, extras dict)
    """
    values = dict(zip(BASE_NAMES, cfg["base_theta"]))
    extras = dict(cfg["fixed"])
    for name, x in zip(cfg["free"], theta):
        if name in BASE_NAMES:
            values[name] = float(x)
        else:
            extras[name] = from_opt(name, x)
    scenario = dict(cfg["scenario"])
    for name, value in extras.items():
        scenario[EXTRAS[name]["key"]] = value
    return ode3.unpack([values[n] for n in BASE_NAMES]), scenario, extras


def bounds(cfg: dict) -> list:
    """
    Optimiser bounds for cfg["free"].
    """
    out = []
    for name in cfg["free"]:
        if name in BASE_NAMES:
            out.append(ode3.BOUNDS[BASE_NAMES.index(name)])
        else:
            low, high = EXTRAS[name]["bounds"]
            out.append((to_opt(name, low), to_opt(name, high)))
    return out


def default_vector(cfg: dict) -> np.ndarray:
    """
    Start vector: base parameters from cfg["base_theta"], constants at their defaults.
    """
    base = dict(zip(BASE_NAMES, cfg["base_theta"]))
    return np.array([base[n] if n in BASE_NAMES else to_opt(n, EXTRAS[n]["default"]) for n in cfg["free"]])


# ---------------------------------------------------------------- likelihood and fitting -----------------------------

def log_likelihood(params: dict, scenario: dict, data: dict, kin: dict) -> float:
    """
    Probit log-likelihood of the fire/no-fire outcomes (no priors).
    """
    T_star = np.minimum(ode3.threshold_rows(data, params, kin, scenario), ode3.T_SEARCH_HIGH_K)
    z = np.clip((data["T_s"] - T_star) / params["sigma"], -30.0, 30.0)
    return float(np.sum(data["y"] * norm.logcdf(z) + (1 - data["y"]) * norm.logcdf(-z)))


def objective(theta, cfg: dict, data: dict, kin: dict) -> float:
    """
    Negative log-posterior: minus the log-likelihood, plus ODE2's weak priors on the free base parameters. The tuned
    constants have flat priors inside their bounds.
    """
    params, scenario, _ = decode(theta, cfg)
    penalty = 0.0
    for name, x in zip(cfg["free"], theta):
        if name in BASE_NAMES:
            i = BASE_NAMES.index(name)
            if np.isfinite(ode3.PRIOR_SD[i]):
                penalty += 0.5 * ((x - ode3.PRIOR_MEAN[i]) / ode3.PRIOR_SD[i]) ** 2
    return -log_likelihood(params, scenario, data, kin) + penalty


def make_starts(cfg: dict, n_random: int, seed: int, warm = None, base_starts: bool = True) -> list:
    """
    Start vectors: the warm start or starts if given (one vector or a list), the defaults, ODE3's four base starts (unless base_starts is False), and
    n_random draws with the constants uniform inside their bounds (base parameters jittered around the base fit).
    """
    box = np.array(bounds(cfg))
    reference = default_vector(cfg)
    starts = [] if warm is None else [np.asarray(w, dtype = float) for w in np.atleast_2d(np.asarray(warm, dtype = float))]
    starts.append(reference)
    for base_start in (ode3.STARTS if base_starts else []):
        vector = reference.copy()
        for i, name in enumerate(cfg["free"]):
            if name in BASE_NAMES:
                vector[i] = base_start[BASE_NAMES.index(name)]
        starts.append(vector)
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        vector = reference.copy()
        for i, name in enumerate(cfg["free"]):
            vector[i] = rng.normal(reference[i], 0.7) if name in BASE_NAMES else rng.uniform(*box[i])
        starts.append(vector)
    return [np.clip(s, box[:, 0], box[:, 1]) for s in starts]


def fit_config(cfg: dict, data: dict, kin: dict, starts: list):
    """
    Multi-start L-BFGS-B, then a bounded Powell polish of the best start (the max of the film and chemistry thresholds
    has a kink that can stall a gradient method).

    OUTPUTS:
        * (best vector, objective value)
    """
    box = bounds(cfg)
    best_x, best_f = None, np.inf
    for start in starts:
        result = minimize(objective, start, args = (cfg, data, kin), method = "L-BFGS-B", bounds = box,
                          options = {"maxiter": 1000})
        if result.fun < best_f:
            best_x, best_f = result.x, float(result.fun)
    polish = minimize(objective, best_x, args = (cfg, data, kin), method = "Powell", bounds = box,
                      options = {"maxiter": 20000, "xtol": 1e-4, "ftol": 1e-9})
    if polish.fun < best_f:
        best_x, best_f = polish.x, float(polish.fun)
    return np.asarray(best_x, dtype = float), best_f


def probit_job(job: dict) -> dict:
    """
    One fit (all rows, or with one group held out), for the process pool.

    INPUTS:
        * job: dict key, cfg, hold (group label or None), n_random, seed, warm

    OUTPUTS:
        * dict key, hold, x, fun, and loglik and in-sample probabilities (full fit) or held-out probabilities (fold)
    """
    cfg = job["cfg"]
    data_all, groups, kin = dataset(cfg["dataset"])
    hold = job["hold"]
    data = data_all if hold is None else ode3.subset(data_all, groups != hold)
    starts = make_starts(cfg, job.get("n_random", 0), job.get("seed", 0), job.get("warm"), not QUICK)
    x, fun = fit_config(cfg, data, kin, starts)
    params, scenario, _ = decode(x, cfg)
    out = {"key": job["key"], "hold": hold, "x": x.tolist(), "fun": fun}
    if hold is None:
        out["loglik"] = log_likelihood(params, scenario, data, kin)
        out["p"] = ode3.probability_rows(data, params, kin, scenario).tolist()
    else:
        test = groups == hold
        out["p_test"] = ode3.probability_rows(ode3.subset(data_all, test), params, kin, scenario).tolist()
    return out


# ---------------------------------------------------------------- batches and summaries ------------------------------

def run_batch(pool, items: dict, cross_validate: bool, n_random: int = 0, label: str = "") -> dict:
    """
    Fit every configuration on all rows, then (optionally) with each group held out, warm-started from the full fit.

    INPUTS:
        * pool: ProcessPoolExecutor
        * items: dict key -> cfg (or (cfg, warm) to warm-start the full fit too)
        * cross_validate: run the held-out folds
        * n_random: random starts per fit
        * label: progress label

    OUTPUTS:
        * dict key -> {"cfg", "full", "folds"}
    """
    started = time.time()
    jobs = []
    for i, (key, item) in enumerate(items.items()):
        cfg, warm = item if isinstance(item, tuple) else (item, None)
        jobs.append({"key": key, "cfg": cfg, "hold": None, "n_random": n_random, "seed": 1000 + i, "warm": warm})
    results = {job["key"]: {"cfg": job["cfg"], "full": None, "folds": {}} for job in jobs}
    for out in pool.map(probit_job, jobs, chunksize = 1):
        results[out["key"]]["full"] = out
    if cross_validate:
        fold_jobs = []
        for i, (key, block) in enumerate(results.items()):
            groups = dataset(block["cfg"]["dataset"])[1]
            for j, group in enumerate(np.unique(groups)):
                fold_jobs.append({"key": key, "cfg": block["cfg"], "hold": group, "n_random": n_random,
                                  "seed": 5000 + 37 * i + j, "warm": block["full"]["x"]})
        for out in pool.map(probit_job, fold_jobs, chunksize = 1):
            results[out["key"]]["folds"][out["hold"]] = out
    print(f"  {label}: {len(items)} configurations in {time.time() - started:.0f} s", flush = True)
    return results


def derived(params: dict, scenario: dict, kin: dict) -> dict:
    """
    Quantities at the report's Table 9 conditions (stream, 120 deg F air, 14.4 psia) for each Table 9 velocity.

    OUTPUTS:
        * dict of lists: velocity, MHSIT50 and MHSIT5 (deg C), T_film and T_chem (deg C), gate binding, t_res, t_g,
          k_d, k_ad, and the Table 9 RMSE (deg C)
    """
    scenario = ode3.scenario_with_defaults(dict(scenario, mode = "stream"))
    T_a = np.full_like(U_TABLE9, T_A_TABLE9)
    p = np.full_like(U_TABLE9, P_TABLE9)
    stage = ode3.stages(np.full_like(U_TABLE9, 900.0), T_a, U_TABLE9, p, params, kin, scenario)
    mhsit = stage["MHSIT"] - ode3.ZERO_C_IN_K
    table9 = (np.array(ode3.TABLE9_F[kin["fuel"]], dtype = float) - 32.0) * 5.0 / 9.0
    clean = lambda a: [float(x) if np.isfinite(x) else None for x in np.asarray(a, dtype = float)]  # noqa: E731
    return {"velocity_m_s": clean(U_TABLE9), "MHSIT50_C": clean(mhsit), "MHSIT5_C": clean(mhsit - Z_5 * params["sigma"]),
            "T_film_C": clean(stage["T_film"] - ode3.ZERO_C_IN_K), "T_chem_C": clean(stage["T_chem"] - ode3.ZERO_C_IN_K),
            "gate_binds": [bool(x) for x in stage["T_film"] > stage["T_chem"]], "t_res_s": clean(stage["t_res"]),
            "t_g_s": clean(stage["t_g"]), "k_d": clean(stage["k_d"]), "k_ad": clean(stage["k_ad"]),
            "table9_C": clean(table9), "table9_rmse_C": float(np.sqrt(np.mean((mhsit - table9) ** 2)))}


def summarise(key: str, block: dict) -> dict:
    """
    Scores and fitted values for one configuration.

    OUTPUTS:
        * dict with k, loglik, AIC, BIC, in-sample Brier, held-out Brier, log loss, missed fires, folds, values, derived
    """
    cfg = block["cfg"]
    data, groups, kin = dataset(cfg["dataset"])
    y = data["y"]
    full = block["full"]
    params, scenario, extras = decode(full["x"], cfg)
    k = len(cfg["free"])
    n = len(y)
    p_in = np.asarray(full["p"])
    row = {"key": key, "name": cfg["name"], "dataset": cfg["dataset"], "free": cfg["free"], "fixed": cfg["fixed"],
           "k": k, "n": n, "neg_log_posterior": full["fun"], "loglik": full["loglik"],
           "aic": 2 * k - 2 * full["loglik"], "bic": k * np.log(n) - 2 * full["loglik"],
           "brier_in": float(np.mean((p_in - y) ** 2)), "x": full["x"],
           "params": {key_: params[key_] for key_ in ("k_s", "k_g", "u0", "sigma")}, "extras": extras,
           "on_bound": [name for name, x, (lo, hi) in zip(cfg["free"], full["x"], bounds(cfg)) if min(x - lo, hi - x) < 1e-3],
           "derived": derived(params, scenario, kin)}
    if block["folds"]:
        held = np.empty(n)
        folds = {}
        for group, out in block["folds"].items():
            mask = groups == group
            held[mask] = out["p_test"]
            folds[group] = float(np.mean((held[mask] - y[mask]) ** 2))
        clipped = np.clip(held, 1e-12, 1 - 1e-12)
        row.update({"brier_held": float(np.mean((held - y) ** 2)),
                    "logloss_held": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
                    "missed_fires_5pc": int(np.sum((y == 1) & (held < 0.05))), "fires": int(y.sum()),
                    "folds_brier": folds, "held_out": held.tolist()})
    return row


# ---------------------------------------------------------------- grids ----------------------------------------------

def grids(quick: bool) -> dict:
    """
    One-at-a-time grids (natural units) for parts A and B.
    """
    if quick:
        return {"L_g": [0.2, ode3.L_G_M, 2.0], "t_res0": [0.3, 3.0, 10.0], "a_res": [0.0, 5.0, 20.0],
                "k_d": [0.01, 0.1, 1.0], "k_ad_mult": [0.1, 1.0, 100.0], "D_drop": [5e-4, 3e-3, 1e-2],
                "q": [0.0, 2.1, 4.0], "D_duct": [1 * INCH, 2 * INCH, 4 * INCH]}
    return {"L_g": sorted(set(np.round(np.geomspace(0.05, 5.0, 15), 5).tolist() + [ode3.L_G_M])),
            "t_res0": np.round(np.geomspace(0.01, 100.0, 17), 5).tolist(),
            "a_res": [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0],
            "k_d": sorted(set(np.round(np.geomspace(1e-3, 10.0, 17), 6).tolist() + [round(EXTRAS["k_d"]["default"], 6)])),
            "k_ad_mult": np.round(np.geomspace(1e-2, 1e3, 16), 5).tolist(),
            "D_drop": np.round(np.geomspace(2e-4, 2e-2, 13), 7).tolist(),
            "q": [-2.0, -1.0, 0.0, 1.0, 2.1, 3.0, 4.0, 6.0],
            "D_duct": [x * INCH for x in (0.5, 1.0, 2.0, 4.0, 8.0)]}


def joint_configs(base_theta) -> dict:
    """
    Part D: nested joint fits on JP-4 location 5.
    """
    gate = ["t_res0", "a_res", "k_d", "k_ad_mult"]
    log_tg = ["log_k_s", "log_k_g", "log_sigma", "t_g0", "b_g"]
    specs = {
        "D0": ("Base: k_s, k_g, u0, sigma", BASE_NAMES, {}),
        "D1": ("Base + L_g", BASE_NAMES + ["L_g"], {}),
        "D2": ("Base + t_res(U) (t_res0, a)", BASE_NAMES + ["t_res0", "a_res"], {}),
        "D3": ("Base + k_d, k_ad", BASE_NAMES + ["k_d", "k_ad_mult"], {}),
        "D4": ("Base + t_res(U), k_d, k_ad", BASE_NAMES + gate, {}),
        "D5": ("Base + L_g, t_res(U), k_d, k_ad", BASE_NAMES + ["L_g"] + gate, {}),
        "D6": ("All: base + L_g, t_res(U), k_d, k_ad, D_d", BASE_NAMES + ["L_g"] + gate + ["D_drop"], {}),
        "D7": ("All + duct term q (D = 4 in)", BASE_NAMES + ["L_g"] + gate + ["D_drop", "q"], {}),
        "D8": ("Log t_g(U): k_s, k_g, sigma, t_g0, b", log_tg, {"t_g_form": "log"}),
        "D9": ("Log t_g(U) + t_res(U), k_d, k_ad, D_d", log_tg + gate + ["D_drop"], {"t_g_form": "log"}),
    }
    return {key: make_config(name, free, scenario = scen, base_theta = base_theta) for key, (name, free, scen) in specs.items()}


# ---------------------------------------------------------------- identifiability ------------------------------------

def hessian(cfg: dict, x, step: float = 2e-3) -> np.ndarray:
    """
    Central-difference Hessian of the negative log-posterior in optimiser coordinates (all rows).
    """
    data, _, kin = dataset(cfg["dataset"])
    x = np.asarray(x, dtype = float)
    n = len(x)
    f0 = objective(x, cfg, data, kin)
    H = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                e = np.zeros(n)
                e[i] = step
                H[i, i] = (objective(x + e, cfg, data, kin) - 2 * f0 + objective(x - e, cfg, data, kin)) / step ** 2
            else:
                ei = np.zeros(n)
                ej = np.zeros(n)
                ei[i] = step
                ej[j] = step
                H[i, j] = H[j, i] = (objective(x + ei + ej, cfg, data, kin) - objective(x + ei - ej, cfg, data, kin)
                                     - objective(x - ei + ej, cfg, data, kin) + objective(x - ei - ej, cfg, data, kin)) \
                    / (4 * step ** 2)
    return H


def hessian_report(cfg: dict, x) -> dict:
    """
    Eigenvalues and eigenvectors of the Hessian, the condition number, and Laplace standard errors where defined.
    """
    H = hessian(cfg, x)
    values, vectors = np.linalg.eigh(H)
    report = {"names": cfg["free"], "eigenvalues": values.tolist(),
              "condition_number": float(abs(values[-1]) / max(abs(values[0]), 1e-300)), "flat_directions": []}
    for k in np.argsort(np.abs(values))[:3]:
        weights = vectors[:, k]
        order = np.argsort(-np.abs(weights))[:3]
        report["flat_directions"].append({"eigenvalue": float(values[k]),
                                          "components": {cfg["free"][i]: float(weights[i]) for i in order}})
    try:
        covariance = np.linalg.inv(H)
        report["laplace_sd"] = {name: (float(np.sqrt(covariance[i, i])) if covariance[i, i] > 0 else None)
                                for i, name in enumerate(cfg["free"])}
    except np.linalg.LinAlgError:
        report["laplace_sd"] = None
    return report


# ---------------------------------------------------------------- Strasser (part F) ----------------------------------

_STRASSER = {}


def strasser_frame() -> pd.DataFrame:
    """
    Strasser JP-4 and JP-8 rows (from fit_ode2_strasser.load_rows), cached.
    """
    if "frame" not in _STRASSER:
        sys.path.insert(0, str(STRASSER_DIR))
        import fit_ode2_strasser  # noqa: E402
        _STRASSER["frame"] = fit_ode2_strasser.load_rows()
    return _STRASSER["frame"]


STRASSER_FREE_ALL = ["log_k_s", "log_k_g", "log_u0", "log_sigma", "q", "log_L_scale"]
STRASSER_BOUNDS = {"log_k_s": ode3.BOUNDS[0], "log_k_g": ode3.BOUNDS[1], "log_u0": ode3.BOUNDS[2],
                   "log_sigma": ode3.BOUNDS[3], "q": (-2.0, 6.0), "log_L_scale": (np.log(0.1), np.log(10.0))}


def strasser_threshold(values: dict, frame: pd.DataFrame) -> np.ndarray:
    """
    ODE3 MHSIT for Strasser rows: each target's own length (times L_scale) as L_g, and its own diameter in the term.
    """
    params = ode3.unpack([values["log_k_s"], values["log_k_g"], values["log_u0"], values["log_sigma"]])
    out = np.empty(len(frame))
    fuels = frame["fuel"].to_numpy()
    for fuel in np.unique(fuels):
        rows = fuels == fuel
        part = frame[rows]
        scenario = {"t_g_form": "hypot", "gas_path_m": part["length"].to_numpy() * np.exp(values["log_L_scale"]),
                    "duct_diameter_m": part["diameter"].to_numpy(), "diameter_exponent": values["q"]}
        out[rows] = ode3.threshold(part["T_a"].to_numpy(), part["v"].to_numpy(), part["p"].to_numpy(), params,
                                   ode3.kinetics(fuel), scenario)
    return out


def strasser_objective(theta, free, fixed, frame) -> float:
    """
    Censored Gaussian likelihood on Strasser's thresholds plus ODE2's priors on log k_s, log k_g and log u0.
    """
    values = dict(fixed)
    values.update(zip(free, theta))
    sigma = np.exp(values["log_sigma"])
    T_star = np.minimum(strasser_threshold(values, frame), ode3.T_SEARCH_HIGH_K)
    observed = frame["observed"].to_numpy()
    z = (observed - T_star) / sigma
    censored = frame["is_censored"].to_numpy()
    log_lik = np.sum(np.where(censored, norm.logcdf(-z), norm.logpdf(z) - np.log(sigma)))
    penalty = sum(0.5 * ((values[n] - ode3.PRIOR_MEAN[i]) / ode3.PRIOR_SD[i]) ** 2
                  for i, n in enumerate(["log_k_s", "log_k_g", "log_u0"]) if n in free)
    return float(-log_lik + penalty)


def strasser_job(job: dict) -> dict:
    """
    One Strasser fit (all rows or one group held out), multi-start L-BFGS-B then Powell.

    INPUTS:
        * job: dict key, free, fixed, hold

    OUTPUTS:
        * dict key, hold, x, fun, thresholds (all rows: in-sample; fold: held-out rows)
    """
    frame = strasser_frame()
    train = frame if job["hold"] is None else frame[frame["group"] != job["hold"]]
    free, fixed = job["free"], job["fixed"]
    box = [STRASSER_BOUNDS[n] for n in free]
    base_start = {"log_k_s": np.log(100.0), "log_k_g": np.log(6.0), "log_u0": np.log(0.25), "log_sigma": np.log(30.0),
                  "q": 2.0, "log_L_scale": 0.0}
    starts = [np.array([base_start[n] for n in free])]
    for s, q0 in ((ode3.STARTS[0], 0.0), (ode3.STARTS[3], 1.0), (ode3.STARTS[1], 3.0)):
        guess = dict(base_start, log_k_s = s[0], log_k_g = s[1], log_u0 = s[2], q = q0)
        starts.append(np.array([guess[n] for n in free]))
    if job.get("warm") is not None:
        starts.insert(0, np.asarray(job["warm"], dtype = float))
    best_x, best_f = None, np.inf
    for start in starts:
        start = np.clip(start, [b[0] for b in box], [b[1] for b in box])
        result = minimize(strasser_objective, start, args = (free, fixed, train), method = "L-BFGS-B", bounds = box,
                          options = {"maxiter": 2000})
        if result.fun < best_f:
            best_x, best_f = result.x, float(result.fun)
    polish = minimize(strasser_objective, best_x, args = (free, fixed, train), method = "Powell", bounds = box,
                      options = {"maxiter": 20000, "xtol": 1e-4, "ftol": 1e-9})
    if polish.fun < best_f:
        best_x, best_f = polish.x, float(polish.fun)
    values = dict(fixed)
    values.update(zip(free, best_x))
    rows = frame if job["hold"] is None else frame[frame["group"] == job["hold"]]
    return {"key": job["key"], "hold": job["hold"], "x": np.asarray(best_x).tolist(), "fun": best_f, "values": values,
            "index": rows.index.tolist(), "T_star": strasser_threshold(values, rows).tolist()}


def strasser_metrics(T_star, frame: pd.DataFrame) -> dict:
    """
    RMSE on reported values, bias by diameter, and censored rows contradicted.
    """
    T_star = np.asarray(T_star)
    error = T_star - frame["observed"].to_numpy()
    ok = ~frame["is_censored"].to_numpy()
    diameters = frame["diameter_in"].to_numpy()
    return {"rmse_K": float(np.sqrt(np.mean(error[ok] ** 2))), "mean_bias_K": float(np.mean(error[ok])),
            "bias_by_diameter_K": {f"{d:g} in": float(np.mean(error[ok & (diameters == d)])) for d in sorted(set(diameters))},
            "censored_contradicted": int(np.sum(~ok & (T_star < frame["observed"].to_numpy())))}


def run_strasser(pool, specs: dict, label: str) -> dict:
    """
    Part F batch: full fit and leave-one-group-out for each spec (key -> (free, fixed)).
    """
    started = time.time()
    frame = strasser_frame()
    jobs = [{"key": key, "free": free, "fixed": fixed, "hold": None} for key, (free, fixed) in specs.items()]
    full = {out["key"]: out for out in pool.map(strasser_job, jobs, chunksize = 1)}
    fold_jobs = [{"key": key, "free": specs[key][0], "fixed": specs[key][1], "hold": group, "warm": full[key]["x"]}
                 for key in specs for group in frame["group"].unique()]
    held = {key: np.empty(len(frame)) for key in specs}
    for out in pool.map(strasser_job, fold_jobs, chunksize = 1):
        held[out["key"]][frame.index.get_indexer(out["index"])] = out["T_star"]
    results = {}
    for key, (free, fixed) in specs.items():
        k = len(free)
        results[key] = {"free": free, "fixed": fixed, "values": full[key]["values"], "neg_log_posterior": full[key]["fun"],
                        "k": k, "aic_approx": 2 * k + 2 * full[key]["fun"],
                        "in_sample": strasser_metrics(full[key]["T_star"], frame),
                        "held_out": strasser_metrics(held[key], frame)}
    print(f"  {label}: {len(specs)} fits in {time.time() - started:.0f} s", flush = True)
    return results


# ---------------------------------------------------------------- main -----------------------------------------------

def checkpoint(results: dict, out_dir: Path) -> None:
    """
    Save the parts finished so far, so a late failure does not lose them.
    """
    (out_dir / "results_partial.json").write_text(json.dumps(results, indent = 1, default = float))


def main() -> None:
    parser = argparse.ArgumentParser(description = "ODE3 parameter study")
    parser.add_argument("--quick", action = "store_true", help = "tiny grids and few starts, for a smoke test")
    parser.add_argument("--workers", type = int, default = os.cpu_count())
    arguments = parser.parse_args()
    quick = arguments.quick
    if quick:
        os.environ["ODE3_STUDY_QUICK"] = "1"     # read by the worker processes when they import this file
        global QUICK
        QUICK = True
    out_dir = OUT_DIR / "quick" if quick else OUT_DIR
    out_dir.mkdir(parents = True, exist_ok = True)
    n_random_joint = 2 if quick else 10
    started = time.time()
    results = {"meta": {"date": "2026-11-25", "quick": quick, "U_ref_m_s": ode3.DEFAULT_SCENARIO["t_res_U_ref"],
                        "k_d_default": EXTRAS["k_d"]["default"], "extras": EXTRAS, "z_5pc": Z_5}}

    with ProcessPoolExecutor(max_workers = arguments.workers) as pool:
        # Base fit, the reference for everything else
        data4, groups4, kin4 = dataset("jp4")
        reference = ode3.fit(data4, kin4, {"t_g_form": "hypot"})
        base_theta = reference.x.tolist()
        results["meta"]["base_theta"] = base_theta
        print("Base fit:", {k: round(v, 4) for k, v in ode3.unpack(base_theta).items() if k in ("k_s", "k_g", "u0", "sigma")},
              flush = True)

        # Part A: one at a time, frozen
        grid = grids(quick)
        base_params = ode3.unpack(base_theta)
        frozen = []
        for name, values in grid.items():
            for value in values:
                cfg = make_config(f"{name}={value:g}", [], fixed = {name: value}, base_theta = base_theta)
                _, scenario, _ = decode([], cfg)
                p = ode3.probability_rows(data4, base_params, kin4, scenario)
                frozen.append({"parameter": name, "value": value,
                               "loglik": log_likelihood(base_params, scenario, data4, kin4),
                               "brier_in": float(np.mean((p - data4["y"]) ** 2))})
        results["A_frozen"] = frozen
        print(f"  A frozen: {len(frozen)} evaluations", flush = True)
        checkpoint(results, out_dir)

        # Part B: one at a time, profiled, with held-out Brier
        items = {}
        for name, values in grid.items():
            for value in values:
                items[f"B|{name}|{value!r}"] = make_config(f"{name}={value:g}", BASE_NAMES, fixed = {name: value},
                                                           base_theta = base_theta)
        batch = run_batch(pool, items, cross_validate = True, label = "B one at a time, profiled")
        results["B_profiled"] = []
        for key, block in batch.items():
            _, name, value = key.split("|")
            row = summarise(key, block)
            row.pop("held_out")
            row.update({"parameter": name, "value": float(value)})
            results["B_profiled"].append(row)

        checkpoint(results, out_dir)

        # Part C: two at a time
        pairs = {"t_res0,a_res": (np.geomspace(0.03, 30.0, 5 if quick else 9), [0.0, 5.0, 20.0] if quick else
                                  [0.0, 1.0, 2.0, 4.0, 7.0, 10.0, 15.0, 25.0, 40.0], True),
                 "k_d,t_res0": (np.geomspace(0.003, 3.0, 3 if quick else 9), np.geomspace(0.03, 30.0, 3 if quick else 9), False),
                 "k_d,k_ad_mult": (np.geomspace(0.003, 3.0, 3 if quick else 9), np.geomspace(0.01, 1000.0, 3 if quick else 11),
                                   False)}
        results["C_pairs"] = []
        for pair, (first, second, with_cv) in pairs.items():
            a, b = pair.split(",")
            items = {f"C|{pair}|{float(x)!r}|{float(y)!r}": make_config(f"{a}={x:g},{b}={y:g}", BASE_NAMES,
                                                                        fixed = {a: float(x), b: float(y)},
                                                                        base_theta = base_theta)
                     for x in first for y in second}
            batch = run_batch(pool, items, cross_validate = with_cv, label = f"C {pair}")
            for key, block in batch.items():
                _, _, x, y = key.split("|")
                row = summarise(key, block)
                row.pop("held_out", None)
                row.update({"pair": pair, "first": float(x), "second": float(y)})
                results["C_pairs"].append(row)

        checkpoint(results, out_dir)

        # Part D: all together
        configs = joint_configs(base_theta)
        batch = run_batch(pool, configs, cross_validate = True, n_random = n_random_joint, label = "D joint fits")
        results["D_joint"] = {key: summarise(key, block) for key, block in batch.items()}

        checkpoint(results, out_dir)

        # Part E: identifiability at the all-free optimum (D6), and at the best held-out gate model
        d6 = results["D_joint"]["D6"]
        results["E_hessian"] = {"D6": hessian_report(configs["D6"], d6["x"]),
                                "D4": hessian_report(configs["D4"], results["D_joint"]["D4"]["x"])}
        items = {}
        for i, name in enumerate(configs["D6"]["free"]):
            if name in BASE_NAMES:
                continue
            low, high = bounds(configs["D6"])[i]
            for x in np.linspace(low, high, 4 if quick else 9):
                free = [n for n in configs["D6"]["free"] if n != name]
                warm = [v for n, v in zip(configs["D6"]["free"], d6["x"]) if n != name]
                cfg = make_config(f"D6 with {name} fixed", free, fixed = {name: from_opt(name, x)}, base_theta = base_theta)
                items[f"E|{name}|{from_opt(name, x)!r}"] = (cfg, warm)
        batch = run_batch(pool, items, cross_validate = False, n_random = 2 if quick else 4, label = "E joint profiles")
        results["E_profiles"] = []
        for key, block in batch.items():
            _, name, value = key.split("|")
            results["E_profiles"].append({"parameter": name, "value": float(value),
                                          "delta_neg_log_posterior": block["full"]["fun"] - d6["neg_log_posterior"],
                                          "extras": decode(block["full"]["x"], block["cfg"])[2],
                                          "params": {k: v for k, v in decode(block["full"]["x"], block["cfg"])[0].items()
                                                     if k in ("k_s", "k_g", "u0", "sigma")}})

        checkpoint(results, out_dir)

        # Part F: diameter and length on Strasser
        q_grid = [0.0, 2.0, 4.0] if quick else [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
        scale_grid = [0.5, 1.0, 2.0] if quick else np.round(np.geomspace(0.25, 4.0, 9), 4).tolist()
        base4 = ["log_k_s", "log_k_g", "log_u0", "log_sigma"]
        specs = {"S0": (base4, {"q": 0.0, "log_L_scale": 0.0}), "S1": (base4 + ["q"], {"log_L_scale": 0.0}),
                 "S2": (base4 + ["q", "log_L_scale"], {}), "S3": (base4 + ["log_L_scale"], {"q": 0.0})}
        specs.update({f"Sq|{q!r}": (base4, {"q": q, "log_L_scale": 0.0}) for q in q_grid})
        specs.update({f"SL|{s!r}": (base4 + ["q"], {"log_L_scale": float(np.log(s))}) for s in scale_grid})
        results["F_strasser"] = run_strasser(pool, specs, "F Strasser")

        checkpoint(results, out_dir)

        # Part G: transfer to JP-8 streams at location 5
        data8, groups8, kin8 = dataset("jp8")
        base8 = ode3.fit(data8, kin8, {"t_g_form": "hypot"}).x.tolist()
        d_rows = results["D_joint"]
        best_gate = min((k for k in d_rows if k not in ("D0",)), key = lambda k: d_rows[k]["brier_held"])
        items = {"G0": make_config("JP-8 base refit", BASE_NAMES, data_name = "jp8", base_theta = base8),
                 "G1": make_config("JP-8 all-free refit (D6 set)", configs["D6"]["free"], data_name = "jp8",
                                   base_theta = base8),
                 "G2": make_config("JP-8 base refit, D6 constants frozen at JP-4 optimum", BASE_NAMES,
                                   fixed = d6["extras"], data_name = "jp8", base_theta = base8)}
        if best_gate != "D6":
            cfg = configs[best_gate]
            free_base = [n for n in cfg["free"] if n in BASE_NAMES]
            items["G3"] = make_config(f"JP-8 base refit, {best_gate} constants frozen at JP-4 optimum", free_base,
                                      fixed = d_rows[best_gate]["extras"], scenario = cfg["scenario"], data_name = "jp8",
                                      base_theta = base8)
        batch = run_batch(pool, items, cross_validate = True, n_random = n_random_joint, label = "G JP-8 transfer")
        results["G_jp8"] = {key: summarise(key, block) for key, block in batch.items()}
        results["G_jp8"]["best_jp4_config"] = best_gate

    results["meta"]["runtime_s"] = time.time() - started
    (out_dir / "results.json").write_text(json.dumps(results, indent = 1, default = float))
    pd.DataFrame(results["A_frozen"]).to_csv(out_dir / "A_frozen.csv", index = False)
    keep = ["parameter", "value", "loglik", "brier_in", "brier_held", "logloss_held", "missed_fires_5pc"]
    table = pd.DataFrame(results["B_profiled"])
    table = pd.concat([table[keep], pd.json_normalize(table["params"])], axis = 1)
    table.to_csv(out_dir / "B_profiled.csv", index = False)
    pair_table = pd.DataFrame(results["C_pairs"])
    pair_table[["pair", "first", "second", "loglik"] + (["brier_held"] if "brier_held" in pair_table else [])].to_csv(
        out_dir / "C_pairs.csv", index = False)
    joint = pd.DataFrame([{key: row[key] for key in ("key", "name", "k", "loglik", "aic", "bic", "brier_in", "brier_held",
                                                     "logloss_held", "missed_fires_5pc")}
                          | {"table9_rmse_C": row["derived"]["table9_rmse_C"], "on_bound": ";".join(row["on_bound"])}
                          | {f"param_{k}": v for k, v in row["params"].items()}
                          | {f"extra_{k}": v for k, v in row["extras"].items()}
                          for row in results["D_joint"].values()])
    joint.to_csv(out_dir / "D_joint.csv", index = False)
    print(joint[["key", "name", "k", "loglik", "aic", "bic", "brier_held", "missed_fires_5pc", "table9_rmse_C"]]
          .to_string(index = False), flush = True)
    print(f"Done in {time.time() - started:.0f} s. Results in {out_dir}", flush = True)


if __name__ == "__main__":
    main()
