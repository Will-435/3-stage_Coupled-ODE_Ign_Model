"""
ODE2: Will's heating ODE combined with Zu's induction ODE, fitted to the Appendix A injections.

Model (see mdFiles/WillODEProgress.md Part 3 and mdFiles/ZuODEProgress.md)
----------------------------------------------------------------------------
    dT/dt = k1 (T_s - T) - k2(v) (T - T_a),          T(0) = T_a      Will's equation (Steps 1 to 3)
    dI/dt = (p / p0)^n exp(-E / (R T)) / f,          I(0) = 0        Zu's equation (Z4, Z5)

    k2(v) = k2_ref (u / 1 m/s)^m_v,      u = sqrt(v^2 + u0^2)          air cooling, power law from Nu = C Re^m Pr^p
    t_res = L_eff / u                                                   time limit on the induction integral
    ignition when I(t_res) >= 1  ->  T_s* (the MHSIT) solves I(t_res; T_s*) = 1
    P(fire) = Phi((T_s - T_s*) / sigma)                                 probability layer, as in the Semenov fit

    T      mixture temperature (K)              T_s   duct surface temperature (K)
    T_a    ventilation air temperature (K)      v     ventilation air velocity (m/s)
    p      air pressure (kPa), p0 = 101.325 kPa I     induction progress (-)
    k1     wall heating rate (1/s)              k2    air cooling rate (1/s)
    m_v    velocity exponent of k2 (-)          u0    speed floor at zero ventilation (m/s)
    L_eff  heated path length, 22.5 in (report Appendix D, a scenario value, not measured for stream injection)
    f, E, n  ignition-delay prefactor, activation energy and pressure order, fixed from the report's Table C-1
             (Spadaccini and TeVelde 1980). Only JP-4 and JP-8 have kinetics.
    sigma  trial-to-trial scatter of the threshold (K)

What is fitted
--------------
log k1, log k2_ref, m_v, log u0 and log sigma, by maximum a posteriori on the fire/no-fire outcomes. Weak priors keep the
fit away from flat directions: m_v ~ N(0.8, 0.4^2) from the turbulent convection correlations (Incropera ch. 7 and 8,
WillODEProgress.md Step 3), log u0 ~ N(log 0.3, 1), log k1 and log k2_ref ~ N(0, 3^2). sigma is unpenalised. u0 is
capped at 2 m/s, the most a natural-convection floor could plausibly be (see U0_MAX_M_S).

Temperature is solved exactly:  T(t) = T_eq + (T_a - T_eq) exp(-(k1 + k2) t),  T_eq = (k1 T_s + k2 T_a) / (k1 + k2).
The induction integral uses 32-point Gauss-Legendre quadrature, as in Zu's jp8_hybrid.py. I(t_res) rises with T_s, so
T_s* is found by bisection.

Run:  python ode2_model.py              fits JP-4 stream location 5 (selected_trials.csv) and writes fit_results/
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
TRIALS_DEFAULT = HERE.parent / "3 variables AIR V p T" / "selected_trials.csv"
RESULTS_DIR = HERE / "fit_results"
CACHE_VERSION = 1

ZERO_C_IN_K = 273.15
R_KCAL = 1.9872e-3                       # kcal/(mol K)
P0_KPA = 101.325
L_EFF_M = 22.5 * 0.0254                  # report Appendix D, projected heated length
KINETICS = {                             # report Table C-1, from Spadaccini and TeVelde (1980), NASA CR-159886
    "JP-4": {"f_ms_atm2": 1.17e-9, "E_kcal_mol": 43.1, "n_pressure": 2.0},
    "JP-8": {"f_ms_atm2": 1.68e-8, "E_kcal_mol": 37.8, "n_pressure": 2.0},
}
# Table 9 (PDF page 89): MHSIT in deg F at 0, 1, 2, 4, 6, 8, 11 ft/s, stream, location 5, no baffle, 14.4 psia, 120 deg F.
TABLE9_F = {"JP-4": [1250, 1200, 1200, 1250, 1260, 1310, 1320], "JP-8": [1160, 1150, 1150, 1200, 1250, 1260, 1220]}
TABLE9_FT_S = [0, 1, 2, 4, 6, 8, 11]

NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)
LOG_WEIGHTS = np.log(WEIGHTS)
BISECTION_STEPS = 50
T_SEARCH_HIGH_K = 2500.0

# Upper limit on the zero-ventilation speed floor u0. Natural convection round the hot duct moves at roughly
# sqrt(g D dT / T) ~ sqrt(9.81 * 0.1 * 2) ~ 1.4 m/s for a ~0.1 m duct at about three times air temperature, so
# speeds above 2 m/s are not credible as a natural-convection floor. Without this limit the full-data fit moves u0 to
# about 3 m/s and the held-out Brier score worsens from 0.203 to 0.238 (checked 19 Nov 2026).
U0_MAX_M_S = 2.0

NAMES = ["log_k1", "log_k2_ref", "m_velocity", "log_u0", "log_sigma"]
BOUNDS = [(np.log(1e-3), np.log(1e3)), (np.log(1e-4), np.log(1e3)), (0.0, 2.0), (np.log(0.02), np.log(U0_MAX_M_S)),
          (np.log(2.0), np.log(400.0))]
PRIOR_MEAN = np.array([0.0, 0.0, 0.8, np.log(0.3), 0.0])
PRIOR_SD = np.array([3.0, 3.0, 0.4, 1.0, np.inf])
STARTS = [np.array([0.0, np.log(0.3), 0.8, np.log(0.3), np.log(50.0)]),
          np.array([np.log(5.0), np.log(1.0), 0.8, np.log(0.1), np.log(30.0)]),
          np.array([np.log(0.3), np.log(0.05), 0.5, np.log(0.6), np.log(80.0)])]


def kinetics(fuel: str) -> dict:
    """
    Report kinetics in SI-friendly form.

    INPUTS:
        * fuel: "JP-4" or "JP-8"

    OUTPUTS:
        * dict with log_f (log of the prefactor in s atm^n), E_over_R (K) and n (pressure order)
    """
    if fuel not in KINETICS:
        raise ValueError(f"No ignition kinetics for {fuel}. The report gives them for JP-4 and JP-8 only.")
    k = KINETICS[fuel]
    return {"log_f": float(np.log(k["f_ms_atm2"] * 1e-3)), "E_over_R": k["E_kcal_mol"] / R_KCAL, "n": k["n_pressure"],
            "f_ms_atm2": k["f_ms_atm2"], "E_kcal_mol": k["E_kcal_mol"]}


def unpack(theta) -> dict:
    """
    Optimiser vector to named physical parameters.

    INPUTS:
        * theta: [log k1, log k2_ref, m_v, log u0, log sigma]

    OUTPUTS:
        * dict k1, k2_ref, m_velocity, u0, sigma
    """
    theta = np.asarray(theta, dtype = float)
    return {"k1": float(np.exp(theta[0])), "k2_ref": float(np.exp(theta[1])), "m_velocity": float(theta[2]),
            "u0": float(np.exp(theta[3])), "sigma": float(np.exp(theta[4]))}


def residence_time(v, params: dict, length_m: float = L_EFF_M):
    """
    Time the mixture spends next to the hot surface (s).

    INPUTS:
        * v: ventilation velocity (m/s), array
        * params: output of unpack
        * length_m: heated path length (m)

    OUTPUTS:
        * array of t_res (s)
    """
    return length_m / np.hypot(v, params["u0"])


def log_progress(T_s, T_a, v, p_kPa, params: dict, kin: dict):
    """
    log I(t_res), the induction progress when the mixture leaves the heated region.

    INPUTS:
        * T_s, T_a: surface and air temperature (K), arrays that broadcast together
        * v: air velocity (m/s)
        * p_kPa: air pressure (kPa absolute)
        * params: output of unpack
        * kin: output of kinetics

    OUTPUTS:
        * array of log I
    """
    T_s, T_a, v, p_kPa = np.broadcast_arrays(*[np.asarray(a, dtype = float) for a in (T_s, T_a, v, p_kPa)])
    speed = np.hypot(v, params["u0"])
    t_res = L_EFF_M / speed
    k1 = params["k1"]
    k2 = params["k2_ref"] * speed ** params["m_velocity"]
    k_total = k1 + k2
    T_eq = (k1 * T_s + k2 * T_a) / k_total
    times = t_res[..., None] * (NODES + 1.0) / 2.0
    T = T_eq[..., None] + (T_a - T_eq)[..., None] * np.exp(-k_total[..., None] * times)
    log_rate = kin["n"] * np.log(p_kPa / P0_KPA)[..., None] - kin["log_f"] - kin["E_over_R"] / T
    return np.log(t_res / 2.0) + logsumexp(log_rate + LOG_WEIGHTS, axis = -1)


def threshold(T_a, v, p_kPa, params: dict, kin: dict):
    """
    MHSIT: the surface temperature at which I(t_res) = 1 (K). Infinite if no root below 2500 K.

    INPUTS:
        * T_a: air temperature (K), array
        * v: air velocity (m/s)
        * p_kPa: air pressure (kPa absolute)
        * params, kin: as for log_progress

    OUTPUTS:
        * array of T_s* (K)
    """
    T_a, v, p_kPa = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype = float)) for a in (T_a, v, p_kPa)])
    low = T_a.copy()
    high = np.full_like(T_a, T_SEARCH_HIGH_K)
    never = log_progress(high, T_a, v, p_kPa, params, kin) < 0.0
    already = log_progress(low, T_a, v, p_kPa, params, kin) >= 0.0
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (low + high)
        below = log_progress(middle, T_a, v, p_kPa, params, kin) < 0.0
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    result = 0.5 * (low + high)
    result = np.where(already, T_a, result)
    return np.where(never, np.inf, result)


def probability(T_s, T_a, v, p_kPa, params: dict, kin: dict):
    """
    P(fire) = Phi((T_s - T_s*) / sigma).

    INPUTS:
        * T_s, T_a (K), v (m/s), p_kPa (kPa), params, kin

    OUTPUTS:
        * array of probabilities
    """
    T_star = threshold(T_a, v, p_kPa, params, kin)
    return norm.cdf((np.asarray(T_s, dtype = float) - T_star) / params["sigma"])


def as_arrays(frame: pd.DataFrame) -> dict:
    """
    Trial columns of selected_trials.csv in model units.

    INPUTS:
        * frame: trials

    OUTPUTS:
        * dict T_s, T_a (K), v (m/s), p (kPa), y (0/1)
    """
    return {"T_s": frame["duct_temperature_C"].to_numpy(dtype = float) + ZERO_C_IN_K,
            "T_a": frame["air_temperature_C"].to_numpy(dtype = float) + ZERO_C_IN_K,
            "v": frame["air_velocity_m_s"].to_numpy(dtype = float),
            "p": frame["air_pressure_kPa_abs"].to_numpy(dtype = float),
            "y": frame["ignition"].to_numpy(dtype = int)}


def neg_log_posterior(theta, data: dict, kin: dict) -> float:
    """
    Binary negative log-likelihood of the probit threshold model plus the weak priors.

    INPUTS:
        * theta: optimiser vector
        * data: output of as_arrays
        * kin: output of kinetics

    OUTPUTS:
        * float
    """
    params = unpack(theta)
    T_star = threshold(data["T_a"], data["v"], data["p"], params, kin)
    z = np.clip((data["T_s"] - T_star) / params["sigma"], -30.0, 30.0)
    log_likelihood = np.sum(data["y"] * norm.logcdf(z) + (1 - data["y"]) * norm.logcdf(-z))
    finite = np.isfinite(PRIOR_SD)
    penalty = 0.5 * np.sum(((np.asarray(theta)[finite] - PRIOR_MEAN[finite]) / PRIOR_SD[finite]) ** 2)
    return float(-log_likelihood + penalty)


def fit(data: dict, kin: dict):
    """
    Multi-start bounded fit.

    INPUTS:
        * data: output of as_arrays
        * kin: output of kinetics

    OUTPUTS:
        * scipy OptimizeResult of the best start
    """
    best = None
    for start in STARTS:
        result = minimize(neg_log_posterior, start, args = (data, kin), method = "L-BFGS-B", bounds = BOUNDS,
                          options = {"maxiter": 500})
        if best is None or result.fun < best.fun:
            best = result
    return best


def subset(data: dict, mask) -> dict:
    """
    Rows of a data dict.

    INPUTS:
        * data: output of as_arrays
        * mask: boolean array

    OUTPUTS:
        * dict
    """
    return {key: value[mask] for key, value in data.items()}


def cross_validate(data: dict, groups, kin: dict) -> np.ndarray:
    """
    Held-out probabilities with each group (test series) left out in turn.

    INPUTS:
        * data: output of as_arrays
        * groups: array of group labels
        * kin: output of kinetics

    OUTPUTS:
        * array of held-out probabilities
    """
    groups = np.asarray(groups)
    held_out = np.empty(len(groups))
    for group in np.unique(groups):
        test = groups == group
        result = fit(subset(data, ~test), kin)
        part = subset(data, test)
        held_out[test] = probability(part["T_s"], part["T_a"], part["v"], part["p"], unpack(result.x), kin)
    return held_out


def constant_held_out(y, groups) -> np.ndarray:
    """
    Baseline: training fire rate with each group left out.

    INPUTS:
        * y: 0/1 outcomes
        * groups: group labels

    OUTPUTS:
        * array of held-out probabilities
    """
    y = np.asarray(y, dtype = float)
    groups = np.asarray(groups)
    out = np.empty(len(y))
    for group in np.unique(groups):
        test = groups == group
        out[test] = y[~test].mean()
    return out


def table9_check(params: dict, kin: dict, fuel: str) -> list:
    """
    Model MHSIT against the report's Table 9 summary (not used in the fit).

    INPUTS:
        * params, kin: fitted parameters and kinetics
        * fuel: "JP-4" or "JP-8"

    OUTPUTS:
        * list of dicts velocity_ms, table9_C, model_C
    """
    v = np.array(TABLE9_FT_S, dtype = float) * 0.3048
    T_a = np.full_like(v, (120.0 - 32.0) * 5.0 / 9.0 + ZERO_C_IN_K)
    p = np.full_like(v, 14.4 * 6.894757)
    model = threshold(T_a, v, p, params, kin) - ZERO_C_IN_K
    observed = (np.array(TABLE9_F[fuel], dtype = float) - 32.0) * 5.0 / 9.0
    return [{"velocity_ms": float(a), "table9_C": float(b), "model_C": float(c)} for a, b, c in zip(v, observed, model)]


def fingerprint(trials_path: Path, fuel: str) -> str:
    """
    Hash of the trials, this script and the fuel, so cached fits are refreshed when any changes.

    INPUTS:
        * trials_path: csv of trials
        * fuel: fuel name

    OUTPUTS:
        * hex string
    """
    digest = hashlib.sha256()
    digest.update(Path(trials_path).read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(f"{fuel}|{CACHE_VERSION}".encode())
    return digest.hexdigest()


def fit_and_validate(frame: pd.DataFrame, fuel: str, group_column: str = "series_id") -> dict:
    """
    Full fit, held-out validation and Table 9 check, as a JSON-ready dict.

    INPUTS:
        * frame: trials with the selected_trials.csv columns
        * fuel: "JP-4" or "JP-8"
        * group_column: column used for leave-one-group-out validation

    OUTPUTS:
        * dict
    """
    kin = kinetics(fuel)
    data = as_arrays(frame)
    groups = frame[group_column].astype(str).to_numpy()
    result = fit(data, kin)
    params = unpack(result.x)
    held_out = cross_validate(data, groups, kin)
    constant = constant_held_out(data["y"], groups)
    y = data["y"]
    folds = {}
    for group in np.unique(groups):
        mask = groups == group
        folds[group] = {"brier": float(np.mean((held_out[mask] - y[mask]) ** 2)),
                        "brier_constant": float(np.mean((constant[mask] - y[mask]) ** 2))}
    on_bound = [name for name, value, (low, high) in zip(NAMES, result.x, BOUNDS) if min(value - low, high - value) < 1e-3]
    return {"fuel": fuel, "theta": result.x.tolist(), "params": params, "neg_log_posterior": float(result.fun),
            "converged": bool(result.success), "on_bound": on_bound, "kinetics": kin, "L_eff_m": L_EFF_M,
            "held_out": held_out.tolist(), "brier": float(np.mean((held_out - y) ** 2)),
            "brier_constant": float(np.mean((constant - y) ** 2)), "folds": folds,
            "table9": table9_check(params, kin, fuel)}


def load_or_fit(frame: pd.DataFrame, trials_path: Path, fuel: str, cache_path: Path) -> dict:
    """
    Cached fit for the dashboard: refits only when the trials, this script or the fuel change.

    INPUTS:
        * frame: trials
        * trials_path: csv the frame came from
        * fuel: fuel name
        * cache_path: json file for the cached result

    OUTPUTS:
        * dict from fit_and_validate
    """
    key = fingerprint(trials_path, fuel)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("fingerprint") == key:
                return cached
        except ValueError:
            pass
    print(f"Fitting the ODE2 model for {fuel} (cached afterwards)...", flush = True)
    result = fit_and_validate(frame, fuel)
    result["fingerprint"] = key
    cache_path.parent.mkdir(parents = True, exist_ok = True)
    cache_path.write_text(json.dumps(result, indent = 1))
    return result


def main() -> None:
    """
    Command line: fit JP-4 stream location 5 and print the results.
    """
    parser = argparse.ArgumentParser(description = "Fit the ODE2 model (Will's dT/dt with Zu's dI/dt).")
    parser.add_argument("--trials", type = Path, default = TRIALS_DEFAULT)
    parser.add_argument("--fuel", default = "JP-4")
    arguments = parser.parse_args()
    frame = pd.read_csv(arguments.trials)
    result = load_or_fit(frame, arguments.trials, arguments.fuel,
                         RESULTS_DIR / f"ode2_fit_{arguments.fuel.replace('-', '').lower()}.json")
    print(json.dumps({key: result[key] for key in ("params", "converged", "on_bound", "brier", "brier_constant")}, indent = 2))
    print("Held-out Brier by series:", {k: round(v["brier"], 3) for k, v in result["folds"].items()})
    print("Table 9 check (deg C):")
    for row in result["table9"]:
        print(f"  {row['velocity_ms']:.2f} m/s  table {row['table9_C']:.0f}  model {row['model_C']:.0f}")


if __name__ == "__main__":
    main()
