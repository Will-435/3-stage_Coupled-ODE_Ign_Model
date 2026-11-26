"""
Fit the Semenov ignition model to the 1988 Appendix A trials
============================================================

What gets fitted
----------------
The ODE itself is not fitted. Its parameters are. For any parameter guess the
model gives a threshold duct temperature T*(U, T_a, P) (the MHSIT) at each
trial's conditions. A probit link turns that threshold into an ignition
probability, and the parameters are chosen to make the observed fires and
no-fires as probable as possible (maximum likelihood).

Model (same as semenov_ignition_model.py)
-----------------------------------------
    dT/dt = G0 exp(-E / (R T)) - k_s (T - T_s) - k_a (T - T_a)

    T     parcel temperature (K)
    T_s   duct surface temperature (K)
    T_a   ventilation air temperature (K)
    G0    maximum reaction heating rate (K/s)
    E     effective activation energy (J/mol), R = 8.314 J/(mol K)
    k_s   heating rate constant from the duct (1/s)
    k_a   cooling rate constant to the air (1/s)

Which parameters the data can pin down
--------------------------------------
Multiplying k_s, k_a and G0 by the same factor only rescales time, so the
threshold depends on ratios alone. The fitted quantities are:

    g     = G0 / k_s, the reaction strength relative to duct heating (K)
    r_ref = k_a / k_s at U = 1 m/s, air cooling relative to duct heating (-)
    n     velocity exponent, r(U) = r_ref * (U / 1 m/s) ** n,
          kept between 0 and 2
    m     pressure exponent, g(P) = g * (P / 14.4 psia) ** m. Only fitted when
          pressure varies by more than 2 psia within the group, otherwise m = 0
    sigma scatter of the threshold between trials (K)

E is not fitted directly. It is swept over a grid and the other parameters are
refitted at every value (a profile likelihood). If the profile is flat, the
data cannot tell activation energies apart, and E is reported as unconstrained.

Threshold
---------
At the threshold the reaction heat gain just touches the heat loss line:

    g exp(-E / R T) = (1 + r) R T^2 / E

T_touch is the smaller root. Its start value comes from the Lambert W formula
and it is refined with Newton's method. Then

    T0*  = T_touch - R T_touch^2 / E          (critical settling temperature, K)
    T_s* = (1 + r) T0* - r T_a                (MHSIT, K)

Probability of ignition for trial i
-----------------------------------
    p_i = Phi((T_s,i - T*_i) / sigma)

    Phi   standard normal cumulative distribution

If no touching point exists (the reaction is too weak to beat the heat loss
at any temperature) the parcel never ignites, so T* is infinite and p = 0.

Validation
----------
Brier score = mean squared error of the predicted probability (lower is better).
It is computed out of sample in two ways, each with 5 folds:
    by day:    whole test days held out. This is the honest test for new
               conditions, because each day mostly tested its own settings
    by trial:  random trials held out. Conditions in the held-out trials were
               usually also tested on the training side, so this measures
               interpolation
Three baselines are fitted on the same folds:
    constant:  the training fire rate, with no inputs at all
    A:         logistic regression on duct temperature only
    B:         logistic regression on duct temperature, velocity, air
               temperature and pressure

Pools
-----
The pools are the ones the group validated (MDM3 minutes 03/11 and 06/11):
    JP-4 stream, high realism, locations 1 and 5
    JP-8 stream, high realism, locations 1 and 5
    5606 stream, high realism, locations 3 and 4
Special setups (baffle tests, variable flow, "300 PNZFUL", "PNACIN") are
removed because they change the apparatus. Pressure tests are kept, because
pressure is a model input. To add a pool, add an entry to POOLS.

Why not fit every fluid and release method as one group: within those wide
groups the fire rate does not rise steadily with duct temperature. The 1988
step-down method tested each condition near its own threshold, and thresholds
differ a lot between release locations, so pooling them hides the temperature
effect from any model.

Not fitted: ignition delays. The model treats the fuel as a gas, while the
recorded delays include the liquid heating and evaporating, so fitting them
would push the gas-phase parameters to absorb physics the model leaves out.

Run:  python3 fit_semenov_parameters.py [path to the Appendix A xlsx]
Outputs go to "fit_results" next to this file.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import lambertw, expit
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

R_GAS = 8.314                      # J/(mol K)
FT_PER_S_TO_M_PER_S = 0.3048
U_REF = 1.0                        # m/s, reference velocity for r_ref
U_FLOOR = 0.1                      # m/s. Rows with 0 ft/s still have some natural convection
P_REF = 14.4                       # psia, reference pressure for the pressure exponent
P_RANGE_TO_FIT_M = 2.0             # psia, fit m only if pressure varies by more than this

E_OVER_R_GRID = np.array([2000, 3000, 4500, 6000, 9000, 12000, 15000, 18000, 24000, 30000], dtype = float)

N_FOLDS = 5
RANDOM_SEED = 0

KEEP_SPECIAL = {"", "ventilation air pressure test", "ventilation air pressure test; low injection pressure"}

POOLS = [
    {"name": "JP-4 stream, high realism, locations 1 and 5",
     "fuel": "JP-4", "test_article": "high realism", "release_method": "stream", "locations": [1, 5]},
    {"name": "JP-8 stream, high realism, locations 1 and 5",
     "fuel": "JP-8", "test_article": "high realism", "release_method": "stream", "locations": [1, 5]},
    {"name": "5606 stream, high realism, locations 3 and 4",
     "fuel": "5606", "test_article": "high realism", "release_method": "stream", "locations": [3, 4]},
]

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = (HERE.parent / "data interrogation"
                / "Appendix_A_Hot_Surface_Ignition_Data (4)_6786771438545964822.xlsx")
OUT_DIR = HERE / "fit_results"


def f_to_k(temp_f):
    """Fahrenheit to kelvin."""
    return (np.asarray(temp_f, dtype = float) - 32.0) * 5.0 / 9.0 + 273.15


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_trials(path):
    """Read the Appendix A sheet and convert to SI units."""
    df = pd.read_excel(path, sheet_name = "data")
    trials = pd.DataFrame({
        "row_id": df["row_id"],
        "fuel": df["fuel"].astype(str),
        "test_article": df["test_article"],
        "release_method": df["release_method"],
        "location": df["location"],
        "special": df["special_condition"].fillna(""),
        "T_s": f_to_k(df["duct_temp_f"]),
        "U": df["vent_air_velocity_ftps"].astype(float) * FT_PER_S_TO_M_PER_S,
        "U_ftps": df["vent_air_velocity_ftps"].astype(float),
        "T_a": f_to_k(df["vent_air_temp_f"]),
        "P": df["vent_air_press_psia"].astype(float),
        "y": (df["fire_ignite"] == "F").astype(int),
        "day": df["test_date"].dt.strftime("%Y-%m-%d").fillna("no date"),
    })
    return trials


# ---------------------------------------------------------------------------
# Physics threshold
# ---------------------------------------------------------------------------

def unpack(theta, fit_m):
    """Turn the unconstrained optimiser vector into physical parameters."""
    log_g, log_r, n_raw = theta[0], theta[1], theta[2]
    if fit_m:
        m = 2.0 * np.tanh(theta[3])
        log_sigma = theta[4]
    else:
        m = 0.0
        log_sigma = theta[3]
    return {
        "g": np.exp(log_g),
        "r_ref": np.exp(log_r),
        "n": 2.0 * expit(n_raw),
        "m": m,
        "sigma": np.exp(log_sigma),
    }


def threshold(params, E, U, T_a, P, newton_steps = 4):
    """
    MHSIT T_s* (K) for arrays of conditions U (m/s), T_a (K), P (psia).
    Returns +inf where no ignition threshold exists (the parcel never ignites).
    """
    with np.errstate(all = "ignore"):
        return _threshold(params, E, U, T_a, P, newton_steps)


def _threshold(params, E, U, T_a, P, newton_steps):
    r = params["r_ref"] * (np.maximum(U, U_FLOOR) / U_REF) ** params["n"]
    g = params["g"] * (P / P_REF) ** params["m"]

    # Lambert W start: u^2 exp(-u) = C with u = E / (R T0*)
    C = (1.0 + r) * E / (np.e * g * R_GAS)
    z = -0.5 * np.sqrt(C)
    valid = z > -1.0 / np.e
    z = np.where(valid, z, -0.5 / np.e)
    u = -2.0 * lambertw(z, k = -1).real
    T0 = E / (R_GAS * u)
    T = T0 + R_GAS * T0 ** 2 / E

    # Newton refinement of the exact touching condition
    for _ in range(newton_steps):
        expo = np.exp(-E / (R_GAS * T))
        h = g * expo - (1.0 + r) * R_GAS * T ** 2 / E
        h_prime = g * E / (R_GAS * T ** 2) * expo - 2.0 * (1.0 + r) * R_GAS * T / E
        T = T - h / h_prime

    T0_crit = T - R_GAS * T ** 2 / E
    T_star = (1.0 + r) * T0_crit - r * T_a
    T_star = np.where(valid, T_star, np.inf)
    return np.where(np.isnan(T_star), np.inf, T_star)


def neg_log_likelihood(theta, E, data, fit_m):
    """Minus the probit log-likelihood of the observed fires and no-fires."""
    params = unpack(theta, fit_m)
    T_star = threshold(params, E, data["U"], data["T_a"], data["P"])
    z = (data["T_s"] - T_star) / params["sigma"]
    y = data["y"]
    with np.errstate(all = "ignore"):
        ll = np.sum(y * norm.logcdf(z) + (1 - y) * norm.logsf(z))
    if not np.isfinite(ll):
        return 1e12
    return -ll


def initial_theta(E, data, fit_m):
    """
    Start where the threshold sits at the median duct temperature, with
    r_ref = 0.5, n = 0.5 and sigma = 50 K.
    """
    r0 = 0.5
    T_target = float(np.median(data["T_s"]))
    T_a = float(np.median(data["T_a"]))
    T0 = (T_target + r0 * T_a) / (1.0 + r0)
    u = E / (R_GAS * T0)
    C = u ** 2 * np.exp(-u)
    g0 = (1.0 + r0) * E / (np.e * C * R_GAS)
    n_raw = np.log(0.25 / 0.75)          # gives n = 0.5
    theta = [np.log(g0), np.log(r0), n_raw]
    if fit_m:
        theta.append(0.0)
    theta.append(np.log(50.0))
    return np.array(theta)


def fit_at_E(E, data, fit_m):
    """Nelder-Mead fit of the remaining parameters with E held fixed."""
    best = None
    start = initial_theta(E, data, fit_m)
    for shift in (0.0, 1.0, -1.0):
        theta0 = start.copy()
        theta0[1] = start[1] + shift          # try different air-cooling starting points
        res = minimize(neg_log_likelihood, theta0, args = (E, data, fit_m),
                       method = "Nelder-Mead",
                       options = {"maxiter": 6000, "maxfev": 6000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    return best


def fit_group(data, fit_m):
    """Profile over E. Returns the best fit and the profile (E/R, minus log-likelihood)."""
    profile = []
    best = None
    best_E = None
    for E_over_R in E_OVER_R_GRID:
        E = E_over_R * R_GAS
        res = fit_at_E(E, data, fit_m)
        profile.append((E_over_R, res.fun))
        if best is None or res.fun < best.fun:
            best = res
            best_E = E
    return best, best_E, np.array(profile)


def predict_physics(theta, E, data, fit_m):
    params = unpack(theta, fit_m)
    T_star = threshold(params, E, data["U"], data["T_a"], data["P"])
    return norm.cdf((data["T_s"] - T_star) / params["sigma"])


# ---------------------------------------------------------------------------
# Logistic baselines
# ---------------------------------------------------------------------------

def fit_logistic(X, y, ridge = 1e-3):
    """Logistic regression by maximum likelihood with a tiny ridge for stability."""
    mean = X.mean(axis = 0)
    std = X.std(axis = 0)
    std[std == 0] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mean) / std])

    def nll(beta):
        eta = Z @ beta
        return np.sum(np.logaddexp(0.0, eta) - y * eta) + ridge * np.sum(beta[1:] ** 2)

    def grad(beta):
        p = expit(Z @ beta)
        g = Z.T @ (p - y)
        g[1:] = g[1:] + 2.0 * ridge * beta[1:]
        return g

    res = minimize(nll, np.zeros(Z.shape[1]), jac = grad, method = "BFGS")
    return res.x, mean, std


def predict_logistic(model, X):
    beta, mean, std = model
    Z = np.column_stack([np.ones(len(X)), (X - mean) / std])
    return expit(Z @ beta)


# ---------------------------------------------------------------------------
# Cross-validation and reporting
# ---------------------------------------------------------------------------

def as_arrays(frame):
    return {
        "T_s": frame["T_s"].to_numpy(),
        "U": frame["U"].to_numpy(),
        "T_a": frame["T_a"].to_numpy(),
        "P": frame["P"].to_numpy(),
        "y": frame["y"].to_numpy(),
    }


def day_folds(days, n_folds, seed):
    """Assign whole test days to folds at random."""
    unique_days = np.array(sorted(set(days)))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_days)
    fold_of_day = {d: i % n_folds for i, d in enumerate(unique_days)}
    return np.array([fold_of_day[d] for d in days])


def trial_folds(n_rows, n_folds, seed):
    """Assign individual trials to folds at random."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n_rows) % n_folds)


def cross_validate(frame, fit_m, folds):
    """Out-of-sample Brier scores for the physics model and the three baselines."""
    n_folds = folds.max() + 1
    preds = {name: np.full(len(frame), np.nan) for name in ("physics", "constant", "logistic_Ts", "logistic_all")}
    cols = ["T_s", "U", "T_a", "P"]

    for k in range(n_folds):
        train = frame[folds != k]
        test = frame[folds == k]
        tr = as_arrays(train)
        te = as_arrays(test)

        res, E, _ = fit_group(tr, fit_m)
        preds["physics"][folds == k] = predict_physics(res.x, E, te, fit_m)
        preds["constant"][folds == k] = tr["y"].mean()
        preds["logistic_Ts"][folds == k] = predict_logistic(
            fit_logistic(train[["T_s"]].to_numpy(), tr["y"]), test[["T_s"]].to_numpy())
        preds["logistic_all"][folds == k] = predict_logistic(
            fit_logistic(train[cols].to_numpy(), tr["y"]), test[cols].to_numpy())

    y = frame["y"].to_numpy()
    return {name: float(np.mean((p - y) ** 2)) for name, p in preds.items()}


def profile_interval(profile):
    """
    E/R values whose minus log-likelihood is within 1.92 of the best
    (an approximate 95% interval from the likelihood-ratio test).
    """
    nll = profile[:, 1]
    inside = profile[nll <= nll.min() + 1.92, 0]
    lo, hi = inside.min(), inside.max()
    unconstrained = (lo == E_OVER_R_GRID[0]) and (hi == E_OVER_R_GRID[-1])
    return lo, hi, unconstrained


def plot_group(name, frame, theta, E, fit_m, profile, path):
    params = unpack(theta, fit_m)
    fig, axes = plt.subplots(1, 2, figsize = (12, 4.6), gridspec_kw = {"width_ratios": [2, 1]})

    ax = axes[0]
    fires = frame["y"] == 1
    ax.scatter(frame.loc[~fires, "U_ftps"], frame.loc[~fires, "T_s"], marker = "o",
               facecolors = "none", edgecolors = "tab:blue", s = 22, label = "No fire")
    ax.scatter(frame.loc[fires, "U_ftps"], frame.loc[fires, "T_s"], marker = "x",
               color = "tab:red", s = 22, label = "Fire")

    U_ftps_line = np.linspace(max(frame["U_ftps"].min(), 0.0), frame["U_ftps"].max(), 200)
    U_line = U_ftps_line * FT_PER_S_TO_M_PER_S
    T_a_med = np.full_like(U_line, frame["T_a"].median())
    P_med = np.full_like(U_line, frame["P"].median())
    T_star = threshold(params, E, U_line, T_a_med, P_med)
    z90 = norm.ppf(0.9)
    ax.plot(U_ftps_line, T_star, "k-", lw = 2, label = "Fitted MHSIT (50% ignition)")
    ax.plot(U_ftps_line, T_star - z90 * params["sigma"], "k--", lw = 1, label = "10% and 90% ignition")
    ax.plot(U_ftps_line, T_star + z90 * params["sigma"], "k--", lw = 1)
    ax.set_xlabel("Ventilation air velocity (ft/s)")
    ax.set_ylabel("Duct temperature T_s (K)")
    ax.set_title(f"{name}\ncurves at median air temperature "
                 f"{frame['T_a'].median():.0f} K and pressure {frame['P'].median():.1f} psia",
                 fontsize = 10)
    ax.legend(fontsize = 8)
    ax.grid(True, alpha = 0.3)

    ax = axes[1]
    ax.plot(profile[:, 0], profile[:, 1] - profile[:, 1].min(), "o-")
    ax.axhline(1.92, color = "grey", ls = ":", label = "approx. 95% limit")
    ax.set_xlabel("E / R (K)")
    ax.set_ylabel("Minus log-likelihood above best")
    ax.set_title("Profile over activation energy", fontsize = 10)
    ax.legend(fontsize = 8)
    ax.grid(True, alpha = 0.3)

    fig.tight_layout()
    fig.savefig(path, dpi = 140)
    plt.close(fig)


def main():
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA
    OUT_DIR.mkdir(exist_ok = True)
    trials = load_trials(data_path)

    rows = []
    for pool in POOLS:
        frame = trials[(trials["fuel"] == pool["fuel"])
                       & (trials["test_article"] == pool["test_article"])
                       & (trials["release_method"] == pool["release_method"])
                       & (trials["location"].isin(pool["locations"]))
                       & (trials["special"].isin(KEEP_SPECIAL))].reset_index(drop = True)
        name = pool["name"]
        n_fire = int(frame["y"].sum())
        n_days = frame["day"].nunique()
        fit_m = (frame["P"].max() - frame["P"].min()) > P_RANGE_TO_FIT_M
        print(f"fit   {name}: {len(frame)} trials, {n_fire} fires, {n_days} test days, "
              f"pressure exponent {'fitted' if fit_m else 'fixed at 0'}")

        res, E, profile = fit_group(as_arrays(frame), fit_m)
        params = unpack(res.x, fit_m)
        lo, hi, unconstrained = profile_interval(profile)

        n_folds_day = min(N_FOLDS, n_days)
        by_day = cross_validate(frame, fit_m, day_folds(frame["day"].to_numpy(), n_folds_day, RANDOM_SEED))
        by_trial = cross_validate(frame, fit_m, trial_folds(len(frame), N_FOLDS, RANDOM_SEED))

        file_stub = f"{pool['fuel']}_{pool['release_method']}_loc" + "-".join(str(l) for l in pool["locations"])
        plot_group(name, frame, res.x, E, fit_m, profile, OUT_DIR / f"fit_{file_stub}.png")

        row = {
            "pool": name, "trials": len(frame), "fires": n_fire, "test_days": n_days,
            "E_over_R_K": E / R_GAS,
            "E_over_R_95pct_low": lo, "E_over_R_95pct_high": hi,
            "E_unconstrained": unconstrained,
            "g_K": params["g"], "r_ref": params["r_ref"], "n_velocity": params["n"],
            "m_pressure": params["m"], "pressure_exponent_fitted": fit_m,
            "sigma_K": params["sigma"],
            "neg_log_likelihood": res.fun,
        }
        for label, scores in (("by_day", by_day), ("by_trial", by_trial)):
            for model, score in scores.items():
                row[f"brier_{label}_{model}"] = score
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "fit_summary.csv", index = False)

    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print()
        print(results[["pool", "trials", "E_over_R_K", "E_over_R_95pct_low", "E_over_R_95pct_high",
                       "r_ref", "n_velocity", "m_pressure", "sigma_K"]].to_string(index = False))
        print("\nOut-of-sample Brier scores (lower is better)")
        brier_cols = [c for c in results.columns if c.startswith("brier_")]
        table = results.set_index("pool")[brier_cols].T
        print(table.to_string())
    print(f"\nResults written to {OUT_DIR}")


if __name__ == "__main__":
    main()
