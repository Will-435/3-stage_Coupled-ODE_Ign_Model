"""Shared Bayesian uncertainty for the current ODE3 probit model.

Based on Samuel Bennett's PR #54 (8a4aa9a). His recommended priors and
adaptive Metropolis method now use ode3_model directly, including its sixth
parameter, log_k_a, with the same prior as log_k_g. The standalone command,
dashboard exporter and report figures use this model and workbook selection.

Usage: python bayes_uncertainty_ode3.py [n_iter] [burn] [chains]
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
WORKBOOK = HERE.parent.parent / "data interrogation" / "Appendix_A_Hot_Surface_Ignition_Data (4)_6786771438545964822.xlsx"
SOURCE_PR = "https://github.com/Will-435/GAM-Logistic_Regression_Ignition_Threshold_mapping/pull/54"
SOURCE_COMMIT = "8a4aa9a66c4ed96bc6e27e7da36e078fda09cf97"
RATE_PRIOR_WIDTH = 2.0
T_G0_PRIOR_MEDIAN_S = 1.0
T_G0_PRIOR_WIDTH = 1.5
SIGMA_PRIOR_MEDIAN_K = 30.0
SIGMA_PRIOR_WIDTH = 1.0
B_PRIOR_SCALE = 2.0
N_ITER, BURN, N_CHAINS, N_DRAWS = 60000, 20000, 4, 300
UNINFORMATIVE_ROW_IDS = (1556, 1557, 1558, 1560, 1561, 1562, 1586, 1587, 1588, 1617, 1618, 1619, 1785, 1786, 1787)


def recommended_priors(names):
    """Gaussian penalty parameters; b_g is half-normal within its nonnegative bounds."""
    priors = {"log_k_s": (0.0, RATE_PRIOR_WIDTH), "log_k_g": (0.0, RATE_PRIOR_WIDTH),
              "log_k_a": (0.0, RATE_PRIOR_WIDTH),
              "log_t_g0": (np.log(T_G0_PRIOR_MEDIAN_S), T_G0_PRIOR_WIDTH),
              "log_sigma": (np.log(SIGMA_PRIOR_MEDIAN_K), SIGMA_PRIOR_WIDTH), "b_g": (0.0, B_PRIOR_SCALE)}
    return tuple(np.asarray(values) for values in zip(*(priors[name] for name in names)))


def load_trials(fuel="JP-8", excluded_rows=UNINFORMATIVE_ROW_IDS):
    """Appendix A streams at location 5, excluding baffles and the chosen workbook rows."""
    import ode3_model as ode3
    sheet = pd.read_excel(WORKBOOK, sheet_name="data")
    rows = sheet[(sheet.fuel == fuel) & (sheet.release_method == "stream") & (sheet.location == 5)
                 & (sheet.special_condition.fillna("") != "baffle test") & ~sheet.row_id.isin(excluded_rows)]
    def to_K(column):
        return (rows[column].to_numpy(dtype=float) - 32.0) * 5.0 / 9.0 + ode3.ZERO_C_IN_K
    data = {"T_s": to_K("duct_temp_f"), "T_a": to_K("vent_air_temp_f"),
            "v": rows.vent_air_velocity_ftps.to_numpy(dtype=float) * 0.3048,
            "p": rows.vent_air_press_psia.to_numpy(dtype=float) * 6.894757,
            "y": (rows.fire_ignite == "F").to_numpy(dtype=int), "mode": np.full(len(rows), "stream")}
    groups = pd.to_datetime(rows.test_date).dt.strftime("%Y-%m-%d").to_numpy()
    return data, groups, ode3.kinetics(fuel)


def implementation_fingerprint():
    """Both the physical equations and shared Bayesian implementation define the fit."""
    import ode3_model as ode3
    return hashlib.sha256(Path(__file__).read_bytes() + Path(ode3.__file__).read_bytes()).hexdigest()


def model_metadata(data, groups, kin):
    """Identify the model and exact training observations so stale exports fail clearly."""
    import ode3_model as ode3
    names, bounds, mean, sd, _ = ode3.form_setup(None)
    observations = {key: np.asarray(value).tolist() for key, value in sorted(data.items())}
    observations["test_dates"] = np.asarray(groups).tolist()
    return {"source_pr": SOURCE_PR, "source_commit": SOURCE_COMMIT, "implementation_sha256": implementation_fingerprint(),
            "data_sha256": hashlib.sha256(json.dumps(observations, sort_keys=True).encode()).hexdigest(),
            "names": names, "bounds": np.asarray(bounds).tolist(), "prior_mean": mean.tolist(), "prior_sd": sd.tolist(),
            "scenario": ode3.scenario_with_defaults(None), "kinetics": kin}


def log_post(theta, data=None, kin=None, scenario=None):
    """The bounded posterior used for MAP fitting and every Metropolis proposal."""
    import ode3_model as ode3
    if data is None:
        data, _, kin = load_trials()
    bounds = np.asarray(ode3.form_setup(scenario)[1])
    theta = np.asarray(theta)
    if not np.all(np.isfinite(theta)) or np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
        return -np.inf
    return -ode3.neg_log_posterior(theta, data, kin, scenario)


def _hessian(f, x, h=2e-3):
    n = len(x); H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.eye(n)[i]*h; ej = np.eye(n)[j]*h
            H[i, j] = H[j, i] = (f(x+ei+ej) - f(x+ei-ej) - f(x-ei+ej) + f(x-ei-ej)) / (4*h*h)
    return H

def _ess(c):
    c = c - c.mean(); n = len(c); f = np.fft.rfft(c, 2*n); a = np.fft.irfft(f*np.conj(f))[:n]; a /= a[0]; t = 0.
    for k in range(1, n-1, 2):
        s = a[k] + a[k+1]
        if s < 0: break
        t += s
    return n / (1 + 2*t)

def _rhat(chs):
    parts = [p for c in chs for p in np.array_split(c, 2)]; m = min(len(p) for p in parts)
    parts = np.array([p[:m] for p in parts]); W = parts.var(axis=1, ddof=1).mean(); B = m*parts.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((m-1)/m*W + B/m) / W))

def posterior_setup(data, kin, scenario=None):
    import ode3_model as ode3
    result = ode3.fit(data, kin, scenario)
    if not np.isfinite(result.fun):
        raise RuntimeError("ODE3 MAP fit has no finite posterior")
    H = _hessian(lambda x: ode3.neg_log_posterior(x, data, kin, scenario), result.x)
    values, vectors = np.linalg.eigh((H + H.T) / 2)
    floor = max(1e-3 * np.abs(values).max(), 1e-9)
    cov = vectors @ np.diag(1 / np.maximum(values, floor)) @ vectors.T
    return {"map": result.x, "cov": (cov + cov.T) / 2, "hessian_eigenvalues": values.tolist()}


def sample_chain(data, kin, start, cov, n_iter=N_ITER, burn=BURN, seed=7, scenario=None):
    """Sam's adaptive random-walk Metropolis; adaptation stops after burn-in."""
    if not 0 <= burn < n_iter:
        raise ValueError("Require 0 <= burn < n_iter")
    rng = np.random.default_rng(seed)
    start, cov = np.asarray(start), np.asarray(cov)
    d = len(start)
    L = np.linalg.cholesky(cov + 1e-9 * np.eye(d))
    x = start.copy()
    for _ in range(100):
        trial = start + 0.5 * L @ rng.standard_normal(d)
        if np.isfinite(log_post(trial, data, kin, scenario)):
            x = trial
            break
    cur = log_post(x, data, kin, scenario)
    if not np.isfinite(cur):
        raise ValueError("Chain start must have a finite posterior")
    shape = cov.copy()
    scale = 2.38 ** 2 / d
    hist = np.empty((n_iter, d))
    block_accepted = accepted = 0
    chol = np.linalg.cholesky(shape * scale + 1e-12 * np.eye(d))
    for i in range(n_iter):
        proposal = x + chol @ rng.standard_normal(d)
        lp = log_post(proposal, data, kin, scenario)
        if np.log(rng.random()) < lp - cur:
            x, cur = proposal, lp
            block_accepted += 1
            accepted += int(i >= burn)
        hist[i] = x
        if i < burn and (i + 1) % 500 == 0:
            if i >= 1000:
                estimate = np.cov(hist[i // 2:i + 1].T)
                if np.all(np.linalg.eigvalsh(estimate) > 0):
                    shape = 0.5 * shape + 0.5 * estimate
            scale *= np.exp(0.7 * (block_accepted / 500 - 0.23))
            block_accepted = 0
            chol = np.linalg.cholesky(shape * scale + 1e-10 * np.eye(d))
    return {"chain": hist[burn:], "acceptance": accepted / (n_iter - burn)}


def summarise_chains(chains, names, n_iter=N_ITER, burn=BURN, n_draws=N_DRAWS):
    arrays = [np.asarray(c["chain"]) for c in chains]
    pool = np.vstack(arrays)
    draws = pool[np.linspace(0, len(pool) - 1, n_draws).astype(int)]
    summary = {n: np.percentile(pool[:, i], [2.5, 50, 97.5]).tolist() for i, n in enumerate(names)}
    diagnostics = {"acceptance": [c["acceptance"] for c in chains],
                   "rhat": {n: _rhat([c[:, i] for c in arrays]) for i, n in enumerate(names)},
                   "ess": {n: float(sum(_ess(c[:, i]) for c in arrays)) for i, n in enumerate(names)},
                   "iterations": n_iter, "burn_in": burn, "chains": len(chains)}
    return draws, summary, diagnostics


def sample(n_iter=N_ITER, burn=BURN, chains=N_CHAINS, seed=100, *, data=None, kin=None,
           scenario=None, n_draws=N_DRAWS):
    import ode3_model as ode3
    if data is None:
        data, _, kin = load_trials()
    setup = posterior_setup(data, kin, scenario)
    results = [sample_chain(data, kin, setup["map"], setup["cov"], n_iter, burn, seed + c, scenario)
               for c in range(chains)]
    draws, summary, diagnostics = summarise_chains(results, ode3.form_setup(scenario)[0], n_iter, burn, n_draws)
    diagnostics["map"] = setup["map"].tolist()
    return draws, summary, diagnostics


def threshold_band(draws, P, Ta_C, U_ms, p_kPa, fuel="JP-8"):
    """Surface temperature (C) for probability P, with 2.5%, 50%, 97.5% posterior quantiles."""
    import ode3_model as ode3
    air, speed, pressure = np.broadcast_arrays(np.atleast_1d(Ta_C) + ode3.ZERO_C_IN_K,
                                              np.atleast_1d(U_ms), np.atleast_1d(p_kPa))
    temperatures = [ode3.threshold(air, speed, pressure, ode3.unpack(t), ode3.kinetics(fuel))
                    - ode3.ZERO_C_IN_K + norm.ppf(P) * np.exp(t[3]) for t in draws]
    return np.percentile(temperatures, [2.5, 50, 97.5], axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_iter", nargs="?", type=int, default=N_ITER)
    parser.add_argument("burn", nargs="?", type=int, default=BURN)
    parser.add_argument("chains", nargs="?", type=int, default=N_CHAINS)
    parser.add_argument("--exclude-rows", default=",".join(map(str, UNINFORMATIVE_ROW_IDS)))
    parser.add_argument("--out-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    data, groups, kin = load_trials(excluded_rows={int(x) for x in args.exclude_rows.split(",") if x.strip()})
    started = time.time()
    draws, summary, diagnostics = sample(args.n_iter, args.burn, args.chains, data=data, kin=kin)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "posterior_draws.npy", draws)
    (args.out_dir / "posterior_summary.json").write_text(json.dumps(
        {"summary": summary, "diagnostics": diagnostics, "model": model_metadata(data, groups, kin)}, indent=2))
    print(json.dumps(diagnostics, indent=2), f"\n{time.time() - started:.0f}s")
