"""
Data for the integrated dashboard: Bayesian uncertainty for the physical model (ODE3) and the comparison charts.

Writes js/data.js, read by the browser. For each fuel (JP-4 and JP-8 streams at Johnson's location 5):

1. ODE3 posterior (the physical model in the Monte Carlo rig).
   Parameters theta = [log k_s, log k_g, log t_g0, log sigma, b], ODE3's default log1p gas time.
   Posterior = ODE3's priors (log k_s, log k_g ~ N(0, 3^2), the rest flat inside ODE3's bounds) times the probit
   likelihood of every fire/no-fire trial. Sampled with adaptive random-walk Metropolis: four chains started around
   the fitted peak (spread by the Laplace Gaussian), with the Laplace (Hessian) covariance as the first proposal shape.
   During burn-in the proposal shape is re-estimated from the chain and its size is tuned towards 23% acceptance.
   This is the method of mdm3_final_optimisation/bayes_uncertainty.py, applied to ODE3. Diagnostics: acceptance,
   split R-hat (below 1.05 wanted) and effective sample size.

2. Bayesian logistic regression (Laplace), exactly as in bayes_uncertainty.py: standardised [pressure, velocity, air
   temperature, surface temperature], intercept ~ N(0, 3^2), slopes ~ N(0, 1).

3. Data support: the width of ODE3's 95% credible band on the 50% ignition temperature (MHSIT), at every trial's
   air conditions. The dashboard flags an operating point as sparse when its band is wider than at 95% of the trials.
   (The 3-variables dashboard used the spread of the log-odds, but that mostly reflects how far the surface
   temperature is from the threshold, not how much data is nearby.)

Run with --support-only to recompute only the data-support thresholds from the draws already in js/data.js.

4. Screening comparison, exactly as mdm3_final_optimisation/evaluate.py, with ODE3 as the physical model: whole test
   series (JP-4) or test dates (JP-8) held out, the 95%-target cutoff chosen inside the training groups only.
   Policies: fixed 200 C, ODE3 at 50%, logistic at 50%, ODE3 at the 95% target, logistic at the 95% target.

Run from this folder with the project venv (about 5 minutes on 14 cores):
    ../venv/bin/python export_dashboard_data.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from math import ceil  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ODE3"))
import ode3_model as ode3  # noqa: E402
import parameter_study as study  # noqa: E402

FUELS = ("JP-4", "JP-8")
N_ITER = 60000             # Metropolis iterations per chain
BURN = 20000               # burn-in (adaptation) iterations per chain
N_CHAINS = 4
N_DRAWS = 300              # thinned draws exported to the browser
TARGET = 95                # recall target for the screening cutoffs, as in the final-optimisation comparison
LOW = np.array([b[0] for b in ode3.BOUNDS_LOG])
HIGH = np.array([b[1] for b in ode3.BOUNDS_LOG])


def load(fuel: str):
    """
    Trials and groups (JP-4: test series, JP-8: test dates).
    """
    data, groups = study.load_jp4() if fuel == "JP-4" else study.load_jp8()
    return data, np.asarray(groups), ode3.kinetics(fuel)


def features(data: dict) -> np.ndarray:
    """
    Logistic inputs in SI units: pressure (Pa), velocity (m/s), air temperature (K), surface temperature (K).
    """
    return np.column_stack([data["p"] * 1e3, data["v"], data["T_a"], data["T_s"]])


# ---------------------------------------------------------------- 1. ODE3 posterior

def neg_log_post(theta, data, kin) -> float:
    if np.any(theta < LOW) or np.any(theta > HIGH):
        return np.inf
    return ode3.neg_log_posterior(theta, data, kin)


def hessian(f, x, step = 1e-3) -> np.ndarray:
    n = len(x)
    H = np.empty((n, n))
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = step
            ej[j] = step
            if i == j:
                H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / step ** 2
            else:
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * step ** 2)
    return H


def split_rhat(chains) -> float:
    parts = [p for c in chains for p in np.array_split(c, 2)]
    m = min(len(p) for p in parts)
    parts = np.array([p[:m] for p in parts])
    W = parts.var(axis = 1, ddof = 1).mean()
    B = m * parts.mean(axis = 1).var(ddof = 1)
    return float(np.sqrt(((m - 1) / m * W + B / m) / W))


def ess(chain) -> float:
    c = chain - chain.mean()
    n = len(c)
    f = np.fft.rfft(c, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    total = 0.0
    for k in range(1, n - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair < 0:
            break
        total += pair
    return float(n / (1 + 2 * total))


def chain_job(job: dict) -> dict:
    """
    One adaptive Metropolis chain for one fuel.
    """
    data, _, kin = load(job["fuel"])
    rng = np.random.default_rng(job["seed"])
    f = lambda z: neg_log_post(z, data, kin)  # noqa: E731
    d = len(job["start"])
    shape = np.asarray(job["cov"])
    # over-dispersed start: a draw from the Laplace Gaussian around the peak, kept inside the bounds
    z = np.asarray(job["start"], dtype = float)
    for _ in range(100):
        trial = rng.multivariate_normal(z, shape)
        if np.isfinite(f(trial)):
            z = trial
            break
    lp = -f(z)
    log_scale = np.log(2.38 ** 2 / d)
    chol = np.linalg.cholesky(shape * np.exp(log_scale) + np.eye(d) * 1e-10)
    out = np.empty((N_ITER, d))
    accepted = recent_accepted = 0
    for i in range(N_ITER):
        if i < BURN and i and i % 100 == 0:
            # tune the size towards 23% acceptance, and from 2000 iterations re-estimate the shape from the chain
            log_scale += (recent_accepted / 100 - 0.234) / np.sqrt(i / 100)
            recent_accepted = 0
            if i >= 2000 and i % 1000 == 0:
                shape = np.cov(out[i // 2:i].T) + np.eye(d) * 1e-8
            chol = np.linalg.cholesky(shape * np.exp(log_scale) + np.eye(d) * 1e-10)
        candidate = z + chol @ rng.standard_normal(d)
        lpc = -f(candidate)
        if np.log(rng.random()) < lpc - lp:
            z, lp = candidate, lpc
            recent_accepted += 1
            if i >= BURN:
                accepted += 1
        out[i] = z
    return {"fuel": job["fuel"], "chain": out[BURN:].tolist(), "acceptance": accepted / (N_ITER - BURN)}


def support_width_threshold(data: dict, kin: dict, thetas) -> float:
    """
    95th percentile, over the trials, of the width (K) of ODE3's 95% credible band on MHSIT at each trial's conditions.
    """
    mhsit = np.column_stack([ode3.threshold_rows(data, ode3.unpack(t), kin) for t in thetas])
    widths = np.percentile(mhsit, 97.5, axis = 1) - np.percentile(mhsit, 2.5, axis = 1)
    return float(np.percentile(widths, 95))


def refresh_support() -> None:
    """
    Recompute the data-support thresholds from the draws already in js/data.js, without rerunning the sampler.
    """
    path = HERE / "js" / "data.js"
    text = path.read_text()
    head, rest = text.split("const DATA = ", 1)
    body, tail = rest.split(";\n  root.MCI_DATA", 1)
    out = json.loads(body)
    for fuel in FUELS:
        data, _, kin = load(fuel)
        draws = out[fuel]["posterior"]["draws"][:150]
        thetas = [np.array([np.log(d["k_s"]), np.log(d["k_g"]), np.log(d["t_g0"]), np.log(d["sigma"]), d["b_g"]]) for d in draws]
        out[fuel]["posterior"]["support_sd_threshold"] = None
        out[fuel]["posterior"]["support_width_threshold_K"] = support_width_threshold(data, kin, thetas)
        print(fuel, "support threshold (K)", round(out[fuel]["posterior"]["support_width_threshold_K"], 1))
    path.write_text(head + "const DATA = " + json.dumps(out) + ";\n  root.MCI_DATA" + tail)


# ---------------------------------------------------------------- 2. Bayesian logistic (Laplace)

def bayes_logistic(x, y) -> dict:
    mean, scale = x.mean(0), x.std(0)
    X = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    precision = np.diag([1 / 9.0] + [1.0] * (X.shape[1] - 1))

    def nlp(w):
        eta = X @ w
        return -np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * w @ precision @ w

    def grad(w):
        return X.T @ (expit(X @ w) - y) + precision @ w

    w = minimize(nlp, np.zeros(X.shape[1]), jac = grad, method = "BFGS").x
    p = expit(X @ w)
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + precision)
    sd_logit = np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))
    return {"mean": mean.tolist(), "scale": scale.tolist(), "w": w.tolist(), "cov": cov.tolist(),
            "support_sd_threshold": float(np.percentile(sd_logit, 95))}


# ---------------------------------------------------------------- 4. screening comparison (as evaluate.py)

def ode_fit_job(job: dict) -> dict:
    data, groups, kin = load(job["fuel"])
    keep = ~np.isin(groups, job["excluded"])
    result = ode3.fit(ode3.subset(data, keep), kin)
    return {"fuel": job["fuel"], "excluded": job["excluded"], "theta": result.x.tolist()}


def ode_probability(theta, data, kin, mask) -> np.ndarray:
    return ode3.probability_rows(ode3.subset(data, mask), ode3.unpack(theta), kin)


def screening(fuel: str, ode_fits: dict) -> dict:
    data, groups, kin = load(fuel)
    y = data["y"]
    x = features(data)
    labels = tuple(sorted(set(groups)))
    logistic_cache = {}

    def logistic(excluded):
        if excluded not in logistic_cache:
            keep = ~np.isin(groups, excluded)
            model = make_pipeline(StandardScaler(), LogisticRegression(C = 1, max_iter = 3000))
            model.fit(x[keep], y[keep])
            logistic_cache[excluded] = model
        return logistic_cache[excluded]

    def scores(mask, excluded):
        excluded = tuple(sorted(excluded))
        return {"ode": ode_probability(ode_fits[excluded], data, kin, mask),
                "logistic": logistic(excluded).predict_proba(x[mask])[:, 1]}

    flags = {key: np.zeros(len(y), dtype = int) for key in
             ("fixed_200c", "ode_50", "logistic_50", f"ode_target{TARGET}", f"logistic_target{TARGET}")}
    held = {"ode": np.empty(len(y)), "logistic": np.empty(len(y))}
    for outer in labels:
        outer_mask = groups == outer
        inner = {"ode": [], "logistic": []}
        for other in labels:
            if other == outer:
                continue
            mask = groups == other
            for name, p in scores(mask, (outer, other)).items():
                inner[name].extend(p[y[mask] == 1])
        flags["fixed_200c"][outer_mask] = (data["T_s"][outer_mask] - ode3.ZERO_C_IN_K >= 200).astype(int)
        for name, p in scores(outer_mask, (outer,)).items():
            held[name][outer_mask] = p
            flags[f"{name}_50"][outer_mask] = (p >= 0.5).astype(int)
            ordered = np.sort(inner[name])[::-1]
            cut = float(ordered[ceil(TARGET * len(ordered) / 100) - 1])
            flags[f"{name}_target{TARGET}"][outer_mask] = (p >= cut).astype(int)
    rows = []
    labels_out = {"fixed_200c": "200 °C screen", "ode_50": "ODE3 · 50% cutoff", "logistic_50": "Logistic · 50% cutoff",
                  f"ode_target{TARGET}": f"ODE3 · {TARGET}% target", f"logistic_target{TARGET}": f"Logistic · {TARGET}% target"}
    for key, flag in flags.items():
        fire = y == 1
        rows.append({"policy": key, "label": labels_out[key], "detected": int(np.sum(fire & (flag == 1))),
                     "missed": int(np.sum(fire & (flag == 0))), "false_flags": int(np.sum(~fire & (flag == 1)))})
    brier = {name: float(np.mean((p - y) ** 2)) for name, p in held.items()}
    brier["fixed_200c"] = float(np.mean((flags["fixed_200c"] - y) ** 2))
    return {"rows": rows, "held_out_brier": brier, "trials": int(len(y)), "fires": int(y.sum()),
            "groups": len(labels), "group_kind": "test series" if fuel == "JP-4" else "test dates"}


# ---------------------------------------------------------------- main

def main() -> None:
    started = time.time()
    setup = {}
    for fuel in FUELS:
        data, groups, kin = load(fuel)
        result = ode3.fit(data, kin)
        f = lambda z: neg_log_post(z, data, kin)  # noqa: E731
        H = hessian(f, result.x)
        values, vectors = np.linalg.eigh((H + H.T) / 2)
        cov = vectors @ np.diag(1 / np.maximum(values, 1e-6 * np.abs(values).max())) @ vectors.T
        setup[fuel] = {"map": result.x, "cov": cov, "hessian_eigenvalues": values.tolist()}
        print(f"{fuel}: MAP {np.round(result.x, 4)}, Hessian eigenvalues {np.round(values, 3)}", flush = True)

    jobs = [{"fuel": fuel, "seed": 100 + 10 * i + c, "start": setup[fuel]["map"].tolist(), "cov": setup[fuel]["cov"].tolist()}
            for i, fuel in enumerate(FUELS) for c in range(N_CHAINS)]
    fit_jobs = []
    for fuel in FUELS:
        labels = sorted(set(load(fuel)[1]))
        fit_jobs += [{"fuel": fuel, "excluded": (g,)} for g in labels]
        fit_jobs += [{"fuel": fuel, "excluded": tuple(sorted(pair))} for pair in itertools.combinations(labels, 2)]
    with ProcessPoolExecutor(max_workers = os.cpu_count()) as pool:
        chain_futures = [pool.submit(chain_job, job) for job in jobs]
        fit_results = list(pool.map(ode_fit_job, fit_jobs, chunksize = 1))
        chains = [future.result() for future in chain_futures]
    print(f"chains and fold fits done in {time.time() - started:.0f} s", flush = True)

    out = {}
    for fuel in FUELS:
        data, groups, kin = load(fuel)
        mine = [c for c in chains if c["fuel"] == fuel]
        arrays = [np.asarray(c["chain"]) for c in mine]
        stacked = np.vstack(arrays)
        names = ode3.NAMES_LOG
        diagnostics = {"acceptance": [c["acceptance"] for c in mine],
                       "rhat": {n: split_rhat([a[:, i] for a in arrays]) for i, n in enumerate(names)},
                       "ess": {n: sum(ess(a[:, i]) for a in arrays) for i, n in enumerate(names)},
                       "iterations": N_ITER, "burn_in": BURN, "chains": len(arrays)}
        thin = stacked[np.linspace(0, len(stacked) - 1, N_DRAWS).astype(int)]
        draws = [{"k_s": float(np.exp(t[0])), "k_g": float(np.exp(t[1])), "t_g0": float(np.exp(t[2])),
                  "sigma": float(np.exp(t[3])), "b_g": float(t[4])} for t in thin]
        support_threshold = support_width_threshold(data, kin, thin[:150])
        x = features(data)
        fits = {r["excluded"]: r["theta"] for r in fit_results if r["fuel"] == fuel}
        out[fuel] = {
            "posterior": {"draws": draws, "map": ode3.unpack(setup[fuel]["map"]) | {"theta": setup[fuel]["map"].tolist()},
                          "diagnostics": diagnostics, "summary": {n: [float(np.percentile(stacked[:, i], q)) for q in (2.5, 50, 97.5)]
                                                                  for i, n in enumerate(names)},
                          "support_width_threshold_K": support_threshold},
            "logistic": bayes_logistic(x, data["y"].astype(float)),
            "table9": [{"velocity_m_s": v * 0.3048, "mhsit_C": (f - 32) * 5 / 9}
                       for v, f in zip(ode3.TABLE9_FT_S, ode3.TABLE9_F[fuel])],
            "trials": {"T_s_C": (data["T_s"] - ode3.ZERO_C_IN_K).round(2).tolist(), "U": data["v"].round(4).tolist(),
                       "T_a_C": (data["T_a"] - ode3.ZERO_C_IN_K).round(2).tolist(), "p_kPa": data["p"].round(2).tolist(),
                       "fire": data["y"].astype(int).tolist()},
            "screening": screening(fuel, fits),
        }
        d = diagnostics
        print(fuel, "acceptance", np.round(d["acceptance"], 3), "R-hat", {k: round(v, 3) for k, v in d["rhat"].items()},
              "ESS", {k: round(v) for k, v in d["ess"].items()}, flush = True)
        print(fuel, "screening", out[fuel]["screening"]["rows"], out[fuel]["screening"]["held_out_brier"], flush = True)

    js = ("// Written by export_dashboard_data.py. Do not edit by hand.\n"
          "(function (root) {\n  const DATA = " + json.dumps(out) + ";\n  root.MCI_DATA = DATA;\n"
          "  if (typeof module !== 'undefined' && module.exports) { module.exports = DATA; }\n"
          "})(typeof window !== 'undefined' ? window : globalThis);\n")
    (HERE / "js" / "data.js").write_text(js)
    print(f"wrote js/data.js in {time.time() - started:.0f} s")


if __name__ == "__main__":
    if "--support-only" in sys.argv:
        refresh_support()
    else:
        main()
