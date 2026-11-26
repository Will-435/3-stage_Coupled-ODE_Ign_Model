"""
Bayesian uncertainty for the final JP-8 model (mdm3_final_optimisation).

Put this file in the mdm3_final_optimisation folder (or pass --folder) and run:

    python bayes_uncertainty.py
    python bayes_uncertainty.py --point surface_C=650,air_C=48.9,velocity_m_s=0.61,pressure_kPa=99.3

It reads data/trials.csv and data/calibration_results.json and changes nothing in the repo.
Outputs go to ./bayes_output/ (figures, CSV bands, posterior JSON).

WHAT IT DOES
------------
Both final-model engines get a posterior over their parameters, so every prediction comes with a credible band.

1. Logistic regression.  P = sigmoid(w0 + w . standardised inputs)
   Prior: w0 ~ N(0, 3^2), slopes ~ N(0, 1^2)  (slope prior = scikit-learn's C = 1 used in export_model.py).
   Posterior: Laplace approximation, N(w_hat, (X'WX + Lambda)^-1).
   Because log-odds are linear in w, the band is exact:  sigmoid(mu +/- 1.96 s),  s^2 = phi' Sigma phi.

2. ODE + probability layer.  P = sigmoid(a + b * log I_exit(x; k1, k2_ref, u_loc)), b = exp(z4)
   Five parameters z = [log k1, log k2_ref, log u_loc, a, log b], the same ones train.py fits.
   Prior: the same ridge penalty train.py uses (so the posterior peak reproduces train.py's fit), written as a Gaussian,
   plus a weak N(0, 5^2) on `a` (train.py leaves it unpenalised; this only keeps the Hessian well-posed).
   Posterior: sampled with Metropolis MCMC (the exact posterior, up to Monte-Carlo error), using the Laplace
   Gaussian only as the proposal shape. The Laplace approximation is also computed and compared, because for a
   nonlinear model it can be a poor fit (on the final JP-8 data it is: the posterior is skewed, see the printout).
   P is not linear in z, so bands come from pushing posterior draws through the model and taking percentiles.
   Use --mcmc-iters 0 to fall back to Laplace draws (faster, less trustworthy).

Bands are PARAMETER (epistemic) uncertainty only. They do not include measurement error in the inputs, model
misspecification, or the trial-to-trial randomness that P itself already expresses.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

# --- constants copied from train.py (the final model) -------------------------------------------------------------
NODES, WEIGHTS = np.polynomial.legendre.leggauss(96)
L_PATH = 0.5715                      # legacy scenario proxy heated length (m)
E_ACT, R_GAS, TAU = 158155.2, 8.314462618, 1.68e-11
BOUNDS = [(np.log(.03), np.log(100)), (np.log(.001), np.log(100)), (np.log(.02), np.log(5)),
          (-30, 30), (np.log(.01), np.log(10))]
ANCHOR = np.log([3., .5, .2])
PARAM_NAMES = ["log k1", "log k2_ref", "log u_loc", "a (prob. intercept)", "log b (prob. slope)"]
FT, PSI = 0.3048, 6894.757293
FEATURES = ["pressure_Pa", "velocity_m_s", "air_K", "surface_K"]
LEVEL = 0.95
Z975 = 1.959963984540054


# =================================================================================================================
# Data
# =================================================================================================================
def load_trials(folder: Path):
    df = pd.read_csv(folder / "data" / "trials.csv")
    x = np.column_stack([df.air_pressure_psia * PSI, df.air_velocity_ft_s * FT,
                         (df.air_temp_F - 32) * 5 / 9 + 273.15, (df.duct_temp_F - 32) * 5 / 9 + 273.15])
    return df, x, df.fire.to_numpy(float)


# =================================================================================================================
# 1. Bayesian logistic regression (Laplace)
# =================================================================================================================
class BayesianLogistic:
    def __init__(self, prior_sd=1.0, intercept_sd=3.0):
        self.prior_sd, self.intercept_sd = prior_sd, intercept_sd

    def design(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        return np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])

    def fit(self, x, y):
        self.mean, self.std = x.mean(0), x.std(0)
        X = self.design(x)
        k = X.shape[1]
        self.precision = np.diag([1 / self.intercept_sd ** 2] + [1 / self.prior_sd ** 2] * (k - 1))

        def nlp(w):
            eta = X @ w
            return -np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * w @ self.precision @ w

        def grad(w):
            return X.T @ (expit(X @ w) - y) + self.precision @ w

        self.w = minimize(nlp, np.zeros(k), jac=grad, method="BFGS").x
        p = expit(X @ self.w)
        self.cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + self.precision)
        return self

    def logit_mean_sd(self, x):
        X = self.design(x)
        return X @ self.w, np.sqrt(np.einsum("ij,jk,ik->i", X, self.cov, X))

    def probability(self, x, level=LEVEL):
        mu, s = self.logit_mean_sd(x)
        z = 1.959963984540054 if level == 0.95 else __import__("scipy.stats").stats.norm.ppf(0.5 + level / 2)
        return {"median": expit(mu), "lower": expit(mu - z * s), "upper": expit(mu + z * s), "sd_logit": s}

    def draws(self, n, rng):
        """Coefficients in raw units: intercepts (n,), coefficients (n, 4)."""
        w = rng.multivariate_normal(self.w, self.cov, n)
        coef = w[:, 1:] / self.std
        return w[:, 0] - coef @ self.mean, coef


# =================================================================================================================
# 2. Bayesian ODE + probability layer
# =================================================================================================================
def log_I(x, z, order=96):
    """log of the induction integral at the exit of the heated region (identical to train.py)."""
    pressure, v, air, surface = np.asarray(x, float).T
    k1, kref, u = np.exp(z[:3])
    k2 = kref * np.sqrt(v / 1.)
    residence = L_PATH / np.hypot(v, u)
    eq = (k1 * surface + k2 * air) / (k1 + k2)
    times = residence[:, None] * (NODES + 1) / 2
    T = eq[:, None] + (air - eq)[:, None] * np.exp(-(k1 + k2)[:, None] * times)
    return np.log(residence / 2) + logsumexp(
        np.log(WEIGHTS) - np.log(TAU) + 2 * np.log(pressure / 101325)[:, None] - E_ACT / (R_GAS * T), axis=1)


def ode_eta(x, z):
    return z[3] + np.exp(z[4]) * log_I(x, z)


class BayesianODE:
    LOW = np.array([b[0] for b in BOUNDS])
    HIGH = np.array([b[1] for b in BOUNDS])

    def __init__(self, x, y):
        self.x, self.y, n = x, y, len(y)
        # train.py minimises MEAN loss + .01*sum((z[:3]-ANCHOR)^2) + .005*z4^2. Times n, that is a Gaussian prior
        # with precision 2*.01*n on z[:3] and .01*n on z4. Weak N(0,5^2) on `a`.
        self.prior_centre = np.r_[ANCHOR, 0., 0.]
        self.prior_precision = np.array([.02 * n] * 3 + [1 / 25., .01 * n])

    def nlp(self, z):
        if np.any(z < self.LOW) or np.any(z > self.HIGH):
            return 1e100
        eta = ode_eta(self.x, z)
        return float(-np.sum(self.y * eta - np.logaddexp(0, eta))
                     + 0.5 * np.sum(self.prior_precision * (z - self.prior_centre) ** 2))

    def fit(self, start=None, n_extra_starts=4, seed=19):
        rng = np.random.default_rng(seed)
        base = np.r_[ANCHOR, 0., 0.] if start is None else np.asarray(start, float)
        starts = [base] + [base + np.r_[rng.normal(0, .3, 3), rng.normal(0, .3), rng.normal(0, .2)]
                           for _ in range(n_extra_starts)]
        fits = [minimize(self.nlp, s, method="L-BFGS-B", bounds=BOUNDS, options={"maxiter": 800, "ftol": 1e-12})
                for s in starts]
        best = min(fits, key=lambda r: r.fun)
        self.z_map = best.x
        self.on_bound = [PARAM_NAMES[i] for i in range(5)
                         if min(self.z_map[i] - self.LOW[i], self.HIGH[i] - self.z_map[i]) < 0.01]
        return self

    def hessian(self, h=1e-3):
        z, n = self.z_map, 5
        H = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
                H[i, j] = (self.nlp(z + ei + ej) - self.nlp(z + ei - ej)
                           - self.nlp(z - ei + ej) + self.nlp(z - ei - ej)) / (4 * h * h)
        return (H + H.T) / 2

    def laplace(self):
        H = self.hessian()
        vals, vecs = np.linalg.eigh(H)
        self.hessian_eigenvalues = vals
        floored = np.maximum(vals, 1e-8 * np.abs(vals).max())
        self.cov = vecs @ np.diag(1 / floored) @ vecs.T
        self.cov = (self.cov + self.cov.T) / 2
        return self

    def laplace_draws(self, n, rng):
        d = rng.multivariate_normal(self.z_map, self.cov, 20 * n)
        keep = d[np.all((d >= self.LOW) & (d <= self.HIGH), axis=1)]
        self.laplace_acceptance = len(keep) / len(d)
        return keep[:n]

    def mcmc(self, n_iter, rng, start=None):
        """Random-walk Metropolis with the Laplace covariance as the proposal shape."""
        chol = np.linalg.cholesky(self.cov * (2.38 ** 2 / 5))
        z = self.z_map.copy() if start is None else start.copy()
        lp = -self.nlp(z)
        out, accepted = np.empty((n_iter, 5)), 0
        for i in range(n_iter):
            prop = z + chol @ rng.standard_normal(5)
            lpp = -self.nlp(prop)
            if np.log(rng.random()) < lpp - lp:
                z, lp, accepted = prop, lpp, accepted + 1
            out[i] = z
        return out, accepted / n_iter


def ess(chain):
    """Effective sample size of one 1-D chain (Geyer initial positive sequence)."""
    c = chain - chain.mean()
    n = len(c)
    f = np.fft.rfft(c, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    total = 0.
    for k in range(1, n - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair < 0:
            break
        total += pair
    return n / (1 + 2 * total)


def split_rhat(chains):
    """Split R-hat for a list of 1-D chains of equal length."""
    parts = [p for c in chains for p in np.array_split(c, 2)]
    m = min(len(p) for p in parts)
    parts = np.array([p[:m] for p in parts])
    W = parts.var(axis=1, ddof=1).mean()
    B = m * parts.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((m - 1) / m * W + B / m) / W))


# =================================================================================================================
# Predictions from draws
# =================================================================================================================
def ode_eta_draws(points, zs):
    """log-odds for each point (rows) under each parameter draw (columns)."""
    return np.column_stack([ode_eta(points, z) for z in zs])


def band(matrix, level=LEVEL):
    lo, med, hi = np.percentile(matrix, [50 * (1 - level), 50, 50 * (1 + level)], axis=1)
    return lo, med, hi


def make_points(pressure_Pa, v_m_s, air_K, surface_K):
    n = max(np.size(v_m_s), np.size(surface_K))
    return np.column_stack([np.full(n, pressure_Pa) if np.size(pressure_Pa) == 1 else pressure_Pa,
                            np.broadcast_to(v_m_s, n), np.full(n, air_K), np.broadcast_to(surface_K, n)])


def ode_crossing(zs, velocities_m_s, pressure_Pa, air_K, target_logit, grid_C):
    """Surface temperature (C) where each draw's log-odds equals target_logit, per velocity: (n_v, n_draws).
    Draws that cross outside the grid are clipped to its ends (censored)."""
    nv, nt = len(velocities_m_s), len(grid_C)
    pts = np.column_stack([np.full(nv * nt, pressure_Pa), np.repeat(velocities_m_s, nt),
                           np.full(nv * nt, air_K), np.tile(grid_C + 273.15, nv)])
    out = np.full((nv, len(zs)), np.nan)
    rows = np.arange(nv)
    for k, z in enumerate(zs):
        f = ode_eta(pts, z).reshape(nv, nt) - target_logit
        ge = f >= 0
        first = ge.argmax(axis=1)
        ok = ge.any(axis=1) & (first > 0)
        i = np.where(ok, first, 1)
        f0, f1 = f[rows, i - 1], f[rows, i]
        t = grid_C[i - 1] + (grid_C[i] - grid_C[i - 1]) * (-f0) / (f1 - f0)
        # Censor instead of dropping: a draw that is already above the target at the lowest grid temperature is
        # clipped to grid_C[0]; one that never reaches it is clipped to grid_C[-1]. Dropping them would bias the
        # band edges, and the low edge is the conservative design temperature.
        t = np.where(~ge.any(axis=1), grid_C[-1], np.where(ge[:, 0], grid_C[0], t))
        out[:, k] = t
    return out


def logistic_crossing(lr_draws, velocities_m_s, pressure_Pa, air_K, target_logit):
    intercepts, coef = lr_draws
    base = intercepts[None, :] + coef[:, 0][None, :] * pressure_Pa + coef[:, 2][None, :] * air_K \
        + coef[:, 1][None, :] * np.asarray(velocities_m_s)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (target_logit - base) / coef[:, 3][None, :] - 273.15
    t[:, coef[:, 3] <= 0] = np.nan
    return t


def pct(matrix, level=LEVEL):
    return np.nanpercentile(matrix, [50 * (1 - level), 50, 50 * (1 + level)], axis=1)


# =================================================================================================================
# Orchestration
# =================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=".", help="mdm3_final_optimisation folder (contains data/)")
    ap.add_argument("--out", default="bayes_output")
    ap.add_argument("--n-draws", type=int, default=2000)
    ap.add_argument("--mcmc-iters", type=int, default=50000, help="iterations per chain; 0 = Laplace draws only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--point", default=None, help="e.g. surface_C=650,air_C=48.9,velocity_m_s=0.61,pressure_kPa=99.3")
    a = ap.parse_args()

    folder, out = Path(a.folder).resolve(), Path(a.out)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    df, x, y = load_trials(folder)
    print(f"{len(y)} trials, {int(y.sum())} fires")

    # ---- logistic ------------------------------------------------------------------------------------------
    lr = BayesianLogistic().fit(x, y)
    lr_draws = lr.draws(a.n_draws, rng)

    # ---- ODE -----------------------------------------------------------------------------------------------
    start = None
    cal = folder / "data" / "calibration_results.json"
    if cal.exists():
        start = json.loads(cal.read_text())["z"]
    ode = BayesianODE(x, y).fit(start).laplace()
    print("\nODE posterior peak (MAP):")
    sd_lap = np.sqrt(np.diag(ode.cov))
    for i, nme in enumerate(PARAM_NAMES):
        print(f"  {nme:22s} {ode.z_map[i]: .4f}   Laplace sd {sd_lap[i]:.4f}   (prior sd {1 / np.sqrt(ode.prior_precision[i]):.2f})")
    print("  Hessian eigenvalues (tiny/negative = poorly determined direction):", np.round(ode.hessian_eigenvalues, 3))
    if ode.on_bound:
        print("  WARNING: parameter(s) on a fitting bound, so Laplace uncertainty is unreliable:", ode.on_bound)
    zs = ode.laplace_draws(a.n_draws, rng)
    print(f"  Laplace draws inside the parameter bounds: {ode.laplace_acceptance:.1%}")

    chains = None
    if a.mcmc_iters > 0:
        print(f"\nMetropolis check ({a.mcmc_iters} iterations x 2 chains) ...")
        c1, acc1 = ode.mcmc(a.mcmc_iters, rng)
        c2, acc2 = ode.mcmc(a.mcmc_iters, rng, start=zs[0])
        burn = a.mcmc_iters // 5
        c1, c2 = c1[burn:], c2[burn:]
        chains = np.vstack([c1, c2])
        print(f"  acceptance {acc1:.2f}/{acc2:.2f}  (0.2-0.4 is healthy)")
        print(f"  {'parameter':22s} {'R-hat':>6s} {'ESS':>7s} {'MCMC mean':>10s} {'MCMC sd':>8s} {'Laplace sd':>10s}")
        for i, nme in enumerate(PARAM_NAMES):
            print(f"  {nme:22s} {split_rhat([c1[:, i], c2[:, i]]):6.3f} {ess(c1[:, i]) + ess(c2[:, i]):7.0f} "
                  f"{chains[:, i].mean():10.3f} {chains[:, i].std():8.3f} {sd_lap[i]:10.3f}")
        print("  R-hat > 1.05 or ESS < ~400 means the chain needs to be longer (--mcmc-iters).")
        mc_zs = chains[np.linspace(0, len(chains) - 1, min(a.n_draws, len(chains))).astype(int)]
    else:
        mc_zs = None
    primary = mc_zs if mc_zs is not None else zs
    method = "MCMC (exact posterior)" if mc_zs is not None else "Laplace"
    print(f"\nODE bands below use: {method}")

    # ---- probability bands: the same three panels as train.py ------------------------------------------------
    p_Pa, air_K = 14.4 * PSI, (120 - 32) * 5 / 9 + 273.15
    temps_C = np.linspace(550, 800, 126)
    panel_v_ft = [0, 2, 8]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, vft in zip(axes, panel_v_ft):
        pts = make_points(p_Pa, vft * FT, air_K, temps_C + 273.15)
        lo, med, hi = band(expit(ode_eta_draws(pts, primary)))
        ax.fill_between(temps_C, lo, hi, color="tab:orange", alpha=.25)
        ax.plot(temps_C, med, color="tab:orange", lw=2, label=f"ODE + probability (95% band, {method.split()[0]})")
        if mc_zs is not None:
            llo, lmed, lhi = band(expit(ode_eta_draws(pts, zs)))
            ax.plot(temps_C, llo, "--", color="tab:red", lw=.9, label="ODE, Laplace-Gaussian edges (for comparison)")
            ax.plot(temps_C, lhi, "--", color="tab:red", lw=.9)
            band_gap = float(max(np.abs(llo - lo).max(), np.abs(lhi - hi).max()))
        else:
            band_gap = np.nan
        r = lr.probability(pts)
        ax.fill_between(temps_C, r["lower"], r["upper"], color="tab:blue", alpha=.2)
        ax.plot(temps_C, r["median"], color="tab:blue", lw=2, label="Bayesian logistic (95% band)")
        near = df[abs(df.air_velocity_ft_s - vft) < 1]
        ax.scatter((near.duct_temp_F - 32) * 5 / 9, near.fire + rng.uniform(-.02, .02, len(near)), s=10, c="k", alpha=.4,
                   label="trials within 1 ft/s")
        ax.set(title=f"{vft} ft/s", xlabel="Duct surface temperature (C)", ylim=(-.05, 1.05))
        ax.grid(alpha=.25)
        for t, a1, b1, c1_, d1, e1, f1 in zip(temps_C, lo, med, hi, r["lower"], r["median"], r["upper"]):
            rows.append([vft, t, a1, b1, c1_, d1, e1, f1])
        print(f"  {vft} ft/s: max |Laplace - exact| band-edge difference in P = {band_gap:.3f}")
    axes[0].set_ylabel("Probability of ignition")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("JP-8 stream, location 5 | 14.4 psia, 120 F air | shaded = 95% credible band (parameter uncertainty only)")
    fig.tight_layout()
    fig.savefig(out / "probability_bands.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(rows, columns=["v_ft_s", "surface_C", "ode_lo", "ode_median", "ode_hi", "logistic_lo",
                                "logistic_median", "logistic_hi"]).to_csv(out / "probability_bands.csv", index=False)

    # ---- ignition line (surface temperature for a target P) with credible band --------------------------------
    v_ft = np.linspace(0, df.air_velocity_ft_s.max(), 15)
    v_m = v_ft * FT
    grid_C = np.arange(100., 1500., 5.)
    n_line = min(len(primary), 400)
    line_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, target in zip(axes, [.5, .1, .01]):
        tl = logit(target)
        o = pct(ode_crossing(primary[:n_line], v_m, p_Pa, air_K, tl, grid_C))
        l = pct(logistic_crossing(lr_draws, v_m, p_Pa, air_K, tl))
        ax.fill_between(v_ft, o[0], o[2], color="tab:orange", alpha=.25)
        ax.plot(v_ft, o[1], color="tab:orange", lw=2, label="ODE + probability")
        ax.fill_between(v_ft, l[0], l[2], color="tab:blue", alpha=.2)
        ax.plot(v_ft, l[1], color="tab:blue", lw=2, label="Bayesian logistic")
        ax.axhline(200, color=".4", ls=":", lw=1, label="fixed 200 C baseline")
        ax.set(title=f"Surface temperature for P = {target:.0%}", xlabel="Air velocity (ft/s)")
        ax.grid(alpha=.25)
        for i, v in enumerate(v_ft):
            line_rows.append([target, v, *o[:, i], *l[:, i]])
    axes[0].set_ylabel("Surface temperature (C)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Ignition lines with 95% credible band (lower edge = conservative design temperature)")
    fig.tight_layout()
    fig.savefig(out / "ignition_line_bands.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(line_rows, columns=["target_P", "v_ft_s", "ode_T_lo", "ode_T_median", "ode_T_hi",
                                     "logistic_T_lo", "logistic_T_median", "logistic_T_hi"]).to_csv(
        out / "ignition_line_bands.csv", index=False)

    # ---- data-support flag (sd of log-odds, as in the 3-variables dashboard) ----------------------------------
    sd_train_lr = lr.logit_mean_sd(x)[1]
    sd_train_ode = ode_eta_draws(x, primary[:500]).std(axis=1)
    thr_lr, thr_ode = np.percentile(sd_train_lr, 95), np.percentile(sd_train_ode, 95)

    posterior = {
        "note": "Parameter uncertainty only. ODE draws are " + method + ", evenly thinned.",
        "logistic": {"mean": lr.mean.tolist(), "scale": lr.std.tolist(), "w_map": lr.w.tolist(),
                     "covariance": lr.cov.tolist(), "support_sd_threshold_95pct": float(thr_lr)},
        "ode": {"parameter_names": PARAM_NAMES, "z_map": ode.z_map.tolist(), "covariance": ode.cov.tolist(),
                "draws": primary[np.linspace(0, len(primary) - 1, 500).astype(int)].tolist(), "support_sd_threshold_95pct": float(thr_ode),
                "hessian_eigenvalues": ode.hessian_eigenvalues.tolist(), "on_bound": ode.on_bound},
        "mcmc": None if chains is None else {"mean": chains.mean(0).tolist(), "sd": chains.std(0).tolist()}}
    (out / "bayes_posterior.json").write_text(json.dumps(posterior, indent=2))

    # ---- optional single-point query --------------------------------------------------------------------------
    if a.point:
        q = dict(kv.split("=") for kv in a.point.split(","))
        q = {k: float(v) for k, v in q.items()}
        pt = make_points(q["pressure_kPa"] * 1000, q["velocity_m_s"], q["air_C"] + 273.15, q["surface_C"] + 273.15)
        r = lr.probability(pt)
        eo = ode_eta_draws(pt, primary)
        plo, pmed, phi = band(expit(eo))
        sd_o = float(eo.std())
        print(f"\nPoint {q}")
        print(f"  Bayesian logistic: P = {r['median'][0]:.3f}, 95% interval [{r['lower'][0]:.3f}, {r['upper'][0]:.3f}], "
              f"sd(log-odds) {r['sd_logit'][0]:.2f} ({'SPARSE' if r['sd_logit'][0] > thr_lr else 'supported'}; threshold {thr_lr:.2f})")
        print(f"  ODE + probability: P = {pmed[0]:.3f}, 95% interval [{plo[0]:.3f}, {phi[0]:.3f}], "
              f"sd(log-odds) {sd_o:.2f} ({'SPARSE' if sd_o > thr_ode else 'supported'}; threshold {thr_ode:.2f})")

    print(f"\nWrote figures, CSVs and bayes_posterior.json to {out.resolve()}")


if __name__ == "__main__":
    main()
