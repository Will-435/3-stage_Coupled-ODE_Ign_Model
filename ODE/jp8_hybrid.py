"""JP-8 stream/location-5 ODE-to-probability prototype and series-wise evaluation.

Physical state: dT/dt = kh(v)*(Ts-T), dI/dt=1/tauchem(T,p).
Observation layer: P(Fire|I) = sigmoid(a + b*log(I)); b > 0.
The fitted parameters are effective, not identified physical measurements.
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from jp8_logistic import FEATURES, load_trials
from jp8_ode import E_KCAL_MOL, F_MS_ATM2, R_KCAL_MOL_K
from jp8_ode_v2 import Parameters as PriorODEParameters, fit_summary as fit_prior_ode, threshold_C as prior_ode_boundary


ROOT = Path(__file__).resolve().parent
HEATED_LENGTH_M = 22.5 * .0254  # Scenario proxy from spray analysis, not stream measurement.
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(32)
FIT_BOUNDS = [(-2.99573, 2.30259), (-2.30259, 3.40120), (-15, 15), (-2.30259, 2.30259)]
# Generic scaling anchors chosen without fitting any Table 9 point.
INITIAL = np.array([np.log(1.0), np.log(1.0), 0.0, np.log(1.0)])


def make_inputs(df):
    return np.column_stack([df.air_pressure_kPa_abs.to_numpy(),
                            df.air_velocity_m_s.to_numpy(),
                            df.air_temperature_C.to_numpy(),
                            df.duct_temperature_C.to_numpy()])


def induction_progress(x, z, length_m=HEATED_LENGTH_M):
    """Vectorized exact thermal trajectory and quadrature for chemical progress.

    x columns: absolute pressure kPa, ventilation speed m/s, ambient air C,
    duct C. Local speed and heat transfer laws are empirical closures.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    p, v, air_C, duct_C = x.T
    if length_m <= 0 or np.any(p <= 0) or np.any(v < 0):
        raise ValueError("Length and pressure must be positive; ventilation speed nonnegative")
    u_local = np.exp(z[0])
    heat0 = np.exp(z[1])
    exposure = length_m / np.hypot(v, u_local)
    heat = heat0 * np.sqrt(1 + v / 1.0)
    times = exposure[:, None] * (GAUSS_X[None, :] + 1) / 2
    temp_K = duct_C[:, None] + 273.15 + (
        air_C[:, None] - duct_C[:, None]) * np.exp(-heat[:, None] * times)
    inv_tau = (p[:, None] / 101.325) ** 2 / (F_MS_ATM2 * 1e-3) * np.exp(
        -E_KCAL_MOL / (R_KCAL_MOL_K * temp_K))
    return exposure / 2 * (inv_tau @ GAUSS_W)


def probability(x, z):
    progress = induction_progress(x, z)
    # The log transform makes the probability increase smoothly with
    # multiplicative changes in induction progress. I is strictly positive.
    return expit(z[2] + np.exp(z[3]) * np.log(np.maximum(progress, 1e-300)))


def fit_hybrid(x, y):
    """Estimate both effective physics and observation layer from training trials.

    The small penalty is an explicit stabilizer around the starting physical
    scenario, not independent evidence for its values.
    """
    y = np.asarray(y, dtype=float)

    def objective(z):
        p = np.clip(probability(x, z), 1e-12, 1 - 1e-12)
        nll = -np.mean(y * np.log(p) + (1-y) * np.log1p(-p))
        penalty = .015 * ((z[0] - INITIAL[0])**2 + (z[1] - INITIAL[1])**2)
        return nll + penalty

    result = minimize(objective, INITIAL.copy(), method="L-BFGS-B",
                      bounds=FIT_BOUNDS, options={"maxiter": 250, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Hybrid fit did not converge: {result.message}")
    return result.x


def metrics(y, p):
    return {"n": len(y), "fires": int(np.sum(y)),
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None}


def cross_validate(df):
    x = make_inputs(df)
    y = df.fire.to_numpy(dtype=int)
    groups = df.series.to_numpy()
    hybrid_oof = np.empty(len(df))
    logistic_oof = np.empty(len(df))
    folds = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        z = fit_hybrid(x[train], y[train])
        hybrid_oof[test] = probability(x[test], z)
        logistic_model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
        logistic_model.fit(x[train], y[train])
        logistic_oof[test] = logistic_model.predict_proba(x[test])[:, 1]
        folds.append({"held_out_series": str(groups[test[0]]),
                      "hybrid": metrics(y[test], hybrid_oof[test]),
                      "logistic": metrics(y[test], logistic_oof[test])})
    return hybrid_oof, logistic_oof, folds


def boundary(x_row, z):
    x_row = np.asarray(x_row, dtype=float).copy()

    def root(duct_C):
        x_row[3] = duct_C
        return float(probability(x_row, z)[0] - .5)

    if root(200) * root(1200) > 0:
        return float("nan")
    return float(brentq(root, 200, 1200))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pressure-psia", type=float, default=14.4)
    ap.add_argument("--velocity-ft-s", type=float, default=2)
    ap.add_argument("--air-temp-F", type=float, default=120)
    ap.add_argument("--duct-temp-F", type=float, default=1200)
    args = ap.parse_args()
    if args.pressure_psia <= 0 or args.velocity_ft_s < 0:
        ap.error("pressure must be positive; velocity nonnegative")
    df = load_trials()
    x = make_inputs(df)
    y = df.fire.to_numpy(dtype=int)
    hybrid_oof, logistic_oof, folds = cross_validate(df)
    z = fit_hybrid(x, y)
    operation = np.array([args.pressure_psia * 6.894757293,
                          args.velocity_ft_s * .3048,
                          (args.air_temp_F-32)*5/9,
                          (args.duct_temp_F-32)*5/9])
    # Final logistic model is fit on all records for the example only.
    baseline = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    baseline.fit(x, y)
    result = {"scope": "JP-8, high-realism stream at location 5 only",
              "physical_scenario": {"effective_length_m": HEATED_LENGTH_M,
                                    "local_speed_m_s": float(np.exp(z[0])),
                                    "zero_flow_heating_rate_s_inv": float(np.exp(z[1])),
                                    "note": "Parameters inferred jointly from outcomes and are not independently measured."},
              "observation_layer": {"intercept": float(z[2]), "slope_log_I": float(np.exp(z[3])),
                                     "I_at_p50": float(np.exp(-z[2] / np.exp(z[3]))),
                                     "equation": "P(Fire)=sigmoid(intercept+slope_log_I*log(I))"},
              "same_series_holdout": {"hybrid": metrics(y, hybrid_oof),
                                      "logistic": metrics(y, logistic_oof), "folds": folds},
              "example": {"inputs": vars(args),
                          "hybrid_progress_I": float(induction_progress(operation, z)[0]),
                          "hybrid_probability": float(probability(operation, z)[0]),
                          "logistic_probability": float(baseline.predict_proba(operation[None, :])[0, 1]),
                          "hybrid_p50_duct_C": boundary(operation, z)},
              "limits": ["Length borrowed as a scenario from the source spray analysis, not measured for stream location 5.",
                         "Effective heating and local speed are not physically identifiable from these outcomes.",
                         "The observation intercept is fitted, so the old deterministic I=1 boundary is not generally the hybrid P=50% boundary.",
                         "Five experimental series only; A45 is the sole high-pressure series.",
                         "Appendix A trial transcriptions require visual audit against the original PDF.",
                         "No Table 9 summary point is used for training or cross-validation in this hybrid comparison."]}
    (ROOT / "jp8_hybrid_results.json").write_text(json.dumps(result, indent=2))
    df.assign(hybrid_held_out_probability=hybrid_oof,
              logistic_held_out_probability=logistic_oof).to_csv(
                  ROOT / "jp8_hybrid_held_out.csv", index=False)
    (ROOT / "jp8_hybrid_parameters.json").write_text(json.dumps(
        {"length_m": HEATED_LENGTH_M, "z": z.tolist(), "features": FEATURES}, indent=2))
    joblib.dump(baseline, ROOT / "jp8_hybrid_logistic_baseline.joblib")

    # A comparable probability plot at the same nominal pressure, air temp,
    # and three tested ventilation velocities. The dashed marker comes from
    # yesterday's *separately Table-9-calibrated* deterministic v2 model,
    # not from this jointly fitted hybrid model.
    surface = np.linspace(550, 750, 250)
    fig, axs = plt.subplots(1, 3, figsize=(12.3, 4.7), sharey=True)
    prior_ode = fit_prior_ode(pd.read_csv(ROOT / "jp8_table9_stream.csv"),
                              PriorODEParameters.length_m)
    for ax, v_ft in zip(axs, [0, 2, 8]):
        scenario = np.column_stack([np.repeat(14.4*6.894757293, len(surface)),
                                    np.repeat(v_ft*.3048, len(surface)),
                                    np.repeat((120-32)*5/9, len(surface)), surface])
        ax.plot(surface, probability(scenario, z), label="ODE + calibrated probability", lw=2.3)
        ax.plot(surface, baseline.predict_proba(scenario)[:, 1], label="Logistic regression", lw=2.2)
        old_threshold = prior_ode_boundary(v_ft*.3048, (120-32)*5/9,
                                           14.4*6.894757293, prior_ode)
        ax.axvline(old_threshold, linestyle="--", linewidth=1.8, color="#292929",
                   label="Earlier ODE v2: I=1 (Table 9 fit)")
        ax.annotate(f"{old_threshold:.0f}°C", (old_threshold, .94),
                    xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color="#292929", rotation=90, va="top")
        ax.set(xlabel="Duct temperature (°C)", title=f"Velocity: {v_ft} ft/s", ylim=(0, 1))
        ax.grid(alpha=.2)
    axs[0].set_ylabel("Predicted P(Fire)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .94))
    fig.suptitle("JP-8 stream, location 5 | 14.4 psia, 120°F air", y=1.02)
    fig.text(.5, .02, "Dashed I=1 markers use the separately Table 9-fitted earlier ODE v2; they are NOT the hybrid P=50% thresholds. Neither model is engineering-validated.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .88))
    fig.savefig(ROOT / "jp8_hybrid_vs_logistic.png", dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
