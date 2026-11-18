"""Fit the original four-input logistic baseline to JP-8 injection trials."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from jp8_ode import Conditions, threshold_C


ROOT = Path(__file__).resolve().parent
FEATURES = ["air_pressure_kPa_abs", "air_velocity_m_s", "air_temperature_C", "duct_temperature_C"]


def load_trials():
    df = pd.read_csv(ROOT / "jp8_trials_review.csv")
    assert len(df) == 66 and df.fire.sum() == 26
    assert set(df.series) == {"A35", "A41", "A45", "A50", "A51"}
    df["air_pressure_kPa_abs"] = df.air_pressure_psia * 6.894757293
    df["air_velocity_m_s"] = df.air_velocity_ft_s * 0.3048
    df["air_temperature_C"] = (df.air_temp_F - 32) * 5 / 9
    df["duct_temperature_C"] = (df.duct_temp_F - 32) * 5 / 9
    return df


def fit(df):
    x = df[FEATURES].to_numpy()
    y = df.fire.to_numpy()
    groups = df.series.to_numpy()
    probabilities = np.empty(len(df))
    folds = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        model.fit(x[train], y[train])
        probabilities[test] = model.predict_proba(x[test])[:, 1]
        folds.append({"series": groups[test[0]], "n": len(test),
                      "brier": float(brier_score_loss(y[test], probabilities[test]))})
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(x, y)
    scaler, logistic = model.steps[0][1], model.steps[1][1]
    coef = logistic.coef_[0] / scaler.scale_
    intercept = logistic.intercept_[0] - np.dot(coef, scaler.mean_)
    result = {"fuel": "JP-8", "mode": "stream", "location": 5,
              "source": "INSANEDOC Appendix A per-injection OCR transcription; review CSV before reuse",
              "n": len(df), "fires": int(y.sum()), "series": folds,
              "leave_one_series_out_brier": float(brier_score_loss(y, probabilities)),
              "leave_one_series_out_log_loss": float(log_loss(y, probabilities)),
              "features": FEATURES, "raw_intercept": float(intercept),
              "raw_coefficients": dict(zip(FEATURES, map(float, coef))),
              "minimum": df[FEATURES].min().to_dict(), "maximum": df[FEATURES].max().to_dict()}
    return model, result, probabilities


def ode_conditions():
    table = pd.read_csv(ROOT / "jp8_table9_stream.csv")
    fit_rows = table[table.split.eq("fit")]
    v = fit_rows.velocity_ft_s.to_numpy() * 0.3048
    t = (fit_rows.mhsit_F.to_numpy() - 32) * 5 / 9

    def residual(z):
        c = Conditions(heat_rate_per_s=np.exp(z[0]), velocity_scale_m_s=np.exp(z[1]))
        return np.array([threshold_C(speed, c) for speed in v]) - t

    sol = least_squares(residual, np.log([0.2, 1.0]),
                        bounds=(np.log([0.002, 0.1]), np.log([5, 100])), max_nfev=120)
    if not sol.success:
        raise RuntimeError("ODE fit failed")
    return Conditions(heat_rate_per_s=np.exp(sol.x[0]), velocity_scale_m_s=np.exp(sol.x[1]))


def main():
    df = load_trials()
    model, result, oof = fit(df)
    joblib.dump(model, ROOT / "jp8_logistic.joblib")
    df.assign(held_out_probability=oof).to_csv(ROOT / "jp8_trials_with_predictions.csv", index=False)
    (ROOT / "jp8_logistic_results.json").write_text(json.dumps(result, indent=2))

    # Compare at the same nominal atmospheric conditions as Table 9.
    v = np.linspace(0, 11 * 0.3048, 120)
    p = Conditions.air_pressure_kPa_abs
    air = Conditions.air_temp_C
    b = result["raw_coefficients"]
    slope = b["duct_temperature_C"]
    if slope <= 0:
        raise RuntimeError("The fitted surface-temperature slope is not positive")
    p50 = -(result["raw_intercept"] + b["air_pressure_kPa_abs"] * p
            + b["air_velocity_m_s"] * v + b["air_temperature_C"] * air) / slope
    c = ode_conditions()
    ode = np.array([threshold_C(speed, c) for speed in v])
    table = pd.read_csv(ROOT / "jp8_table9_stream.csv")
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.plot(v, p50, lw=2.4, label="JP-8 logistic: P(Fire) = 50%")
    ax.plot(v, ode, lw=2.4, label="JP-8 ODE: induction progress = 1")
    ax.scatter(table.velocity_ft_s * 0.3048, (table.mhsit_F - 32) * 5 / 9,
               s=48, marker="x", color="black", label="Report Table 9 MHSIT")
    ax.set(xlabel="Air velocity (m/s)", ylabel="Duct temperature (°C)",
           title="JP-8 stream, location 5 | 14.4 psia, 120°F air")
    ax.grid(alpha=.25)
    ax.legend(loc="upper left")
    fig.text(.10, .015, "P50, model induction boundary and experimental MHSIT have different definitions.\n"
             "Appendix trials and Table 9 may describe overlapping experiments; this is not independent validation.",
             fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, 1))
    fig.savefig(ROOT / "jp8_logistic_vs_ode.png", dpi=190)
    plt.close(fig)
    print(json.dumps({"n": result["n"], "fires": result["fires"],
                      "LOSO_brier": result["leave_one_series_out_brier"],
                      "LOSO_log_loss": result["leave_one_series_out_log_loss"],
                      "p50_at_v0_C": float(p50[0]), "p50_at_v3.35_C": float(p50[-1]),
                      "coefficients": result["raw_coefficients"]}, indent=2))


if __name__ == "__main__":
    main()
