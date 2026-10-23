"""Reproduce the conditional JP-4 ignition-probability baseline.

Inputs: pressure, air velocity, air temperature, measured hot-surface (duct)
temperature. Outcome: per-injection Fire (1) or No Fire (0).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
FULL = ["air_pressure_kPa_abs", "air_velocity_m_s", "air_temperature_C", "duct_temperature_C"]
SIMPLE = ["duct_temperature_C"]
SERIES = ["S088", "S110", "S118", "S120", "S138", "S156"]


def fit(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(x, y)
    return model


def evaluate(df, features):
    x = df[features].to_numpy(dtype=float)
    y = df.ignition.to_numpy(dtype=int)
    oof = np.empty(len(df), dtype=float)
    folds = []
    for train_idx, test_idx in LeaveOneGroupOut().split(x, y, groups=df.series_id):
        group = str(df.iloc[test_idx[0]].series_id)
        model = fit(x[train_idx], y[train_idx])
        oof[test_idx] = model.predict_proba(x[test_idx])[:, 1]
        folds.append({"held_out_series": group, "n": len(test_idx),
                      "fires": int(y[test_idx].sum()),
                      "brier": float(brier_score_loss(y[test_idx], oof[test_idx]))})
    metrics = {"brier": float(brier_score_loss(y, oof)),
               "log_loss": float(log_loss(y, oof)),
               "roc_auc": float(roc_auc_score(y, oof)),
               "accuracy_at_0_5": float(np.mean((oof >= 0.5) == y)),
               "folds": sorted(folds, key=lambda r: r["held_out_series"])}
    return fit(x, y), metrics, oof


def main():
    df = pd.read_csv(ROOT / "selected_trials.csv")
    assert set(df.series_id) == set(SERIES)
    assert len(df) == 78 and int(df.ignition.sum()) == 27
    assert df["fluid"].eq("JP-4").all()
    assert df["apparatus"].eq("high_realism").all()
    assert df["injection_mode"].eq("stream").all()
    assert df["injection_location"].eq(5).all()
    assert df[FULL + ["ignition"]].notna().all().all()
    assert set(df.ignition) == {0, 1}
    base_model, base_result, base_oof = evaluate(df, SIMPLE)
    model, result, oof = evaluate(df, FULL)
    y = df.ignition.to_numpy(dtype=int)
    result_all = {"source": "INSANEDOC Appendix A per-injection tables; selected_trials.csv",
                  "selection": "JP-4, high_realism, stream, location 5; series S088/S110/S118/S120/S138/S156; exclude documented changed flow, clamp and baffle series",
                  "n_trials": len(df), "n_fires": int(y.sum()),
                  "n_no_fires": int(len(y)-y.sum()), "n_series": int(df.series_id.nunique()),
                  "features_in_order": FULL,
                  "target": "ignition (binary F/N)",
                  "constant_prevalence_brier_in_sample": float(brier_score_loss(y, np.repeat(y.mean(), len(y)))),
                  "surface_only_leave_one_series_out": base_result,
                  "full_leave_one_series_out": result,
                  "notes": ["Brier and log loss: lower is better; ROC AUC: higher is better.",
                            "Constant-prevalence number is descriptive in-sample, not a cross-validated baseline.",
                            "Only six experiment series. Per-injection extracted data include OCR cross-checks and have not all been visually audited.",
                            "Fluid temperature is unreported per trial, so it is not verified constant.",
                            "Duct temperature is the source-reported hot-surface proxy; distinguish its measurement site from a local ignition point."]}
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    raw_coef = classifier.coef_[0] / scaler.scale_
    raw_intercept = classifier.intercept_[0] - float(np.dot(raw_coef, scaler.mean_))
    result_all["final_fit"] = {"standardized_coefficients": classifier.coef_[0].tolist(),
                                "standardized_intercept": float(classifier.intercept_[0]),
                                "raw_unit_coefficients": dict(zip(FULL, raw_coef.tolist())),
                                "raw_unit_intercept": float(raw_intercept),
                                "equation": "P(Fire|x)=sigmoid(intercept+sum(raw_coefficient_j*x_j))",
                                "train_feature_min": df[FULL].min().to_dict(),
                                "train_feature_max": df[FULL].max().to_dict(),
                                "pressure_velocity_joint_support_is_sparse": True}
    joblib.dump(model, ROOT / "model.joblib")
    df[["test_id", "series_id", "source_pdf_page", "ignition"] + FULL].assign(
        predicted_probability=oof, surface_only_probability=base_oof
    ).to_csv(ROOT / "held_out_predictions.csv", index=False)
    (ROOT / "results.json").write_text(json.dumps(result_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": len(df), "full": result, "surface_only": base_result}, indent=2))


if __name__ == "__main__":
    main()
