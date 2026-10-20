"""Compare existing outputs from the three methods, without refitting them.

Run each model first, then: python compare_models.py
Refuses to compare runs with different held-out observations or curve settings.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from model_common import plt, RESULTS, FIGURES


def main():
    folders = [RESULTS / name for name in ["logistic", "gam", "bayesian"]]
    metrics, curves, identifiers = [], [], None
    fingerprint = None
    for folder in folders:
        meta = json.loads((folder / "metrics.json").read_text())
        test = pd.read_csv(folder / "heldout_predictions.csv").sort_values("trial_id")
        if fingerprint is not None and meta["data_sha256"] != fingerprint:
            raise ValueError("The runs use different versions of the cleaned data.")
        fingerprint = meta["data_sha256"]
        identity = list(zip(test.trial_id, test.ignition))
        if identifiers is not None and identity != identifiers:
            raise ValueError("Different held-out trials: rerun all scripts with matching --data, --fluid and --seed.")
        identifiers = identity
        metrics.append({k: meta[k] for k in ["method", "training_rows", "test_rows", "log_loss", "brier_score", "roc_auc"]})
        curves.append(pd.read_csv(folder / "probability_curves.csv"))
    for curve in curves[1:]:
        keys = ["curve_id", "plot_row", "reference_trial_id", "surface_temp_C", "scenario"]
        if not curves[0][keys].equals(curve[keys]):
            raise ValueError("Conditional curve operating points differ between model runs.")
    out = RESULTS / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    figures = FIGURES / "comparison"
    figures.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(metrics)
    table.to_csv(out / "metrics_comparison.csv", index=False)
    print(table.to_string(index=False))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    colors = ["#175b8e", "#cf6b32", "#46845e"]
    for ax, fluid in zip(axes.flat, curves[0].curve_id.unique()):
        for metric, frame, color in zip(metrics, curves, colors):
            subset = frame[frame.curve_id == fluid]
            ax.plot(subset.surface_temp_C, subset.probability, color=color, lw=2, label=metric["method"])
        reference = curves[0][curves[0].curve_id == fluid].iloc[0]
        ax.set(title=f"{fluid}\nV={reference.air_velocity_m_s:.2f} m/s, air={reference.air_temp_C:.0f} C, P={reference.air_pressure_kPa:.0f} kPa",
               xlabel="Initial surface temperature (C)", ylabel="Ignition probability", ylim=(0, 1))
        ax.grid(alpha=.15)
    for ax in list(axes.flat)[curves[0].curve_id.nunique():]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(.985, .1))
    fig.suptitle("Model comparison at identical operating conditions\nExploratory fits to provisional historical transcriptions", fontsize=13)
    fig.savefig(figures / "model_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, column, title in zip(axes, ["log_loss", "brier_score"], ["Held-out log loss (lower is better)", "Held-out Brier score (lower is better)"]):
        ax.bar(["Logistic", "GAM", "Bayesian"], table[column], color=colors)
        ax.set(title=title, ylabel=column.replace("_", " "))
    fig.savefig(figures / "validation_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
