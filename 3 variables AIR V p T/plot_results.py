"""Produce a plot of held-out prediction quality and conditional curves."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


R = Path(__file__).resolve().parent
d = pd.read_csv(R / "held_out_predictions.csv")
model = joblib.load(R / "model.joblib")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

# Each point is an out-of-series prediction (not the final model's training fit).
pred = d.predicted_probability.to_numpy()
y = d.ignition.to_numpy()
edges = np.linspace(0, 1, 6)
for i in range(5):
    select = (pred >= edges[i]) & ((pred < edges[i+1]) if i < 4 else (pred <= edges[i+1]))
    if select.sum():
        axes[0].scatter(pred[select].mean(), y[select].mean(), s=25+select.sum()*11,
                        color="#23649f", edgecolor="white", linewidth=1)
        axes[0].annotate(str(select.sum()), (pred[select].mean(), y[select].mean()),
                         xytext=(5, 5), textcoords="offset points", fontsize=9)
axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
            ylabel="Observed fraction igniting", title="Leave-one-series-out predictions")
axes[0].text(.03, .96, "Numbers = trials per bin\nOnly 6 series / 78 trials",
             transform=axes[0].transAxes, va="top", fontsize=9)

# Conditional illustration at a configuration represented by selected data.
temperature = np.linspace(585, 735, 120)
for velocity, label, color in [(0.0, "v = 0 m/s", "#25677e"),
                               (0.61, "v = 0.61 m/s", "#db7c26"),
                               (2.4, "v = 2.4 m/s", "#962c46")]:
    x = np.column_stack([np.full(len(temperature), 99.0),
                         np.full(len(temperature), velocity),
                         np.full(len(temperature), 70.0), temperature])
    axes[1].plot(temperature, model.predict_proba(x)[:, 1], label=label, color=color, lw=2)
axes[1].set(xlabel="Reported duct / hot-surface temperature (°C)",
            ylabel="Predicted P(Fire)", ylim=(0, 1),
            title="Example: pressure 99 kPa, air 70°C")
axes[1].legend(frameon=False)
fig.suptitle("JP-4 stream, high-realism test, leakage location 5", fontsize=12)
fig.savefig(R / "model_overview.png", dpi=180)
print(R / "model_overview.png")
