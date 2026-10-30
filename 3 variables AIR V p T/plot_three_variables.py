"""Plot the selected air conditions, coloured by predicted ignition probability."""

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
FEATURES = [
    "air_pressure_kPa_abs",
    "air_velocity_m_s",
    "air_temperature_C",
    "duct_temperature_C",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--surface-temp",
        type=float,
        default=660.0,
        help="Duct temperature in °C, held fixed for the plot (default: 660)",
    )
    args = parser.parse_args()

    trials = pd.read_csv(ROOT / "selected_trials.csv")
    lower = trials.duct_temperature_C.min()
    upper = trials.duct_temperature_C.max()
    if not lower <= args.surface_temp <= upper:
        parser.error(
            f"Surface temperature must stay within observed range: "
            f"{lower:.1f} to {upper:.1f} °C"
        )

    x = trials[FEATURES].to_numpy(dtype=float)
    x[:, 3] = args.surface_temp
    model = joblib.load(ROOT / "model.joblib")
    probability = model.predict_proba(x)[:, 1]

    pressure = x[:, 0]
    velocity = x[:, 1]
    air_temp = x[:, 2]

    fig = plt.figure(figsize=(10, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    dots = ax.scatter(
        pressure,
        velocity,
        air_temp,
        c=probability,
        cmap="viridis",
        vmin=0,
        vmax=1,
        s=52,
        edgecolors="#222222",
        linewidths=0.3,
        depthshade=False,
    )
    ax.set_xlabel("Air pressure (kPa abs)", labelpad=10)
    ax.set_ylabel("Air velocity (m/s)", labelpad=11)
    ax.set_zlabel("Air temperature (°C)", labelpad=12)
    ax.set_xlim(30, 145)
    ax.set_ylim(-0.2, 3.7)
    ax.set_zlim(10, 320)
    ax.view_init(elev=22, azim=-64)

    colorbar = fig.colorbar(dots, ax=ax, shrink=0.68, pad=0.11)
    colorbar.set_label("Predicted P(Fire)")
    fig.suptitle("JP-4 stream at location 5", fontsize=14)
    fig.text(
        0.5,
        0.025,
        f"Dots: air conditions in the selected tests. Duct temperature fixed at "
        f"{args.surface_temp:g}°C. Colour: predicted probability, not observed frequency.",
        ha="center",
        fontsize=9,
    )
    output = ROOT / "three_variables_probability.png"
    fig.savefig(output, dpi=190, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
