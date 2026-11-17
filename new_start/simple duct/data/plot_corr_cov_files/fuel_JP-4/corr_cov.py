"""JP-4: pandas preparation first, then separate correlation/covariance blocks."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import (DATA, INPUT_WORKBOOK, AIR_TEMP, PRESSURE, clean_trials,
                         build_panels, prepare_plot_data, require_layout,
                         run_configuration, prepare_matrices)

# %% 1. Read and select this fuel, pooling every duct configuration.
FUEL = 'JP-4'
OUTPUT = DATA / "output" / f"fuel_{FUEL}" / "pooled_matrices"
df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, _ = clean_trials(df)
data = df.loc[(df["fuel"] == FUEL) & (df["test_article"] == "simple duct")].copy()

# %% 2. Calculate the matrices with pandas before drawing either graph.
variables = data[["surface_temp_c", "air_velocity_m_s", "air_temp_c", "pressure_kpa"]]
correlation = variables.corr(method="pearson")
covariance = variables.cov(ddof=1)
labels = ["Hot surface temperature (°C)", "Air velocity (m/s)",
          "Air temperature (°C)", "Tunnel pressure (kPa abs)"]


# %% GRAPH: correlation.png
def plot_JP_4_pooled_correlation():
    """Draw and save only correlation.png; every cell annotation is explicit."""
    if data.empty:
        return None
    array = correlation.to_numpy()
    limit = 1.0
    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    shown = ax.imshow(array, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(4), labels, rotation=25, ha="right")
    ax.set_yticks(range(4), labels)
    value = array[0, 0]
    ax.text(0, 0, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[0, 1]
    ax.text(1, 0, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[0, 2]
    ax.text(2, 0, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[0, 3]
    ax.text(3, 0, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 0]
    ax.text(0, 1, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 1]
    ax.text(1, 1, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 2]
    ax.text(2, 1, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 3]
    ax.text(3, 1, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 0]
    ax.text(0, 2, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 1]
    ax.text(1, 2, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 2]
    ax.text(2, 2, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 3]
    ax.text(3, 2, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 0]
    ax.text(0, 3, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 1]
    ax.text(1, 3, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 2]
    ax.text(2, 3, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 3]
    ax.text(3, 3, "n/a" if not np.isfinite(value) else f"{value:.3f}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    fig.colorbar(shown, ax=ax, shrink=0.75)
    ax.set_title(f"{FUEL}: pooled correlation matrix\nSimple duct only; all recorded duct configurations, including unspecified · n = {len(data)}")
    fig.text(0.5, 0.02, 'Pearson correlation', ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "correlation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# %% GRAPH: covariance.png
def plot_JP_4_pooled_covariance():
    """Draw and save only covariance.png; every cell annotation is explicit."""
    if data.empty:
        return None
    array = covariance.to_numpy()
    limit = max(float(np.nanmax(np.abs(array))), 1e-12)
    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    shown = ax.imshow(array, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(4), labels, rotation=25, ha="right")
    ax.set_yticks(range(4), labels)
    value = array[0, 0]
    ax.text(0, 0, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[0, 1]
    ax.text(1, 0, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[0, 2]
    ax.text(2, 0, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[0, 3]
    ax.text(3, 0, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 0]
    ax.text(0, 1, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 1]
    ax.text(1, 1, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 2]
    ax.text(2, 1, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[1, 3]
    ax.text(3, 1, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 0]
    ax.text(0, 2, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 1]
    ax.text(1, 2, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 2]
    ax.text(2, 2, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[2, 3]
    ax.text(3, 2, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 0]
    ax.text(0, 3, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 1]
    ax.text(1, 3, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 2]
    ax.text(2, 3, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    value = array[3, 3]
    ax.text(3, 3, "n/a" if not np.isfinite(value) else f"{value:.4g}", ha="center", va="center",
            color="white" if abs(value) > limit*0.6 else "black")
    fig.colorbar(shown, ax=ax, shrink=0.75)
    ax.set_title(f"{FUEL}: pooled covariance matrix\nSimple duct only; all recorded duct configurations, including unspecified · n = {len(data)}")
    fig.text(0.5, 0.02, "Sample covariance (n−1); each cell's units are the product of its axis units", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "covariance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# %% Run the two graph blocks explicitly.
def main():
    prepare_matrices(data, FUEL)
    plot_JP_4_pooled_correlation()
    plot_JP_4_pooled_covariance()


if __name__ == "__main__":
    main()
