"""83282: pandas preparation first, then separate correlation/covariance blocks."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import DATA, INPUT_WORKBOOK, clean_trials, export_matrices

# %% 1. Read and select this fuel, pooling every duct configuration.
FUEL = '83282'
OUTPUT = DATA / "output" / f"fuel_{FUEL}" / "pooled_matrices"
df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, _ = clean_trials(df)
data = df.loc[(df["fuel"] == FUEL) & (df["test_article"] == "high realism")].copy()

# %% 2. Calculate the matrices with pandas before drawing either graph.
variables = data[["surface_temp_c", "air_velocity_m_s", "air_temp_c", "pressure_kpa"]]
correlation = variables.corr(method="pearson")
covariance = variables.cov(ddof=1)
labels = ["Hot surface temperature (°C)", "Air velocity (m/s)",
          "Air temperature (°C)", "Tunnel pressure (kPa abs)"]


# %% Export numeric matrices only; bubble plots are the retained PNG format.
def main():
    export_matrices(data, OUTPUT, correlation, covariance)


if __name__ == "__main__":
    main()
