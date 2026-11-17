"""JP-4, with clamp (vertical): pandas preparation first; one drawing block per graph below."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_common import (DATA, INPUT_WORKBOOK, AIR_TEMP, PRESSURE, clean_trials,
                         build_panels, prepare_plot_data, require_layout,
                         run_configuration, prepare_matrices, prepare_comparison_grid)

# %% 1. Read the workbook and select this fuel and duct configuration.
FUEL = 'JP-4'
DUCT_CONFIG = 'with clamp (vertical)'
OUTPUT = DATA / "output" / f"fuel_{FUEL}" / 'duct_config_with_clamp_vertical'

df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, invalid_rows = clean_trials(df)  # Validate measurements and add SI columns.
data = df.loc[(df["fuel"] == FUEL) & (df["duct_config"] == DUCT_CONFIG)].copy()
rejected = invalid_rows.loc[
    (invalid_rows["fuel"] == FUEL) & (invalid_rows["duct_config"] == DUCT_CONFIG)
].copy()

# %% 2. Prepare matching groups once. No graphs are drawn in this section.
# Group by report-guided nominal settings. clean_trials adds the nominal columns without changing measured values.
# One combined image: nominal-pressure columns, heating/held-condition rows.
pressure_grid = prepare_comparison_grid(data, PRESSURE, plt.get_cmap("Blues"))
air_temperature_grid = prepare_comparison_grid(data, AIR_TEMP, plt.get_cmap("Reds"))
pressure_panels = pressure_grid["panels"]
air_temperature_panels = air_temperature_grid["panels"]
require_layout(air_temperature_panels, ())
if (pressure_grid["nrows"], pressure_grid["ncols"]) != (0, 0):
    raise ValueError("Comparison grid changed; extend the explicit plot blocks for the new rows/pressure columns.")


# No matching data for this combination: there are no plotting blocks.


# %% Run the blocks explicitly and write the supporting JSON data.
def main():
    summary = run_configuration(data, rejected, FUEL, DUCT_CONFIG, [])
    return summary


if __name__ == "__main__":
    main()
