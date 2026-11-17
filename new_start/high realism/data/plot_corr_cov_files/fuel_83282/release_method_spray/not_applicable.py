"""83282 spray not_applicable: pandas first; one explicit plotting function per PNG."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plot_common import (DATA, INPUT_WORKBOOK, JSON_OUTPUT, clean_trials, prepare_panels,
                         check_layout, export_selection, save_json, prepare_temperature_bubbles)

# %% 1. Read and clean with pandas, then select this apparatus/fuel/release/direction.
FUEL = '83282'
METHOD = 'spray'
DIRECTION = 'not_applicable'
OUTPUT = DATA / "output" / 'fuel_83282/release_method_spray/spray_direction_not_applicable'
df = pd.read_excel(INPUT_WORKBOOK, sheet_name="data")
df, invalid_rows = clean_trials(df)  # Only high-realism rows; measured columns preserved.
data = df.loc[(df["fuel"] == FUEL) & (df["release_method"] == METHOD) & (df["direction_group"] == DIRECTION)].copy()
rejected = invalid_rows.loc[(invalid_rows["fuel"] == FUEL) & (invalid_rows["release_method"] == METHOD)].copy()
# %% 2. Prepare all DataFrames and groups before any plotting commands.
panels = prepare_panels(data, combined=False)
review = data.loc[~data["candidate_group_eligible"]].copy()
bubble_figures = prepare_temperature_bubbles(data)
# Guard against silently omitting newly added conditions from explicit plot blocks.
check_layout(panels, '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945')




# %% Export the audit data, then run each figure explicitly.
def main():
    export_selection(data, rejected, panels, OUTPUT, [])


if __name__ == "__main__":
    main()
