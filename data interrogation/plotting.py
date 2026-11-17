"""
Plots the nominal groups found by nominal_values.py.

1. nominal_groups_1d.png: for each varied ventilation variable, every injection's measured value on a single axis,
   coloured by its nominal group and labelled with the group's nominal integer. The vertical spread is random jitter
   so that overlapping points stay visible; it has no meaning.
2. independent_pairs.png: the three variables in pairs, one point per run at its nominal values (marker area grows
   with the number of runs at that combination), with a least-squares line and Pearson r. A run is the experimental
   unit: one step-down search at fixed set points.
Also writes output/numerical/independent_pairs_regression.csv (slope, intercept, r per pair) and
output/numerical/nominal_combinations.csv (runs at every tested combination of nominal values). The second shows
dependence that r misses: a variable can be tied to another without lying on a straight line.

Usage, from this folder, after nominal_values.py:  python plotting.py
Writes PNG and SVG versions of both figures to output/visual/.
"""

from itertools import combinations
from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "data-interrogation-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nominal_values import DOCUMENTED_LEVELS, GROUPS_FILE, OUTPUT_FOLDER, ROWS_FILE, VARIABLE_NAMES


VISUAL_FOLDER = Path(__file__).resolve().parent / "output" / "visual"
SEED = 7
JITTER = 0.35
POINT_SIZE = 9
POINT_ALPHA = 0.45
RUN_MARKER_BASE = 18
RUN_MARKER_PER_RUN = 9
DPI = 160
ONE_D_SIZE = (10, 7.5)
PAIRS_SIZE = (14, 4.6)
LABEL_HEIGHT = 0.55
LABEL_STAGGER = 0.35
GROUP_COLOURS = plt.get_cmap("tab10").colors
LINE_COLOUR = "#c0392b"
MEASURED_COLOUR = "#9aa3b2"


def save(figure, name: str) -> None:
    """
    Writes a figure as PNG and SVG to the visual output folder.

    INPUTS:
        * figure: matplotlib Figure
        * name: file name without extension

    OUTPUTS:
        * none, writes files
    """
    VISUAL_FOLDER.mkdir(parents = True, exist_ok = True)
    for extension in ["png", "svg"]:
        figure.savefig(VISUAL_FOLDER / f"{name}.{extension}", dpi = DPI, bbox_inches = "tight")
    plt.close(figure)


def plot_one_dimensional(rows: pd.DataFrame, groups: pd.DataFrame) -> None:
    """
    One single-axis scatter per variable, coloured by nominal group.

    INPUTS:
        * rows: injections with group and nominal columns
        * groups: nominal_groups.csv content

    OUTPUTS:
        * none, writes nominal_groups_1d
    """
    rng = np.random.default_rng(SEED)
    figure, axes = plt.subplots(len(DOCUMENTED_LEVELS), 1, figsize = ONE_D_SIZE, layout = "constrained")
    for axis, variable in zip(axes, DOCUMENTED_LEVELS):
        variable_groups = groups[groups["variable"] == variable].reset_index(drop = True)
        for position, group in enumerate(variable_groups.itertuples()):
            block = rows[rows[f"{variable}_group"].astype(str) == str(group.group)]
            colour = GROUP_COLOURS[position % len(GROUP_COLOURS)]
            axis.scatter(block[variable], rng.uniform(-JITTER, JITTER, len(block)), s = POINT_SIZE, alpha = POINT_ALPHA,
                         color = colour, linewidths = 0)
            axis.axvline(group.nominal_integer, color = colour, linewidth = 1, linestyle = "--")
            runs = f"{group.n_runs} run" + ("" if group.n_runs == 1 else "s")
            # Alternate label heights so that neighbouring groups (0, 1 and 2 ft/s) do not overlap.
            axis.text(group.nominal_integer, LABEL_HEIGHT + LABEL_STAGGER * (position % 2), f"{group.nominal_integer}\n({runs})",
                      color = colour, ha = "center", va = "bottom", fontsize = 8)
        axis.set_ylim(-1, 1.6)
        axis.set_yticks([])
        axis.set_xlabel(f"{VARIABLE_NAMES[variable]}: measured value per injection")
        for side in ["left", "right", "top"]:
            axis.spines[side].set_visible(False)
    figure.suptitle("Nominal groups of the varied ventilation variables (dashed line and label: the group's nominal integer)")
    save(figure, "nominal_groups_1d")


def run_nominals(rows: pd.DataFrame) -> pd.DataFrame:
    """
    One row per run with its nominal integer and mean measured value for each variable.

    INPUTS:
        * rows: injections with nominal columns

    OUTPUTS:
        * DataFrame indexed by run_id
    """
    aggregations = {}
    for variable in DOCUMENTED_LEVELS:
        aggregations[f"{variable}_nominal"] = (f"{variable}_nominal", "first")
        aggregations[f"{variable}_mean"] = (variable, "mean")
    return rows.groupby("run_id").agg(**aggregations)


def plot_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Each pair of variables against each other, one point per run, with a least-squares line.

    INPUTS:
        * rows: injections with nominal columns

    OUTPUTS:
        * DataFrame of slope, intercept, r and R squared per pair, also printed
    """
    runs = run_nominals(rows)
    pairs = list(combinations(DOCUMENTED_LEVELS, 2))
    figure, axes = plt.subplots(1, len(pairs), figsize = PAIRS_SIZE, layout = "constrained")
    results = []
    for axis, (x_variable, y_variable) in zip(axes, pairs):
        x_nominal, y_nominal = runs[f"{x_variable}_nominal"], runs[f"{y_variable}_nominal"]
        axis.scatter(runs[f"{x_variable}_mean"], runs[f"{y_variable}_mean"], s = POINT_SIZE, color = MEASURED_COLOUR,
                     alpha = POINT_ALPHA, linewidths = 0, label = "run mean (measured)")
        combinations_count = pd.DataFrame({"x": x_nominal, "y": y_nominal}).value_counts().reset_index(name = "runs")
        axis.scatter(combinations_count["x"], combinations_count["y"], s = RUN_MARKER_BASE + RUN_MARKER_PER_RUN * combinations_count["runs"],
                     facecolors = "none", edgecolors = GROUP_COLOURS[0], linewidths = 1.2, label = "nominal combination (area: runs)")
        slope, intercept = np.polyfit(x_nominal, y_nominal, 1)
        correlation = np.corrcoef(x_nominal, y_nominal)[0, 1]
        grid = np.linspace(x_nominal.min(), x_nominal.max(), 2)
        axis.plot(grid, intercept + slope * grid, color = LINE_COLOUR, linewidth = 2, label = "least-squares line (runs)")
        axis.set_title(f"r = {correlation:.2f}, R² = {correlation ** 2:.2f}, slope = {slope:.3g}", fontsize = 10)
        axis.set_xlabel(VARIABLE_NAMES[x_variable])
        axis.set_ylabel(VARIABLE_NAMES[y_variable])
        results.append({"x": x_variable, "y": y_variable, "slope": slope, "intercept": intercept, "r": correlation,
                        "r_squared": correlation ** 2, "n_runs": len(runs)})
    axes[0].legend(fontsize = 8, loc = "best")
    figure.suptitle("Independent variables in pairs: one point per run at its nominal values")
    save(figure, "independent_pairs")
    return pd.DataFrame(results)


def main() -> None:
    """
    Command line entry point.
    """
    rows = pd.read_csv(OUTPUT_FOLDER / ROWS_FILE, low_memory = False)
    groups = pd.read_csv(OUTPUT_FOLDER / GROUPS_FILE)
    plot_one_dimensional(rows, groups)
    regression = plot_pairs(rows)
    regression.to_csv(OUTPUT_FOLDER / "independent_pairs_regression.csv", index = False)
    nominal_columns = [f"{variable}_nominal" for variable in DOCUMENTED_LEVELS]
    combinations_table = run_nominals(rows).value_counts(nominal_columns).rename("runs").reset_index()
    combinations_table.to_csv(OUTPUT_FOLDER / "nominal_combinations.csv", index = False)
    print(regression.round(3).to_string(index = False))
    print(f"\nRuns at each tested combination of nominal values:\n{combinations_table.to_string(index = False)}")
    print(f"Wrote figures to {VISUAL_FOLDER}")


if __name__ == "__main__":
    main()
