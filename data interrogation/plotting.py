"""
Plots the nominal groups found by nominal_values.py.

1. nominal_groups_1d.png: for each varied ventilation variable, every injection's measured value on a single axis,
   coloured by its nominal group and labelled with the group's nominal integer. The vertical spread is random jitter
   so that overlapping points stay visible; it has no meaning.
2. independent_pairs.png: the three variables in pairs, one point per run at its nominal values (marker area grows
   with the number of runs at that combination), with a least-squares line and Pearson r. A run is the experimental
   unit: one step-down search at fixed set points.
3. fig_ignition_temp_vs_pressure.png: JP-8 ignition temperature against air pressure at 0, 5 and 11 ft/s. Lines are
   dashed where they are hotter than the hottest JP-8 duct tested, because the data cannot support them there.
4. fig_ignition_temperature.png: JP-8 ignition temperature against air velocity at sea level. Panel (a) compares the
   fitted form a + b ln(V + 1) with the physics form a + b ln V. Panel (b) plots the physics form against ln V, where
   it is a straight line: every doubling of velocity adds the same temperature rise.
Figures 3 and 4 share one logistic regression, fitted to every JP-8 test point in the Appendix A spreadsheet:
    logit P(fire) = b0 + b1 T + b2 ln(V + 1) + b3 ln p
with T the duct temperature (F), V the air velocity (ft/s) and p the air pressure (psia). The ignition temperature is
the duct temperature at which P(fire) = 0.5, where the logit is zero: T = -(b0 + b2 ln(V + 1) + b3 ln p) / b1.
Also writes output/numerical/independent_pairs_regression.csv (slope, intercept, r per pair) and
output/numerical/nominal_combinations.csv (runs at every tested combination of nominal values). The second shows
dependence that r misses: a variable can be tied to another without lying on a straight line.

Usage, from this folder, after nominal_values.py:  python plotting.py
Writes PNG and SVG versions of all four figures to output/visual/. Reading the spreadsheet needs openpyxl.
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

# Ignition temperature figures (3 and 4).
SPREADSHEET_FILE = Path(__file__).resolve().parent / "Appendix_A_Hot_Surface_Ignition_Data (4)_6786771438545964822.xlsx"
SPREADSHEET_SHEET = "data"
FUEL_NAME = "JP-8"
FIRE_LABEL = "F"
PRESSURE_FIGURE_NAME = "fig_ignition_temp_vs_pressure"
VELOCITY_FIGURE_NAME = "fig_ignition_temperature"
# The +1 ft/s offset keeps ln(V + 1) finite in still air.
VELOCITY_OFFSET_FTPS = 1.0
SEA_LEVEL_PRESSURE_PSIA = 14.7
FIT_MAX_ITERATIONS = 50
FIT_TOLERANCE = 1e-10
DOUBLING_FACTOR = 2.0
PRESSURE_MIN_PSIA = 5.0
PRESSURE_MAX_PSIA = 21.0
STILL_AIR_VELOCITY_FTPS = 0.0
MEDIUM_VELOCITY_FTPS = 5.0
RAM_VELOCITY_FTPS = 11.0
# ln V has no value at 0 ft/s, so the physics curve starts just above it.
PHYSICS_VELOCITY_MIN_FTPS = 0.3
VELOCITY_MAX_FTPS = 10.0
DOUBLING_VELOCITIES_FTPS = np.array([1.0, 2.0, 4.0, 8.0])
CURVE_POINTS = 2000
SMALLEST_FONT_SIZE = 30
AXIS_LABEL_FONT_SIZE = 34
TITLE_FONT_SIZE = 37
LARGE_FONT_SETTINGS = {
    "font.size": SMALLEST_FONT_SIZE,
    "axes.labelsize": AXIS_LABEL_FONT_SIZE,
    "axes.titlesize": TITLE_FONT_SIZE,
    "xtick.labelsize": SMALLEST_FONT_SIZE,
    "ytick.labelsize": SMALLEST_FONT_SIZE,
    "legend.fontsize": SMALLEST_FONT_SIZE,
}
PRESSURE_FIGURE_SIZE = (16, 10)
VELOCITY_FIGURE_SIZE = (22, 11)
CURVE_LINE_WIDTH = 3.5
REFERENCE_LINE_WIDTH = 2
ARROW_LINE_WIDTH = 2
DOUBLING_MARKER_SIZE = 160
POINTS_ABOVE_LINES = 3
RED = "#d1001f"
GREEN = "#008f5a"
BLUE = "#1f3fbf"
REFERENCE_COLOUR = "black"
ARROW_STYLE = {"arrowstyle": "->", "color": RED, "linewidth": ARROW_LINE_WIDTH}
# Offsets in points from the anchor, so labels sit clear of the lines.
RISE_LABEL_OFFSET_POINTS = (14, -14)
POINT_LABEL_OFFSET_POINTS = (18, -26)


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


def load_fuel_trials(spreadsheet_file = SPREADSHEET_FILE, fuel_name = FUEL_NAME):
    """
    Reads the Appendix A spreadsheet and keeps one fuel's test points, with fire coded as 1 and no fire as 0.

    INPUTS:
        * spreadsheet_file: path to the Appendix A .xlsx file
        * fuel_name: fuel code as printed in the spreadsheet, for example "JP-8"

    OUTPUTS:
        * DataFrame of the fuel's test points with an added "fire" column
    """
    all_trials = pd.read_excel(spreadsheet_file, sheet_name = SPREADSHEET_SHEET)
    fuel_trials = all_trials[all_trials["fuel"] == fuel_name].copy()
    fuel_trials["fire"] = (fuel_trials["fire_ignite"] == FIRE_LABEL).astype(int)
    return fuel_trials


def fit_ignition_model(trials):
    """
    Fits the logistic regression logit P(fire) = b0 + b1 T + b2 ln(V + 1) + b3 ln p to the test points, so the
    ignition temperature can be read off at any air velocity and pressure.

    The coefficients maximise the likelihood of the observed fires and no-fires. Newton's method finds them: each step
    solves the Hessian of the log-likelihood against its gradient, and the loop stops once a step is negligible.

    INPUTS:
        * trials: DataFrame with duct_temp_f, vent_air_velocity_ftps, vent_air_press_psia and fire columns

    OUTPUTS:
        * array of the four coefficients [b0, b1, b2, b3]
    """
    design_matrix = np.column_stack([
        np.ones(len(trials)),
        trials["duct_temp_f"].to_numpy(float),
        np.log(trials["vent_air_velocity_ftps"].to_numpy(float) + VELOCITY_OFFSET_FTPS),
        np.log(trials["vent_air_press_psia"].to_numpy(float)),
    ])
    fire_outcome = trials["fire"].to_numpy(float)
    coefficients = np.zeros(design_matrix.shape[1])
    for iteration in range(FIT_MAX_ITERATIONS):
        fire_probability = 1 / (1 + np.exp(-design_matrix @ coefficients))
        gradient = design_matrix.T @ (fire_outcome - fire_probability)
        point_weights = fire_probability * (1 - fire_probability)
        hessian = design_matrix.T @ (design_matrix * point_weights[:, None])
        newton_step = np.linalg.solve(hessian, gradient)
        coefficients = coefficients + newton_step
        if np.max(np.abs(newton_step)) < FIT_TOLERANCE:
            break
    return coefficients


def ignition_temperature(coefficients, air_velocity_ftps, air_pressure_psia):
    """
    Gives the duct temperature (F) at which the fitted fire probability is 50%, found by setting the logit to zero
    and solving for T.

    INPUTS:
        * coefficients: [b0, b1, b2, b3] from fit_ignition_model
        * air_velocity_ftps: air velocity in ft/s, a number or an array
        * air_pressure_psia: air pressure in psia, a number or an array

    OUTPUTS:
        * ignition temperature in F, with the shape of the inputs
    """
    intercept, temperature_coefficient, velocity_coefficient, pressure_coefficient = coefficients
    other_terms = (intercept + velocity_coefficient * np.log(air_velocity_ftps + VELOCITY_OFFSET_FTPS)
                   + pressure_coefficient * np.log(air_pressure_psia))
    return -other_terms / temperature_coefficient


def split_at_limit(temperature, temperature_limit):
    """
    Splits a curve into the part supported by the data (at or below the limit) and the extrapolated part (at or above
    it), so the two can be drawn solid and dashed. Values outside each part become NaN, which matplotlib skips.

    INPUTS:
        * temperature: array of temperatures along the curve
        * temperature_limit: hottest duct temperature tested

    OUTPUTS:
        * tested part of the curve
        * extrapolated part of the curve
    """
    tested_part = np.where(temperature <= temperature_limit, temperature, np.nan)
    extrapolated_part = np.where(temperature >= temperature_limit, temperature, np.nan)
    return tested_part, extrapolated_part


def plot_ignition_temperature_against_pressure(coefficients, hottest_duct_temperature):
    """
    Plots ignition temperature against air pressure at three air velocities, to show how much hotter a surface must be
    to ignite fuel at altitude.

    Each velocity gets its own red, green or blue line. A line turns dashed where it is hotter than the hottest duct
    tested, because no test point supports it there.

    INPUTS:
        * coefficients: [b0, b1, b2, b3] from fit_ignition_model
        * hottest_duct_temperature: hottest duct temperature in the data (F)

    OUTPUTS:
        * none, writes fig_ignition_temp_vs_pressure
    """
    with plt.rc_context(LARGE_FONT_SETTINGS):
        air_pressure = np.linspace(PRESSURE_MIN_PSIA, PRESSURE_MAX_PSIA, CURVE_POINTS)
        figure, axis = plt.subplots(figsize = PRESSURE_FIGURE_SIZE, layout = "constrained")

        # Still air, 0 ft/s.
        still_air_temperature = ignition_temperature(coefficients, STILL_AIR_VELOCITY_FTPS, air_pressure)
        still_air_tested, still_air_extrapolated = split_at_limit(still_air_temperature, hottest_duct_temperature)
        axis.plot(air_pressure, still_air_tested, color = RED, linewidth = CURVE_LINE_WIDTH,
                  label = f"$V$ = {STILL_AIR_VELOCITY_FTPS:.0f} ft/s")
        axis.plot(air_pressure, still_air_extrapolated, color = RED, linewidth = CURVE_LINE_WIDTH, linestyle = "--")

        # Medium ventilation, 5 ft/s.
        medium_temperature = ignition_temperature(coefficients, MEDIUM_VELOCITY_FTPS, air_pressure)
        medium_tested, medium_extrapolated = split_at_limit(medium_temperature, hottest_duct_temperature)
        axis.plot(air_pressure, medium_tested, color = GREEN, linewidth = CURVE_LINE_WIDTH,
                  label = f"$V$ = {MEDIUM_VELOCITY_FTPS:.0f} ft/s")
        axis.plot(air_pressure, medium_extrapolated, color = GREEN, linewidth = CURVE_LINE_WIDTH, linestyle = "--")

        # Ram-simulation ventilation, 11 ft/s.
        ram_temperature = ignition_temperature(coefficients, RAM_VELOCITY_FTPS, air_pressure)
        ram_tested, ram_extrapolated = split_at_limit(ram_temperature, hottest_duct_temperature)
        axis.plot(air_pressure, ram_tested, color = BLUE, linewidth = CURVE_LINE_WIDTH,
                  label = f"$V$ = {RAM_VELOCITY_FTPS:.0f} ft/s")
        axis.plot(air_pressure, ram_extrapolated, color = BLUE, linewidth = CURVE_LINE_WIDTH, linestyle = "--")

        # Reference lines: the hottest duct tested and sea-level pressure.
        axis.axhline(hottest_duct_temperature, color = REFERENCE_COLOUR, linewidth = REFERENCE_LINE_WIDTH, linestyle = ":",
                     label = f"Hottest duct tested ({hottest_duct_temperature:.0f} °F)")
        axis.axvline(SEA_LEVEL_PRESSURE_PSIA, color = REFERENCE_COLOUR, linewidth = REFERENCE_LINE_WIDTH, linestyle = "-.",
                     label = f"Sea level ({SEA_LEVEL_PRESSURE_PSIA} psia)")

        # An empty line that only adds the dashed style to the legend.
        axis.plot([], [], color = REFERENCE_COLOUR, linewidth = CURVE_LINE_WIDTH, linestyle = "--",
                  label = "Extrapolated above hottest duct")

        axis.set_xlim(PRESSURE_MIN_PSIA, PRESSURE_MAX_PSIA)
        axis.set_xlabel("Air pressure, $p$ (psia)")
        axis.set_ylabel("Ignition temperature (°F)")
        axis.set_title("Ignition temperature against air pressure")
        axis.legend(loc = "upper right")
        save(figure, PRESSURE_FIGURE_NAME)


def plot_ignition_temperature_against_velocity(coefficients):
    """
    Plots ignition temperature against air velocity at sea level, to show that every doubling of velocity adds the
    same temperature rise.

    Panel (a) draws the fitted model a + b ln(V + 1) next to the physics form a + b ln V, using the same a and b. The
    +1 ft/s offset only matters at low velocity. Panel (b) draws the physics form against ln V, where it is a straight
    line with slope b, so each doubling adds b ln 2.

    INPUTS:
        * coefficients: [b0, b1, b2, b3] from fit_ignition_model

    OUTPUTS:
        * none, writes fig_ignition_temperature
    """
    with plt.rc_context(LARGE_FONT_SETTINGS):
        intercept, temperature_coefficient, velocity_coefficient, pressure_coefficient = coefficients
        # a is the still-air ignition temperature at sea level, b the rise per unit of ln(V + 1).
        intercept_a = ignition_temperature(coefficients, STILL_AIR_VELOCITY_FTPS, SEA_LEVEL_PRESSURE_PSIA)
        slope_b = -velocity_coefficient / temperature_coefficient
        rise_per_doubling = slope_b * np.log(DOUBLING_FACTOR)
        rise_label = f"+{rise_per_doubling:.0f} °F"

        physics_velocity = np.linspace(PHYSICS_VELOCITY_MIN_FTPS, VELOCITY_MAX_FTPS, CURVE_POINTS)
        physics_temperature = intercept_a + slope_b * np.log(physics_velocity)
        model_velocity = np.linspace(STILL_AIR_VELOCITY_FTPS, VELOCITY_MAX_FTPS, CURVE_POINTS)
        model_temperature = ignition_temperature(coefficients, model_velocity, SEA_LEVEL_PRESSURE_PSIA)
        doubling_temperatures = intercept_a + slope_b * np.log(DOUBLING_VELOCITIES_FTPS)
        one_ftps, two_ftps, four_ftps, eight_ftps = DOUBLING_VELOCITIES_FTPS
        temperature_one, temperature_two, temperature_four, temperature_eight = doubling_temperatures

        figure, (velocity_axis, log_velocity_axis) = plt.subplots(1, 2, figsize = VELOCITY_FIGURE_SIZE,
                                                                  layout = "constrained")

        # Panel (a): physics form and fitted model against velocity.
        velocity_axis.plot(physics_velocity, physics_temperature, color = BLUE, linewidth = CURVE_LINE_WIDTH,
                           label = "physics: $a + b\\ln V$")
        velocity_axis.plot(model_velocity, model_temperature, color = GREEN, linewidth = CURVE_LINE_WIDTH,
                           linestyle = "--", label = "model: $a + b\\ln(V + 1)$")
        velocity_axis.scatter(DOUBLING_VELOCITIES_FTPS, doubling_temperatures, color = RED, s = DOUBLING_MARKER_SIZE,
                              zorder = POINTS_ABOVE_LINES)

        # Arrow and rise label from 1 to 2 ft/s.
        velocity_axis.annotate("", xy = (two_ftps, temperature_two), xytext = (one_ftps, temperature_one),
                               arrowprops = ARROW_STYLE)
        velocity_axis.annotate(rise_label, xy = (np.mean([one_ftps, two_ftps]), np.mean([temperature_one, temperature_two])),
                               xytext = RISE_LABEL_OFFSET_POINTS, textcoords = "offset points", ha = "left",
                               va = "top", color = RED)

        # Arrow and rise label from 2 to 4 ft/s.
        velocity_axis.annotate("", xy = (four_ftps, temperature_four), xytext = (two_ftps, temperature_two),
                               arrowprops = ARROW_STYLE)
        velocity_axis.annotate(rise_label, xy = (np.mean([two_ftps, four_ftps]), np.mean([temperature_two, temperature_four])),
                               xytext = RISE_LABEL_OFFSET_POINTS, textcoords = "offset points", ha = "left",
                               va = "top", color = RED)

        # Arrow and rise label from 4 to 8 ft/s.
        velocity_axis.annotate("", xy = (eight_ftps, temperature_eight), xytext = (four_ftps, temperature_four),
                               arrowprops = ARROW_STYLE)
        velocity_axis.annotate(rise_label, xy = (np.mean([four_ftps, eight_ftps]), np.mean([temperature_four, temperature_eight])),
                               xytext = RISE_LABEL_OFFSET_POINTS, textcoords = "offset points", ha = "left",
                               va = "top", color = RED)

        velocity_axis.set_xlabel("Air velocity, $V$ (ft/s)")
        velocity_axis.set_ylabel("Ignition temperature (°F)")
        velocity_axis.set_title("(a) Against velocity")
        velocity_axis.legend(loc = "lower right")

        # Panel (b): physics form against ln V, a straight line.
        log_velocity_axis.plot(np.log(physics_velocity), physics_temperature, color = BLUE, linewidth = CURVE_LINE_WIDTH)
        log_velocity_axis.scatter(np.log(DOUBLING_VELOCITIES_FTPS), doubling_temperatures, color = RED,
                                  s = DOUBLING_MARKER_SIZE, zorder = POINTS_ABOVE_LINES)

        # Velocity label for 1 ft/s.
        log_velocity_axis.annotate(f"{one_ftps:.0f} ft/s", xy = (np.log(one_ftps), temperature_one),
                                   xytext = POINT_LABEL_OFFSET_POINTS, textcoords = "offset points")
        # Velocity label for 2 ft/s.
        log_velocity_axis.annotate(f"{two_ftps:.0f} ft/s", xy = (np.log(two_ftps), temperature_two),
                                   xytext = POINT_LABEL_OFFSET_POINTS, textcoords = "offset points")
        # Velocity label for 4 ft/s.
        log_velocity_axis.annotate(f"{four_ftps:.0f} ft/s", xy = (np.log(four_ftps), temperature_four),
                                   xytext = POINT_LABEL_OFFSET_POINTS, textcoords = "offset points")
        # Velocity label for 8 ft/s.
        log_velocity_axis.annotate(f"{eight_ftps:.0f} ft/s", xy = (np.log(eight_ftps), temperature_eight),
                                   xytext = POINT_LABEL_OFFSET_POINTS, textcoords = "offset points")

        log_velocity_axis.set_xticks(np.log(DOUBLING_VELOCITIES_FTPS))
        log_velocity_axis.set_xticklabels([f"{log_value:.2f}" for log_value in np.log(DOUBLING_VELOCITIES_FTPS)])
        log_velocity_axis.set_xlabel(f"$\\ln V$  (each doubling adds {np.log(DOUBLING_FACTOR):.2f})")
        log_velocity_axis.set_ylabel("Ignition temperature (°F)")
        log_velocity_axis.set_title("(b) Against $\\ln V$: a straight line")
        log_velocity_axis.set_ylim(velocity_axis.get_ylim())
        save(figure, VELOCITY_FIGURE_NAME)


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

    fuel_trials = load_fuel_trials()
    ignition_coefficients = fit_ignition_model(fuel_trials)
    hottest_duct_temperature = fuel_trials["duct_temp_f"].max()
    plot_ignition_temperature_against_pressure(ignition_coefficients, hottest_duct_temperature)
    plot_ignition_temperature_against_velocity(ignition_coefficients)
    intercept, temperature_coefficient, velocity_coefficient, pressure_coefficient = ignition_coefficients
    still_air_sea_level = ignition_temperature(ignition_coefficients, STILL_AIR_VELOCITY_FTPS, SEA_LEVEL_PRESSURE_PSIA)
    print(f"\n{FUEL_NAME} ignition model from {len(fuel_trials)} test points:")
    print(f"  still air at sea level: {still_air_sea_level:.0f} F")
    print(f"  rise per unit of ln(V + 1): {-velocity_coefficient / temperature_coefficient:.1f} F")
    print(f"  change per unit of ln p: {-pressure_coefficient / temperature_coefficient:.1f} F")
    print(f"  hottest duct tested: {hottest_duct_temperature:.0f} F")
    print(f"Wrote figures to {VISUAL_FOLDER}")


if __name__ == "__main__":
    main()
