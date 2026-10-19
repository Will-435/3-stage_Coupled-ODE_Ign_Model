"""
Every report figure. Each function takes the data frame or model outputs and returns a matplotlib Figure,
so the same code draws real and synthetic data. make_all_figures saves each as PNG (dpi 160) and SVG.

Style: DejaVu Sans 10 pt on #fcfcfb, no top or right spines, recessive grid, left-aligned titles that state
the finding. Ignition is an orange plus, no ignition a blue square, as in the report's Figure 26.
"""

from pathlib import Path
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import BoxStyle
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_expit

from mhsit.config import output_dir
from mhsit.io import fahrenheit_to_celsius
from mhsit.models import (EFFECT_THRESHOLD, MODEL_FOREST, MODEL_GAMM, MODEL_LABELS, MODEL_MIXED, MODEL_POOLED,
                          shared_effect_in_F)
from mhsit.support import EXTRAPOLATION, INTERPOLATION, REFUSED, WEAK
from mhsit.thresholds import AVERAGE_LINK
from mhsit.validate import prediction_column


LOGGER = logging.getLogger(__name__)

# Palette and style tokens.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
AXIS_EDGE = "#8a8984"
GRID = "#e6e5e0"
IGNITION_COLOUR = "#eb6834"
NO_IGNITION_COLOUR = "#2a78d6"
IGNITION_MARKER = "P"
NO_IGNITION_MARKER = "s"
MARKER_EDGE_WIDTH = 1.5
MARKER_SIZE = 7.5
CONNECTOR_COLOUR = "#b9b8b3"
SEQUENTIAL_COLOURS = ["#f3f7fd", "#9cc0ec", "#2a78d6", "#0e3f7f"]
DIVERGING_COLOURS = ["#2a78d6", "#f0efec", "#eb6834"]
CATEGORICAL_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
FLUID_ORDER = ["5606", "83282", "7808", "JP-4", "JP-8"]
MODEL_COLOURS = {MODEL_POOLED: CATEGORICAL_COLOURS[0], MODEL_MIXED: CATEGORICAL_COLOURS[1],
                 MODEL_GAMM: CATEGORICAL_COLOURS[2], MODEL_FOREST: CATEGORICAL_COLOURS[3]}
WEAK_SHADE = "#ecebe6"
EXTRAPOLATION_SHADE = "#dad9d3"
REFUSED_GREY = "#a9a8a3"
LINE_WIDTH = 1.6
BAND_ALPHA = 0.25
FADED_ALPHA = 0.3
FONT_SIZE = 10
TITLE_SIZE = 11.5
SMALL_SIZE = 8.5
TITLE_X = 0.012
DPI = 160
CAPTION_HEIGHT_IN = 0.55
STYLE = {
    "font.family": "DejaVu Sans", "font.size": FONT_SIZE, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": AXIS_EDGE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SECONDARY,
    "ytick.color": SECONDARY, "axes.titlelocation": "left", "axes.titlesize": FONT_SIZE,
    "axes.titlecolor": SECONDARY, "legend.frameon": False, "svg.fonttype": "none",
}

# Figure-specific constants.
STAIRCASE_LABEL_OFFSET_F = 18.0
HEAVY_COUNT = 120
DARK_SHARE = 0.55
LABEL_GAP_SHARE = 0.05
ALIGNED_BIN_F = 25.0
ALIGNED_RANGE_F = 150.0
ALIGNED_DOT_MIN = 8.0
ALIGNED_DOT_MAX = 200.0
ALIGNED_DOT_PER_INJECTION = 2.0
CENTRE_SEARCH_MARGIN_F = 250.0
LOGISTIC_10_90_FACTOR = 2.0 * np.log(9.0)
CALIBRATION_BINS = 10
VELOCITY_BIN_FTS = 0.5
AIR_TEMP_BIN_F = 15.0
PRESSURE_BIN_PSIA = 0.25
DUCT_TEMP_BIN_F = 25.0
QUANTILE_PERCENT = 100.0

# Figure sizes in inches. Heatmap and dot-plot heights grow with their row count.
STAIRCASE_SIZE = (9.0, 4.6)
SINGLE_PANEL_SIZE = (7.5, 4.6)
HIST_SIZE = (12.0, 3.4)
CORR_SIZE = (6.6, 5.4)
PARTIAL_SIZE = (13.0, 4.8)
OPERATING_SIZE = (8.0, 5.0)
CALIBRATION_SIZE = (6.4, 5.6)
RANDOM_EFFECTS_SIZE = (10.0, 3.9)
ROWED_WIDTH_IN = 8.0
RECOVERY_WIDTH_IN = 8.5
ROW_HEIGHT_IN = 0.42
RECOVERY_ROW_HEIGHT_IN = 0.36
ROWED_BASE_HEIGHT_IN = 1.7
RECOVERY_BASE_HEIGHT_IN = 2.6

# Mark and layout details.
THIN_LINE_WIDTH = 1.0
SERIES_LINE_WIDTH = 1.2
SEPARATOR_WIDTH = 0.6
INTERVAL_LINE_WIDTH = 2.0
DOT_SIZE = 7
SMALL_DOT_SIZE = 6
OPERATING_MARKER_SIZE = 9
RUG_MARKER_SIZE = 10
TRUTH_TICK_SIZE = 14
CAP_SIZE = 3
CURVE_POINTS = 300
PROBABILITY_PAD = 0.03
COLOURBAR_SHRINK = 0.8
SHADE_LABEL_NUDGE_FTS = 0.15
SHADE_LABEL_HEIGHT = 0.97
RUG_HEIGHT = 0.02
LABEL_OFFSET_POINTS = 4
Y_LOW_PERCENTILE = 1
Y_HIGH_PERCENTILE = 99
Y_MARGIN_SHARE = 0.08
BOX_PAD = 0.4
RUN_EFFECT_BINS = 30
DAY_EFFECT_BINS = 20


def apply_style() -> None:
    """
    Sets the report style for every subsequent figure.

    INPUTS:
        * none

    OUTPUTS:
        * none, updates matplotlib rcParams
    """
    plt.rcParams.update(STYLE)


def set_finding(figure, finding: str, caption: str = "") -> None:
    """
    Writes the left-aligned finding as the figure title and an optional caption under the plot.

    INPUTS:
        * figure: matplotlib Figure using the constrained layout
        * finding: one-line statement of what the figure shows
        * caption: optional note in secondary ink

    OUTPUTS:
        * none
    """
    figure.suptitle(finding, x = TITLE_X, ha = "left", fontsize = TITLE_SIZE, color = INK)
    if caption:
        caption_share = CAPTION_HEIGHT_IN / figure.get_figheight()
        figure.get_layout_engine().set(rect = (0.0, caption_share, 1.0, 1.0 - caption_share))
        figure.text(TITLE_X, 0.012, caption, ha = "left", va = "bottom", fontsize = SMALL_SIZE, color = SECONDARY, wrap = True)


def outcome_scatter(axis, x_values, y_values, ignited) -> None:
    """
    Draws ignitions as orange pluses and no-ignitions as blue squares with a surface-coloured edge.

    INPUTS:
        * axis: matplotlib Axes
        * x_values, y_values: positions
        * ignited: 0/1 outcomes

    OUTPUTS:
        * none
    """
    outcome = np.asarray(ignited).astype(bool)
    x_array, y_array = np.asarray(x_values), np.asarray(y_values)
    axis.plot(x_array[outcome], y_array[outcome], linestyle = "none", marker = IGNITION_MARKER, markersize = MARKER_SIZE,
              color = IGNITION_COLOUR, markeredgecolor = SURFACE, markeredgewidth = MARKER_EDGE_WIDTH, label = "Ignition", zorder = 3)
    axis.plot(x_array[~outcome], y_array[~outcome], linestyle = "none", marker = NO_IGNITION_MARKER, markersize = MARKER_SIZE - 1,
              color = NO_IGNITION_COLOUR, markeredgecolor = SURFACE, markeredgewidth = MARKER_EDGE_WIDTH, label = "No ignition", zorder = 3)


def fluid_colour(fluid: str) -> str:
    """
    Fixed categorical colour of a fluid, so a fluid keeps its colour in every figure.

    INPUTS:
        * fluid: fluid name

    OUTPUTS:
        * hex colour
    """
    if fluid in FLUID_ORDER:
        return CATEGORICAL_COLOURS[FLUID_ORDER.index(fluid)]
    return SECONDARY


def fig1_staircase(frame: pd.DataFrame, day: str | None = None, fluid: str | None = None):
    """
    Duct temperature against injection number for every run of one fluid on one day.

    INPUTS:
        * frame: injection table
        * day: date label, None picks the day and fluid with the most runs
        * fluid: fluid, None picks with the day

    OUTPUTS:
        * Figure
    """
    apply_style()
    if day is None or fluid is None:
        runs_per = frame.groupby(["date", "fluid"])["run_id"].nunique()
        if day is not None:
            runs_per = runs_per.loc[[day]]
        if fluid is not None:
            runs_per = runs_per.xs(fluid, level = "fluid", drop_level = False)
        day, fluid = runs_per.idxmax()
    selected = frame[(frame["date"] == day) & (frame["fluid"] == fluid)].sort_values("order").reset_index(drop = True)
    if selected.empty:
        raise ValueError(f"No injections for fluid {fluid} on {day}")
    selected["position"] = np.arange(1, len(selected) + 1)

    figure, axis = plt.subplots(figsize = STAIRCASE_SIZE, layout = "constrained")
    run_ids = list(dict.fromkeys(selected["run_id"]))
    for run_number, run_id in enumerate(run_ids):
        run = selected[selected["run_id"] == run_id]
        axis.plot(run["position"], run["duct_temp_F"], color = CONNECTOR_COLOUR, linewidth = THIN_LINE_WIDTH, zorder = 2)
        axis.text(run["position"].mean(), run["duct_temp_F"].max() + STAIRCASE_LABEL_OFFSET_F,
                  f"{run['vel_fts'].mean():.0f} ft/s", ha = "center", va = "bottom", fontsize = SMALL_SIZE, color = SECONDARY)
        if run_number > 0:
            axis.axvline(run["position"].min() - 0.5, color = AXIS_EDGE, linewidth = SEPARATOR_WIDTH, zorder = 1)
    outcome_scatter(axis, selected["position"], selected["duct_temp_F"], selected["ignited"])
    axis.set_xlabel("Injection number on the day (count)")
    axis.set_ylabel("Duct temperature (°F)")
    axis.set_xlim(0.3, len(selected) + 0.7)
    low, high = selected["duct_temp_F"].min(), selected["duct_temp_F"].max()
    axis.set_ylim(low - 2 * STAIRCASE_LABEL_OFFSET_F, high + 3 * STAIRCASE_LABEL_OFFSET_F)
    axis.legend(loc = "lower left", ncols = 2)
    modes = ", ".join(sorted(selected["mode"].unique()))
    set_finding(figure, f"{fluid} {modes} on {day}: each run steps down about 50 °F until it stops igniting",
                f"{len(run_ids)} runs, {len(selected)} injections. Vertical lines separate runs. Labels give each run's mean velocity.")
    return figure


def fig2_coverage(frame: pd.DataFrame):
    """
    Heatmap of injection counts by fluid and mode (rows) and nominal velocity (columns).

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * Figure
    """
    apply_style()
    labelled = frame.assign(row = frame["fluid"] + " · " + frame["mode"])
    counts = labelled.pivot_table(index = "row", columns = "vel_nominal_fts", values = "ignited", aggfunc = "size", fill_value = 0)
    row_order = sorted(counts.index, key = lambda label: (FLUID_ORDER.index(label.split(" · ")[0]) if label.split(" · ")[0] in FLUID_ORDER else len(FLUID_ORDER), label))
    counts = counts.loc[row_order].sort_index(axis = 1)

    figure, axis = plt.subplots(figsize = (ROWED_WIDTH_IN, ROW_HEIGHT_IN * len(counts) + ROWED_BASE_HEIGHT_IN), layout = "constrained")
    colour_map = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_COLOURS)
    axis.imshow(counts.to_numpy(), cmap = colour_map, aspect = "auto", vmin = 0)
    peak = counts.to_numpy().max()
    for row_index in range(counts.shape[0]):
        for column_index in range(counts.shape[1]):
            value = counts.iat[row_index, column_index]
            axis.text(column_index, row_index, f"{value}" if value else "·", ha = "center", va = "center",
                      fontsize = SMALL_SIZE, color = SURFACE if value > HEAVY_COUNT or value > DARK_SHARE * peak else INK)
    axis.set_xticks(range(counts.shape[1]), [f"{level:g}" for level in counts.columns])
    axis.set_yticks(range(counts.shape[0]), counts.index)
    axis.set_xlabel("Nominal ventilation velocity (ft/s)")
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length = 0)
    column_share = counts.sum(axis = 0) / counts.to_numpy().sum()
    top_two = column_share.sort_values(ascending = False).index[:2]
    set_finding(figure, f"{column_share[top_two].sum():.0%} of injections sit at {top_two[0]:g} and {top_two[1]:g} ft/s",
                f"Injection counts, n = {len(frame)}. A dot marks an untested cell.")
    return figure


def fig3_hist(frame: pd.DataFrame):
    """
    Four histograms: velocity, air temperature, pressure and duct temperature.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * Figure
    """
    apply_style()
    figure, axes = plt.subplots(1, 4, figsize = HIST_SIZE, layout = "constrained")
    bar_style = {"color": NO_IGNITION_COLOUR, "edgecolor": "white", "linewidth": 0.6}

    # Velocity in 0.5 ft/s bins.
    velocity = frame["vel_fts"]
    axes[0].hist(velocity, bins = np.arange(0.0, velocity.max() + VELOCITY_BIN_FTS, VELOCITY_BIN_FTS), **bar_style)
    axes[0].set_xlabel("Ventilation velocity (ft/s)")
    axes[0].set_ylabel("Injections (count)")

    # Air temperature in 15 F bins.
    air_temp = frame["air_temp_F"]
    axes[1].hist(air_temp, bins = np.arange(air_temp.min() // AIR_TEMP_BIN_F * AIR_TEMP_BIN_F, air_temp.max() + AIR_TEMP_BIN_F, AIR_TEMP_BIN_F), **bar_style)
    axes[1].set_xlabel("Air temperature (°F)")

    # Pressure in 0.25 psia bins.
    pressure = frame["air_press_psia"]
    axes[2].hist(pressure, bins = np.arange(pressure.min() // PRESSURE_BIN_PSIA * PRESSURE_BIN_PSIA, pressure.max() + PRESSURE_BIN_PSIA, PRESSURE_BIN_PSIA), **bar_style)
    axes[2].set_xlabel("Air pressure (psia)")

    # Duct temperature in 25 F bins.
    duct = frame["duct_temp_F"]
    axes[3].hist(duct, bins = np.arange(duct.min() // DUCT_TEMP_BIN_F * DUCT_TEMP_BIN_F, duct.max() + DUCT_TEMP_BIN_F, DUCT_TEMP_BIN_F), **bar_style)
    axes[3].set_xlabel("Duct temperature (°F)")

    set_finding(figure, f"Conditions sit on a few set-points while duct temperature spreads widely (n = {len(frame)} injections)")
    return figure


def fit_common_scale(frame: pd.DataFrame) -> float:
    """
    Common within-run logistic scale s from a conditional logit of ignition on duct temperature, grouped by run.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * s in F
    """
    from statsmodels.discrete.conditional_models import ConditionalLogit

    two_sided = frame[frame.groupby("run_id")["ignited"].transform("nunique") == 2]
    scaled = (two_sided["duct_temp_F"].to_numpy() / QUANTILE_PERCENT)[:, None]
    result = ConditionalLogit(two_sided["ignited"].to_numpy(), scaled, groups = two_sided["run_id"].to_numpy()).fit(disp = 0)
    return QUANTILE_PERCENT / float(result.params[0])


def fit_run_centre(temps: np.ndarray, ignited: np.ndarray, scale_F: float) -> float:
    """
    One run's 50% point by 1-D maximum likelihood with the logistic scale held fixed.

    INPUTS:
        * temps: duct temperatures of the run
        * ignited: outcomes
        * scale_F: common logistic scale

    OUTPUTS:
        * centre in F
    """
    def negative_log_likelihood(centre: float) -> float:
        """
        Negative log-likelihood of the run at a candidate centre.

        INPUTS:
            * centre: candidate 50% point

        OUTPUTS:
            * value to minimise
        """
        standardised = (temps - centre) / scale_F
        return -float(np.sum(np.where(ignited == 1, log_expit(standardised), log_expit(-standardised))))

    result = minimize_scalar(negative_log_likelihood, bounds = (temps.min() - CENTRE_SEARCH_MARGIN_F, temps.max() + CENTRE_SEARCH_MARGIN_F),
                             method = "bounded")
    return float(result.x)


def fig4_aligned(frame: pd.DataFrame):
    """
    Ignition fraction against duct temperature minus each two-sided run's own fitted centre.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * Figure
    """
    apply_style()
    scale_F = fit_common_scale(frame)
    offsets, outcomes = [], []
    for run_id, run in frame.groupby("run_id"):
        if run["ignited"].nunique() < 2:
            continue
        temps, ignited = run["duct_temp_F"].to_numpy(), run["ignited"].to_numpy()
        centre = fit_run_centre(temps, ignited, scale_F)
        offsets.extend(temps - centre)
        outcomes.extend(ignited)
    offsets, outcomes = np.array(offsets), np.array(outcomes)
    edges = np.arange(-ALIGNED_RANGE_F, ALIGNED_RANGE_F + ALIGNED_BIN_F, ALIGNED_BIN_F)
    bin_index = np.digitize(offsets, edges) - 1
    inside = (bin_index >= 0) & (bin_index < len(edges) - 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts = np.bincount(bin_index[inside], minlength = len(centres))
    ignitions = np.bincount(bin_index[inside], weights = outcomes[inside], minlength = len(centres))
    filled = counts > 0

    figure, axis = plt.subplots(figsize = SINGLE_PANEL_SIZE, layout = "constrained")
    curve_x = np.linspace(-ALIGNED_RANGE_F, ALIGNED_RANGE_F, CURVE_POINTS)
    axis.plot(curve_x, expit(curve_x / scale_F), color = INK, linewidth = LINE_WIDTH, label = f"Logistic, scale s = {scale_F:.0f}°F")
    sizes = np.clip(ALIGNED_DOT_PER_INJECTION * counts[filled], ALIGNED_DOT_MIN, ALIGNED_DOT_MAX)
    axis.scatter(centres[filled], ignitions[filled] / counts[filled], s = sizes, color = IGNITION_COLOUR,
                 edgecolor = SURFACE, linewidth = MARKER_EDGE_WIDTH, zorder = 3, label = "Observed fraction (dot size = injections)")
    axis.set_xlabel("Duct temperature minus run centre (°F)")
    axis.set_ylabel("Ignition fraction")
    axis.set_ylim(-PROBABILITY_PAD, 1.0 + PROBABILITY_PAD)
    axis.legend(loc = "upper left")
    set_finding(figure, f"Within a run, ignition rises from 10% to 90% over about {LOGISTIC_10_90_FACTOR * scale_F:.0f} °F",
                f"{int(filled.sum())} bins of {ALIGNED_BIN_F:.0f} °F from two-sided runs. Each run is centred on its own fitted 50% point, "
                "which slightly overstates the steepness.")
    return figure


def fig5_corr(frame: pd.DataFrame):
    """
    Spearman correlation matrix of the conditions, duct temperature and outcome.

    INPUTS:
        * frame: injection table

    OUTPUTS:
        * Figure
    """
    apply_style()
    columns = {"vel_fts": "Velocity (ft/s)", "air_temp_F": "Air temp (°F)", "air_press_psia": "Pressure (psia)",
               "duct_temp_F": "Duct temp (°F)", "ignited": "Ignited (0/1)"}
    matrix = frame[list(columns)].corr(method = "spearman")
    figure, axis = plt.subplots(figsize = CORR_SIZE, layout = "constrained")
    colour_map = LinearSegmentedColormap.from_list("diverging_blue_orange", DIVERGING_COLOURS)
    image = axis.imshow(matrix.to_numpy(), cmap = colour_map, norm = TwoSlopeNorm(vcenter = 0.0, vmin = -1.0, vmax = 1.0))
    for row_index in range(len(columns)):
        for column_index in range(len(columns)):
            axis.text(column_index, row_index, f"{matrix.iat[row_index, column_index]:.2f}", ha = "center", va = "center",
                      fontsize = SMALL_SIZE, color = INK)
    labels = list(columns.values())
    axis.set_xticks(range(len(labels)), labels, rotation = 30, ha = "right")
    axis.set_yticks(range(len(labels)), labels)
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length = 0)
    figure.colorbar(image, ax = axis, shrink = COLOURBAR_SHRINK, label = "Spearman correlation")
    pooled = matrix.loc["duct_temp_F", "ignited"]
    set_finding(figure, f"Pooled over runs, duct temperature barely tracks ignition (ρ = {pooled:.2f})")
    return figure


def fig6_velocity_effect(velocity_grid: pd.DataFrame, frame: pd.DataFrame, link: str, knots_fts: list):
    """
    Posterior median and 90% band of the GAMM's total velocity effect, with the linear-only part dashed.

    INPUTS:
        * velocity_grid: velocity_effect_grid.csv content
        * frame: injection table (for the rug of tested levels)
        * link: link to show
        * knots_fts: spline knots in ft/s

    OUTPUTS:
        * Figure
    """
    apply_style()
    grid = velocity_grid[(velocity_grid["model"] == MODEL_GAMM) & (velocity_grid["link"] == link)]
    figure, axis = plt.subplots(figsize = SINGLE_PANEL_SIZE, layout = "constrained")
    outer_knot = max(knots_fts)
    axis.axvspan(outer_knot, grid["V_fts"].max(), color = WEAK_SHADE, zorder = 0)
    axis.text(outer_knot + SHADE_LABEL_NUDGE_FTS, SHADE_LABEL_HEIGHT, "linear extrapolation", transform = axis.get_xaxis_transform(),
              fontsize = SMALL_SIZE, color = SECONDARY, va = "top")
    axis.fill_between(grid["V_fts"], grid["total_lb05_F"], grid["total_ub95_F"], color = CATEGORICAL_COLOURS[2],
                      alpha = BAND_ALPHA, linewidth = 0, label = "90% band")
    axis.plot(grid["V_fts"], grid["total_med_F"], color = CATEGORICAL_COLOURS[2], linewidth = LINE_WIDTH, label = "Total effect (median)")
    axis.plot(grid["V_fts"], grid["linear_med_F"], color = INK, linewidth = THIN_LINE_WIDTH, linestyle = "--", label = "Linear part only")
    if "truth_F" in grid:
        axis.plot(grid["V_fts"], grid["truth_F"], color = SECONDARY, linewidth = THIN_LINE_WIDTH, linestyle = ":", label = "Synthetic truth")
    levels = np.sort(frame["vel_nominal_fts"].unique())
    axis.plot(levels, np.full(len(levels), RUG_HEIGHT), transform = axis.get_xaxis_transform(), linestyle = "none",
              marker = "|", markersize = RUG_MARKER_SIZE, color = INK, label = "Tested levels")
    axis.set_xlabel("Ventilation velocity (ft/s)")
    axis.set_ylabel("Threshold shift from 1 ft/s (°F)")
    axis.set_xlim(grid["V_fts"].min(), grid["V_fts"].max())
    axis.legend(loc = "upper left")
    shift = np.interp(outer_knot, grid["V_fts"], grid["total_med_F"])
    tau = grid["tau_median"].iloc[0]
    monotone = grid["prob_monotone_to_max_knot"].iloc[0]
    same_for_fluids = grid["effect_scale"].iloc[0] == EFFECT_THRESHOLD
    scope = "Shift in °F, the same for every fluid" if same_for_fluids else "Shift shown for a typical fluid (mean 1/beta)"
    set_finding(figure, f"Velocity raises the threshold by {shift:.0f} °F from 1 to {outer_knot:g} ft/s (tau median {tau:.2f})",
                f"GAMM, {link} link. {scope}. "
                f"P(threshold never falls with velocity up to {outer_knot:g} ft/s) = {monotone:.2f}.")
    return figure


def shade_support(axis, values: np.ndarray, labels: np.ndarray) -> None:
    """
    Shades weak support light and extrapolation darker with a hatch along the x axis.

    INPUTS:
        * axis: Axes
        * values: increasing x grid
        * labels: support label at each grid value

    OUTPUTS:
        * none
    """
    half_steps = np.diff(values) / 2.0
    lefts = np.concatenate([[values[0]], values[1:] - half_steps])
    rights = np.concatenate([values[:-1] + half_steps, [values[-1]]])
    for left, right, label in zip(lefts, rights, labels):
        if label == WEAK:
            axis.axvspan(left, right, color = WEAK_SHADE, linewidth = 0, zorder = 0)
        elif label == EXTRAPOLATION:
            axis.axvspan(left, right, facecolor = EXTRAPOLATION_SHADE, edgecolor = SURFACE, hatch = "//", linewidth = 0, zorder = 0)


def best_label(labels: pd.Series) -> str:
    """
    Most supportive label among fluids at one grid value.

    INPUTS:
        * labels: support labels

    OUTPUTS:
        * label
    """
    for label in [INTERPOLATION, WEAK, EXTRAPOLATION]:
        if (labels == label).any():
            return label
    return EXTRAPOLATION


def partial_panel(axis, partial: pd.DataFrame, variable: str, label_gap_F: float | None) -> list:
    """
    One panel of figure 7: T50 median (solid) and T1% lower bound (dashed) per fluid against one condition.

    INPUTS:
        * axis: Axes
        * partial: partial_effects_grid.csv content
        * variable: varied column
        * label_gap_F: minimum vertical gap between direct labels at the right end of the T50 lines,
          None for no labels

    OUTPUTS:
        * list of line handles for the legend
    """
    block = partial[partial["varied"] == variable]
    median_rows = block[block["quantity"] == "T50"]
    lower_rows = block[block["quantity"] == "T01"]
    support = median_rows.groupby("value")["support_label"].agg(best_label)
    shade_support(axis, support.index.to_numpy(), support.to_numpy())
    handles, label_points = [], []
    fluids = sorted(block["fluid"].unique(), key = lambda name: FLUID_ORDER.index(name) if name in FLUID_ORDER else len(FLUID_ORDER))
    for fluid in fluids:
        colour = fluid_colour(fluid)
        median = median_rows[median_rows["fluid"] == fluid].sort_values("value")
        lower = lower_rows[lower_rows["fluid"] == fluid].sort_values("value")
        supported = (median["support_label"] != EXTRAPOLATION).to_numpy()
        line, = axis.plot(median["value"], np.where(supported, median["T_med_F"], np.nan), color = colour, linewidth = LINE_WIDTH, label = fluid)
        axis.plot(median["value"], median["T_med_F"], color = colour, linewidth = LINE_WIDTH, alpha = FADED_ALPHA)
        axis.plot(lower["value"], np.where(supported, lower["T_lb95_F"], np.nan), color = colour, linewidth = THIN_LINE_WIDTH, linestyle = "--")
        axis.plot(lower["value"], lower["T_lb95_F"], color = colour, linewidth = THIN_LINE_WIDTH, linestyle = "--", alpha = FADED_ALPHA)
        handles.append(line)
        label_points.append((median["value"].iloc[-1], median["T_med_F"].iloc[-1], fluid))
    if label_gap_F is not None:
        # Push labels apart upwards, then shift the whole stack so it stays centred on the line ends.
        label_points.sort(key = lambda point: point[1])
        wanted = np.array([point[1] for point in label_points])
        placed = wanted.copy()
        for position in range(1, len(placed)):
            placed[position] = max(placed[position], placed[position - 1] + label_gap_F)
        placed -= (placed.mean() - wanted.mean())
        for (x_value, y_value, fluid), position in zip(label_points, placed):
            axis.annotate(fluid, (x_value, position), xytext = (LABEL_OFFSET_POINTS, 0), textcoords = "offset points", va = "center",
                          fontsize = SMALL_SIZE, color = INK, annotation_clip = False)
    return handles


def fig7_partial_effects(partial: pd.DataFrame, model_label: str):
    """
    Small multiples of T50 and the T1% lower bound per fluid as velocity, pressure and air temperature vary.

    INPUTS:
        * partial: partial_effects_grid.csv content
        * model_label: reported model name for the caption

    OUTPUTS:
        * Figure
    """
    apply_style()
    figure, axes = plt.subplots(1, 3, figsize = PARTIAL_SIZE, layout = "constrained", sharey = True)
    supported = partial[(partial["support_label"] != EXTRAPOLATION)]
    low = np.nanpercentile(supported["T_lb95_F"], Y_LOW_PERCENTILE)
    high = np.nanpercentile(supported["T_med_F"], Y_HIGH_PERCENTILE)
    margin = Y_MARGIN_SHARE * (high - low)
    axes[0].set_ylim(low - margin, high + margin)
    label_gap_F = LABEL_GAP_SHARE * (high - low + 2 * margin)

    # Velocity panel, with direct labels.
    handles = partial_panel(axes[0], partial, "vel_fts", label_gap_F)
    axes[0].set_xlabel("Ventilation velocity (ft/s)")
    axes[0].set_ylabel("Surface temperature (°F)")
    axes[0].set_title("Velocity")

    # Pressure panel.
    partial_panel(axes[1], partial, "air_press_psia", None)
    axes[1].set_xlabel("Air pressure (psia)")
    axes[1].set_title("Pressure")

    # Air temperature panel.
    partial_panel(axes[2], partial, "air_temp_F", None)
    axes[2].set_xlabel("Air temperature (°F)")
    axes[2].set_title("Air temperature")
    figure.legend(handles = handles, loc = "outside upper right", ncols = len(handles), fontsize = SMALL_SIZE)
    set_finding(figure, "Thresholds per fluid as one condition varies from baseline: solid T50, dashed T1% lower bound",
                f"{MODEL_LABELS.get(model_label, model_label)}, marginal over runs and days, link-averaged. Baseline: spray, high realism, "
                "1 ft/s, 14.4 psia, 120 °F. Light shading: best support weak. Hatched: every fluid extrapolates. "
                "Faded line: that fluid extrapolates.")
    return figure


def fig8_operating_point(operating: pd.DataFrame, queries: pd.DataFrame, config: dict, model_label: str):
    """
    The brief's GUI plot: surface temperature against air velocity with T50, T10 and the T1% lower bound,
    the operating point and its support label and status.

    INPUTS:
        * operating: operating_point_curves.csv content
        * queries: threshold_queries.csv content
        * config: loaded config (operating_point)
        * model_label: reported model name

    OUTPUTS:
        * Figure
    """
    apply_style()
    point = config["operating_point"]
    marginal = queries[(queries["description"] == "operating point from config") & (queries["kind"] == "marginal")
                       & (queries["model"] == model_label)]
    at_point = marginal.set_index("quantity")
    status = at_point.loc["T50", "status"]
    refused = (marginal["status"] == REFUSED).any()
    median_curve = operating[operating["quantity"] == "T50"].sort_values("vel_fts")
    ten_curve = operating[operating["quantity"] == "T10"].sort_values("vel_fts")
    one_curve = operating[operating["quantity"] == "T01"].sort_values("vel_fts")

    figure, axis = plt.subplots(figsize = OPERATING_SIZE, layout = "constrained")
    shade_support(axis, median_curve["vel_fts"].to_numpy(), median_curve["support_label"].to_numpy())
    colours = [REFUSED_GREY] * 3 if refused else [INK, CATEGORICAL_COLOURS[1], CATEGORICAL_COLOURS[0]]

    # T50 median.
    axis.plot(median_curve["vel_fts"], median_curve["T_med_F"], color = colours[0], linewidth = LINE_WIDTH, label = "T50 (median)")
    # T10 median.
    axis.plot(ten_curve["vel_fts"], ten_curve["T_med_F"], color = colours[1], linewidth = LINE_WIDTH, label = "T10 (median)")
    # T1% one-sided 95% lower bound, the design number.
    axis.plot(one_curve["vel_fts"], one_curve["T_lb95_F"], color = colours[2], linewidth = LINE_WIDTH, linestyle = "--",
              label = "T1% one-sided 95% lower bound")

    axis.plot([point["V_fts"]], [point["Ts_F"]], linestyle = "none", marker = "D", markersize = OPERATING_MARKER_SIZE, color = INK,
              markeredgecolor = SURFACE, markeredgewidth = MARKER_EDGE_WIDTH, label = "Operating point", zorder = 4)
    axis.set_xlabel("Air velocity (ft/s)")
    axis.set_ylabel("Surface temperature (°F)")
    axis.set_xlim(median_curve["vel_fts"].min(), median_curve["vel_fts"].max())
    axis.legend(loc = "lower right", fontsize = SMALL_SIZE)

    lower_bound = at_point.loc["T01", "T_lb95_F"]
    probability = at_point.loc["T50", "p_ign_med"] if "p_ign_med" in at_point else np.nan
    lines = [f"Support: {at_point.loc['T50', 'support_label']}", f"Status: {status}",
             f"T50 {at_point.loc['T50', 'T_med_F']:.0f} °F ({fahrenheit_to_celsius(at_point.loc['T50', 'T_med_F']):.0f} °C)",
             f"T1% lower bound {lower_bound:.0f} °F ({fahrenheit_to_celsius(lower_bound):.0f} °C)",
             f"P(ignition) at {point['Ts_F']:.0f} °F: {probability:.2g}"]
    if refused:
        lines.append("Refused: " + ", ".join(sorted(set(filter(None, marginal["status_message"])))))
    axis.text(0.02, 0.98, "\n".join(lines), transform = axis.transAxes, va = "top", ha = "left", fontsize = SMALL_SIZE,
              color = INK, bbox = {"boxstyle": BoxStyle("round", pad = BOX_PAD), "facecolor": SURFACE, "edgecolor": AXIS_EDGE,
                                   "linewidth": 0.6})
    margin = lower_bound - point["Ts_F"]
    relation = "below" if margin > 0 else "above"
    set_finding(figure, f"{point['fluid']} {point['mode']}, {point['P_psia']:g} psia, {point['Ta_F']:g} °F air: "
                        f"operating point {abs(margin):.0f} °F {relation} the T1% lower bound",
                f"{MODEL_LABELS.get(model_label, model_label)}, marginal over runs and days, link-averaged. "
                "Light shading: weak support. Hatched: extrapolation.")
    return figure


def calibration_points(outcomes: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    """
    Mean predicted probability and observed fraction in deciles of predicted probability.

    INPUTS:
        * outcomes: 0/1 array
        * probabilities: predicted probabilities

    OUTPUTS:
        * DataFrame with mean_pred, observed and n per decile
    """
    deciles = pd.qcut(probabilities, CALIBRATION_BINS, labels = False, duplicates = "drop")
    table = pd.DataFrame({"decile": deciles, "pred": probabilities, "obs": outcomes})
    return table.groupby("decile").agg(mean_pred = ("pred", "mean"), observed = ("obs", "mean"), n = ("obs", "size"))


def fig9_calibration(predictions: pd.DataFrame, link: str = "logit"):
    """
    Reliability diagram of held-out-day predictions for the pooled GLM, mixed GLM and GAMM.

    INPUTS:
        * predictions: injection_predictions.csv content
        * link: link shown for every model

    OUTPUTS:
        * Figure
    """
    apply_style()
    figure, axis = plt.subplots(figsize = CALIBRATION_SIZE, layout = "constrained")
    axis.plot([0, 1], [0, 1], color = AXIS_EDGE, linewidth = THIN_LINE_WIDTH, linestyle = "--", label = "Perfect calibration")
    gaps = {}
    for model_name in [MODEL_POOLED, MODEL_MIXED, MODEL_GAMM]:
        points = calibration_points(predictions["ignited"].to_numpy(), predictions[prediction_column(model_name, link)].to_numpy())
        gaps[model_name] = float(np.average(np.abs(points["mean_pred"] - points["observed"]), weights = points["n"]))
        axis.plot(points["mean_pred"], points["observed"], color = MODEL_COLOURS[model_name], linewidth = SERIES_LINE_WIDTH, marker = "o",
                  markersize = DOT_SIZE, markeredgecolor = SURFACE, markeredgewidth = MARKER_EDGE_WIDTH,
                  label = f"{MODEL_LABELS[model_name]} (mean gap {gaps[model_name]:.3f})")
    per_bin = int(round(len(predictions) / CALIBRATION_BINS))
    axis.set_xlabel("Predicted ignition probability (held-out, marginal)")
    axis.set_ylabel("Observed ignition fraction")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect("equal")
    axis.legend(loc = "upper left", fontsize = SMALL_SIZE)
    best = min(gaps, key = gaps.get)
    set_finding(figure, f"Held-out days: {MODEL_LABELS[best]} is best calibrated (mean gap {gaps[best]:.3f})",
                f"{link} link. Each point is one decile of predicted probability, about {per_bin} injections.")
    return figure


def fig10_random_effects(per_run: pd.DataFrame, per_day: pd.DataFrame, fit):
    """
    Histograms of fitted run effects and day effects as threshold shifts in F.

    INPUTS:
        * per_run: per_run.csv content
        * per_day: per_day.csv content
        * fit: FitResult whose sigma_run and sigma_day are annotated

    OUTPUTS:
        * Figure
    """
    apply_style()
    sigma_run_F = float(np.median(np.abs(shared_effect_in_F(fit, fit.draws["sigma_run"]))))
    sigma_day_F = float(np.median(np.abs(shared_effect_in_F(fit, fit.draws["sigma_day"]))))
    figure, axes = plt.subplots(1, 2, figsize = RANDOM_EFFECTS_SIZE, layout = "constrained")
    bar_style = {"color": NO_IGNITION_COLOUR, "edgecolor": "white", "linewidth": 0.6}

    # Run effects.
    axes[0].hist(per_run["u_run_mean_F"], bins = RUN_EFFECT_BINS, **bar_style)
    axes[0].set_xlabel("Run effect, threshold shift (°F)")
    axes[0].set_ylabel("Runs (count)")
    axes[0].set_title(f"Runs: sigma_run median {sigma_run_F:.0f} °F")

    # Day effects.
    axes[1].hist(per_day["w_day_mean_F"], bins = DAY_EFFECT_BINS, **bar_style)
    axes[1].set_xlabel("Day effect, threshold shift (°F)")
    axes[1].set_ylabel("Days (count)")
    axes[1].set_title(f"Days: sigma_day median {sigma_day_F:.0f} °F")

    larger = "Day-to-day" if sigma_day_F > sigma_run_F else "Run-to-run"
    smaller = "run-to-run" if sigma_day_F > sigma_run_F else "day-to-day"
    set_finding(figure, f"{larger} spread in threshold exceeds {smaller} spread",
                f"{MODEL_LABELS.get(fit.model_name, fit.model_name)}, {fit.link} link. Posterior mean of each effect, "
                "shrunk towards zero, so the spread is narrower than sigma. Positive: needed a hotter duct.")
    return figure


def fig11_model_comparison(summary: pd.DataFrame, decision: dict):
    """
    Dot plot of mean held-out log loss with one standard error per model and link, and the verdict.

    INPUTS:
        * summary: CV comparison summary
        * decision: decision rule output

    OUTPUTS:
        * Figure
    """
    apply_style()
    ordered = summary.sort_values("cv_mean_logloss", ascending = False).reset_index(drop = True)
    labels = [f"{MODEL_LABELS.get(row.model, row.model)}" + ("" if row.link == "none" else f", {row.link}") for row in ordered.itertuples()]
    figure, axis = plt.subplots(figsize = (ROWED_WIDTH_IN, ROW_HEIGHT_IN * len(ordered) + ROWED_BASE_HEIGHT_IN), layout = "constrained")
    for position, row in enumerate(ordered.itertuples()):
        colour = MODEL_COLOURS.get(row.model, SECONDARY)
        axis.errorbar(row.cv_mean_logloss, position, xerr = row.cv_se_logloss, color = colour, marker = "o", markersize = DOT_SIZE,
                      markeredgecolor = SURFACE, markeredgewidth = MARKER_EDGE_WIDTH, capsize = CAP_SIZE,
                      linewidth = SERIES_LINE_WIDTH)
    axis.set_yticks(range(len(ordered)), labels)
    axis.set_xlabel("Mean held-out log loss per injection (lower is better), ± 1 SE across folds")
    axis.grid(axis = "y", visible = False)
    detail = decision["verdict"].split(":", 1)[1].strip()
    set_finding(figure, decision["verdict"].split(":")[0], detail[0].upper() + detail[1:])
    return figure


def fig12_recovery(recovery: pd.DataFrame):
    """
    Synthetic only: truth against posterior median and 90% interval for every recoverable parameter.

    INPUTS:
        * recovery: parameter_recovery.csv content

    OUTPUTS:
        * Figure
    """
    apply_style()
    groups = {"Band width and random-effect SDs": recovery["parameter"].str.match(r"^(s\[|sigma_)"),
              "Condition effects": recovery["parameter"].str.match(r"^(velocity|air_temp|pressure|mode|article)"),
              "Baseline T50 per fluid": recovery["parameter"].str.startswith("T50_baseline")}
    heights = [max(int(mask.sum()), 1) for mask in groups.values()]
    figure, axes = plt.subplots(len(groups), 1, figsize = (RECOVERY_WIDTH_IN, RECOVERY_ROW_HEIGHT_IN * sum(heights) + RECOVERY_BASE_HEIGHT_IN), layout = "constrained",
                                height_ratios = heights)

    def recovery_panel(axis, rows: pd.DataFrame, title: str) -> None:
        """
        One panel: 90% interval line, posterior median dot and truth marker per parameter.

        INPUTS:
            * axis: Axes
            * rows: recovery rows of one group
            * title: panel title

        OUTPUTS:
            * none
        """
        rows = rows.reset_index(drop = True)
        for position, row in enumerate(rows.itertuples()):
            colour = CATEGORICAL_COLOURS[2] if row.inside_90 else CATEGORICAL_COLOURS[1]
            axis.plot([row.lower_90, row.upper_90], [position, position], color = colour, linewidth = INTERVAL_LINE_WIDTH)
            axis.plot(row.posterior_median, position, marker = "o", color = colour, markersize = SMALL_DOT_SIZE, markeredgecolor = SURFACE)
            axis.plot(row.truth, position, marker = "|", color = INK, markersize = TRUTH_TICK_SIZE, markeredgewidth = INTERVAL_LINE_WIDTH)
        axis.set_yticks(range(len(rows)), rows["parameter"])
        axis.invert_yaxis()
        axis.set_title(title)
        axis.set_xlabel("°F")
        axis.grid(axis = "y", visible = False)

    # Band widths and SDs.
    recovery_panel(axes[0], recovery[groups["Band width and random-effect SDs"]], "Band width s and random-effect SDs")
    # Condition effects.
    recovery_panel(axes[1], recovery[groups["Condition effects"]], "Condition effects")
    # Baseline thresholds.
    recovery_panel(axes[2], recovery[groups["Baseline T50 per fluid"]], "Baseline T50 per fluid")

    inside = int(recovery["inside_90"].sum())
    set_finding(figure, f"{inside} of {len(recovery)} synthetic parameters fall inside their 90% interval",
                f"{recovery['model'].iloc[0]}. Black tick: truth. Dot and line: posterior median and 90% interval, "
                "green when the truth is inside, orange when not.")
    return figure


def save_figure(figure, folder: Path, name: str) -> None:
    """
    Saves a figure as PNG (dpi 160) and SVG and closes it.

    INPUTS:
        * figure: Figure
        * folder: output folder
        * name: file stem

    OUTPUTS:
        * none
    """
    figure.savefig(folder / f"{name}.png", dpi = DPI)
    figure.savefig(folder / f"{name}.svg")
    plt.close(figure)
    LOGGER.info("Saved figure %s", name)


def make_all_figures(frame, config, fits, weights, reported, per_run, cross_validation, summary, decision,
                     velocity_grid, partial, operating, queries, recovery) -> None:
    """
    Draws and saves every figure in the brief.

    INPUTS:
        * frame: injection table
        * config: loaded config
        * fits: dict (model, link) -> FitResult
        * weights: dict model -> dict link -> stacking weight
        * reported: reported model name
        * per_run: per_run table
        * cross_validation: CrossValidation or None
        * summary: CV comparison summary or None
        * decision: decision rule output or None
        * velocity_grid, partial, operating, queries: model artefact tables
        * recovery: parameter recovery table or None

    OUTPUTS:
        * none, writes PNG and SVG files
    """
    folder = output_dir(config, "figures")
    per_day = pd.read_csv(output_dir(config, "per_day") / "per_day.csv", dtype = {"date": str})
    gamm_link = max(weights[MODEL_GAMM], key = weights[MODEL_GAMM].get)
    first_link = config["links"][0]

    save_figure(fig1_staircase(frame, config.get("staircase_day"), config.get("staircase_fluid")), folder, "fig1_staircase")
    save_figure(fig2_coverage(frame), folder, "fig2_coverage")
    save_figure(fig3_hist(frame), folder, "fig3_hist")
    save_figure(fig4_aligned(frame), folder, "fig4_aligned")
    save_figure(fig5_corr(frame), folder, "fig5_corr")
    save_figure(fig6_velocity_effect(velocity_grid, frame, gamm_link, config["spline_knots_fts"]), folder, "fig6_velocity_effect")
    save_figure(fig7_partial_effects(partial, reported), folder, "fig7_partial_effects")
    save_figure(fig8_operating_point(operating, queries, config, reported), folder, "fig8_operating_point")
    save_figure(fig10_random_effects(per_run, per_day, fits[(reported, first_link)]), folder, "fig10_random_effects")
    if cross_validation is not None:
        save_figure(fig9_calibration(cross_validation.injection_predictions, first_link), folder, "fig9_calibration")
        save_figure(fig11_model_comparison(summary, decision), folder, "fig11_model_comparison")
    else:
        LOGGER.warning("Cross-validation skipped, figures 9 and 11 not drawn")
    if recovery is not None:
        save_figure(fig12_recovery(recovery), folder, "fig12_recovery")
