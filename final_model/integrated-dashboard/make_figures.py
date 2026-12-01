"""
Report figures for the JP-8 hot-surface ignition model, written as PNG files to final_model/data_outputs/.

The figures come in four groups:
    * The physical model (ODE3): gas heating, the ignition clock, ignition delay, gas time and the stage that sets the
      ignition temperature.
    * The data and the model comparison: the trials, ignition probability, screening, Brier scores, ignition
      boundaries and calibration.
    * Bayesian uncertainty: posterior marginals, the main parameter trade-off, MCMC checks, ignition temperature at set
      probabilities, and scalar maps of probability, uncertainty, data support and the gap between the two models.
    * The Monte Carlo leak rig: one droplet, all flow lines, flow-line density, droplet sizes, outcomes, droplet
      flight, leak-event probability and convergence, an exemplar run at the surface temperature where half the
      droplets that reach the surface ignite, and a grid of runs varying air velocity, air pressure and initial fuel
      temperature one at a time from that exemplar.

Where the numbers come from:
    * ODE3 is the Python model in ../ODE3/ode3_model.py. The dashboard's JavaScript port matches it to 1e-15.
    * The posterior draws, logistic posterior, trials, Table 9 and screening results are read from js/data.js, and
      ODE3's fitted values from js/params.js. Both files are written by export_dashboard_data.py.
    * The test dates come from the Appendix A workbook through export_dashboard_data.load.
    * The logistic bands repeat the dashboard's seeded random draws (mulberry32, seed 7).
    * The Monte Carlo figures run the dashboard's own engine (js/sim.js) through Node (tools/run_rig.js), so the
      droplets are the ones the dashboard shows for the same inputs and seed.

Run from this folder with the project venv. Node must be installed.
    ../../venv/bin/python make_figures.py
    ../../venv/bin/python make_figures.py --U 3.35 --T_s 700
    ../../venv/bin/python make_figures.py --data-dir DIR --exclude-rows 1556,1557 --out ../data_outputs/without_tests
        (figures from an export run with those workbook rows left out: export_dashboard_data.py --exclude-rows ...
        --out-dir DIR)
"""

import argparse
import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm, to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from scipy.integrate import cumulative_trapezoid  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ODE3"))
import ode3_model as ode3  # noqa: E402
import export_dashboard_data as exporter  # noqa: E402

# Files and folders
HERE = Path(__file__).resolve().parent
OUTPUT_DIRECTORY = HERE.parent / "data_outputs"
DATA_DIRECTORY = HERE / "js"            # params.js and data.js; another folder holds a run with workbook rows left out
RIG_RUNNER = HERE / "tools" / "run_rig.js"
FUEL = "JP-8"

# Unit conversions
ZERO_C_IN_K = ode3.ZERO_C_IN_K
PA_PER_KPA = 1e3
MICROMETRES_PER_METRE = 1e6
PERCENT = 100.0
U_REF_M_S = ode3.DEFAULT_SCENARIO["t_res_U_ref"]

# Default test conditions and rig set-up, the same as the dashboard's inputs (index.html). With rr_b = 2,
# rr_a = 0.3183 (1 / pi) makes smd_um the true Sauter mean diameter of the sampled spray.
DEFAULT_CONDITIONS = {"fuel": FUEL, "U": 1.22, "p_kPa": 99.3, "T_a_C": 48.9, "T_f_C": 20.0, "T_s_C": 650.0,
                      "L": 0.305, "h": 0.10, "y_leak": 0.05, "launch_speed": 32.0, "half_angle_deg": 26.6,
                      "distribution": "rosin_rammler", "smd_um": 49.0, "rr_a": 0.3183, "rr_b": 2.0, "G": 1.85,
                      "turbulence_intensity": 0.10, "eddy_length": 0.01, "scatter": "independent", "n": 2000,
                      "seed": 1}

# Statistics
CREDIBLE_PERCENTILES = [2.5, 50.0, 97.5]
Z_975 = norm.ppf(0.975)
PROBABILITY_HIGH = 0.5
PROBABILITY_MID = 0.1
PROBABILITY_LOW = 0.01
LOGISTIC_SEED = 7
LOGISTIC_DRAW_COUNT = 300
LOGISTIC_SURFACE_INDEX = 3            # position of the surface temperature among the logistic inputs
NEARBY_SPEED_WINDOW_M_S = 0.35        # trials this close to the chosen air speed are shown on the probability curve
CALIBRATION_BIN_COUNT = 5
RHAT_TARGET = 1.05
ESS_TARGET = 400                      # 100 per chain for 4 chains
MCMC_ESS_HEADROOM = 1.3                # leave room for the legend above the largest bar label
SCREENING_LABELS = {"fixed_200c": "Fixed 200 °C screen", "ode_50": "ODE3, 50% cutoff",
                    "logistic_50": "Logistic, 50% cutoff", "ode_target95": "ODE3, 95% recall target",
                    "logistic_target95": "Logistic, 95% recall target"}

# Table 9 of Johnson et al. (1988) holds only at 120 F air and 14.4 psia
TABLE9_AIR_C = 48.9
TABLE9_PRESSURE_KPA = 99.3
TABLE9_AIR_TOLERANCE_C = 3.0
TABLE9_PRESSURE_TOLERANCE_KPA = 2.0
SCREEN_TEMPERATURE_C = 200.0

# Grids
SPEED_POINTS = 61
SPEED_HEADROOM = 1.35                 # speed axis runs to this multiple of the fastest trial
OPERATING_SPEED_HEADROOM = 1.1
SPEED_AXIS_MINIMUM_M_S = 1.0
PROBABILITY_TEMPERATURE_RANGE_C = (450.0, 850.0)
PROBABILITY_TEMPERATURE_MARGIN_C = 50.0
PROBABILITY_POINTS = 161
MAP_TEMPERATURE_RANGE_C = (450.0, 900.0)
MAP_TEMPERATURE_POINTS = 91
PROBABILITY_CONTOURS = [0.01, 0.1, 0.5, 0.9, 0.99]
SUPPORT_AIR_RANGE_C = (0.0, 330.0)
SUPPORT_AIR_POINTS = 34
SUPPORT_SPEED_POINTS = 41
BOUNDARY_ROUNDING_C = 50.0
BOUNDARY_MARGIN_C = 30.0
PANEL_ROUNDING_C = 200.0
PANEL_MARGIN_C = 40.0

# Physical-process figures: four surface temperatures either side of the stream MHSIT at the default conditions
SURFACE_COOL_C = 580.0
SURFACE_WARM_C = 620.0
SURFACE_NEAR_C = 660.0
SURFACE_HOT_C = 700.0
TIME_POINTS = 2000
TIME_AXIS_EXTENSION = 1.4             # time axis runs to this multiple of the gas time
CLOCK_FLOOR = 1e-4                    # lowest value shown on the ignition-clock axis
CLOCK_HEADROOM = 3.0
LABEL_BOX = {"facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.85, "pad": 1.5}
DELAY_TEMPERATURE_RANGE_C = (300.0, 1000.0)
DELAY_POINTS = 200
HISTOGRAM_BINS = 24

# Monte Carlo figures
FLOW_LINE_LIMIT = 400
FLOW_LINE_MINIMUM = 15
FLOW_LINE_MINIMUM_DIVISOR = 20
GROUP_ORDER = ("ignited", "hit", "missed")
OUTCOME_ROWS = [("Hit and ignited", "ignited"), ("Hit, did not ignite", "hit, no ignition"),
                ("Missed: passed over the surface", "missed: passed over the surface"),
                ("Missed: stopped on the floor", "missed: stopped on the floor"),
                ("Missed: still airborne after 10 s", "missed: still airborne"),
                ("Missed: evaporated in flight", "missed: evaporated in flight")]
DENSITY_SPACING_M = 0.002
DENSITY_BINS = (120, 60)
SIZE_BIN_COUNT = 22
DIAMETER_TICKS_UM = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
SWEEP_TEMPERATURE_RANGE_C = (450.0, 850.0)
SWEEP_TEMPERATURE_STEP_C = 25.0
SWEEP_SPEED_SLOW_M_S = 0.3048         # 1 ft/s
SWEEP_SPEED_FAST_M_S = 3.3528         # 11 ft/s, the fastest Table 9 speed
SURFACE_THICKNESS_M = 0.008
RIG_X_MARGIN_M = 0.03
RIG_TOP_MARGIN_M = 0.03
FLOOR_DEPTH_M = 0.015
SINGLE_DROPLET_TOP_MARGIN_M = 0.05
STREAM_ALPHA_TAIL = 0.08
STREAM_ALPHA_HEAD = 0.55
ALPHA_CHANNEL = 3
EXEMPLAR_FIGURE_NAME = "28.png"
EXEMPLAR_IGNITED_SHARE = 0.5           # share of the droplets reaching the surface that should ignite
EXEMPLAR_SEARCH_TOLERANCE_C = 0.5      # the bisection stops when the surface-temperature bracket is this narrow
EXEMPLAR_SHUFFLE_SEED = 28             # order in which ignited and non-ignited flow lines are drawn
EXEMPLAR_RIGHT_MARGIN_M = 0.04         # extra room right of the surface so its label sits inside the axes
EXEMPLAR_FLOW_LINE_LIMIT = 100         # flow lines drawn in 28.png
GRID_FIGURE_NAME = "29.png"
GRID_FLOW_LINE_LIMIT = 100
GRID_SHUFFLE_SEED = 29
GRID_VELOCITIES_M_S = (0.3048, 1.22, 3.3528)  # 1, 4 and 11 ft/s, the slowest, base and fastest tested speeds
GRID_PRESSURES_KPA = (34.5, 99.3, 138.0)       # 5, 14.4 and 20 psia, the lowest, base and highest tested pressures
GRID_FUEL_TEMPERATURES_C = (20.0, 100.0, 150.0)  # base case first, all below the 192 C boiling point
GRID_X_TICKS_M = (0.0, 0.1, 0.2, 0.3)
GRID_Y_TICKS_M = (0.0, 0.05, 0.10, 0.15)

# Mulberry32 generator constants (published algorithm, as in js/sim.js)
UINT32_MASK = 0xFFFFFFFF
UINT32_RANGE = 4294967296
MULBERRY_INCREMENT = 0x6D2B79F5
MULBERRY_SHIFTS = (15, 7, 14)
MULBERRY_ORS = (1, 61)
SMALLEST_UNIFORM = 1e-300

# Colours: red, green and blue lead. The trio passes a colour-blind check (worst pair, red and green under
# deuteranopia, Delta E 13.5), and every chart also separates series by line style or marker.
RED = "#b3121f"
GREEN = "#22a06b"
BLUE = "#1f45c8"
DARK_RED = "#5e0911"
BLACK = "#111111"
DARK_GREY = "#4a4a4a"
MID_GREY = "#8c8c8c"
LIGHT_GREY = "#e8e8e8"
WHITE = "#ffffff"
RED_RAMP = ("#ee8a7d", "#d6493a", RED, DARK_RED)
PROBABILITY_MAP = LinearSegmentedColormap.from_list("white_to_red", [WHITE, "#f7c4bd", "#e0604f", RED, "#4a060d"])
UNCERTAINTY_MAP = LinearSegmentedColormap.from_list("white_to_blue", [WHITE, "#c7d3f5", "#6f8fe6", BLUE, "#0c1d5e"])
SUPPORT_MAP = LinearSegmentedColormap.from_list("white_to_green", [WHITE, "#c4ead8", "#5cc394", GREEN, "#0a4a2e"])
DIFFERENCE_MAP = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, "#9fb2e8", "#e3e3e3", "#e8a39b", RED])

# Figure style, base text sizes: FONTSIZE (22 pt) for tick labels, annotations and bar labels,
# LEGEND_FONTSIZE for legends, AXIS_LABEL_FONTSIZE for axis labels and TITLE_FONTSIZE for every title, a panel's or a
# whole figure's. The figures are about 2.2 times larger than at 10 pt text, so the layout still fits, and saved at
# 200 dpi, which is about 440 dpi when scaled to the same printed width.
FONTSIZE = 22
LEGEND_FONTSIZE = 22
AXIS_LABEL_FONTSIZE = 23
TITLE_FONTSIZE = 24
SUPTITLE_FONTSIZE = TITLE_FONTSIZE
# Enlarge every text element in these report figures, including colour-bar text, when saving.
LARGER_FONT_FIGURES = {"01.png", "05.png", "06.png", "08.png", "10.png", "17.png", "23.png", "27.png", "29.png"}
LARGER_FONT_SCALE = 1.25
DPI = 200
SIZE_SINGLE = (11.5, 7.6)
SIZE_WIDE = (19.0, 7.6)
SIZE_TRIPLE = (21.0, 7.2)
SIZE_SIX = (22.0, 11.5)
SIZE_RIG = (17.0, 7.9)
SIZE_EXEMPLAR = (13.0, 6.4)
SIZE_GRID = (21.0, 15.5)
SIZE_MAP = (12.2, 8.3)
LINE_MAIN = 2.9
LINE_SECOND = 2.1
LINE_THIN = 1.3
LINE_STREAM = 1.4
LINE_REFERENCE = 1.6
BAND_ALPHA = 0.2
SOFT_ALPHA = 0.12
HISTOGRAM_ALPHA = 0.75
MARKER_AREA = 75
SMALL_MARKER_AREA = 22
MARKER_SIZE = 10
PIN_SIZE = 7.5
LEAK_SIZE = 14
EDGE_WIDTH = 1.1
BAR_HEIGHT = 0.36
BAR_WIDTH = 0.6
BAR_GAP_FRACTION = 0.9
TEXT_TOP = 0.96
TEXT_MIDDLE = 0.5
TEXT_LOW = 0.3
BOILING_LABEL_FRACTION = 0.25       # boiling-point label starts a quarter of the way along the time axis
GAS_TIME_HEADROOM = 5.0
SUPPORT_COLOUR_STEP_K = 50.0
LEGEND_ABOVE_SCREEN = (0.0, 0.08)
LEGEND_BELOW_AXIS = (0.5, -0.16)          # legend centred under the x-axis label
LEGEND_ABOVE_PANEL_SCREEN = (0.0, 0.27)
CONTOUR_LABEL_FRACTION = 0.45             # contour labels sit this far along the speed axis, between trial columns
RUG_HEIGHT = 0.03
BAR_LABEL_PADDING = 6
BAR_AXIS_HEADROOM = 1.15
CAP_SIZE = 5
STAR_SIZE = 20
DATE_ROTATION_DEG = 40
TRIAL_PANEL_RATIOS = [1.15, 1.0]
SUPTITLE_HEIGHT = 0.99
COLOUR_BAR_SHRINK = 0.8
LINE_ALPHA = 0.6
PROBABILITY_AXIS_PADDING = 0.04
DIFFERENCE_MINIMUM_RANGE = 0.1
LEGEND_BELOW_ARROW = (0.0, 0.88)
LEGEND_BELOW_LABEL = (0.0, 0.9)
SURFACE_LABEL_OFFSET = (0, 12)
LEAK_LABEL_OFFSET = (0, 14)
DROPLET_LABEL_OFFSET = (-22, -26)
AIR_ARROW_START = (0.12, 0.92)
AIR_ARROW_END = (0.30, 0.92)
AIR_LABEL_POSITION = (0.31, 0.92)
FLOOR_LABEL_INSET_M = 0.01
DASHED = (0, (5, 3))
DOTTED = (0, (1, 2))
DASH_DOT = (0, (6, 2, 1, 2))
REPORT_STYLE = {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                "font.size": FONTSIZE, "axes.titlesize": TITLE_FONTSIZE, "axes.labelsize": AXIS_LABEL_FONTSIZE,
                "legend.fontsize": LEGEND_FONTSIZE, "legend.title_fontsize": LEGEND_FONTSIZE,
                "figure.titlesize": SUPTITLE_FONTSIZE,
                "xtick.labelsize": FONTSIZE, "ytick.labelsize": FONTSIZE, "axes.linewidth": 1.2,
                "axes.edgecolor": BLACK,
                "xtick.major.size": 6.0, "ytick.major.size": 6.0, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
                "xtick.minor.size": 3.5, "ytick.minor.size": 3.5, "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
                "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                "axes.grid": False, "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "#bdbdbd",
                "legend.fancybox": False, "figure.facecolor": WHITE, "axes.facecolor": WHITE,
                "savefig.facecolor": WHITE, "hatch.linewidth": 1.0}

def apply_report_style():
    """
    Sets matplotlib's defaults for report figures: serif text, boxed axes with inward ticks and no grid.

    INPUTS:
        * none

    OUTPUTS:
        * none (updates matplotlib.rcParams)
    """
    plt.rcParams.update(REPORT_STYLE)


def read_js_object(path, name):
    """
    Reads the JSON object that js/params.js or js/data.js assigns to a constant, so the figures use the dashboard's
    own numbers.

    INPUTS:
        * path: the .js file
        * name: the constant's name, for example "DATA"

    OUTPUTS:
        * the object as a dict
    """
    text = path.read_text()
    body = text.split(f"const {name} = ", 1)[1].split(f";\n  root.MCI_{name}", 1)[0]
    return json.loads(body)


def ode3_parameters(values):
    """
    Converts a set of named ODE3 values (one posterior draw, or the fit) into the parameter dict ODE3 expects.

    INPUTS:
        * values: dict with k_s, k_g, t_g0, sigma, b_g and k_a

    OUTPUTS:
        * ODE3 parameter dict (ode3.unpack output)
    """
    log_values = np.log([values["k_s"], values["k_g"], values["t_g0"], values["sigma"]])
    return ode3.unpack(np.r_[log_values, values["b_g"], np.log(values["k_a"])])


def stream_scenario(conditions):
    """
    The leak description ODE3 was fitted with: a stream landing at the fuel temperature with no flight time.

    INPUTS:
        * conditions: test conditions dict

    OUTPUTS:
        * ODE3 scenario dict
    """
    return {"mode": "stream", "fuel_temperature_C": conditions["T_f_C"], "flight_time_s": 0.0}


def stream_mhsit_c(parameters, kinetic_data, conditions, speeds, air_c = None, pressure_kpa = None):
    """
    ODE3's 50% ignition temperature for a stream, in deg C. The air temperature and pressure default to the chosen
    conditions and may also be arrays, one value per speed.

    INPUTS:
        * parameters: ODE3 parameter dict
        * kinetic_data: ode3.kinetics output
        * conditions: test conditions dict
        * speeds: air speeds (m/s), array
        * air_c: air temperature (deg C), number or array, or None
        * pressure_kpa: air pressure (kPa), number or array, or None

    OUTPUTS:
        * array of MHSIT (deg C), infinite where ODE3 never ignites below 2500 K
    """
    speeds = np.atleast_1d(np.asarray(speeds, dtype = float))
    air_c = conditions["T_a_C"] if air_c is None else air_c
    pressure_kpa = conditions["p_kPa"] if pressure_kpa is None else pressure_kpa
    air_k = np.broadcast_to(np.asarray(air_c, dtype = float) + ZERO_C_IN_K, speeds.shape)
    pressures = np.broadcast_to(np.asarray(pressure_kpa, dtype = float), speeds.shape)
    return ode3.threshold(air_k, speeds, pressures, parameters, kinetic_data, stream_scenario(conditions)) - ZERO_C_IN_K


def posterior_mhsit_matrix(parameter_sets, kinetic_data, conditions, speeds, air_c = None):
    """
    The stream MHSIT for every posterior draw, so credible bands can be taken across draws.

    INPUTS:
        * parameter_sets: list of ODE3 parameter dicts, one per draw
        * kinetic_data: ode3.kinetics output
        * conditions: test conditions dict
        * speeds: air speeds (m/s), array
        * air_c: air temperature (deg C), number or array matching speeds, or None for the chosen conditions

    OUTPUTS:
        * array of MHSIT (deg C), one row per draw and one column per speed
    """
    return np.array([stream_mhsit_c(parameters, kinetic_data, conditions, speeds, air_c)
                     for parameters in parameter_sets])


def credible_band(matrix):
    """
    The 2.5%, 50% and 97.5% points across posterior draws (rows), ignoring non-finite values.

    INPUTS:
        * matrix: array with one row per draw

    OUTPUTS:
        * (low, median, high) arrays
    """
    finite = np.where(np.isfinite(matrix), matrix, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, median, high = np.nanpercentile(finite, CREDIBLE_PERCENTILES, axis = 0)
    return low, median, high


class Mulberry32:
    """
    The dashboard's random number generator (js/sim.js), repeated here so the logistic bands use the same draws.
    """

    def __init__(self, seed):
        """
        Stores the generator state.

        INPUTS:
            * seed: integer seed

        OUTPUTS:
            * none
        """
        self.state = seed & UINT32_MASK
        self.spare_gaussian = None

    def uniform(self):
        """
        Returns the next uniform number with the same 32-bit integer steps as the JavaScript version.

        INPUTS:
            * none

        OUTPUTS:
            * float in [0, 1)
        """
        self.state = (self.state + MULBERRY_INCREMENT) & UINT32_MASK
        mixed = self.state
        mixed = ((mixed ^ (mixed >> MULBERRY_SHIFTS[0])) * (mixed | MULBERRY_ORS[0])) & UINT32_MASK
        mixed ^= (mixed + (((mixed ^ (mixed >> MULBERRY_SHIFTS[1])) * (mixed | MULBERRY_ORS[1])) & UINT32_MASK)) \
            & UINT32_MASK
        return ((mixed ^ (mixed >> MULBERRY_SHIFTS[2])) & UINT32_MASK) / UINT32_RANGE

    def gaussian(self):
        """
        Returns a standard normal number by the Box-Muller method, keeping the second value for the next call as the
        dashboard does.

        INPUTS:
            * none

        OUTPUTS:
            * float
        """
        if self.spare_gaussian is not None:
            value, self.spare_gaussian = self.spare_gaussian, None
            return value
        first = 0.0
        while first <= SMALLEST_UNIFORM:
            first = self.uniform()
        second = self.uniform()
        radius = math.sqrt(-2.0 * math.log(first))
        self.spare_gaussian = radius * math.sin(2.0 * math.pi * second)
        return radius * math.cos(2.0 * math.pi * second)


def logistic_linear_predictor(logistic, weights, pressure_kpa, speed, air_c, surface_c):
    """
    The logistic regression's log-odds of ignition. Inputs are standardised with the training mean and scale, as in
    bayes_uncertainty.py. Any input may be an array, and the arrays broadcast together.

    INPUTS:
        * logistic: logistic posterior from js/data.js (mean, scale, w, cov)
        * weights: intercept then four slopes
        * pressure_kpa, speed: air pressure (kPa) and air speed (m/s)
        * air_c, surface_c: air and surface temperature (deg C)

    OUTPUTS:
        * log-odds, array
    """
    raw_inputs = [np.asarray(pressure_kpa, dtype = float) * PA_PER_KPA, np.asarray(speed, dtype = float),
                  np.asarray(air_c, dtype = float) + ZERO_C_IN_K, np.asarray(surface_c, dtype = float) + ZERO_C_IN_K]
    predictor = weights[0]
    for weight, raw, mean, scale in zip(weights[1:], raw_inputs, logistic["mean"], logistic["scale"]):
        predictor = predictor + weight * (raw - mean) / scale
    return predictor


def logistic_t50_c(logistic, weights, pressure_kpa, speeds, air_c):
    """
    The surface temperature at which the logistic regression gives 50%, found by setting the log-odds to zero.

    INPUTS:
        * logistic: logistic posterior from js/data.js
        * weights: intercept then four slopes
        * pressure_kpa: air pressure (kPa)
        * speeds: air speeds (m/s), array
        * air_c: air temperature (deg C)

    OUTPUTS:
        * array of temperatures (deg C), NaN when the surface slope is not positive
    """
    surface_mean_k = logistic["mean"][LOGISTIC_SURFACE_INDEX]
    rest = logistic_linear_predictor(logistic, weights, pressure_kpa, speeds, air_c, surface_mean_k - ZERO_C_IN_K)
    surface_weight = weights[LOGISTIC_SURFACE_INDEX + 1]
    if surface_weight <= 0:
        return np.full_like(np.asarray(rest, dtype = float), np.nan)
    return surface_mean_k - rest / surface_weight * logistic["scale"][LOGISTIC_SURFACE_INDEX] - ZERO_C_IN_K


def logistic_weight_draws(logistic):
    """
    Draws from the logistic regression's Laplace posterior with the dashboard's seeded generator, so the bands match
    the dashboard.

    INPUTS:
        * logistic: logistic posterior from js/data.js

    OUTPUTS:
        * array of weight vectors, one row per draw
    """
    cholesky = np.linalg.cholesky(np.array(logistic["cov"]))
    generator = Mulberry32(LOGISTIC_SEED)
    mean = np.array(logistic["w"])
    draws = []
    for draw_number in range(LOGISTIC_DRAW_COUNT):
        normals = np.array([generator.gaussian() for coefficient in mean])
        draws.append(mean + cholesky @ normals)
    return np.array(draws)


def speed_axis(conditions, trials):
    """
    Air speeds for the speed sweeps: from still air to a little past the fastest trial and the chosen speed.

    INPUTS:
        * conditions: test conditions dict
        * trials: trial columns from js/data.js

    OUTPUTS:
        * (speeds array in m/s, fastest tested speed in m/s)
    """
    fastest_tested = max(trials["U"])
    top = max(SPEED_HEADROOM * fastest_tested, OPERATING_SPEED_HEADROOM * conditions["U"], SPEED_AXIS_MINIMUM_M_S)
    return np.linspace(0.0, top, SPEED_POINTS), fastest_tested


def gas_time_s(speeds, parameters):
    """
    t_g, the time the gas spends next to the hot surface, in the log1p form t_g0 / (1 + b ln(1 + U / U_ref)).

    INPUTS:
        * speeds: air speed (m/s), number or array
        * parameters: ODE3 parameter dict

    OUTPUTS:
        * array of t_g (s)
    """
    return ode3.gas_time(np.atleast_1d(np.asarray(speeds, dtype = float)), parameters,
                         ode3.scenario_with_defaults(None))


def gas_temperature_k(times, surface_c, conditions, parameters, kinetic_data):
    """
    The gas parcel's temperature next to the wall. It solves dT/dt = k_s (T_s - T) + k_g (T_L - T) + k_a (T_a - T) in
    closed form: the surface heats the gas, and the droplet (at its boiling point T_L) and the ventilation air cool
    it. The gas starts at the fuel's boiling point when the film forms.

    INPUTS:
        * times: time since the film forms (s), array
        * surface_c: surface temperature (deg C)
        * conditions: test conditions dict (air temperature)
        * parameters: ODE3 parameter dict
        * kinetic_data: ode3.kinetics output (boiling point)

    OUTPUTS:
        * array of gas temperatures (K)
    """
    rate = parameters["k_s"] + parameters["k_g"] + parameters["k_a"]
    surface_k = surface_c + ZERO_C_IN_K
    air_k = conditions["T_a_C"] + ZERO_C_IN_K
    start_k = kinetic_data["liquid"]["T_b_C"] + ZERO_C_IN_K
    equilibrium_k = (parameters["k_s"] * surface_k + parameters["k_g"] * start_k + parameters["k_a"] * air_k) / rate
    return equilibrium_k + (start_k - equilibrium_k) * np.exp(-rate * times)


def inverse_ignition_delay(gas_k, pressure_kpa, kinetic_data):
    """
    1 / tau, the rate at which the ignition clock runs, from the report's Arrhenius fit for JP-8.

    INPUTS:
        * gas_k: gas temperature (K), array
        * pressure_kpa: air pressure (kPa)
        * kinetic_data: ode3.kinetics output

    OUTPUTS:
        * array of 1 / tau (1/s)
    """
    pressure_term = kinetic_data["n"] * np.log(pressure_kpa / ode3.P0_KPA)
    return np.exp(pressure_term - kinetic_data["log_f"] - kinetic_data["E_over_R"] / np.asarray(gas_k, dtype = float))


def ignition_integral(times, surface_c, conditions, parameters, kinetic_data):
    """
    The Livengood-Wu ignition integral I(t), the integral of dt / tau along the gas parcel's heating. Ignition is
    predicted when I reaches 1 before the gas leaves the hot zone.

    INPUTS:
        * times: time since the film forms (s), array starting at 0
        * surface_c: surface temperature (deg C)
        * conditions: test conditions dict
        * parameters: ODE3 parameter dict
        * kinetic_data: ode3.kinetics output

    OUTPUTS:
        * array of I(t)
    """
    gas_k = gas_temperature_k(times, surface_c, conditions, parameters, kinetic_data)
    return cumulative_trapezoid(inverse_ignition_delay(gas_k, conditions["p_kPa"], kinetic_data), times, initial = 0.0)


def table9_applies(conditions):
    """
    Whether the chosen air temperature and pressure are close enough to Table 9's 120 F and 14.4 psia to show it.

    INPUTS:
        * conditions: test conditions dict

    OUTPUTS:
        * bool
    """
    close_air = abs(conditions["T_a_C"] - TABLE9_AIR_C) <= TABLE9_AIR_TOLERANCE_C
    close_pressure = abs(conditions["p_kPa"] - TABLE9_PRESSURE_KPA) <= TABLE9_PRESSURE_TOLERANCE_KPA
    return close_air and close_pressure


def shade_untested_speeds(axis, fastest_tested, top_speed, label_height = TEXT_TOP):
    """
    Greys out the air speeds faster than any trial, where the model is extrapolating.

    INPUTS:
        * axis: matplotlib axes with air speed on x
        * fastest_tested: fastest trial speed (m/s)
        * top_speed: right edge of the axis (m/s)
        * label_height: height of the "untested" label as a fraction of the axis

    OUTPUTS:
        * none
    """
    if fastest_tested < top_speed:
        axis.axvspan(fastest_tested, top_speed, color = LIGHT_GREY, lw = 0, zorder = 0)
        axis.text(top_speed, label_height, "untested  ", transform = axis.get_xaxis_transform(), ha = "right",
                  va = "top", fontsize = FONTSIZE, color = DARK_GREY, style = "italic")


def overlay_trials(axis, x_values, y_values, fires, with_labels = True):
    """
    Plots trials as filled red triangles (fire) and open circles (no fire), the same marks in every figure.

    INPUTS:
        * axis: matplotlib axes
        * x_values, y_values: trial coordinates, arrays
        * fires: bool array, True where the trial ignited
        * with_labels: add legend labels with counts

    OUTPUTS:
        * none
    """
    fire_label = f"Fire ({fires.sum()})" if with_labels else None
    no_fire_label = f"No fire ({(~fires).sum()})" if with_labels else None
    # trials that ignited
    axis.scatter(x_values[fires], y_values[fires], marker = "^", s = MARKER_AREA, color = RED, edgecolors = BLACK,
                 linewidths = EDGE_WIDTH, zorder = 5, label = fire_label)
    # trials that did not ignite
    axis.scatter(x_values[~fires], y_values[~fires], marker = "o", s = MARKER_AREA, facecolors = WHITE,
                 edgecolors = BLACK, linewidths = EDGE_WIDTH, zorder = 5, label = no_fire_label)


def percent_axis(axis, which = "y"):
    """
    Shows a probability axis as percentages.

    INPUTS:
        * axis: matplotlib axes
        * which: "x" or "y"

    OUTPUTS:
        * none
    """
    formatter = FuncFormatter(lambda value, position: f"{PERCENT * value:.0f}%")
    if which == "y":
        axis.yaxis.set_major_formatter(formatter)
    else:
        axis.xaxis.set_major_formatter(formatter)


def in_view_tick_labels(axis_object, limits):
    """
    The visible major tick labels whose ticks lie inside the axis limits, sorted by tick position.

    INPUTS:
        * axis_object: axis.xaxis or axis.yaxis
        * limits: the axis limits (low, high)

    OUTPUTS:
        * list of matplotlib Text objects
    """
    low, high = min(limits), max(limits)
    span = (high - low) * 1e-9
    pairs = zip(axis_object.get_majorticklocs(), axis_object.get_major_ticks())
    labels = [(location, tick.label1) for location, tick in pairs
              if low - span <= location <= high + span and tick.label1.get_visible() and tick.label1.get_text()]
    return [pair[1] for pair in sorted(labels, key = lambda pair: pair[0])]


def separate_corner_labels(figure):
    """
    At large text sizes the lowest y tick label can run into the first x tick label where the axes meet. Where the
    two overlap, the y label is lifted to sit on top of its tick so both stay readable.

    INPUTS:
        * figure: matplotlib figure

    OUTPUTS:
        * none (updates the tick labels)
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis in figure.axes:
        x_labels = in_view_tick_labels(axis.xaxis, axis.get_xlim())
        y_labels = in_view_tick_labels(axis.yaxis, axis.get_ylim())
        if not x_labels or not y_labels:
            continue
        first_x = x_labels[-1] if axis.xaxis_inverted() else x_labels[0]
        lowest_y = y_labels[-1] if axis.yaxis_inverted() else y_labels[0]
        if first_x.get_window_extent(renderer).overlaps(lowest_y.get_window_extent(renderer)):
            lowest_y.set_verticalalignment("bottom")


def save_figure(figure, path):
    """
    Applies any figure-specific font increase, writes a PNG at report resolution and closes it.

    INPUTS:
        * figure: matplotlib figure
        * path: output file

    OUTPUTS:
        * none (writes the file)
    """
    if path.name in LARGER_FONT_FIGURES:
        for text in figure.findobj(match = Text):
            text.set_fontsize(text.get_fontsize() * LARGER_FONT_SCALE)
    separate_corner_labels(figure)
    figure.savefig(path, dpi = DPI, bbox_inches = "tight")
    plt.close(figure)


def figure_gas_heating(conditions, fit_parameters, kinetic_data, output_directory):
    """
    Plots the gas parcel's temperature next to the hot surface against time for four surface temperatures. The gas
    starts at the boiling point when the film forms and heats towards an equilibrium set by k_s, k_g and k_a, until it
    leaves the hot zone at t_g.

    INPUTS:
        * conditions: test conditions dict
        * fit_parameters: ODE3 fitted parameters
        * kinetic_data: ode3.kinetics output
        * output_directory: folder for the PNG

    OUTPUTS:
        * 01.png
    """
    gas_time = float(gas_time_s(conditions["U"], fit_parameters)[0])
    times = np.linspace(0.0, TIME_AXIS_EXTENSION * gas_time, TIME_POINTS)
    cool_c = gas_temperature_k(times, SURFACE_COOL_C, conditions, fit_parameters, kinetic_data) - ZERO_C_IN_K
    warm_c = gas_temperature_k(times, SURFACE_WARM_C, conditions, fit_parameters, kinetic_data) - ZERO_C_IN_K
    near_c = gas_temperature_k(times, SURFACE_NEAR_C, conditions, fit_parameters, kinetic_data) - ZERO_C_IN_K
    hot_c = gas_temperature_k(times, SURFACE_HOT_C, conditions, fit_parameters, kinetic_data) - ZERO_C_IN_K
    boiling_c = kinetic_data["liquid"]["T_b_C"]

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    # time after the gas has left the hot zone
    axis.axvspan(gas_time, times[-1], color = LIGHT_GREY, lw = 0)
    axis.axvline(gas_time, color = BLACK, lw = LINE_REFERENCE, ls = DASHED)
    axis.text(gas_time, TEXT_LOW, f"gas leaves the hot zone \n$t_g$ = {gas_time:.2f} s ",
              transform = axis.get_xaxis_transform(), ha = "right", va = "top", fontsize = FONTSIZE)
    # coolest surface
    axis.plot(times, cool_c, color = RED_RAMP[0], lw = LINE_MAIN, label = f"Surface {SURFACE_COOL_C:.0f} °C")
    # second surface
    axis.plot(times, warm_c, color = RED_RAMP[1], lw = LINE_MAIN, ls = DASH_DOT,
              label = f"Surface {SURFACE_WARM_C:.0f} °C")
    # surface close to the stream MHSIT
    axis.plot(times, near_c, color = RED_RAMP[2], lw = LINE_MAIN, ls = DASHED,
              label = f"Surface {SURFACE_NEAR_C:.0f} °C")
    # hottest surface
    axis.plot(times, hot_c, color = RED_RAMP[3], lw = LINE_MAIN, label = f"Surface {SURFACE_HOT_C:.0f} °C")
    # starting temperature of the gas
    axis.axhline(boiling_c, color = MID_GREY, lw = LINE_REFERENCE, ls = DOTTED)
    axis.text(times[-1] * BOILING_LABEL_FRACTION, boiling_c, f"boiling point {boiling_c:.0f} °C (start)",
              ha = "left", va = "bottom",
              fontsize = FONTSIZE, color = DARK_GREY)
    axis.set(xlim = (0.0, times[-1]), xlabel = "Time since the fuel film forms (s)", ylabel = "Gas temperature (°C)",
             title = f"Gas heating next to the hot surface ({FUEL}, {conditions['U']:.2f} m/s, "
                     f"{conditions['T_a_C']:.1f} °C air)")
    axis.legend(loc = "center right")
    save_figure(figure, output_directory / "01.png")


def figure_ignition_clock(conditions, fit_parameters, kinetic_data, output_directory):
    """
    Plots the ignition integral I(t) for the same four surface temperatures. ODE3 predicts ignition (50% point) when
    I reaches 1 before the gas leaves the hot zone, so the surface that just reaches 1 at t_g sits at the MHSIT.

    INPUTS:
        * conditions: test conditions dict
        * fit_parameters: ODE3 fitted parameters
        * kinetic_data: ode3.kinetics output
        * output_directory: folder for the PNG

    OUTPUTS:
        * 02.png
    """
    gas_time = float(gas_time_s(conditions["U"], fit_parameters)[0])
    times = np.linspace(0.0, TIME_AXIS_EXTENSION * gas_time, TIME_POINTS)
    cool = ignition_integral(times, SURFACE_COOL_C, conditions, fit_parameters, kinetic_data)
    warm = ignition_integral(times, SURFACE_WARM_C, conditions, fit_parameters, kinetic_data)
    near = ignition_integral(times, SURFACE_NEAR_C, conditions, fit_parameters, kinetic_data)
    hot = ignition_integral(times, SURFACE_HOT_C, conditions, fit_parameters, kinetic_data)
    mhsit_c = float(stream_mhsit_c(fit_parameters, kinetic_data, conditions, [conditions["U"]])[0])

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    axis.axvspan(gas_time, times[-1], color = LIGHT_GREY, lw = 0)
    axis.axvline(gas_time, color = BLACK, lw = LINE_REFERENCE, ls = DASHED)
    axis.text(gas_time, TEXT_TOP, f"  $t_g$ = {gas_time:.2f} s", transform = axis.get_xaxis_transform(), va = "top",
              fontsize = FONTSIZE)
    # ignition line
    axis.axhline(1.0, color = BLACK, lw = LINE_REFERENCE)
    axis.text(times[1], 1.0, "ignition, I = 1", va = "bottom", fontsize = FONTSIZE)
    # coolest surface
    axis.plot(times[1:], cool[1:], color = RED_RAMP[0], lw = LINE_MAIN, label = f"Surface {SURFACE_COOL_C:.0f} °C")
    # second surface
    axis.plot(times[1:], warm[1:], color = RED_RAMP[1], lw = LINE_MAIN, ls = DASH_DOT,
              label = f"Surface {SURFACE_WARM_C:.0f} °C")
    # surface close to the stream MHSIT
    axis.plot(times[1:], near[1:], color = RED_RAMP[2], lw = LINE_MAIN, ls = DASHED,
              label = f"Surface {SURFACE_NEAR_C:.0f} °C")
    # hottest surface
    axis.plot(times[1:], hot[1:], color = RED_RAMP[3], lw = LINE_MAIN, label = f"Surface {SURFACE_HOT_C:.0f} °C")
    axis.set_yscale("log")
    axis.set(xlim = (0.0, times[-1]), ylim = (CLOCK_FLOOR, CLOCK_HEADROOM * max(hot[-1], 1.0)),
             xlabel = "Time since the fuel film forms (s)", ylabel = "Ignition integral $I(t) = \\int dt / \\tau$",
             title = f"Ignition clock (Livengood-Wu): stream MHSIT here is {mhsit_c:.0f} °C")
    axis.legend(loc = "lower right")
    save_figure(figure, output_directory / "02.png")


def figure_ignition_delay(conditions, fit_parameters, kinetic_data, fastest_tested, output_directory):
    """
    Plots JP-8's ignition delay against gas temperature, with the gas time at three air speeds. The gas must get hot
    enough for tau to fall to roughly t_g, so a shorter t_g (faster air) needs a hotter gas.

    INPUTS:
        * conditions: test conditions dict
        * fit_parameters: ODE3 fitted parameters
        * kinetic_data: ode3.kinetics output
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 03.png
    """
    gas_c = np.linspace(*DELAY_TEMPERATURE_RANGE_C, DELAY_POINTS)
    delay_s = 1.0 / inverse_ignition_delay(gas_c + ZERO_C_IN_K, conditions["p_kPa"], kinetic_data)
    still_s = float(gas_time_s(0.0, fit_parameters)[0])
    operating_s = float(gas_time_s(conditions["U"], fit_parameters)[0])
    fastest_s = float(gas_time_s(fastest_tested, fit_parameters)[0])

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    # Arrhenius ignition delay
    axis.plot(gas_c, delay_s, color = BLUE, lw = LINE_MAIN,
              label = f"Ignition delay $\\tau$ of {FUEL} at {conditions['p_kPa']:.1f} kPa")
    # gas time in still air
    axis.axhline(still_s, color = GREEN, lw = LINE_SECOND, ls = DASHED, label = f"$t_g$ in still air ({still_s:.2f} s)")
    # gas time at the chosen air speed
    axis.axhline(operating_s, color = RED, lw = LINE_SECOND, ls = DASH_DOT,
                 label = f"$t_g$ at {conditions['U']:.2f} m/s ({operating_s:.2f} s)")
    # gas time at the fastest trial speed
    axis.axhline(fastest_s, color = BLACK, lw = LINE_SECOND, ls = DOTTED,
                 label = f"$t_g$ at {fastest_tested:.2f} m/s, fastest trial ({fastest_s:.2f} s)")
    axis.set_yscale("log")
    axis.set(xlim = DELAY_TEMPERATURE_RANGE_C, xlabel = "Gas temperature (°C)", ylabel = "Time (s)",
             title = f"Ignition delay of {FUEL} against the gas time $t_g$")
    axis.legend(loc = "upper right")
    save_figure(figure, output_directory / "03.png")


def figure_gas_time(conditions, data, fit_parameters, speeds, fastest_tested, output_directory):
    """
    Plots the gas time t_g against air speed: the fitted curve and the posterior median with its 95% credible band.
    The trial speeds are marked along the bottom.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * fit_parameters: ODE3 fitted parameters
        * speeds: air speeds (m/s), array
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 04.png
    """
    draws = data["posterior"]["draws"]
    draw_times = np.array([draw["t_g0"] / (1.0 + draw["b_g"] * np.log1p(speeds / U_REF_M_S)) for draw in draws])
    low, median, high = credible_band(draw_times)
    fitted = gas_time_s(speeds, fit_parameters)
    trial_speeds = np.array(data["trials"]["U"])

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    shade_untested_speeds(axis, fastest_tested, speeds[-1], TEXT_LOW)
    # posterior band and median
    axis.fill_between(speeds, low, high, color = BLUE, alpha = BAND_ALPHA, lw = 0, label = "95% credible band")
    axis.plot(speeds, median, color = BLUE, lw = LINE_MAIN, label = "Posterior median")
    # fitted curve (posterior mode)
    axis.plot(speeds, fitted, color = RED, lw = LINE_SECOND, ls = DASHED,
              label = f"Fit: $t_{{g,0}}$ = {fit_parameters['t_g0']:.2f} s, b = {fit_parameters['b_g']:.3f}")
    # trial speeds as a rug
    axis.plot(trial_speeds, np.full(len(trial_speeds), RUG_HEIGHT), "|", color = BLACK, ms = MARKER_SIZE,
              transform = axis.get_xaxis_transform(), label = "Trial air speeds")
    axis.axvline(conditions["U"], color = DARK_GREY, lw = LINE_REFERENCE, ls = DOTTED)
    axis.set_yscale("log")
    axis.set_ylim(top = np.nanmax(high) * GAS_TIME_HEADROOM)
    axis.set(xlim = (0.0, speeds[-1]), xlabel = "Air speed (m/s)", ylabel = "Gas time next to the wall, $t_g$ (s)",
             title = "Gas time: $t_g = t_{g,0} \\, / \\, (1 + b \\ln(1 + U / U_{ref}))$")
    axis.legend(loc = "upper center", ncol = 2)
    save_figure(figure, output_directory / "04.png")


def figure_limiting_stage(conditions, data, fit_parameters, kinetic_data, speeds, fastest_tested, output_directory):
    """
    Plots ODE3's two limits against air speed for a stream: the film limit (the film must form within the 10 s
    stream) and the chemistry limit (the clock must reach 1 within t_g). MHSIT is the higher of the two.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js (Table 9)
        * fit_parameters: ODE3 fitted parameters
        * kinetic_data: ode3.kinetics output
        * speeds: air speeds (m/s), array
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 05.png
    """
    air_k = np.full_like(speeds, conditions["T_a_C"] + ZERO_C_IN_K)
    pressures = np.full_like(speeds, conditions["p_kPa"])
    surface_k = np.full_like(speeds, conditions["T_s_C"] + ZERO_C_IN_K)
    stage_values = ode3.stages(surface_k, air_k, speeds, pressures, fit_parameters, kinetic_data,
                               stream_scenario(conditions))
    chemistry_c = stage_values["T_chem"] - ZERO_C_IN_K
    film_c = stage_values["T_film"] - ZERO_C_IN_K

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    shade_untested_speeds(axis, fastest_tested, speeds[-1])
    # chemistry limit
    axis.plot(speeds, chemistry_c, color = BLUE, lw = LINE_MAIN,
              label = "Chemistry limit (clock reaches 1 within $t_g$)")
    # film limit
    axis.plot(speeds, film_c, color = GREEN, lw = LINE_MAIN, ls = DASHED,
              label = "Film limit (film forms within the 10 s stream)")
    # measured MHSIT from Table 9
    if table9_applies(conditions):
        axis.plot([row["velocity_m_s"] for row in data["table9"]], [row["mhsit_C"] for row in data["table9"]], "s",
                  color = RED, mec = BLACK, mew = EDGE_WIDTH, ms = MARKER_SIZE, label = "Table 9 MHSIT (measured)")
    # fixed screening temperature
    axis.axhline(SCREEN_TEMPERATURE_C, color = BLACK, lw = LINE_REFERENCE, ls = DOTTED, label = "Fixed 200 °C screen")
    axis.set(xlim = (0.0, speeds[-1]), xlabel = "Air speed (m/s)", ylabel = "Surface temperature (°C)",
             title = "Which stage sets the ignition temperature of a stream")
    axis.legend(loc = "center left")
    save_figure(figure, output_directory / "05.png")


def figure_trials(data, trial_dates, trial_fires, output_directory):
    """
    Plots the JP-8 trials: (a) air speed against surface temperature, by outcome, and (b) the number of fires and
    non-fires on each test date (the groups left out in turn for the held-out scores).

    INPUTS:
        * data: JP-8 block of js/data.js
        * trial_dates: test date of each trial, array of strings
        * trial_fires: 0/1 outcome of each trial, in the same order as trial_dates
        * output_directory: folder for the PNG

    OUTPUTS:
        * 06.png
    """
    trials = data["trials"]
    speeds = np.array(trials["U"])
    surfaces = np.array(trials["T_s_C"])
    fires = np.array(trials["fire"]) == 1
    dates = sorted(set(trial_dates))
    fire_counts = np.array([np.sum((trial_dates == date) & (trial_fires == 1)) for date in dates])
    no_fire_counts = np.array([np.sum((trial_dates == date) & (trial_fires == 0)) for date in dates])
    positions = np.arange(len(dates))

    figure, (left, right) = plt.subplots(1, 2, figsize = SIZE_WIDE, gridspec_kw = {"width_ratios": TRIAL_PANEL_RATIOS})
    # (a) trial conditions
    overlay_trials(left, speeds, surfaces, fires)
    left.set(xlabel = "Air speed (m/s)", ylabel = "Surface temperature (°C)",
             title = f"(a) {len(fires)} {FUEL} stream trials, location 5")
    left.legend(loc = "lower right")
    # (b) non-fires per test date
    right.bar(positions, no_fire_counts, width = BAR_WIDTH, color = WHITE, edgecolor = BLACK, lw = EDGE_WIDTH,
              label = "No fire")
    # (b) fires per test date, stacked on top
    right.bar(positions, fire_counts, width = BAR_WIDTH, bottom = no_fire_counts, color = RED, edgecolor = BLACK,
              lw = EDGE_WIDTH, label = "Fire")
    right.set_xticks(positions, dates, rotation = DATE_ROTATION_DEG, ha = "right")
    right.set(ylabel = "Trials", title = "(b) Trials on each test date")
    right.legend(loc = "upper left")
    figure.set_layout_engine("tight")
    save_figure(figure, output_directory / "06.png")


def figure_probability(conditions, data, parameter_sets, sigmas, kinetic_data, output_directory):
    """
    Plots ignition probability against surface temperature at the chosen air conditions, for ODE3 (posterior median
    and 95% credible band) and logistic regression (Laplace median and band). Trials near the chosen air speed are
    marked at 0 (no fire) and 1 (fire).

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * parameter_sets: ODE3 parameter dicts, one per posterior draw
        * sigmas: probit sigma of each draw (K)
        * kinetic_data: ode3.kinetics output
        * output_directory: folder for the PNG

    OUTPUTS:
        * 07.png
    """
    lowest_c = min(PROBABILITY_TEMPERATURE_RANGE_C[0], conditions["T_s_C"] - PROBABILITY_TEMPERATURE_MARGIN_C)
    highest_c = max(PROBABILITY_TEMPERATURE_RANGE_C[1], conditions["T_s_C"] + PROBABILITY_TEMPERATURE_MARGIN_C)
    temperatures = np.linspace(lowest_c, highest_c, PROBABILITY_POINTS)
    mhsit_draws = posterior_mhsit_matrix(parameter_sets, kinetic_data, conditions, [conditions["U"]])[:, 0]
    ode_low, ode_median, ode_high = credible_band(norm.cdf((temperatures[None, :] - mhsit_draws[:, None])
                                                           / sigmas[:, None]))
    logistic = data["logistic"]
    log_odds = logistic_linear_predictor(logistic, np.array(logistic["w"]), conditions["p_kPa"], conditions["U"],
                                         conditions["T_a_C"], temperatures)
    unit_inputs = np.eye(len(logistic["w"]))
    gradients = np.array([logistic_linear_predictor(logistic, unit, conditions["p_kPa"], conditions["U"],
                                                    conditions["T_a_C"], temperatures) for unit in unit_inputs]).T
    log_odds_sd = np.sqrt(np.einsum("ij,jk,ik->i", gradients, np.array(logistic["cov"]), gradients))
    trials = data["trials"]
    nearby = np.abs(np.array(trials["U"]) - conditions["U"]) <= NEARBY_SPEED_WINDOW_M_S
    nearby_surfaces = np.array(trials["T_s_C"])[nearby]
    nearby_fires = np.array(trials["fire"])[nearby] == 1

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    # logistic regression band and median
    axis.fill_between(temperatures, expit(log_odds - Z_975 * log_odds_sd), expit(log_odds + Z_975 * log_odds_sd),
                      color = GREEN, alpha = BAND_ALPHA, lw = 0)
    axis.plot(temperatures, expit(log_odds), color = GREEN, lw = LINE_MAIN, ls = DASHED,
              label = "Logistic regression (median, 95% band)")
    # ODE3 band and median
    axis.fill_between(temperatures, ode_low, ode_high, color = BLUE, alpha = BAND_ALPHA, lw = 0)
    axis.plot(temperatures, ode_median, color = BLUE, lw = LINE_MAIN, label = "ODE3 (median, 95% band)")
    # nearby trials at 0 and 1
    overlay_trials(axis, nearby_surfaces, nearby_fires.astype(float), nearby_fires, with_labels = False)
    axis.scatter([], [], marker = "^", s = MARKER_AREA, color = RED, edgecolors = BLACK,
                 label = f"Trials within {NEARBY_SPEED_WINDOW_M_S} m/s (fire at 1, no fire at 0)")
    axis.axvline(conditions["T_s_C"], color = DARK_GREY, lw = LINE_REFERENCE, ls = DOTTED)
    axis.set(xlim = (lowest_c, highest_c), ylim = (-PROBABILITY_AXIS_PADDING, 1.0 + PROBABILITY_AXIS_PADDING),
             xlabel = "Surface temperature (°C)",
             ylabel = "Ignition probability",
             title = f"Ignition probability at {conditions['U']:.2f} m/s, {conditions['T_a_C']:.1f} °C air, "
                     f"{conditions['p_kPa']:.1f} kPa")
    percent_axis(axis)
    axis.legend(loc = "upper center", bbox_to_anchor = LEGEND_BELOW_AXIS, ncol = 2)
    save_figure(figure, output_directory / "07.png")


def figure_screening(data, output_directory):
    """
    Plots missed fires and false flags on held-out test dates for five screening policies, as grouped bars.

    INPUTS:
        * data: JP-8 block of js/data.js
        * output_directory: folder for the PNG

    OUTPUTS:
        * 08.png
    """
    rows = data["screening"]["rows"]
    labels = [SCREENING_LABELS[row["policy"]] for row in rows]
    missed = [row["missed"] for row in rows]
    false_flags = [row["false_flags"] for row in rows]
    positions = np.arange(len(rows))

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    # missed fires
    missed_bars = axis.barh(positions - BAR_HEIGHT / 2, missed, height = BAR_HEIGHT, color = RED, edgecolor = WHITE,
                            label = "Missed fires")
    # false flags
    flag_bars = axis.barh(positions + BAR_HEIGHT / 2, false_flags, height = BAR_HEIGHT, color = BLUE,
                          edgecolor = WHITE, hatch = "///", label = "False flags")
    axis.bar_label(missed_bars, padding = BAR_LABEL_PADDING, fontsize = FONTSIZE)
    axis.bar_label(flag_bars, padding = BAR_LABEL_PADDING, fontsize = FONTSIZE)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    screening = data["screening"]
    axis.set(xlabel = "Held-out trials",
             title = f"Screening on held-out test dates ({screening['trials']} trials, {screening['fires']} fires)")
    axis.set_xlim(0, max(max(missed), max(false_flags)) * BAR_AXIS_HEADROOM)
    axis.legend(loc = "center right")
    save_figure(figure, output_directory / "08.png")


def figure_brier(data, base_rate_brier, output_directory):
    """
    Plots the held-out Brier score of each model and of two simple baselines. Lower is better. The Brier score
    penalises an over-cautious screen as much as a missed fire.

    INPUTS:
        * data: JP-8 block of js/data.js
        * base_rate_brier: held-out Brier of predicting each training set's fire rate
        * output_directory: folder for the PNG

    OUTPUTS:
        * 09.png
    """
    scores = data["screening"]["held_out_brier"]
    labels = ["ODE3", "Logistic\nregression", "Fire rate of the\ntraining dates", "Fixed 200 °C\nscreen"]
    values = [scores["ode"], scores["logistic"], base_rate_brier, scores["fixed_200c"]]
    colours = [BLUE, GREEN, MID_GREY, DARK_GREY]
    hatches = ["", "///", "", "..."]

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    bars = axis.bar(labels, values, width = BAR_WIDTH, color = colours, edgecolor = WHITE, hatch = hatches)
    axis.bar_label(bars, fmt = "%.3f", padding = BAR_LABEL_PADDING, fontsize = FONTSIZE)
    axis.set(ylabel = "Held-out Brier score (lower is better)", ylim = (0.0, max(values) * BAR_AXIS_HEADROOM),
             title = "Held-out Brier score, each test date left out in turn")
    save_figure(figure, output_directory / "09.png")


def figure_boundaries(conditions, data, mhsit_matrix, speeds, fastest_tested, weight_draws, output_directory):
    """
    Plots the 50% ignition boundary against air speed for ODE3 and logistic regression, each with a 95% band, with
    Table 9's measured MHSIT, the fixed 200 deg C screen and the chosen conditions.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * mhsit_matrix: ODE3 stream MHSIT (deg C), one row per draw, one column per speed
        * speeds: air speeds (m/s), array
        * fastest_tested: fastest trial speed (m/s)
        * weight_draws: logistic weight draws
        * output_directory: folder for the PNG

    OUTPUTS:
        * 10.png
    """
    ode_low, ode_median, ode_high = credible_band(mhsit_matrix)
    logistic = data["logistic"]
    logistic_draws_c = np.array([logistic_t50_c(logistic, weights, conditions["p_kPa"], speeds, conditions["T_a_C"])
                                 for weights in weight_draws])
    logistic_low, logistic_middle, logistic_high = credible_band(logistic_draws_c)
    logistic_median = logistic_t50_c(logistic, np.array(logistic["w"]), conditions["p_kPa"], speeds,
                                     conditions["T_a_C"])
    show_table9 = table9_applies(conditions)
    every_value = np.r_[SCREEN_TEMPERATURE_C, conditions["T_s_C"], ode_low, ode_high, logistic_low, logistic_high]
    every_value = every_value[np.isfinite(every_value)]
    lowest_c = math.floor((every_value.min() - BOUNDARY_MARGIN_C) / BOUNDARY_ROUNDING_C) * BOUNDARY_ROUNDING_C
    highest_c = math.ceil((every_value.max() + BOUNDARY_MARGIN_C) / BOUNDARY_ROUNDING_C) * BOUNDARY_ROUNDING_C

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    shade_untested_speeds(axis, fastest_tested, speeds[-1])
    # logistic regression band and median
    axis.fill_between(speeds, logistic_low, logistic_high, color = GREEN, alpha = BAND_ALPHA, lw = 0)
    axis.plot(speeds, logistic_median, color = GREEN, lw = LINE_MAIN, ls = DASHED, label = "Logistic, P = 50%")
    # ODE3 band and median
    axis.fill_between(speeds, ode_low, ode_high, color = BLUE, alpha = BAND_ALPHA, lw = 0)
    axis.plot(speeds, ode_median, color = BLUE, lw = LINE_MAIN, label = "ODE3, P = 50%")
    # measured MHSIT from Table 9
    if show_table9:
        axis.plot([row["velocity_m_s"] for row in data["table9"]], [row["mhsit_C"] for row in data["table9"]], "s-",
                  color = RED, mec = BLACK, mew = EDGE_WIDTH, ms = MARKER_SIZE, lw = LINE_THIN,
                  label = "Table 9 MHSIT (measured)")
    # fixed screening temperature
    axis.axhline(SCREEN_TEMPERATURE_C, color = BLACK, lw = LINE_REFERENCE, ls = DOTTED, label = "Fixed 200 °C screen")
    # chosen conditions
    axis.plot(min(conditions["U"], speeds[-1]), conditions["T_s_C"], "D", color = BLACK, mec = WHITE,
              ms = MARKER_SIZE, label = "Chosen conditions")
    axis.set(xlim = (0.0, speeds[-1]), ylim = (lowest_c, highest_c), xlabel = "Air speed (m/s)",
             ylabel = "Surface temperature (°C)",
             title = f"50% ignition boundary, 95% bands ({conditions['T_a_C']:.1f} °C air, "
                     f"{conditions['p_kPa']:.1f} kPa)")
    axis.legend(loc = "lower left", bbox_to_anchor = LEGEND_ABOVE_SCREEN, fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "10.png")


def calibration_points(predicted, observed):
    """
    Groups trials into bins of equal size by predicted probability and returns the mean prediction, the observed fire
    fraction and its 95% Wilson interval in each bin.

    INPUTS:
        * predicted: predicted probability of each trial, array
        * observed: 0/1 outcome of each trial, array

    OUTPUTS:
        * (mean predicted, observed fraction, lower error, upper error) arrays, one value per bin
    """
    order = np.argsort(predicted)
    bins = np.array_split(order, CALIBRATION_BIN_COUNT)
    mean_predicted = np.array([predicted[members].mean() for members in bins])
    counts = np.array([len(members) for members in bins], dtype = float)
    fires = np.array([observed[members].sum() for members in bins], dtype = float)
    fraction = fires / counts
    centre = (fraction + Z_975 ** 2 / (2 * counts)) / (1 + Z_975 ** 2 / counts)
    half_width = Z_975 * np.sqrt(fraction * (1 - fraction) / counts + Z_975 ** 2 / (4 * counts ** 2)) \
        / (1 + Z_975 ** 2 / counts)
    return mean_predicted, fraction, fraction - (centre - half_width), (centre + half_width) - fraction


def figure_calibration(conditions, data, parameter_sets, kinetic_data, weight_draws, output_directory):
    """
    Plots a calibration diagram for both models on the trials: the posterior mean predicted probability against
    the observed fire fraction, in five bins of equal size. Points on the diagonal are well calibrated.

    INPUTS:
        * conditions: test conditions dict (fuel temperature)
        * data: JP-8 block of js/data.js
        * parameter_sets: ODE3 parameter dicts, one per posterior draw
        * kinetic_data: ode3.kinetics output
        * weight_draws: logistic weight draws
        * output_directory: folder for the PNG

    OUTPUTS:
        * 11.png
    """
    trials = data["trials"]
    surfaces = np.array(trials["T_s_C"])
    speeds = np.array(trials["U"])
    airs = np.array(trials["T_a_C"])
    pressures = np.array(trials["p_kPa"])
    observed = np.array(trials["fire"])
    ode_predicted = np.mean([norm.cdf((surfaces - stream_mhsit_c(parameters, kinetic_data, conditions, speeds, airs,
                                                                 pressures)) / parameters["sigma"])
                             for parameters in parameter_sets], axis = 0)
    logistic_predicted = np.mean([expit(logistic_linear_predictor(data["logistic"], weights, pressures, speeds, airs,
                                                                  surfaces)) for weights in weight_draws], axis = 0)
    ode_x, ode_y, ode_below, ode_above = calibration_points(ode_predicted, observed)
    logistic_x, logistic_y, logistic_below, logistic_above = calibration_points(logistic_predicted, observed)

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    axis.plot([0, 1], [0, 1], color = MID_GREY, lw = LINE_REFERENCE, ls = DOTTED, label = "Perfect calibration")
    # ODE3
    axis.errorbar(ode_x, ode_y, yerr = [ode_below, ode_above], fmt = "o-", color = BLUE, lw = LINE_SECOND,
                  ms = MARKER_SIZE, capsize = CAP_SIZE, label = "ODE3 (posterior mean)")
    # logistic regression
    axis.errorbar(logistic_x, logistic_y, yerr = [logistic_below, logistic_above], fmt = "s--", color = GREEN,
                  lw = LINE_SECOND, ms = MARKER_SIZE, capsize = CAP_SIZE,
                  label = "Logistic regression (posterior mean)")
    padded = (-PROBABILITY_AXIS_PADDING, 1 + PROBABILITY_AXIS_PADDING)
    axis.set(xlim = padded, ylim = padded, xlabel = "Predicted ignition probability",
             ylabel = "Observed fire fraction (95% interval)",
             title = f"Calibration on the {len(observed)} trials, {CALIBRATION_BIN_COUNT} bins of equal size")
    percent_axis(axis, "x")
    percent_axis(axis, "y")
    axis.legend(loc = "upper center", bbox_to_anchor = LEGEND_BELOW_AXIS, ncol = 2)
    save_figure(figure, output_directory / "11.png")


def log_bins(values):
    """
    Histogram bin edges spaced evenly on a log scale across the values.

    INPUTS:
        * values: positive numbers, array

    OUTPUTS:
        * array of bin edges
    """
    return np.logspace(np.log10(np.min(values)), np.log10(np.max(values)), HISTOGRAM_BINS + 1)


def figure_posterior_marginals(data, output_directory):
    """
    Plots the posterior of each of ODE3's six parameters as a histogram of the MCMC draws, with the fitted value
    (posterior mode) and the posterior median.

    INPUTS:
        * data: JP-8 block of js/data.js
        * output_directory: folder for the PNG

    OUTPUTS:
        * 12.png
    """
    draws = data["posterior"]["draws"]
    fit = data["posterior"]["map"]
    wall_rates = np.array([draw["k_s"] for draw in draws])
    droplet_rates = np.array([draw["k_g"] for draw in draws])
    air_rates = np.array([draw["k_a"] for draw in draws])
    still_times = np.array([draw["t_g0"] for draw in draws])
    scatters = np.array([draw["sigma"] for draw in draws])
    slopes = np.array([draw["b_g"] for draw in draws])

    figure, axes = plt.subplots(2, 3, figsize = SIZE_SIX, sharey = True)
    # (a) wall heating rate
    axes[0, 0].hist(wall_rates, bins = log_bins(wall_rates), color = BLUE, alpha = HISTOGRAM_ALPHA, edgecolor = WHITE)
    axes[0, 0].axvline(fit["k_s"], color = RED, lw = LINE_SECOND, label = "Fit (posterior mode)")
    axes[0, 0].axvline(np.median(wall_rates), color = BLACK, lw = LINE_SECOND, ls = DASHED, label = "Posterior median")
    axes[0, 0].set(xscale = "log", xlabel = "$k_s$, surface heating rate (1/s)", ylabel = "Posterior draws",
                   title = "(a)")
    # one legend for all six panels, in the empty upper right of (e) so it covers no lines
    axes[1, 1].legend(*axes[0, 0].get_legend_handles_labels(), loc = "upper right", fontsize = LEGEND_FONTSIZE)
    # (b) droplet cooling rate
    axes[0, 1].hist(droplet_rates, bins = log_bins(droplet_rates), color = BLUE, alpha = HISTOGRAM_ALPHA,
                    edgecolor = WHITE)
    axes[0, 1].axvline(fit["k_g"], color = RED, lw = LINE_SECOND)
    axes[0, 1].axvline(np.median(droplet_rates), color = BLACK, lw = LINE_SECOND, ls = DASHED)
    axes[0, 1].set(xscale = "log", xlabel = "$k_g$, droplet cooling rate (1/s)", title = "(b)")
    # (c) air cooling rate
    axes[0, 2].hist(air_rates, bins = log_bins(air_rates), color = BLUE, alpha = HISTOGRAM_ALPHA, edgecolor = WHITE)
    axes[0, 2].axvline(fit["k_a"], color = RED, lw = LINE_SECOND)
    axes[0, 2].axvline(np.median(air_rates), color = BLACK, lw = LINE_SECOND, ls = DASHED)
    axes[0, 2].set(xscale = "log", xlabel = "$k_a$, air cooling rate (1/s)", title = "(c)")
    # (d) gas time in still air
    axes[1, 0].hist(still_times, bins = log_bins(still_times), color = BLUE, alpha = HISTOGRAM_ALPHA, edgecolor = WHITE)
    axes[1, 0].axvline(fit["t_g0"], color = RED, lw = LINE_SECOND)
    axes[1, 0].axvline(np.median(still_times), color = BLACK, lw = LINE_SECOND, ls = DASHED)
    axes[1, 0].set(xscale = "log", xlabel = "$t_{g,0}$, gas time in still air (s)", ylabel = "Posterior draws",
                   title = "(d)")
    # (e) probit scatter
    axes[1, 1].hist(scatters, bins = HISTOGRAM_BINS, color = BLUE, alpha = HISTOGRAM_ALPHA, edgecolor = WHITE)
    axes[1, 1].axvline(fit["sigma"], color = RED, lw = LINE_SECOND)
    axes[1, 1].axvline(np.median(scatters), color = BLACK, lw = LINE_SECOND, ls = DASHED)
    axes[1, 1].set(xlabel = "$\\sigma$, trial-to-trial scatter (K)", title = "(e)")
    # (f) speed coefficient of the gas time
    axes[1, 2].hist(slopes, bins = log_bins(slopes), color = BLUE, alpha = HISTOGRAM_ALPHA, edgecolor = WHITE)
    axes[1, 2].axvline(fit["b_g"], color = RED, lw = LINE_SECOND)
    axes[1, 2].axvline(np.median(slopes), color = BLACK, lw = LINE_SECOND, ls = DASHED)
    axes[1, 2].set(xscale = "log", xlabel = "$b$, speed coefficient of $t_g$", title = "(f)")
    diagnostics = data["posterior"]["diagnostics"]
    figure.suptitle(f"ODE3 posterior, {len(draws)} draws from {diagnostics['chains']} MCMC chains", y = SUPTITLE_HEIGHT)
    figure.tight_layout()
    save_figure(figure, output_directory / "12.png")


def figure_posterior_correlation(data, output_directory):
    """
    Plots the posterior draws of k_s against k_a, coloured by t_g0. Surface heating and air cooling trade off: a
    faster-heating gas can be matched by faster air cooling, which is one reason the bands are wide.

    INPUTS:
        * data: JP-8 block of js/data.js
        * output_directory: folder for the PNG

    OUTPUTS:
        * 13.png
    """
    draws = data["posterior"]["draws"]
    fit = data["posterior"]["map"]
    wall_rates = np.array([draw["k_s"] for draw in draws])
    air_rates = np.array([draw["k_a"] for draw in draws])
    still_times = np.array([draw["t_g0"] for draw in draws])
    correlation = np.corrcoef(np.log(wall_rates), np.log(air_rates))[0, 1]

    figure, axis = plt.subplots(figsize = SIZE_MAP)
    # posterior draws
    points = axis.scatter(wall_rates, air_rates, c = still_times, cmap = SUPPORT_MAP,
                          norm = LogNorm(still_times.min(), still_times.max()), s = MARKER_AREA, edgecolors = BLACK,
                          linewidths = EDGE_WIDTH / 2)
    # fitted values
    axis.plot(fit["k_s"], fit["k_a"], "*", color = RED, mec = BLACK, mew = EDGE_WIDTH, ms = STAR_SIZE,
              label = "Fit (posterior mode)")
    figure.colorbar(points, ax = axis, label = "$t_{g,0}$, gas time in still air (s)")
    axis.set(xscale = "log", yscale = "log", xlabel = "$k_s$, surface heating rate (1/s)",
             ylabel = "$k_a$, air cooling rate (1/s)",
             title = f"Posterior trade-off: correlation of ln $k_s$ and ln $k_a$ = {correlation:.2f}")
    axis.legend(loc = "upper left")
    save_figure(figure, output_directory / "13.png")


def figure_mcmc_diagnostics(data, output_directory):
    """
    Plots the MCMC checks for each parameter: (a) split R-hat, which should be below 1.05, and (b) the effective
    sample size.

    INPUTS:
        * data: JP-8 block of js/data.js
        * output_directory: folder for the PNG

    OUTPUTS:
        * 14.png
    """
    diagnostics = data["posterior"]["diagnostics"]
    names = ["log_k_s", "log_k_g", "log_k_a", "log_t_g0", "log_sigma", "b_g"]
    labels = ["ln $k_s$", "ln $k_g$", "ln $k_a$", "ln $t_{g,0}$", "ln $\\sigma$", "$b$"]
    rhat = [diagnostics["rhat"][name] for name in names]
    ess = [diagnostics["ess"][name] for name in names]
    lowest_rhat = 1.0

    figure, (left, right) = plt.subplots(1, 2, figsize = SIZE_WIDE)
    # (a) split R-hat
    rhat_bars = left.bar(labels, rhat, width = BAR_WIDTH, color = BLUE, edgecolor = WHITE)
    left.bar_label(rhat_bars, fmt = "%.3f", padding = BAR_LABEL_PADDING, fontsize = FONTSIZE)
    left.axhline(RHAT_TARGET, color = RED, lw = LINE_SECOND, ls = DASHED, label = f"Target, below {RHAT_TARGET}")
    left.set(ylim = (lowest_rhat, RHAT_TARGET * (1 + (RHAT_TARGET - lowest_rhat) / 2)), ylabel = "Split R-hat",
             title = f"(a) Mixing across {diagnostics['chains']} chains")
    left.legend(loc = "upper right")
    # (b) effective sample size
    ess_bars = right.bar(labels, ess, width = BAR_WIDTH, color = GREEN, edgecolor = WHITE, hatch = "///")
    right.bar_label(ess_bars, fmt = "%.0f", padding = BAR_LABEL_PADDING, fontsize = FONTSIZE, bbox = LABEL_BOX)
    right.axhline(ESS_TARGET, color = RED, lw = LINE_SECOND, ls = DASHED, label = f"{ESS_TARGET} (100 per chain)")
    right.set(ylabel = "Effective sample size", ylim = (0, max(max(ess), ESS_TARGET) * MCMC_ESS_HEADROOM),
              title = f"(b) {diagnostics['iterations']:,} iterations per chain, {diagnostics['burn_in']:,} burn-in")
    right.legend(loc = "upper right")
    figure.tight_layout()
    save_figure(figure, output_directory / "14.png")


def figure_ignition_lines(conditions, data, mhsit_matrix, sigmas, speeds, fastest_tested, output_directory):
    """
    Plots the surface temperature at which ODE3 predicts ignition probabilities of 50%, 10% and 1%, against air
    speed, each with its posterior median and 95% credible band. T_P = MHSIT + sigma z_P for each draw. The lower edge
    of each band is a conservative design temperature.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * mhsit_matrix: ODE3 stream MHSIT (deg C), one row per draw, one column per speed
        * sigmas: probit sigma of each draw (K)
        * speeds: air speeds (m/s), array
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 15.png
    """
    high_low, high_median, high_top = credible_band(mhsit_matrix + sigmas[:, None] * norm.ppf(PROBABILITY_HIGH))
    mid_low, mid_median, mid_top = credible_band(mhsit_matrix + sigmas[:, None] * norm.ppf(PROBABILITY_MID))
    low_low, low_median, low_top = credible_band(mhsit_matrix + sigmas[:, None] * norm.ppf(PROBABILITY_LOW))
    top_c = math.ceil((np.nanmax(high_top) + PANEL_MARGIN_C) / PANEL_ROUNDING_C) * PANEL_ROUNDING_C
    diagnostics = data["posterior"]["diagnostics"]

    figure, axes = plt.subplots(1, 3, figsize = SIZE_TRIPLE, sharey = True)
    # (a) P = 50%
    shade_untested_speeds(axes[0], fastest_tested, speeds[-1])
    axes[0].fill_between(speeds, high_low, high_top, color = BLUE, alpha = BAND_ALPHA, lw = 0, label = "95% band")
    axes[0].plot(speeds, high_median, color = BLUE, lw = LINE_MAIN, label = "Posterior median")
    axes[0].axhline(SCREEN_TEMPERATURE_C, color = BLACK, lw = LINE_REFERENCE, ls = DOTTED,
                    label = "Fixed 200 °C screen")
    axes[0].set(xlim = (0.0, speeds[-1]), ylim = (0.0, top_c), xlabel = "Air speed (m/s)",
                ylabel = "Surface temperature (°C)", title = f"(a) P = {PERCENT * PROBABILITY_HIGH:.0f}%")
    axes[0].legend(loc = "lower left", bbox_to_anchor = LEGEND_ABOVE_PANEL_SCREEN)
    # (b) P = 10%
    shade_untested_speeds(axes[1], fastest_tested, speeds[-1])
    axes[1].fill_between(speeds, mid_low, mid_top, color = BLUE, alpha = BAND_ALPHA, lw = 0)
    axes[1].plot(speeds, mid_median, color = BLUE, lw = LINE_MAIN)
    axes[1].axhline(SCREEN_TEMPERATURE_C, color = BLACK, lw = LINE_REFERENCE, ls = DOTTED)
    axes[1].set(xlim = (0.0, speeds[-1]), xlabel = "Air speed (m/s)",
                title = f"(b) P = {PERCENT * PROBABILITY_MID:.0f}%")
    # (c) P = 1%
    shade_untested_speeds(axes[2], fastest_tested, speeds[-1])
    axes[2].fill_between(speeds, low_low, low_top, color = BLUE, alpha = BAND_ALPHA, lw = 0)
    axes[2].plot(speeds, low_median, color = BLUE, lw = LINE_MAIN)
    axes[2].axhline(SCREEN_TEMPERATURE_C, color = BLACK, lw = LINE_REFERENCE, ls = DOTTED)
    axes[2].set(xlim = (0.0, speeds[-1]), xlabel = "Air speed (m/s)",
                title = f"(c) P = {PERCENT * PROBABILITY_LOW:.0f}%")
    figure.suptitle(f"Surface temperature for a set ignition probability (ODE3, {len(sigmas)} posterior draws, worst "
                    f"R-hat {max(diagnostics['rhat'].values()):.3f}, {conditions['T_a_C']:.1f} °C air)",
                    y = SUPTITLE_HEIGHT)
    figure.tight_layout()
    save_figure(figure, output_directory / "15.png")


def posterior_probability_cube(mhsit_matrix, sigmas, temperatures):
    """
    ODE3's ignition probability for every draw, air speed and surface temperature: Phi((T_s - MHSIT) / sigma).

    INPUTS:
        * mhsit_matrix: stream MHSIT (deg C), one row per draw, one column per speed
        * sigmas: probit sigma of each draw (K)
        * temperatures: surface temperatures (deg C), array

    OUTPUTS:
        * array with axes (draw, speed, surface temperature)
    """
    return norm.cdf((temperatures[None, None, :] - mhsit_matrix[:, :, None]) / sigmas[:, None, None])


def figure_probability_map(conditions, data, cube, speeds, temperatures, fastest_tested, output_directory):
    """
    Plots a scalar map of ODE3's posterior median ignition probability over air speed and surface temperature, with
    contours at 1%, 10%, 50%, 90% and 99% and the trials on top.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * cube: ODE3 probability with axes (draw, speed, surface temperature)
        * speeds: air speeds (m/s), array
        * temperatures: surface temperatures (deg C), array
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 16.png
    """
    median_map = np.median(cube, axis = 0)
    trials = data["trials"]

    figure, axis = plt.subplots(figsize = SIZE_MAP)
    mesh = axis.pcolormesh(speeds, temperatures, median_map.T, cmap = PROBABILITY_MAP, vmin = 0.0, vmax = 1.0,
                           shading = "gouraud", rasterized = True)
    contours = axis.contour(speeds, temperatures, median_map.T, levels = PROBABILITY_CONTOURS, colors = BLACK,
                            linewidths = LINE_THIN)
    # labels placed on each contour at one speed, away from the y-axis and the trials
    label_index = int(round(CONTOUR_LABEL_FRACTION * (len(speeds) - 1)))
    label_positions = [(speeds[label_index], np.interp(level, median_map[label_index], temperatures))
                       for level in PROBABILITY_CONTOURS]
    axis.clabel(contours, fmt = lambda level: f"{PERCENT * level:g}%", fontsize = FONTSIZE, manual = label_positions)
    overlay_trials(axis, np.array(trials["U"]), np.array(trials["T_s_C"]), np.array(trials["fire"]) == 1)
    axis.axvline(fastest_tested, color = BLACK, lw = LINE_REFERENCE, ls = DASHED, label = "Fastest trial")
    colour_bar = figure.colorbar(mesh, ax = axis, label = "Posterior median ignition probability")
    colour_bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{PERCENT * value:.0f}%"))
    axis.set(xlim = (0.0, speeds[-1]), ylim = (temperatures[0], temperatures[-1]), xlabel = "Air speed (m/s)",
             ylabel = "Surface temperature (°C)",
             title = f"ODE3 ignition probability ({conditions['T_a_C']:.1f} °C air, {conditions['p_kPa']:.1f} kPa)")
    axis.legend(loc = "lower right", fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "16.png")


def figure_uncertainty_map(conditions, data, cube, speeds, temperatures, fastest_tested, output_directory):
    """
    Plots a scalar map of the width of ODE3's 95% credible band on ignition probability. The band is widest along
    the boundary and grows where there are no trials, for example beyond the fastest trial.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * cube: ODE3 probability with axes (draw, speed, surface temperature)
        * speeds: air speeds (m/s), array
        * temperatures: surface temperatures (deg C), array
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 17.png
    """
    low_map, median_map, high_map = credible_band(cube)
    width_map = high_map - low_map
    trials = data["trials"]

    figure, axis = plt.subplots(figsize = SIZE_MAP)
    mesh = axis.pcolormesh(speeds, temperatures, width_map.T, cmap = UNCERTAINTY_MAP, vmin = 0.0, vmax = 1.0,
                           shading = "gouraud", rasterized = True)
    # posterior median 50% boundary for reference
    axis.contour(speeds, temperatures, median_map.T, levels = [PROBABILITY_HIGH], colors = BLACK,
                 linewidths = LINE_SECOND, linestyles = "dashed")
    overlay_trials(axis, np.array(trials["U"]), np.array(trials["T_s_C"]), np.array(trials["fire"]) == 1)
    axis.plot([], [], color = BLACK, lw = LINE_SECOND, ls = DASHED, label = "Median 50% boundary")
    axis.axvline(fastest_tested, color = BLACK, lw = LINE_REFERENCE, ls = DOTTED, label = "Fastest trial")
    colour_bar = figure.colorbar(mesh, ax = axis, label = "Width of the 95% credible band on P")
    colour_bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{PERCENT * value:.0f}%"))
    axis.set(xlim = (0.0, speeds[-1]), ylim = (temperatures[0], temperatures[-1]), xlabel = "Air speed (m/s)",
             ylabel = "Surface temperature (°C)",
             title = f"Uncertainty in ODE3's ignition probability ({conditions['T_a_C']:.1f} °C air)")
    axis.legend(loc = "lower right", fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "17.png")


def figure_support_map(conditions, data, parameter_sets, kinetic_data, fastest_tested, output_directory):
    """
    Plots a scalar map of data support over air speed and air temperature: the width of ODE3's 95% band on the 50%
    ignition temperature. The dashboard flags a point as sparse when the width is above the value reached at 95% of
    the trials' own conditions, drawn here as a contour.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * parameter_sets: ODE3 parameter dicts, one per posterior draw
        * kinetic_data: ode3.kinetics output
        * fastest_tested: fastest trial speed (m/s)
        * output_directory: folder for the PNG

    OUTPUTS:
        * 18.png
    """
    top_speed = max(SPEED_HEADROOM * fastest_tested, OPERATING_SPEED_HEADROOM * conditions["U"])
    speeds = np.linspace(0.0, top_speed, SUPPORT_SPEED_POINTS)
    airs = np.linspace(*SUPPORT_AIR_RANGE_C, SUPPORT_AIR_POINTS)
    speed_grid, air_grid = np.meshgrid(speeds, airs, indexing = "ij")
    matrix = posterior_mhsit_matrix(parameter_sets, kinetic_data, conditions, speed_grid.ravel(), air_grid.ravel())
    low, median, high = credible_band(matrix)
    width_map = (high - low).reshape(speed_grid.shape)
    threshold_k = data["posterior"]["support_width_threshold_K"]
    trials = data["trials"]
    colour_top = math.ceil(np.nanmax(width_map) / SUPPORT_COLOUR_STEP_K) * SUPPORT_COLOUR_STEP_K

    figure, axis = plt.subplots(figsize = SIZE_MAP)
    mesh = axis.pcolormesh(speeds, airs, width_map.T, cmap = SUPPORT_MAP, vmin = 0.0, vmax = colour_top,
                           shading = "gouraud", rasterized = True)
    # sparse region: band wider than at 95% of the trials' own conditions
    axis.contourf(speeds, airs, width_map.T, levels = [threshold_k, np.inf], colors = "none", hatches = ["///"])
    axis.contour(speeds, airs, width_map.T, levels = [threshold_k], colors = BLACK, linewidths = LINE_SECOND,
                 linestyles = "dashed")
    axis.add_patch(Rectangle((0, 0), 0, 0, facecolor = "none", edgecolor = BLACK, hatch = "///",
                             label = f"Sparse data (band wider than {threshold_k:.0f} K)"))
    # trial conditions
    axis.scatter(trials["U"], trials["T_a_C"], marker = "o", s = MARKER_AREA, facecolors = WHITE, edgecolors = BLACK,
                 linewidths = EDGE_WIDTH, label = "Trial conditions")
    # chosen conditions
    axis.plot(conditions["U"], conditions["T_a_C"], "D", color = RED, mec = BLACK, ms = MARKER_SIZE,
              label = "Chosen conditions")
    figure.colorbar(mesh, ax = axis, label = "Width of the 95% band on the 50% temperature (K)")
    axis.set(xlim = (0.0, speeds[-1]), ylim = SUPPORT_AIR_RANGE_C, xlabel = "Air speed (m/s)",
             ylabel = "Air temperature (°C)", title = f"Data support for ODE3 ({conditions['p_kPa']:.1f} kPa)")
    axis.legend(loc = "upper center", bbox_to_anchor = LEGEND_BELOW_AXIS, ncol = 2, fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "18.png")


def figure_difference_map(conditions, data, cube, speeds, temperatures, weight_draws, output_directory):
    """
    Plots a scalar map of ODE3's median ignition probability minus logistic regression's. Red is where ODE3 gives
    the higher probability, blue where logistic regression does. Both 50% boundaries are drawn on top.

    INPUTS:
        * conditions: test conditions dict
        * data: JP-8 block of js/data.js
        * cube: ODE3 probability with axes (draw, speed, surface temperature)
        * speeds: air speeds (m/s), array
        * temperatures: surface temperatures (deg C), array
        * weight_draws: logistic weight draws
        * output_directory: folder for the PNG

    OUTPUTS:
        * 19.png
    """
    ode_map = np.median(cube, axis = 0)
    speed_grid, temperature_grid = np.meshgrid(speeds, temperatures, indexing = "ij")
    logistic_map = np.median([expit(logistic_linear_predictor(data["logistic"], weights, conditions["p_kPa"],
                                                               speed_grid, conditions["T_a_C"], temperature_grid))
                              for weights in weight_draws], axis = 0)
    difference = ode_map - logistic_map
    largest = max(np.abs(difference).max(), DIFFERENCE_MINIMUM_RANGE)

    figure, axis = plt.subplots(figsize = SIZE_MAP)
    mesh = axis.pcolormesh(speeds, temperatures, difference.T, cmap = DIFFERENCE_MAP,
                           norm = TwoSlopeNorm(vcenter = 0.0, vmin = -largest, vmax = largest), shading = "gouraud",
                           rasterized = True)
    # ODE3 50% boundary
    axis.contour(speeds, temperatures, ode_map.T, levels = [PROBABILITY_HIGH], colors = BLACK, linewidths = LINE_SECOND)
    # logistic 50% boundary
    axis.contour(speeds, temperatures, logistic_map.T, levels = [PROBABILITY_HIGH], colors = BLACK,
                 linewidths = LINE_SECOND, linestyles = "dashed")
    handles = [Line2D([], [], color = BLACK, lw = LINE_SECOND, label = "ODE3, P = 50%"),
               Line2D([], [], color = BLACK, lw = LINE_SECOND, ls = DASHED, label = "Logistic, P = 50%")]
    colour_bar = figure.colorbar(mesh, ax = axis, label = "ODE3 minus logistic ignition probability")
    colour_bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{PERCENT * value:+.0f}%"))
    axis.set(xlim = (0.0, speeds[-1]), ylim = (temperatures[0], temperatures[-1]), xlabel = "Air speed (m/s)",
             ylabel = "Surface temperature (°C)",
             title = f"Where the two models disagree ({conditions['T_a_C']:.1f} °C air)")
    axis.legend(handles = handles, loc = "lower right", fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "19.png")


def run_rig(conditions, data_directory, summary_only = False):
    """
    Runs the dashboard's Monte Carlo engine in Node and returns its results.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * data_directory: folder holding the params.js and data.js to run with
        * summary_only: leave out the per-droplet results, for sweeps

    OUTPUTS:
        * dict of the run's counts, probabilities, credible interval and (unless summary_only) every droplet
    """
    engine_conditions = dict(conditions, summary_only = summary_only)
    node_environment = dict(os.environ, MCI_DATA_DIR = str(Path(data_directory).resolve()))
    result = subprocess.run(["node", str(RIG_RUNNER), json.dumps(engine_conditions)], capture_output = True,
                            text = True, check = True, env = node_environment)
    return json.loads(result.stdout)


def outcome_group(outcome):
    """
    Groups the engine's six outcomes into three for colouring: ignited, hit without ignition, and missed.

    INPUTS:
        * outcome: outcome string from the engine

    OUTPUTS:
        * "ignited", "hit" or "missed"
    """
    if outcome == "ignited":
        return "ignited"
    if outcome == "hit, no ignition":
        return "hit"
    return "missed"


def pick_drawn_parcels(parcels, limit):
    """
    The dashboard's choice of flow lines to draw: shares in proportion to the outcomes, with at least a few of each.

    INPUTS:
        * parcels: droplets from the engine
        * limit: most flow lines to draw

    OUTPUTS:
        * list of droplets to draw
    """
    limit = min(limit, len(parcels))
    chosen = []
    for group_name in GROUP_ORDER:
        members = [parcel for parcel in parcels if outcome_group(parcel["outcome"]) == group_name]
        share = round(limit * len(members) / len(parcels))
        floor_share = min(FLOW_LINE_MINIMUM, limit // FLOW_LINE_MINIMUM_DIVISOR)
        chosen += members[:min(len(members), max(share, floor_share))]
    return chosen


def parcel_path(parcel):
    """
    A droplet's flow line as an array of (x, y) points in metres.

    INPUTS:
        * parcel: one droplet from the engine

    OUTPUTS:
        * array with one row per point
    """
    flat = np.asarray(parcel["path"], dtype = float)
    return np.column_stack([flat[0::2], flat[1::2]])


def resample_path(path, spacing):
    """
    Points spaced evenly along a flow line, so long and short steps count equally in the density map.

    INPUTS:
        * path: array of (x, y) points
        * spacing: distance between samples (m)

    OUTPUTS:
        * array of (x, y) samples
    """
    steps = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
    distance = np.r_[0.0, np.cumsum(steps)]
    samples = np.arange(0.0, distance[-1], spacing)
    return np.column_stack([np.interp(samples, distance, path[:, 0]), np.interp(samples, distance, path[:, 1])])


def rig_limits(conditions, paths, top_margin = RIG_TOP_MARGIN_M):
    """
    Axis limits for the rig drawings: from just behind the leak to just past the hot surface, and from the floor to
    just above the highest flow line.

    INPUTS:
        * conditions: rig set-up dict
        * paths: list of flow-line arrays to fit in
        * top_margin: space above the highest flow line or the top of the surface (m), room for labels

    OUTPUTS:
        * ((x low, x high), (y low, y high)) in metres
    """
    highest = max([conditions["h"], conditions["y_leak"]] + [path[:, 1].max() for path in paths])
    x_limits = (-RIG_X_MARGIN_M, conditions["L"] + SURFACE_THICKNESS_M + RIG_X_MARGIN_M)
    y_limits = (-FLOOR_DEPTH_M, highest + top_margin)
    return x_limits, y_limits


def draw_rig_geometry(axis, conditions, x_limits, y_limits, label_size = FONTSIZE):
    """
    Draws the rig: the smooth floor, the hot surface as a red rectangle, the leak point and the air-flow arrow.

    INPUTS:
        * axis: matplotlib axes in metres
        * conditions: test conditions and rig set-up dict
        * x_limits, y_limits: axis limits (m)
        * label_size: font size of the rig's labels (pt)

    OUTPUTS:
        * none
    """
    surface_x = conditions["L"]
    # smooth floor, level with the base of the hot surface
    axis.add_patch(Rectangle((x_limits[0], y_limits[0]), x_limits[1] - x_limits[0], -y_limits[0],
                             facecolor = LIGHT_GREY, edgecolor = MID_GREY, hatch = "////", lw = 0, zorder = 1))
    axis.plot(x_limits, [0.0, 0.0], color = BLACK, lw = LINE_SECOND, zorder = 2)
    axis.text(x_limits[0] + FLOOR_LABEL_INSET_M, y_limits[0] / 2, "smooth floor", va = "center", fontsize = label_size,
              color = DARK_GREY, zorder = 3, bbox = dict(facecolor = LIGHT_GREY, edgecolor = "none", pad = 1))
    # hot surface
    axis.add_patch(Rectangle((surface_x, 0.0), SURFACE_THICKNESS_M, conditions["h"], facecolor = RED,
                             edgecolor = DARK_RED, lw = EDGE_WIDTH, zorder = 6))
    axis.annotate(f"Hot surface\n{conditions['T_s_C']:.0f} °C", xy = (surface_x + SURFACE_THICKNESS_M / 2,
                                                                      conditions["h"]),
                  xytext = SURFACE_LABEL_OFFSET, textcoords = "offset points", ha = "center", va = "bottom",
                  fontsize = label_size, color = DARK_RED, fontweight = "bold", zorder = 11, bbox = LABEL_BOX)
    # leak point
    axis.plot(0.0, conditions["y_leak"], marker = "o", ms = LEAK_SIZE, mfc = WHITE, mec = BLACK, mew = LINE_SECOND,
              zorder = 8)
    axis.plot(0.0, conditions["y_leak"], marker = "+", ms = LEAK_SIZE, color = BLACK, mew = EDGE_WIDTH, zorder = 9)
    axis.annotate("Leak", xy = (0.0, conditions["y_leak"]), xytext = LEAK_LABEL_OFFSET, textcoords = "offset points",
                  ha = "center", va = "bottom", fontsize = label_size, fontweight = "bold", zorder = 11,
                  bbox = LABEL_BOX)
    # air flow
    axis.annotate("", xy = AIR_ARROW_END, xytext = AIR_ARROW_START, xycoords = "axes fraction",
                  arrowprops = dict(arrowstyle = "-|>", color = BLACK, lw = LINE_SECOND), zorder = 9)
    axis.text(*AIR_LABEL_POSITION, f"Air flow {conditions['U']:.2f} m/s", transform = axis.transAxes,
              fontsize = label_size, va = "center", zorder = 9, bbox = LABEL_BOX)


def figure_single_droplet(conditions, rig, output_directory):
    """
    Plots one droplet's flight from the leak to the hot surface: a thin flow line that fades towards the leak, led by
    the droplet as a dark point. The droplet is the ignited droplet (arriving through the air) closest in size to the
    Sauter mean diameter.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 20.png
    """
    candidates = [parcel for parcel in rig["parcels"] if parcel["outcome"] == "ignited" and not parcel["viaFloor"]]
    if not candidates:
        candidates = [parcel for parcel in rig["parcels"] if outcome_group(parcel["outcome"]) != "missed"]
    if not candidates:
        candidates = rig["parcels"]
    droplet = min(candidates, key = lambda parcel: abs(parcel["D"] * MICROMETRES_PER_METRE - conditions["smd_um"]))
    path = parcel_path(droplet)
    segments = np.stack([path[:-1], path[1:]], axis = 1)
    fade = np.tile(to_rgba(BLUE), (len(segments), 1))
    fade[:, ALPHA_CHANNEL] = np.linspace(STREAM_ALPHA_TAIL, STREAM_ALPHA_HEAD, len(segments))
    x_limits, y_limits = rig_limits(conditions, [path], SINGLE_DROPLET_TOP_MARGIN_M)
    diameter_um = droplet["D"] * MICROMETRES_PER_METRE
    outcome_text = "ignited" if droplet["outcome"] == "ignited" else droplet["outcome"]

    figure, axis = plt.subplots(figsize = SIZE_RIG)
    draw_rig_geometry(axis, conditions, x_limits, y_limits, FONTSIZE)
    # faded flow line
    axis.add_collection(LineCollection(segments, colors = fade, linewidths = LINE_STREAM, zorder = 4))
    # the droplet leading the flow line
    axis.plot(path[-1, 0], path[-1, 1], "o", color = BLACK, ms = PIN_SIZE, zorder = 10)
    axis.annotate(f"Droplet, D = {diameter_um:.0f} µm\nflight {droplet['t']:.2f} s, {outcome_text}",
                  xy = (path[-1, 0], path[-1, 1]), xytext = DROPLET_LABEL_OFFSET, textcoords = "offset points",
                  ha = "right", va = "top", fontsize = FONTSIZE, bbox = LABEL_BOX,
                  arrowprops = dict(arrowstyle = "-", color = BLACK, lw = LINE_THIN), zorder = 10)
    axis.set(xlim = x_limits, ylim = y_limits, aspect = "equal")
    axis.set_xlabel("Distance from the leak (m)", fontsize = AXIS_LABEL_FONTSIZE)
    axis.set_ylabel("Height above the floor (m)", fontsize = AXIS_LABEL_FONTSIZE)
    axis.set_title("One droplet from the leak to the hot surface", fontsize = TITLE_FONTSIZE)
    axis.tick_params(labelsize = FONTSIZE)
    save_figure(figure, output_directory / "20.png")


def figure_flow_lines(conditions, rig, output_directory):
    """
    Plots a sample of the droplets' flow lines from the leak, coloured by outcome: red ignited, blue hit without
    ignition, green missed. The sample keeps the outcome shares of the full run.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 21.png
    """
    drawn = pick_drawn_parcels(rig["parcels"], FLOW_LINE_LIMIT)
    ignited = [parcel_path(parcel) for parcel in drawn if outcome_group(parcel["outcome"]) == "ignited"]
    hit = [parcel_path(parcel) for parcel in drawn if outcome_group(parcel["outcome"]) == "hit"]
    missed = [parcel_path(parcel) for parcel in drawn if outcome_group(parcel["outcome"]) == "missed"]
    counts = {group_name: sum(1 for parcel in rig["parcels"] if outcome_group(parcel["outcome"]) == group_name)
              for group_name in GROUP_ORDER}
    x_limits, y_limits = rig_limits(conditions, ignited + hit + missed)
    ends = np.array([path[-1] for path in ignited]) if ignited else np.empty((0, 2))

    figure, axis = plt.subplots(figsize = SIZE_RIG)
    draw_rig_geometry(axis, conditions, x_limits, y_limits)
    # missed the surface
    axis.add_collection(LineCollection(missed, colors = GREEN, linewidths = LINE_THIN, linestyles = "dashed",
                                       alpha = HISTOGRAM_ALPHA, zorder = 3,
                                       label = f"Missed the surface ({counts['missed']:,})"))
    # hit without ignition
    axis.add_collection(LineCollection(hit, colors = BLUE, linewidths = LINE_THIN, alpha = LINE_ALPHA, zorder = 4,
                                       label = f"Hit, did not ignite ({counts['hit']:,})"))
    # hit and ignited
    axis.add_collection(LineCollection(ignited, colors = RED, linewidths = LINE_THIN, alpha = LINE_ALPHA,
                                       zorder = 5, label = f"Hit and ignited ({counts['ignited']:,})"))
    axis.scatter(ends[:, 0], ends[:, 1], s = SMALL_MARKER_AREA, color = RED, edgecolors = BLACK,
                 linewidths = EDGE_WIDTH / 2, zorder = 7)
    axis.set(xlim = x_limits, ylim = y_limits, aspect = "equal", xlabel = "Distance from the leak (m)",
             ylabel = "Height above the floor (m)",
             title = f"Droplet flow lines: {len(drawn)} of {conditions['n']:,} droplets (seed {conditions['seed']})")
    axis.legend(loc = "upper left", bbox_to_anchor = LEGEND_BELOW_ARROW, fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "21.png")


def figure_flow_density(conditions, rig, output_directory):
    """
    Plots a scalar map of where the droplets travel: the flow-line length of all droplets in each cell, on a log
    colour scale. Each flow line is sampled at even spacing so every millimetre of path counts once.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 22.png
    """
    paths = [parcel_path(parcel) for parcel in rig["parcels"]]
    samples = np.vstack([resample_path(path, DENSITY_SPACING_M) for path in paths])
    x_limits, y_limits = rig_limits(conditions, paths)
    counts, x_edges, y_edges = np.histogram2d(samples[:, 0], samples[:, 1], bins = DENSITY_BINS,
                                              range = [[0.0, conditions["L"]], [0.0, y_limits[1]]])
    path_length = np.ma.masked_equal(counts * DENSITY_SPACING_M, 0.0)

    figure, axis = plt.subplots(figsize = SIZE_RIG)
    mesh = axis.pcolormesh(x_edges, y_edges, path_length.T, cmap = UNCERTAINTY_MAP,
                           norm = LogNorm(path_length.min(), path_length.max()), zorder = 2, rasterized = True)
    draw_rig_geometry(axis, conditions, x_limits, y_limits)
    figure.colorbar(mesh, ax = axis, label = "Flow-line length in each cell, all droplets (m)",
                    shrink = COLOUR_BAR_SHRINK)
    axis.set(xlim = x_limits, ylim = y_limits, aspect = "equal", xlabel = "Distance from the leak (m)",
             ylabel = "Height above the floor (m)", title = f"Where the {conditions['n']:,} droplets travel")
    save_figure(figure, output_directory / "22.png")


def figure_droplet_sizes(conditions, rig, output_directory):
    """
    Plots the droplet sizes as a stacked histogram on a log scale, split by outcome. Each droplet carries an equal
    share of the leaked fuel volume.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 23.png
    """
    diameters = np.array([parcel["D"] * MICROMETRES_PER_METRE for parcel in rig["parcels"]])
    groups = np.array([outcome_group(parcel["outcome"]) for parcel in rig["parcels"]])
    edges = np.logspace(np.log10(diameters.min()), np.log10(diameters.max()), SIZE_BIN_COUNT + 1)
    missed_counts = np.histogram(diameters[groups == "missed"], bins = edges)[0]
    hit_counts = np.histogram(diameters[groups == "hit"], bins = edges)[0]
    ignited_counts = np.histogram(diameters[groups == "ignited"], bins = edges)[0]
    widths = np.diff(edges) * BAR_GAP_FRACTION
    ticks = [tick for tick in DIAMETER_TICKS_UM if edges[0] <= tick <= edges[-1]]

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    # missed the surface
    axis.bar(edges[:-1], missed_counts, width = widths, align = "edge", color = GREEN, edgecolor = WHITE,
             hatch = "///", label = "Missed the surface")
    # hit without ignition
    axis.bar(edges[:-1], hit_counts, width = widths, align = "edge", bottom = missed_counts, color = BLUE,
             edgecolor = WHITE, label = "Hit, did not ignite")
    # hit and ignited
    axis.bar(edges[:-1], ignited_counts, width = widths, align = "edge", bottom = missed_counts + hit_counts,
             color = RED, edgecolor = WHITE, label = "Hit and ignited")
    axis.axvline(conditions["smd_um"], color = BLACK, lw = LINE_REFERENCE, ls = DASHED)
    axis.text(conditions["smd_um"], TEXT_TOP, f"Sauter mean {conditions['smd_um']:.0f} µm ", ha = "right", va = "top",
              fontsize = FONTSIZE, transform = axis.get_xaxis_transform())
    axis.set_xscale("log")
    axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set(xlabel = "Droplet diameter (µm)", ylabel = "Droplets (equal shares of the fuel)",
             title = f"Droplet sizes by outcome (Rosin-Rammler, a = {conditions['rr_a']}, b = {conditions['rr_b']})")
    axis.legend(loc = "upper left", bbox_to_anchor = LEGEND_BELOW_LABEL)
    save_figure(figure, output_directory / "23.png")


def figure_outcomes(conditions, rig, output_directory):
    """
    Plots the share of leaked fuel that ends in each outcome as horizontal bars, labelled with the droplet counts.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 24.png
    """
    total = conditions["n"]
    labels = [label for label, key in OUTCOME_ROWS] + ["Of the hits: slid along the floor"]
    counts = [rig["counts"][key] for label, key in OUTCOME_ROWS] + [rig["hitsViaFloor"]]
    shares = [PERCENT * count / total for count in counts]
    colours = [RED, BLUE, GREEN, GREEN, GREEN, GREEN, MID_GREY]
    interval = rig["interval"]["pEvent"]

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    bars = axis.barh(labels, shares, height = BAR_WIDTH, color = colours, edgecolor = WHITE)
    axis.bar_label(bars, labels = [f"{count:,} ({share:.1f}%)" for count, share in zip(counts, shares)],
                   padding = BAR_LABEL_PADDING,
                   fontsize = FONTSIZE)
    axis.invert_yaxis()
    axis.tick_params(axis = "y", which = "both", length = 0)     # category axis: ticks would cut into the bar labels
    axis.set(xlim = (0.0, PERCENT), xlabel = "Share of the leaked fuel (%)",
             title = f"Outcomes: leak-event ignition probability {PERCENT * rig['pEvent']:.1f}%\n"
                     f"(95% credible {PERCENT * interval['lo']:.1f} to {PERCENT * interval['hi']:.1f}%)")
    save_figure(figure, output_directory / "24.png")


def figure_droplet_flight(conditions, rig, output_directory):
    """
    Plots how droplet size sets each droplet's flight: (a) flight time from the leak to the end of its flight, and
    (b) the height at which it reaches the plane of the hot surface. Small droplets follow the air and drift down
    with the eddies. Large droplets keep their launch momentum, arrive sooner and can overshoot the top of the
    surface. Droplet size does not change the MHSIT at these conditions: every landed droplet takes the spray route,
    and its evaporation delay is short against the gas time, so the size matters only through where it lands.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 25.png
    """
    parcels = rig["parcels"]
    diameters = np.array([parcel["D"] * MICROMETRES_PER_METRE for parcel in parcels])
    flight_times = np.array([parcel["t"] for parcel in parcels])
    end_heights = np.array([parcel_path(parcel)[-1, 1] for parcel in parcels])
    groups = np.array([outcome_group(parcel["outcome"]) for parcel in parcels])
    ignited = groups == "ignited"
    hit = groups == "hit"
    missed = groups == "missed"
    ticks = [tick for tick in DIAMETER_TICKS_UM if diameters.min() <= tick <= diameters.max()]

    figure, (left, right) = plt.subplots(1, 2, figsize = SIZE_WIDE)
    # (a) missed the surface
    left.scatter(diameters[missed], flight_times[missed], s = SMALL_MARKER_AREA, marker = "s", color = GREEN,
                 alpha = HISTOGRAM_ALPHA, linewidths = 0, label = f"Missed the surface ({missed.sum():,})")
    # (a) hit without ignition
    left.scatter(diameters[hit], flight_times[hit], s = SMALL_MARKER_AREA, color = BLUE, alpha = HISTOGRAM_ALPHA,
                 linewidths = 0, label = f"Hit, did not ignite ({hit.sum():,})")
    # (a) hit and ignited
    left.scatter(diameters[ignited], flight_times[ignited], s = SMALL_MARKER_AREA, marker = "^", color = RED,
                 alpha = HISTOGRAM_ALPHA, linewidths = 0, label = f"Hit and ignited ({ignited.sum():,})")
    left.axhline(conditions["L"] / conditions["U"], color = BLACK, lw = LINE_REFERENCE, ls = DASHED,
                 label = f"Carried by the air alone, L / U = {conditions['L'] / conditions['U']:.2f} s")
    left.set_xscale("log")
    left.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set(xlabel = "Droplet diameter (µm)", ylabel = "Flight time (s)", title = "(a) Time in flight")
    # (b) missed the surface
    right.scatter(diameters[missed], end_heights[missed], s = SMALL_MARKER_AREA, marker = "s", color = GREEN,
                  alpha = HISTOGRAM_ALPHA, linewidths = 0)
    # (b) hit without ignition
    right.scatter(diameters[hit], end_heights[hit], s = SMALL_MARKER_AREA, color = BLUE, alpha = HISTOGRAM_ALPHA,
                  linewidths = 0)
    # (b) hit and ignited
    right.scatter(diameters[ignited], end_heights[ignited], s = SMALL_MARKER_AREA, marker = "^", color = RED,
                  alpha = HISTOGRAM_ALPHA, linewidths = 0)
    # (b) the hot surface and the leak height
    right.axhspan(0.0, conditions["h"], color = RED, alpha = SOFT_ALPHA, lw = 0, label = "Hot surface")
    right.axhline(conditions["y_leak"], color = BLACK, lw = LINE_REFERENCE, ls = DOTTED, label = "Leak height")
    right.set_xscale("log")
    right.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    right.xaxis.set_minor_formatter(NullFormatter())
    right.set(xlabel = "Droplet diameter (µm)", ylabel = "Height at the surface plane (m)",
              title = "(b) Where each droplet arrives")
    right.legend(loc = "upper left", fontsize = LEGEND_FONTSIZE)
    figure.suptitle(f"Droplet flight by size ({conditions['n']:,} droplets, {conditions['U']:.2f} m/s air)",
                    y = SUPTITLE_HEIGHT)
    figure.tight_layout()
    # (a)'s legend goes under both panels: inside (a) it would cover the droplets
    figure.legend(*left.get_legend_handles_labels(), loc = "upper center", bbox_to_anchor = (0.5, 0.0), ncol = 2,
                  fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / "25.png")


def rig_sweep(conditions, speed, temperatures, data_directory):
    """
    Runs the Monte Carlo engine at one air speed over a range of surface temperatures and collects the leak-event
    ignition probability with its 95% credible interval.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * speed: air speed (m/s)
        * temperatures: surface temperatures (deg C), array
        * data_directory: folder holding params.js and data.js

    OUTPUTS:
        * (probability, lower, upper) arrays, one value per temperature
    """
    probability, lower, upper = [], [], []
    for temperature in temperatures:
        result = run_rig(dict(conditions, U = speed, T_s_C = float(temperature)), data_directory,
                         summary_only = True)
        probability.append(result["pEvent"])
        lower.append(result["interval"]["pEvent"]["lo"])
        upper.append(result["interval"]["pEvent"]["hi"])
    return np.array(probability), np.array(lower), np.array(upper)


def figure_event_probability(conditions, data_directory, output_directory):
    """
    Plots the leak-event ignition probability from the Monte Carlo rig against surface temperature at three air
    speeds, each with its 95% credible band from the posterior.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * data_directory: folder holding params.js and data.js
        * output_directory: folder for the PNG

    OUTPUTS:
        * 26.png
    """
    temperatures = np.arange(SWEEP_TEMPERATURE_RANGE_C[0], SWEEP_TEMPERATURE_RANGE_C[1] + SWEEP_TEMPERATURE_STEP_C / 2,
                             SWEEP_TEMPERATURE_STEP_C)
    slow, slow_low, slow_high = rig_sweep(conditions, SWEEP_SPEED_SLOW_M_S, temperatures, data_directory)
    chosen, chosen_low, chosen_high = rig_sweep(conditions, conditions["U"], temperatures, data_directory)
    fast, fast_low, fast_high = rig_sweep(conditions, SWEEP_SPEED_FAST_M_S, temperatures, data_directory)

    figure, axis = plt.subplots(figsize = SIZE_SINGLE)
    # slow air
    axis.fill_between(temperatures, slow_low, slow_high, color = GREEN, alpha = SOFT_ALPHA, lw = 0)
    axis.plot(temperatures, slow, "o-", color = GREEN, lw = LINE_MAIN, ms = MARKER_SIZE / 2,
              label = f"{SWEEP_SPEED_SLOW_M_S:.2f} m/s")
    # chosen air speed
    axis.fill_between(temperatures, chosen_low, chosen_high, color = BLUE, alpha = SOFT_ALPHA, lw = 0)
    axis.plot(temperatures, chosen, "s--", color = BLUE, lw = LINE_MAIN, ms = MARKER_SIZE / 2,
              label = f"{conditions['U']:.2f} m/s (chosen)")
    # fast air
    axis.fill_between(temperatures, fast_low, fast_high, color = RED, alpha = SOFT_ALPHA, lw = 0)
    axis.plot(temperatures, fast, "^:", color = RED, lw = LINE_MAIN, ms = MARKER_SIZE / 2,
              label = f"{SWEEP_SPEED_FAST_M_S:.2f} m/s")
    axis.set(xlim = SWEEP_TEMPERATURE_RANGE_C, ylim = (-PROBABILITY_AXIS_PADDING, 1 + PROBABILITY_AXIS_PADDING),
             xlabel = "Surface temperature (°C)", ylabel = "Leak-event ignition probability",
             title = f"Monte Carlo leak event, {conditions['n']:,} droplets per run, 95% credible bands")
    percent_axis(axis)
    axis.legend(loc = "lower right", title = "Air speed")
    save_figure(figure, output_directory / "26.png")


def wilson_band(successes, totals):
    """
    The 95% Wilson interval for a running fraction.

    INPUTS:
        * successes: running count of successes, array
        * totals: running count of trials, array

    OUTPUTS:
        * (lower, upper) arrays
    """
    fraction = successes / totals
    centre = (fraction + Z_975 ** 2 / (2 * totals)) / (1 + Z_975 ** 2 / totals)
    half_width = Z_975 * np.sqrt(fraction * (1 - fraction) / totals + Z_975 ** 2 / (4 * totals ** 2)) \
        / (1 + Z_975 ** 2 / totals)
    return centre - half_width, centre + half_width


def figure_convergence(conditions, rig, output_directory):
    """
    Plots how the Monte Carlo estimates settle as droplets are added: (a) the running fraction that reaches the
    surface and that ignites, with 95% intervals, and (b) the standard error of those fractions, which falls as
    1 / sqrt(n) as expected for independent droplets.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * rig: Monte Carlo results
        * output_directory: folder for the PNG

    OUTPUTS:
        * 27.png
    """
    groups = [outcome_group(parcel["outcome"]) for parcel in rig["parcels"]]
    totals = np.arange(1, len(groups) + 1, dtype = float)
    reached = np.cumsum([group_name != "missed" for group_name in groups])
    ignited = np.cumsum([group_name == "ignited" for group_name in groups])
    reached_low, reached_high = wilson_band(reached, totals)
    ignited_low, ignited_high = wilson_band(ignited, totals)
    reached_fraction = reached / totals
    ignited_fraction = ignited / totals
    # standard error of a binomial fraction, hidden while it is still exactly zero
    reached_error = np.sqrt(reached_fraction * (1.0 - reached_fraction) / totals)
    ignited_error = np.sqrt(ignited_fraction * (1.0 - ignited_fraction) / totals)
    reached_error = np.where(reached_error > 0, reached_error, np.nan)
    ignited_error = np.where(ignited_error > 0, ignited_error, np.nan)
    reference = ignited_error[-1] * np.sqrt(totals[-1] / totals)

    figure, (left, right) = plt.subplots(1, 2, figsize = SIZE_WIDE)
    # (a) droplets reaching the surface
    left.fill_between(totals, reached_low, reached_high, color = BLUE, alpha = BAND_ALPHA, lw = 0)
    left.plot(totals, reached / totals, color = BLUE, lw = LINE_SECOND, label = "Reached the hot surface")
    # (a) droplets that ignited
    left.fill_between(totals, ignited_low, ignited_high, color = RED, alpha = BAND_ALPHA, lw = 0)
    left.plot(totals, ignited / totals, color = RED, lw = LINE_SECOND, ls = DASHED, label = "Ignited")
    left.set(xscale = "log", xlim = (1, totals[-1]), ylim = (0.0, 1.0), xlabel = "Droplets simulated",
             ylabel = "Running fraction (95% interval)", title = "(a) Droplet fractions")
    percent_axis(left)
    left.legend(loc = "lower right")
    # (b) standard error of the fraction reaching the surface
    right.plot(totals, reached_error, color = BLUE, lw = LINE_SECOND, label = "Reached the hot surface")
    # (b) standard error of the ignited fraction
    right.plot(totals, ignited_error, color = RED, lw = LINE_SECOND, ls = DASHED, label = "Ignited")
    # (b) the 1 / sqrt(n) rate
    right.plot(totals, reference, color = GREEN, lw = LINE_MAIN, ls = DOTTED, label = "Falls as $1/\\sqrt{n}$")
    right.set(xscale = "log", yscale = "log", xlim = (1, totals[-1]), xlabel = "Droplets simulated, n",
              ylabel = "Standard error of the fraction", title = "(b) Monte Carlo error")
    right.legend(loc = "upper right")
    figure.suptitle(f"Monte Carlo convergence at {conditions['U']:.2f} m/s and {conditions['T_s_C']:.0f} °C "
                    f"(seed {conditions['seed']})", y = SUPTITLE_HEIGHT)
    figure.set_layout_engine("tight")
    save_figure(figure, output_directory / "27.png")


def contact_ignition_share(counts):
    """
    The share of the droplets reaching the hot surface that ignite.

    INPUTS:
        * counts: outcome counts from the Monte Carlo engine

    OUTPUTS:
        * ignited droplets divided by all droplets that reached the surface
    """
    ignited_count = counts["ignited"]
    return ignited_count / (ignited_count + counts["hit, no ignition"])


def find_even_split_temperature(conditions, data_directory):
    """
    Finds the hot-surface temperature at which half the droplets that reach the surface ignite, so the exemplar run
    shows both outcomes in equal measure.

    Bisection on summary runs of the engine. The flights do not depend on the surface temperature and the seed is
    fixed, so each run draws the same random numbers and the ignited share only rises with temperature.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * data_directory: folder holding the params.js and data.js to run with

    OUTPUTS:
        * surface temperature (deg C) at which the ignited share crosses one half
    """
    low_c, high_c = SWEEP_TEMPERATURE_RANGE_C
    while high_c - low_c > EXEMPLAR_SEARCH_TOLERANCE_C:
        middle_c = (low_c + high_c) / 2
        summary = run_rig(dict(conditions, T_s_C = middle_c), data_directory, summary_only = True)
        if contact_ignition_share(summary["counts"]) < EXEMPLAR_IGNITED_SHARE:
            low_c = middle_c
        else:
            high_c = middle_c
    return (low_c + high_c) / 2


def figure_exemplar_monte_carlo(conditions, rig, output_directory):
    """
    Plots an exemplar Monte Carlo leak at the surface temperature where about half the droplets that reach the hot
    surface ignite, so ignited and non-ignited flow lines show in equal measure.

    100 flow lines (EXEMPLAR_FLOW_LINE_LIMIT) are drawn in the run's outcome shares. Ignited and non-ignited droplets follow the same
    paths, so drawing one set last would hide the other. They are drawn as one collection in a shuffled order
    instead, and both colours stay visible.

    INPUTS:
        * conditions: test conditions and rig set-up dict, with T_s_C at the even-split temperature
        * rig: Monte Carlo results for those conditions
        * output_directory: folder for the PNG

    OUTPUTS:
        * 28.png
    """
    drawn = pick_drawn_parcels(rig["parcels"], EXEMPLAR_FLOW_LINE_LIMIT)
    reached = [parcel for parcel in drawn if outcome_group(parcel["outcome"]) != "missed"]
    missed = [parcel_path(parcel) for parcel in drawn if outcome_group(parcel["outcome"]) == "missed"]
    draw_order = np.random.default_rng(EXEMPLAR_SHUFFLE_SEED).permutation(len(reached))
    reached_paths = [parcel_path(reached[index]) for index in draw_order]
    reached_colours = [RED if reached[index]["outcome"] == "ignited" else BLUE for index in draw_order]
    ignition_points = np.array([parcel_path(parcel)[-1] for parcel in reached if parcel["outcome"] == "ignited"])
    counts = rig["counts"]
    ignited_count = counts["ignited"]
    not_ignited_count = counts["hit, no ignition"]
    missed_count = sum(counts.values()) - ignited_count - not_ignited_count
    x_limits, y_limits = rig_limits(conditions, reached_paths + missed)
    x_limits = (x_limits[0], x_limits[1] + EXEMPLAR_RIGHT_MARGIN_M)

    figure, axis = plt.subplots(figsize = SIZE_EXEMPLAR)
    draw_rig_geometry(axis, conditions, x_limits, y_limits)
    # droplets that missed the surface
    axis.add_collection(LineCollection(missed, colors = GREEN, linewidths = LINE_THIN, linestyles = "dashed",
                                       alpha = HISTOGRAM_ALPHA, zorder = 3))
    # droplets that reached the surface, ignited (red) and not ignited (blue), in shuffled order
    axis.add_collection(LineCollection(reached_paths, colors = reached_colours, linewidths = LINE_THIN,
                                       alpha = LINE_ALPHA, zorder = 4))
    # where the ignited droplets met the surface
    axis.scatter(ignition_points[:, 0], ignition_points[:, 1], s = SMALL_MARKER_AREA, color = RED,
                 edgecolors = BLACK, linewidths = EDGE_WIDTH / 2, zorder = 7)
    legend_handles = [
        Line2D([], [], color = RED, lw = LINE_MAIN, label = f"Ignited ({ignited_count:,})"),
        Line2D([], [], color = BLUE, lw = LINE_MAIN, label = f"Did not ignite ({not_ignited_count:,})"),
        Line2D([], [], color = GREEN, lw = LINE_MAIN, ls = DASHED, label = f"Missed the surface ({missed_count:,})"),
        Line2D([], [], color = RED, marker = "o", ls = "none", markersize = MARKER_SIZE, markeredgecolor = BLACK,
               label = "Ignition at contact"),
    ]
    axis.set(xlim = x_limits, ylim = y_limits, aspect = "equal")
    axis.set_xlabel("Distance from the leak (m)", fontsize = AXIS_LABEL_FONTSIZE)
    axis.set_ylabel("Height (m)", fontsize = AXIS_LABEL_FONTSIZE)
    axis.legend(handles = legend_handles, loc = "upper center", bbox_to_anchor = LEGEND_BELOW_AXIS, ncol = 2,
                fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / EXEMPLAR_FIGURE_NAME)


def draw_grid_panel(axis, conditions, rig, x_limits, setting_label):
    """
    Draws one panel of the Monte Carlo grid: the floor, hot surface and leak, and about 100 flow lines coloured by
    outcome, with the panel's setting and the share of surface contacts that ignite in its title.

    Ignited and non-ignited lines are drawn as one collection in a shuffled order, so neither colour hides the other.

    INPUTS:
        * axis: matplotlib axes in metres
        * conditions: test conditions and rig set-up dict for this panel
        * rig: Monte Carlo results for those conditions
        * x_limits: shared horizontal axis limits (m)
        * setting_label: text naming the varied setting, for example "$U$ = 0.30 m/s"

    OUTPUTS:
        * highest point of the drawn flow lines (m), for the shared vertical limit
    """
    drawn = pick_drawn_parcels(rig["parcels"], GRID_FLOW_LINE_LIMIT)
    reached = [parcel for parcel in drawn if outcome_group(parcel["outcome"]) != "missed"]
    missed = [parcel_path(parcel) for parcel in drawn if outcome_group(parcel["outcome"]) == "missed"]
    draw_order = np.random.default_rng(GRID_SHUFFLE_SEED).permutation(len(reached))
    reached_paths = [parcel_path(reached[index]) for index in draw_order]
    reached_colours = [RED if reached[index]["outcome"] == "ignited" else BLUE for index in draw_order]
    ignition_points = np.array([parcel_path(parcel)[-1] for parcel in reached if parcel["outcome"] == "ignited"])

    # smooth floor and its surface line
    axis.add_patch(Rectangle((x_limits[0], -FLOOR_DEPTH_M), x_limits[1] - x_limits[0], FLOOR_DEPTH_M,
                             facecolor = LIGHT_GREY, edgecolor = MID_GREY, hatch = "////", lw = 0, zorder = 1))
    axis.plot(x_limits, [0.0, 0.0], color = BLACK, lw = LINE_SECOND, zorder = 2)
    # hot surface
    axis.add_patch(Rectangle((conditions["L"], 0.0), SURFACE_THICKNESS_M, conditions["h"], facecolor = RED,
                             edgecolor = DARK_RED, lw = EDGE_WIDTH, zorder = 6))
    # leak point
    axis.plot(0.0, conditions["y_leak"], marker = "o", ms = MARKER_SIZE, mfc = WHITE, mec = BLACK, mew = LINE_SECOND,
              zorder = 8)
    # droplets that missed the surface
    axis.add_collection(LineCollection(missed, colors = GREEN, linewidths = LINE_THIN, linestyles = "dashed",
                                       alpha = HISTOGRAM_ALPHA, zorder = 3))
    # droplets that reached the surface, ignited (red) and not ignited (blue), in shuffled order
    axis.add_collection(LineCollection(reached_paths, colors = reached_colours, linewidths = LINE_THIN,
                                       alpha = LINE_ALPHA, zorder = 4))
    # where the ignited droplets met the surface
    if len(ignition_points):
        axis.scatter(ignition_points[:, 0], ignition_points[:, 1], s = SMALL_MARKER_AREA, color = RED,
                     edgecolors = BLACK, linewidths = EDGE_WIDTH / 2, zorder = 7)
    axis.set_title(f"{setting_label}: {contact_ignition_share(rig['counts']):.0%} ignite", fontsize = TITLE_FONTSIZE)
    return max(path[:, 1].max() for path in reached_paths + missed)


def figure_monte_carlo_grid(conditions, data_directory, output_directory):
    """
    Plots a 3 x 3 grid of Monte Carlo leaks that shows how each test condition changes ignition. The rows vary air
    velocity, air pressure and initial fuel temperature, one at a time from the exemplar case, at the exemplar's
    surface temperature, where half the droplets reaching the surface ignite. Each row includes the exemplar setting
    for comparison.

    Every panel uses the same seed, so differences between panels come from the physics, not from the random draws.

    INPUTS:
        * conditions: exemplar test conditions and rig set-up dict, with T_s_C at the even-split temperature
        * data_directory: folder holding the params.js and data.js to run with
        * output_directory: folder for the PNG

    OUTPUTS:
        * 29.png
    """
    slowest_speed, base_speed, fastest_speed = GRID_VELOCITIES_M_S
    lowest_pressure, base_pressure, highest_pressure = GRID_PRESSURES_KPA
    base_fuel, hot_fuel, hottest_fuel = GRID_FUEL_TEMPERATURES_C
    x_limits = (-RIG_X_MARGIN_M, conditions["L"] + SURFACE_THICKNESS_M + RIG_X_MARGIN_M)

    figure, axes = plt.subplots(3, 3, figsize = SIZE_GRID, sharex = True, sharey = True, layout = "constrained",
                                subplot_kw = {"aspect": "equal"})
    heights = []
    # row 1: air velocity
    heights.append(draw_grid_panel(axes[0, 0], dict(conditions, U = slowest_speed),
                                   run_rig(dict(conditions, U = slowest_speed), data_directory), x_limits,
                                   f"$U$ = {slowest_speed:.2f} m/s"))
    heights.append(draw_grid_panel(axes[0, 1], dict(conditions, U = base_speed),
                                   run_rig(dict(conditions, U = base_speed), data_directory), x_limits,
                                   f"$U$ = {base_speed:.2f} m/s"))
    heights.append(draw_grid_panel(axes[0, 2], dict(conditions, U = fastest_speed),
                                   run_rig(dict(conditions, U = fastest_speed), data_directory), x_limits,
                                   f"$U$ = {fastest_speed:.2f} m/s"))
    # row 2: air pressure
    heights.append(draw_grid_panel(axes[1, 0], dict(conditions, p_kPa = lowest_pressure),
                                   run_rig(dict(conditions, p_kPa = lowest_pressure), data_directory), x_limits,
                                   f"$p$ = {lowest_pressure:.1f} kPa"))
    heights.append(draw_grid_panel(axes[1, 1], dict(conditions, p_kPa = base_pressure),
                                   run_rig(dict(conditions, p_kPa = base_pressure), data_directory), x_limits,
                                   f"$p$ = {base_pressure:.1f} kPa"))
    heights.append(draw_grid_panel(axes[1, 2], dict(conditions, p_kPa = highest_pressure),
                                   run_rig(dict(conditions, p_kPa = highest_pressure), data_directory), x_limits,
                                   f"$p$ = {highest_pressure:.1f} kPa"))
    # row 3: initial fuel temperature
    heights.append(draw_grid_panel(axes[2, 0], dict(conditions, T_f_C = base_fuel),
                                   run_rig(dict(conditions, T_f_C = base_fuel), data_directory), x_limits,
                                   f"$T_f$ = {base_fuel:.0f} °C"))
    heights.append(draw_grid_panel(axes[2, 1], dict(conditions, T_f_C = hot_fuel),
                                   run_rig(dict(conditions, T_f_C = hot_fuel), data_directory), x_limits,
                                   f"$T_f$ = {hot_fuel:.0f} °C"))
    heights.append(draw_grid_panel(axes[2, 2], dict(conditions, T_f_C = hottest_fuel),
                                   run_rig(dict(conditions, T_f_C = hottest_fuel), data_directory), x_limits,
                                   f"$T_f$ = {hottest_fuel:.0f} °C"))

    axes[0, 0].set(xlim = x_limits, ylim = (-FLOOR_DEPTH_M, max(heights) + RIG_TOP_MARGIN_M),
                   xticks = GRID_X_TICKS_M, yticks = GRID_Y_TICKS_M)
    figure.supxlabel("Distance from the leak (m)", fontsize = AXIS_LABEL_FONTSIZE)
    figure.supylabel("Height (m)", fontsize = AXIS_LABEL_FONTSIZE)
    figure.suptitle(f"Rows vary air velocity $U$, air pressure $p$ and initial fuel temperature $T_f$ from "
                    f"$U$ = {conditions['U']:.2f} m/s, $p$ = {conditions['p_kPa']:.1f} kPa, $T_f$ = "
                    f"{conditions['T_f_C']:.0f} °C. Surface at {conditions['T_s_C']:.0f} °C.",
                    fontsize = SUPTITLE_FONTSIZE)
    legend_handles = [
        Line2D([], [], color = RED, lw = LINE_MAIN, label = "Ignited"),
        Line2D([], [], color = BLUE, lw = LINE_MAIN, label = "Did not ignite"),
        Line2D([], [], color = GREEN, lw = LINE_MAIN, ls = DASHED, label = "Missed the surface"),
        Line2D([], [], color = RED, marker = "o", ls = "none", markersize = MARKER_SIZE, markeredgecolor = BLACK,
               label = "Ignition at contact"),
    ]
    # legend hung below the figure, under the shared x-axis label
    figure.legend(handles = legend_handles, loc = "upper center", bbox_to_anchor = (0.5, 0.0),
                  ncol = len(legend_handles), fontsize = LEGEND_FONTSIZE)
    save_figure(figure, output_directory / GRID_FIGURE_NAME)



def held_out_base_rate_brier():
    """
    The held-out Brier score of the simplest forecast: each left-out test date gets the fire rate of the other dates.

    INPUTS:
        * none (reads the trials and their test dates from the workbook)

    OUTPUTS:
        * (Brier score, test dates array, 0/1 outcomes array)
    """
    trial_data, dates, kinetic_data = exporter.load(FUEL)
    outcomes = np.asarray(trial_data["y"])
    forecast = ode3.constant_held_out(outcomes, dates)
    return float(np.mean((outcomes - forecast) ** 2)), np.asarray(dates), outcomes


def write_conditions(conditions, params, data, rig, base_rate_brier, output_directory, exemplar = None):
    """
    Records the inputs and headline numbers behind the figures.

    INPUTS:
        * conditions: test conditions and rig set-up dict
        * params: js/params.js object
        * data: JP-8 block of js/data.js
        * rig: Monte Carlo results
        * base_rate_brier: held-out Brier of the fire-rate forecast
        * output_directory: folder for the file
        * exemplar: surface temperature and counts of the exemplar Monte Carlo run (28.png), or None

    OUTPUTS:
        * figure_conditions.json
    """
    interval = rig["interval"]["pEvent"]
    summary = {"inputs": conditions, "bayesian_model": data["posterior"]["model"],
               "trials": len(data["trials"]["fire"]),
               "excluded_row_ids": sorted(exporter.excluded_row_ids()), "ode3_fit": params["fits"][FUEL],
               "held_out_brier": dict(data["screening"]["held_out_brier"], base_rate = base_rate_brier),
               "monte_carlo": {"p_event": rig["pEvent"], "p_event_95": [interval["lo"], interval["hi"]],
                               "counts": rig["counts"], "hits_via_floor": rig["hitsViaFloor"]}}
    if exemplar is not None:
        summary["monte_carlo_exemplar"] = exemplar
    (output_directory / "figure_conditions.json").write_text(json.dumps(summary, indent = 2))


def main():
    """
    Reads the dashboard's data, runs the Monte Carlo engine and writes every report figure.

    INPUTS:
        * command-line options for the test conditions and output folder

    OUTPUTS:
        * PNG figures and figure_conditions.json in the output folder
    """
    parser = argparse.ArgumentParser(description = "Write the report figures as PNG files")
    parser.add_argument("--U", type = float, default = DEFAULT_CONDITIONS["U"], help = "air velocity (m/s)")
    parser.add_argument("--p", type = float, default = DEFAULT_CONDITIONS["p_kPa"], help = "air pressure (kPa abs)")
    parser.add_argument("--T_a", type = float, default = DEFAULT_CONDITIONS["T_a_C"], help = "air temperature (deg C)")
    parser.add_argument("--T_f", type = float, default = DEFAULT_CONDITIONS["T_f_C"],
                        help = "initial fluid temperature (deg C)")
    parser.add_argument("--T_s", type = float, default = DEFAULT_CONDITIONS["T_s_C"],
                        help = "hot surface temperature (deg C)")
    parser.add_argument("--n", type = int, default = DEFAULT_CONDITIONS["n"], help = "droplets in the Monte Carlo run")
    parser.add_argument("--seed", type = int, default = DEFAULT_CONDITIONS["seed"], help = "Monte Carlo random seed")
    parser.add_argument("--out", type = Path, default = OUTPUT_DIRECTORY, help = "output folder")
    parser.add_argument("--data-dir", type = Path, default = DATA_DIRECTORY,
                        help = "folder with params.js and data.js (export_dashboard_data.py --out-dir)")
    parser.add_argument("--exclude-rows", default = None,
                        help = "comma-separated workbook row_ids left out, the same as in the export run (default: the "
                               "export's UNINFORMATIVE_ROW_IDS, '' keeps every row)")
    arguments = parser.parse_args()
    # the workbook rows to leave out, read by export_dashboard_data.load for the test dates and fire-rate baseline
    if arguments.exclude_rows is not None:
        os.environ[exporter.EXCLUDE_ENV] = arguments.exclude_rows
    conditions = dict(DEFAULT_CONDITIONS, U = arguments.U, p_kPa = arguments.p, T_a_C = arguments.T_a,
                      T_f_C = arguments.T_f, T_s_C = arguments.T_s, n = arguments.n, seed = arguments.seed)
    output_directory = arguments.out
    output_directory.mkdir(parents = True, exist_ok = True)
    apply_report_style()

    # the dashboard's data and the shared posterior quantities
    data_directory = arguments.data_dir
    data = read_js_object(data_directory / "data.js", "DATA")[FUEL]
    params = read_js_object(data_directory / "params.js", "PARAMS")
    exporter.validate_export(data, params)
    # the export and these figures must leave out the same rows
    workbook_trials = len(exporter.load(FUEL)[0]["y"])
    if len(data["trials"]["fire"]) != workbook_trials:
        raise SystemExit(f"{data_directory} holds {len(data['trials']['fire'])} trials but the workbook gives "
                         f"{workbook_trials}: run the export with the same --exclude-rows")
    kinetic_data = ode3.kinetics(FUEL)
    fit_parameters = ode3_parameters(params["fits"][FUEL])
    parameter_sets = [ode3_parameters(draw) for draw in data["posterior"]["draws"]]
    sigmas = np.array([draw["sigma"] for draw in data["posterior"]["draws"]])
    weight_draws = logistic_weight_draws(data["logistic"])
    base_rate_brier, trial_dates, trial_fires = held_out_base_rate_brier()
    speeds, fastest_tested = speed_axis(conditions, data["trials"])
    mhsit_matrix = posterior_mhsit_matrix(parameter_sets, kinetic_data, conditions, speeds)
    map_temperatures = np.linspace(*MAP_TEMPERATURE_RANGE_C, MAP_TEMPERATURE_POINTS)
    cube = posterior_probability_cube(mhsit_matrix, sigmas, map_temperatures)

    # the physical model
    figure_gas_heating(conditions, fit_parameters, kinetic_data, output_directory)
    figure_ignition_clock(conditions, fit_parameters, kinetic_data, output_directory)
    figure_ignition_delay(conditions, fit_parameters, kinetic_data, fastest_tested, output_directory)
    figure_gas_time(conditions, data, fit_parameters, speeds, fastest_tested, output_directory)
    figure_limiting_stage(conditions, data, fit_parameters, kinetic_data, speeds, fastest_tested, output_directory)

    # the data and the model comparison
    figure_trials(data, trial_dates, trial_fires, output_directory)
    figure_probability(conditions, data, parameter_sets, sigmas, kinetic_data, output_directory)
    figure_screening(data, output_directory)
    figure_brier(data, base_rate_brier, output_directory)
    figure_boundaries(conditions, data, mhsit_matrix, speeds, fastest_tested, weight_draws, output_directory)
    figure_calibration(conditions, data, parameter_sets, kinetic_data, weight_draws, output_directory)

    # Bayesian uncertainty
    figure_posterior_marginals(data, output_directory)
    figure_posterior_correlation(data, output_directory)
    figure_mcmc_diagnostics(data, output_directory)
    figure_ignition_lines(conditions, data, mhsit_matrix, sigmas, speeds, fastest_tested, output_directory)
    figure_probability_map(conditions, data, cube, speeds, map_temperatures, fastest_tested, output_directory)
    figure_uncertainty_map(conditions, data, cube, speeds, map_temperatures, fastest_tested, output_directory)
    figure_support_map(conditions, data, parameter_sets, kinetic_data, fastest_tested, output_directory)
    figure_difference_map(conditions, data, cube, speeds, map_temperatures, weight_draws, output_directory)

    # the Monte Carlo leak rig
    rig = run_rig(conditions, data_directory)
    figure_single_droplet(conditions, rig, output_directory)
    figure_flow_lines(conditions, rig, output_directory)
    figure_flow_density(conditions, rig, output_directory)
    figure_droplet_sizes(conditions, rig, output_directory)
    figure_outcomes(conditions, rig, output_directory)
    figure_droplet_flight(conditions, rig, output_directory)
    figure_event_probability(conditions, data_directory, output_directory)
    figure_convergence(conditions, rig, output_directory)
    # the exemplar run, at the surface temperature where half the droplets reaching the surface ignite
    exemplar_conditions = dict(conditions, T_s_C = find_even_split_temperature(conditions, data_directory))
    exemplar_rig = run_rig(exemplar_conditions, data_directory)
    figure_exemplar_monte_carlo(exemplar_conditions, exemplar_rig, output_directory)
    # the same exemplar, varying one test condition at a time
    figure_monte_carlo_grid(exemplar_conditions, data_directory, output_directory)
    exemplar = {"T_s_C": exemplar_conditions["T_s_C"], "counts": exemplar_rig["counts"],
                "ignited_share_of_contacts": contact_ignition_share(exemplar_rig["counts"])}

    write_conditions(conditions, params, data, rig, base_rate_brier, output_directory, exemplar)
    print("wrote", len(list(output_directory.glob("*.png"))), "figures to", output_directory)


if __name__ == "__main__":
    main()
