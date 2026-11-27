"""
Back end for the JP-4 ignition dashboard. Three engines, all fitted to the same 78 Appendix A injections
(selected_trials.csv: JP-4, stream, location 5, high-realism rig):

1. Logistic regression (Zu's train.py). The ignition probability given the Appendix A data. Fitted in memory with
   train.py's own functions, so no model.joblib is needed.
2. ODE2 model (ODE2/ode2_model.py). Will's heating ODE combined with Zu's induction ODE, with a residence-time limit
   and a probit probability layer, fitted by maximum a posteriori. It replaces the old Semenov model. The fit takes
   about half a minute, so it is cached in ode2_fit.json next to this file and refitted only when selected_trials.csv
   or ode2_model.py changes.
3. Bayesian logistic regression (ODE/bayesian_logistic.py, the engine from Sam's jp8_bayesian_simple.py). Its
   posterior standard deviation of the log-odds is sent as a scalar field over the air conditions, to show where the
   data are sparse, along with a 95% credible interval at the operating point.

Abstention: as in predict.py, nothing is predicted when any input lies outside the range seen in training. The
data-support field is still returned, so the page can show why. Inside the ranges, the Bayesian field adds a warning
(not a refusal) when the operating point is less well supported than 95% of the tested injections.

Run from this folder:  python server.py   then open http://127.0.0.1:8766
Needs numpy, pandas, scipy, scikit-learn and matplotlib (the folder's requirements.txt).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(PROJECT / "ODE2"))
sys.path.insert(0, str(PROJECT / "ODE"))

import train  # noqa: E402  (Zu's train.py)
import ode2_model as ode2  # noqa: E402  (Will's dT/dt + Zu's dI/dt)
from bayesian_logistic import BayesianLogistic  # noqa: E402  (Sam's Bayesian engine)


DEFAULT_PORT = 8766
HOST = "127.0.0.1"
STATIC_FILES = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
INPUT_NAMES = {"air_pressure_kPa_abs": "pressure_kPa", "air_velocity_m_s": "velocity_ms",
               "air_temperature_C": "air_temp_C", "duct_temperature_C": "surface_temp_C"}
INPUT_LABELS = {"air_pressure_kPa_abs": "air pressure", "air_velocity_m_s": "air velocity",
                "air_temperature_C": "air temperature", "duct_temperature_C": "surface temperature"}
QUANTILES = [0.5, 0.1, 0.01, 0.001]
CURVE_MARGIN_C = 60.0
CURVE_POINTS = 61
README_EXAMPLE = {"pressure_kPa": 99.0, "velocity_ms": 0.61, "air_temp_C": 50.0, "surface_temp_C": 660.0}
# The velocities Zu compares in plot_results.py, and its five equal-width calibration bins.
REFERENCE_VELOCITIES_MS = (0.0, 0.61, 2.4)
CALIBRATION_BINS = 5

# ODE2 model
FUEL = "JP-4"
ZERO_C_IN_K = 273.15
ODE_CACHE = HERE / "ode2_fit.json"
THRESHOLD_LINE_POINTS = 60

# Bayesian data-support field: the same two flat views as the tested-conditions panels.
SUPPORT_PERCENTILE = 95
SUPPORT_VELOCITY = (0.0, 3.7)
SUPPORT_FIELDS = [{"key": "pressure_kPa", "feature": "air_pressure_kPa_abs", "domain": (30.0, 145.0)},
                  {"key": "air_temp_C", "feature": "air_temperature_C", "domain": (10.0, 320.0)}]
SUPPORT_GRID = (41, 31)


def clean_number(value) -> float | None:
    """
    A float for JSON, or None for nan and infinity.

    INPUTS:
        * value: number

    OUTPUTS:
        * float or None
    """
    value = float(value)
    return value if math.isfinite(value) else None


def load_model() -> dict:
    """
    Fits the three engines and records the training ranges and validation scores.

    INPUTS:
        * none

    OUTPUTS:
        * dict with the fitted models, raw-unit coefficients, ranges and metadata
    """
    frame = pd.read_csv(train.ROOT / "selected_trials.csv")
    model, metrics, held_out = train.evaluate(frame, train.FULL)
    surface_model, surface_metrics, surface_held_out = train.evaluate(frame, train.SIMPLE)
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    raw_coefficients = classifier.coef_[0] / scaler.scale_
    raw_intercept = classifier.intercept_[0] - float(np.dot(raw_coefficients, scaler.mean_))
    surface_folds = {fold["held_out_series"]: fold["brier"] for fold in surface_metrics["folds"]}
    folds = [{"series": fold["held_out_series"], "n": fold["n"], "fires": fold["fires"], "brier": fold["brier"],
              "brier_surface_only": surface_folds[fold["held_out_series"]]} for fold in metrics["folds"]]
    ode_state = load_ode(frame)
    for fold in folds:
        fold["brier_ode"] = ode_state["folds"][fold["series"]]["brier"]
        fold["brier_constant"] = ode_state["folds"][fold["series"]]["brier_constant"]
    trials = [{"series": row.series_id, "pressure_kPa": row.air_pressure_kPa_abs, "velocity_ms": row.air_velocity_m_s,
               "air_temp_C": row.air_temperature_C, "surface_temp_C": row.duct_temperature_C, "ignition": int(row.ignition)}
              for row in frame.itertuples()]
    return {"model": model, "raw_coefficients": dict(zip(train.FULL, raw_coefficients)), "raw_intercept": raw_intercept,
            "lower": frame[train.FULL].min().to_dict(), "upper": frame[train.FULL].max().to_dict(),
            "trial_features": frame[train.FULL].to_numpy(dtype = float), "trials": trials, "folds": folds,
            "calibration": calibration_bins(held_out, frame["ignition"].to_numpy()),
            "ode": ode_state,
            "bayes": load_bayes(frame),
            "meta": {"n_trials": len(frame), "n_fires": int(frame["ignition"].sum()), "n_series": int(frame["series_id"].nunique()),
                     "brier": metrics["brier"], "brier_surface_only": surface_metrics["brier"],
                     "brier_constant": ode_state["brier_constant"], "penalty_C": float(classifier.C)}}


def calibration_bins(predicted: np.ndarray, observed: np.ndarray) -> list:
    """
    Held-out calibration in equal-width probability bins, as in Zu's plot_results.py.

    INPUTS:
        * predicted: leave-one-series-out predicted probabilities
        * observed: 0/1 outcomes

    OUTPUTS:
        * list of dicts with mean_predicted, observed_fraction and n for each non-empty bin
    """
    edges = np.linspace(0.0, 1.0, CALIBRATION_BINS + 1)
    bins = []
    for position in range(CALIBRATION_BINS):
        upper_ok = predicted <= edges[position + 1] if position == CALIBRATION_BINS - 1 else predicted < edges[position + 1]
        selected = (predicted >= edges[position]) & upper_ok
        if selected.any():
            bins.append({"mean_predicted": float(predicted[selected].mean()), "observed_fraction": float(observed[selected].mean()),
                         "n": int(selected.sum())})
    return bins


def load_ode(frame: pd.DataFrame) -> dict:
    """
    Loads the cached ODE2 fit if it matches the current data and script, otherwise fits, validates and caches it.

    INPUTS:
        * frame: rows of selected_trials.csv

    OUTPUTS:
        * dict with the fitted parameters, kinetics, validation scores and calibration
    """
    fitted = ode2.load_or_fit(frame, train.ROOT / "selected_trials.csv", FUEL, ODE_CACHE)
    held_out = np.array(fitted["held_out"])
    observed = frame["ignition"].to_numpy(dtype = int)
    params = fitted["params"]
    kin = ode2.kinetics(FUEL)
    return {"params": params, "kinetics": kin, "brier": fitted["brier"], "brier_constant": fitted["brier_constant"],
            "folds": fitted["folds"], "calibration": calibration_bins(held_out, observed),
            "summary": {"k1_per_s": params["k1"], "k2_ref_per_s": params["k2_ref"], "m_velocity": params["m_velocity"],
                        "u0_m_s": params["u0"], "sigma_K": params["sigma"], "L_eff_m": fitted["L_eff_m"],
                        "E_kcal_mol": kin["E_kcal_mol"], "f_ms_atm2": kin["f_ms_atm2"], "n_pressure": kin["n"],
                        "on_bound": fitted["on_bound"], "fuel": FUEL},
            "table9": fitted["table9"]}


def load_bayes(frame: pd.DataFrame) -> dict:
    """
    Fits the Bayesian logistic regression and records how well supported each tested injection is.

    INPUTS:
        * frame: rows of selected_trials.csv

    OUTPUTS:
        * dict with the model and the support threshold (sd of log-odds)
    """
    x = frame[train.FULL].to_numpy(dtype = float)
    model = BayesianLogistic().fit(x, frame["ignition"].to_numpy(dtype = float))
    trained_sd = model.logit_mean_sd(x)[1]
    return {"model": model, "sd_threshold": float(np.percentile(trained_sd, SUPPORT_PERCENTILE)),
            "sd_max_tested": float(trained_sd.max()), "prior_sd": model.prior_sd}


def ode_threshold_C(state: dict, velocity_ms, pressure_kPa: float, air_temp_C: float) -> np.ndarray:
    """
    ODE2 MHSIT (50% ignition) in degrees C. Infinite where the model never ignites below 2500 K.

    INPUTS:
        * state: output of load_model
        * velocity_ms: array of air velocities (m/s)
        * pressure_kPa: air pressure (kPa absolute)
        * air_temp_C: air temperature (degrees C)

    OUTPUTS:
        * numpy array of temperatures in degrees C
    """
    velocity = np.atleast_1d(np.asarray(velocity_ms, dtype = float))
    air_temp_K = np.full_like(velocity, air_temp_C + ZERO_C_IN_K)
    pressure = np.full_like(velocity, pressure_kPa)
    ode_state = state["ode"]
    return ode2.threshold(air_temp_K, velocity, pressure, ode_state["params"], ode_state["kinetics"]) - ZERO_C_IN_K


def predict_ode(state: dict, values: dict, grid: np.ndarray) -> dict:
    """
    ODE2 outputs for one set of conditions: probability, MHSIT, temperatures at each chance of ignition, the
    probability curve, and the threshold line against air velocity (with the logistic 50% line beside it).

    INPUTS:
        * state: output of load_model
        * values: parsed inputs
        * grid: surface temperatures for the probability curve (degrees C)

    OUTPUTS:
        * JSON-ready dict
    """
    sigma = state["ode"]["params"]["sigma"]
    pressure = values["air_pressure_kPa_abs"]
    air_temp = values["air_temperature_C"]
    mhsit = float(ode_threshold_C(state, values["air_velocity_m_s"], pressure, air_temp)[0])
    surface_low, surface_high = state["lower"]["duct_temperature_C"], state["upper"]["duct_temperature_C"]

    thresholds = []
    for probability in QUANTILES:
        temperature = mhsit + sigma * norm.ppf(probability)
        thresholds.append({"q": probability, "temperature_C": clean_number(temperature),
                           "within_tested_surface": bool(surface_low <= temperature <= surface_high)})

    velocities = np.linspace(state["lower"]["air_velocity_m_s"], state["upper"]["air_velocity_m_s"], THRESHOLD_LINE_POINTS)
    line_50 = ode_threshold_C(state, velocities, pressure, air_temp)
    z90 = norm.ppf(0.9)
    coefficients = state["raw_coefficients"]
    logistic_50 = -(state["raw_intercept"] + coefficients["air_pressure_kPa_abs"] * pressure
                    + coefficients["air_velocity_m_s"] * velocities
                    + coefficients["air_temperature_C"] * air_temp) / coefficients["duct_temperature_C"]

    return {"probability": clean_number(norm.cdf((values["duct_temperature_C"] - mhsit) / sigma)),
            "mhsit_C": clean_number(mhsit),
            "residence_s": clean_number(ode2.residence_time(values["air_velocity_m_s"], state["ode"]["params"])),
            "thresholds": thresholds,
            "curve_probability": norm.cdf((grid - mhsit) / sigma).tolist(),
            "threshold_line": {"velocity_ms": velocities.tolist(),
                               "t50_C": [clean_number(v) for v in line_50],
                               "t10_C": [clean_number(v) for v in line_50 - z90 * sigma],
                               "t90_C": [clean_number(v) for v in line_50 + z90 * sigma],
                               "logistic_t50_C": [clean_number(v) for v in logistic_50]}}


def predict_bayes(state: dict, values: dict, withheld: bool) -> dict:
    """
    Bayesian logistic regression at the operating point, plus the data-support field over two air-condition views.

    INPUTS:
        * state: output of load_model
        * values: parsed inputs
        * withheld: True when the abstention rule applies (the probability is then not reported)

    OUTPUTS:
        * JSON-ready dict
    """
    bayes = state["bayes"]
    model = bayes["model"]
    point = np.array([[values[feature] for feature in train.FULL]])
    estimate = model.probability(point)
    sd_point = float(estimate["sd_logit"][0])
    result = {"sd_logit": sd_point, "sd_threshold": bayes["sd_threshold"],
              "support": "sparse" if sd_point > bayes["sd_threshold"] else "supported"}
    if not withheld:
        result.update({"probability": float(estimate["median"][0]),
                       "interval": [float(estimate["lower"][0]), float(estimate["upper"][0])]})

    velocities = np.linspace(*SUPPORT_VELOCITY, SUPPORT_GRID[0])
    fields = []
    for field in SUPPORT_FIELDS:
        levels = np.linspace(*field["domain"], SUPPORT_GRID[1])
        v_grid, y_grid = np.meshgrid(velocities, levels)
        points = np.repeat(point, v_grid.size, axis = 0)
        points[:, train.FULL.index("air_velocity_m_s")] = v_grid.ravel()
        points[:, train.FULL.index(field["feature"])] = y_grid.ravel()
        sd = model.logit_mean_sd(points)[1].reshape(v_grid.shape)
        fields.append({"key": field["key"], "velocity_ms": velocities.tolist(), "levels": levels.tolist(),
                       "sd_logit": sd.tolist()})
    result["fields"] = fields
    return result


def parse_inputs(body: dict) -> dict:
    """
    Reads the four inputs in the model's units (kPa absolute, m/s, degrees C).

    INPUTS:
        * body: decoded JSON request

    OUTPUTS:
        * dict feature name -> value
    """
    values = {}
    for feature, name in INPUT_NAMES.items():
        try:
            values[feature] = float(body[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(values[feature]):
            raise ValueError(f"{name} must be a finite number")
    return values


def predict(state: dict, body: dict) -> dict:
    """
    Probabilities, thresholds, curves and the data-support field for one set of conditions.

    INPUTS:
        * state: output of load_model
        * body: decoded JSON request

    OUTPUTS:
        * JSON-ready dict
    """
    values = parse_inputs(body)
    outside = [f"{INPUT_LABELS[feature]} {values[feature]:g} is outside the tested {state['lower'][feature]:.4g} to {state['upper'][feature]:.4g}"
               for feature in train.FULL if not state["lower"][feature] <= values[feature] <= state["upper"][feature]]
    result = {"inputs": values, "withheld": bool(outside), "reasons": outside,
              "tested_surface_C": [state["lower"]["duct_temperature_C"], state["upper"]["duct_temperature_C"]],
              "bayes": predict_bayes(state, values, bool(outside))}

    # Each tested trial's air conditions at the engineer's surface temperature, as in Zu's plot_three_variables.py.
    surface = values["duct_temperature_C"]
    if state["lower"]["duct_temperature_C"] <= surface <= state["upper"]["duct_temperature_C"]:
        trial_features = state["trial_features"].copy()
        trial_features[:, -1] = surface
        result["trial_probabilities"] = state["model"].predict_proba(trial_features)[:, 1].tolist()
    if outside:
        return result

    features = np.array([[values[feature] for feature in train.FULL]])
    result["probability"] = clean_number(state["model"].predict_proba(features)[0, 1])

    coefficients = state["raw_coefficients"]
    other_terms = state["raw_intercept"] + sum(coefficients[feature] * values[feature] for feature in train.FULL[:-1])
    slope = coefficients["duct_temperature_C"]
    thresholds = []
    for probability in QUANTILES:
        temperature = (logit(probability) - other_terms) / slope
        tested = state["lower"]["duct_temperature_C"] <= temperature <= state["upper"]["duct_temperature_C"]
        thresholds.append({"q": probability, "temperature_C": clean_number(temperature), "within_tested_surface": bool(tested)})
    result["thresholds"] = thresholds

    grid = np.linspace(state["lower"]["duct_temperature_C"] - CURVE_MARGIN_C, state["upper"]["duct_temperature_C"] + CURVE_MARGIN_C, CURVE_POINTS)
    grid_features = np.repeat(features, CURVE_POINTS, axis = 0)
    grid_features[:, -1] = grid
    result["curve"] = {"surface_temp_C": grid.tolist(), "probability": state["model"].predict_proba(grid_features)[:, 1].tolist()}
    velocity_column = train.FULL.index("air_velocity_m_s")
    reference = {}
    for velocity in REFERENCE_VELOCITIES_MS:
        grid_features[:, velocity_column] = velocity
        reference[f"{velocity:g}"] = state["model"].predict_proba(grid_features)[:, 1].tolist()
    result["reference_curves"] = reference
    result["ode"] = predict_ode(state, values, grid)
    return result


def describe(state: dict) -> dict:
    """
    Static facts the page needs.

    INPUTS:
        * state: output of load_model

    OUTPUTS:
        * JSON-ready dict
    """
    ranges = {INPUT_NAMES[feature]: [state["lower"][feature], state["upper"][feature]] for feature in train.FULL}
    summary = {key: (clean_number(value) if isinstance(value, float) else value) for key, value in state["ode"]["summary"].items()}
    return {"defaults": README_EXAMPLE, "ranges": ranges, "meta": state["meta"],
            "coefficients": {feature: clean_number(value) for feature, value in state["raw_coefficients"].items()},
            "trials": state["trials"], "folds": state["folds"], "calibration": state["calibration"],
            "reference_velocities": list(REFERENCE_VELOCITIES_MS),
            "ode": {"brier": state["ode"]["brier"], "brier_constant": state["ode"]["brier_constant"],
                    "calibration": state["ode"]["calibration"], "summary": summary, "table9": state["ode"]["table9"]},
            "bayes": {"sd_threshold": state["bayes"]["sd_threshold"], "sd_max_tested": state["bayes"]["sd_max_tested"],
                      "prior_sd": state["bayes"]["prior_sd"], "percentile": SUPPORT_PERCENTILE,
                      "velocity_domain": list(SUPPORT_VELOCITY)}}


def make_handler(state: dict):
    """
    Request handler class bound to the fitted models.

    INPUTS:
        * state: output of load_model

    OUTPUTS:
        * BaseHTTPRequestHandler subclass
    """
    class Handler(BaseHTTPRequestHandler):
        """
        Serves the three static files and the two API routes.
        """

        def send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/meta":
                self.send_json(200, describe(state))
                return
            if self.path not in STATIC_FILES:
                self.send_error(404)
                return
            name, content_type = STATIC_FILES[self.path]
            body = (HERE / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                self.send_json(200, predict(state, json.loads(self.rfile.read(length) or b"{}")))
            except (ValueError, KeyError) as error:
                self.send_json(400, {"error": str(error)})

        def log_message(self, format: str, *args) -> None:
            sys.stderr.write(f"{self.address_string()} {format % args}\n")

    return Handler


def main() -> None:
    """
    Command line entry point.
    """
    parser = argparse.ArgumentParser(description = "Serve the JP-4 ignition dashboard.")
    parser.add_argument("--port", type = int, default = DEFAULT_PORT)
    arguments = parser.parse_args()
    state = load_model()
    server = ThreadingHTTPServer((HOST, arguments.port), make_handler(state))
    print(f"Ignition dashboard on http://{HOST}:{arguments.port}", flush = True)
    server.serve_forever()


if __name__ == "__main__":
    main()
