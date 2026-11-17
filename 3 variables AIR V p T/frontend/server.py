"""
Back end for the front end of Zu's JP-4 logistic regression (train.py in the folder above).

It fits the model in memory with train.py's own fit function and selected_trials.csv, so no model.joblib is
needed, then answers POST /api/predict with the ignition probability, the surface temperatures at which the
probability is 50%, 10%, 1% and 0.1%, and the probability curve against surface temperature. Like predict.py,
it withholds a prediction when any input lies outside the range seen in training. For the dashboard it also sends
the curves at Zu's three reference velocities, every tested trial's probability at the chosen surface temperature
(the view in plot_three_variables.py) and the leave-one-series-out calibration (the view in plot_results.py).

It also fits the Semenov ODE model (ODE Model/fit_semenov_parameters.py) to the same 78 trials and returns its
ignition probability, its MHSIT threshold line against air velocity, and its own leave-one-series-out scores, so
the two models can be compared on the same tests. The ODE fit takes about a minute, so the result is cached in
ode_fit.json next to this file and refitted only when selected_trials.csv or the fitting script changes.

Run from this folder:  python server.py   then open http://127.0.0.1:8766
Needs numpy, pandas, scipy, scikit-learn and matplotlib (the folder's requirements.txt).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ODE_DIR = HERE.parent.parent / "ODE Model"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ODE_DIR))

import train  # noqa: E402  (Zu's train.py)
import fit_semenov_parameters as ode  # noqa: E402  (the Semenov ODE fit)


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

# Semenov ODE model
KPA_PER_PSI = 6.894757
ZERO_C_IN_K = 273.15
ODE_CACHE = HERE / "ode_fit.json"
ODE_CACHE_VERSION = 1
THRESHOLD_LINE_POINTS = 60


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
    Fits the model exactly as train.py does and records the training ranges and validation scores.

    INPUTS:
        * none

    OUTPUTS:
        * dict with the fitted pipeline, raw-unit coefficients, ranges and metadata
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
        fold["brier_ode"] = ode_state["folds"][fold["series"]]
    trials = [{"series": row.series_id, "pressure_kPa": row.air_pressure_kPa_abs, "velocity_ms": row.air_velocity_m_s,
               "air_temp_C": row.air_temperature_C, "surface_temp_C": row.duct_temperature_C, "ignition": int(row.ignition)}
              for row in frame.itertuples()]
    return {"model": model, "raw_coefficients": dict(zip(train.FULL, raw_coefficients)), "raw_intercept": raw_intercept,
            "lower": frame[train.FULL].min().to_dict(), "upper": frame[train.FULL].max().to_dict(),
            "trial_features": frame[train.FULL].to_numpy(dtype = float), "trials": trials, "folds": folds,
            "calibration": calibration_bins(held_out, frame["ignition"].to_numpy()),
            "ode": ode_state,
            "meta": {"n_trials": len(frame), "n_fires": int(frame["ignition"].sum()), "n_series": int(frame["series_id"].nunique()),
                     "brier": metrics["brier"], "brier_surface_only": surface_metrics["brier"],
                     "penalty_C": float(classifier.C)}}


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


def ode_arrays(frame: pd.DataFrame) -> dict:
    """
    The trial columns in the units the ODE fit uses (K, m/s, psia).

    INPUTS:
        * frame: rows of selected_trials.csv

    OUTPUTS:
        * dict of numpy arrays T_s, U, T_a, P, y
    """
    return {"T_s": frame["duct_temperature_C"].to_numpy(dtype = float) + ZERO_C_IN_K,
            "U": frame["air_velocity_m_s"].to_numpy(dtype = float),
            "T_a": frame["air_temperature_C"].to_numpy(dtype = float) + ZERO_C_IN_K,
            "P": frame["air_pressure_kPa_abs"].to_numpy(dtype = float) / KPA_PER_PSI,
            "y": frame["ignition"].to_numpy(dtype = int)}


def ode_fingerprint() -> str:
    """
    Hash of the trial file and the fitting script, so the cache is refitted when either changes.

    INPUTS:
        * none

    OUTPUTS:
        * hex string
    """
    digest = hashlib.sha256()
    digest.update((train.ROOT / "selected_trials.csv").read_bytes())
    digest.update((ODE_DIR / "fit_semenov_parameters.py").read_bytes())
    digest.update(str(ODE_CACHE_VERSION).encode())
    return digest.hexdigest()


def fit_ode(frame: pd.DataFrame) -> dict:
    """
    Fits the Semenov model to all trials (activation energy profiled, as in fit_semenov_parameters.py), then
    refits it with each test series held out in turn, exactly like train.evaluate does for the logistic model.

    INPUTS:
        * frame: rows of selected_trials.csv

    OUTPUTS:
        * JSON-ready dict with the optimiser vector, E, the profile and the held-out predictions
    """
    arrays = ode_arrays(frame)
    fit_m = bool(np.ptp(arrays["P"]) > ode.P_RANGE_TO_FIT_M)
    result, E, profile = ode.fit_group(arrays, fit_m)
    held_out = np.empty(len(frame))
    for series in sorted(frame["series_id"].unique()):
        mask = (frame["series_id"] == series).to_numpy()
        fold_result, fold_E, _ = ode.fit_group(ode_arrays(frame[~mask]), fit_m)
        held_out[mask] = ode.predict_physics(fold_result.x, fold_E, ode_arrays(frame[mask]), fit_m)
    return {"theta": result.x.tolist(), "E": float(E), "fit_m": fit_m, "neg_log_likelihood": float(result.fun),
            "profile": profile.tolist(), "held_out": held_out.tolist()}


def load_ode(frame: pd.DataFrame) -> dict:
    """
    Loads the cached ODE fit if it matches the current data and script, otherwise fits and caches it.

    INPUTS:
        * frame: rows of selected_trials.csv

    OUTPUTS:
        * dict with the fitted parameters, validation scores and calibration
    """
    fingerprint = ode_fingerprint()
    cached = None
    if ODE_CACHE.exists():
        try:
            cached = json.loads(ODE_CACHE.read_text())
        except ValueError:
            cached = None
    if cached is None or cached.get("fingerprint") != fingerprint:
        print("Fitting the Semenov ODE model (about a minute, cached afterwards)...", flush = True)
        cached = fit_ode(frame)
        cached["fingerprint"] = fingerprint
        ODE_CACHE.write_text(json.dumps(cached))

    theta = np.array(cached["theta"])
    params = ode.unpack(theta, cached["fit_m"])
    held_out = np.array(cached["held_out"])
    observed = frame["ignition"].to_numpy(dtype = int)
    folds = {}
    for series in sorted(frame["series_id"].unique()):
        mask = (frame["series_id"] == series).to_numpy()
        folds[series] = float(np.mean((held_out[mask] - observed[mask]) ** 2))
    low, high, unconstrained = ode.profile_interval(np.array(cached["profile"]))
    return {"params": params, "E": cached["E"], "fit_m": cached["fit_m"],
            "brier": float(np.mean((held_out - observed) ** 2)), "folds": folds,
            "calibration": calibration_bins(held_out, observed),
            "summary": {"E_over_R_K": cached["E"] / ode.R_GAS, "E_over_R_95pct": [low, high],
                        "E_unconstrained": bool(unconstrained), "g_K": params["g"], "r_ref": params["r_ref"],
                        "n_velocity": params["n"], "m_pressure": params["m"], "sigma_K": params["sigma"],
                        "pressure_exponent_fitted": cached["fit_m"]}}


def ode_threshold_C(state: dict, velocity_ms, pressure_kPa: float, air_temp_C: float) -> np.ndarray:
    """
    MHSIT (50% ignition) from the ODE model, in degrees C. Infinite where the model never ignites.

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
    pressure_psia = np.full_like(velocity, pressure_kPa / KPA_PER_PSI)
    ode_state = state["ode"]
    return ode.threshold(ode_state["params"], ode_state["E"], velocity, air_temp_K, pressure_psia) - ZERO_C_IN_K


def predict_ode(state: dict, values: dict, grid: np.ndarray) -> dict:
    """
    ODE model outputs for one set of conditions: probability, MHSIT, temperatures at each chance of ignition,
    the probability curve, and the threshold line against air velocity (with the logistic 50% line beside it).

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
            "thresholds": thresholds,
            "curve_probability": norm.cdf((grid - mhsit) / sigma).tolist(),
            "threshold_line": {"velocity_ms": velocities.tolist(),
                               "t50_C": [clean_number(v) for v in line_50],
                               "t10_C": [clean_number(v) for v in line_50 - z90 * sigma],
                               "t90_C": [clean_number(v) for v in line_50 + z90 * sigma],
                               "logistic_t50_C": [clean_number(v) for v in logistic_50]}}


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
    Probability, thresholds and curve for one set of conditions.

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
              "tested_surface_C": [state["lower"]["duct_temperature_C"], state["upper"]["duct_temperature_C"]]}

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
    return {"defaults": README_EXAMPLE, "ranges": ranges, "meta": state["meta"],
            "coefficients": {feature: clean_number(value) for feature, value in state["raw_coefficients"].items()},
            "trials": state["trials"], "folds": state["folds"], "calibration": state["calibration"],
            "reference_velocities": list(REFERENCE_VELOCITIES_MS),
            "ode": {"brier": state["ode"]["brier"], "calibration": state["ode"]["calibration"],
                    "summary": {key: (clean_number(value) if isinstance(value, float) else value)
                                for key, value in state["ode"]["summary"].items()}}}


def make_handler(state: dict):
    """
    Request handler class bound to the fitted model.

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
    parser = argparse.ArgumentParser(description = "Serve the front end for the JP-4 logistic regression.")
    parser.add_argument("--port", type = int, default = DEFAULT_PORT)
    arguments = parser.parse_args()
    state = load_model()
    server = ThreadingHTTPServer((HOST, arguments.port), make_handler(state))
    print(f"Logistic regression front end on http://{HOST}:{arguments.port}", flush = True)
    server.serve_forever()


if __name__ == "__main__":
    main()
