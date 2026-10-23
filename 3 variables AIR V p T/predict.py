"""Predict conditional ignition probability within the supported experiment family."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="JP-4 location-5 stream ignition probability")
    parser.add_argument("--pressure", type=float, required=True, help="Absolute air pressure (kPa)")
    parser.add_argument("--velocity", type=float, required=True, help="Air velocity (m/s)")
    parser.add_argument("--air-temp", type=float, required=True, help="Air temperature (°C)")
    parser.add_argument("--surface-temp", type=float, required=True, help="Reported duct/hot-surface temperature (°C)")
    args = parser.parse_args()
    x = np.array([[args.pressure, args.velocity, args.air_temp, args.surface_temp]])
    info = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    lower = np.array([info["final_fit"]["train_feature_min"][f] for f in info["features_in_order"]])
    upper = np.array([info["final_fit"]["train_feature_max"][f] for f in info["features_in_order"]])
    if ((x < lower) | (x > upper)).any():
        parser.error("One or more inputs lie outside the observed range; prediction withheld")
    model = joblib.load(ROOT / "model.joblib")
    p = model.predict_proba(x)[0, 1]
    print(f"P(Fire | measured conditions) = {p:.3f} ({p*100:.1f}%)")
    print("Applicable family: JP-4, high-realism, stream, location 5.")
    print("Exploratory probability estimate; fluid temperature is not recorded per trial.")
    print("Ranges alone do not ensure this combination was tested; inspect selected_trials.csv.")


if __name__ == "__main__":
    main()
