"""Compare the screen with existing date-held-out predictions on matched trials."""

import argparse
import csv
import json
import math
from pathlib import Path

from baseline import predict


def read_trials(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = row["trial_id"]
            if not key or key in rows:
                raise ValueError(f"Missing or duplicate trial ID in {path}: {key!r}")
            rows[key] = row
    if not rows:
        raise ValueError(f"No trials in {path}")
    return rows


def metrics(scores, labels, cutoff=0.5):
    pairs = list(zip((int(p >= cutoff) for p in scores), labels))
    tp, tn, fp, fn = (pairs.count(pair) for pair in ((1, 1), (0, 0), (1, 0), (0, 1)))
    return {
        "brier_0_1_score": sum((p-y)**2 for p, y in zip(scores, labels)) / len(labels),
        "true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
    }


def compare(trial_path, heldout_path):
    trials, heldout = read_trials(trial_path), read_trials(heldout_path)
    if trials.keys() != heldout.keys():
        raise ValueError("Trial IDs differ between source data and held-out predictions.")
    scores = {key: [] for key in ("threshold_200c", "coupled_ode", "logistic_regression", "training_fold_fire_rate")}
    labels, temperatures, dates = [], [], set()
    for key, trial in trials.items():
        row = heldout[key]
        label = int(trial["fire"])
        if label not in (0, 1) or int(row["fire"]) != label or trial["test_date"] != row["date"]:
            raise ValueError(f"Outcome or date mismatch for {key}")
        temperature = (float(trial["duct_temp_F"]) - 32) * 5 / 9
        scores["threshold_200c"].append(predict(temperature)["screening_flag"])
        for name, column in zip(
            ("coupled_ode", "logistic_regression", "training_fold_fire_rate"),
            ("ode_heldout", "logistic_heldout", "constant_heldout"),
        ):
            value = float(row[column])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid probability for {key}: {column}")
            scores[name].append(value)
        labels.append(label)
        temperatures.append(temperature)
        dates.add(row["date"])
    return {
        "n_trials": len(labels), "fires": sum(labels), "n_dates": len(dates),
        "tested_surface_temperature_range_c": [min(temperatures), max(temperatures)],
        "comparison_cutoff_for_probabilistic_models": 0.5,
        "note": "The screen's binary decisions are scored as 0/1 forecasts for comparison only. They are not calibrated probabilities.",
        "models": {key: metrics(values, labels) for key, values in scores.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("heldout", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.trials, args.heldout), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
