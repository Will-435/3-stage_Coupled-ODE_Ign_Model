"""Deterministic 200 °C screening baseline from the supplied project brief."""

import argparse
import json
import math

THRESHOLD_C = 200.0


def predict(surface_temperature_c: float) -> dict:
    """Flag temperatures at or above the constant threshold.

    Fluid and operating conditions do not enter this rule.
    A flag is a screening decision, not a calibrated ignition probability.
    """
    temperature = float(surface_temperature_c)
    if not math.isfinite(temperature) or temperature < -273.15:
        raise ValueError("Surface temperature must be finite and at least -273.15 °C.")
    return {
        "surface_temperature_c": temperature,
        "threshold_c": THRESHOLD_C,
        "screening_flag": int(temperature >= THRESHOLD_C),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface_temperature_c", type=float)
    args = parser.parse_args()
    try:
        print(json.dumps(predict(args.surface_temperature_c), indent=2))
    except ValueError as error:
        parser.error(str(error))
