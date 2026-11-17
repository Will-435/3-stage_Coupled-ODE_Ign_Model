"""
Exports a compact copy of a fitted model for the front end.

The full fit cache holds 12,000 posterior draws per fit and the ArviZ InferenceData, about 200 MB, and is not
in git. The front end needs only the draws behind the thresholds, a thinned subset of them, the tested runs for
the support score, and a few settings. This writes them to frontend_model.pkl in the model output folder so the
front end runs without PyMC, ArviZ or the cache.

Run from this folder after a full run of mhsit.run_all, with the environment of mhsit_gamm/requirements.txt:
    python export_model.py --config ../mhsit_gamm/config.yaml --model gamm
"""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import pickle
import sys

import numpy as np

PACKAGE_FOLDER = Path(__file__).resolve().parents[1] / "mhsit_gamm"
sys.path.insert(0, str(PACKAGE_FOLDER))

from mhsit.config import load_config, model_effect_scale, output_dir, resolve_path  # noqa: E402
from mhsit.io import load_injections  # noqa: E402
from mhsit.models import BAYESIAN_MODELS, FitResult  # noqa: E402
from mhsit.run_all import CACHE_FOLDER, FIT_CACHE, cache_key, load_truth, read_cache  # noqa: E402
from mhsit.support import run_conditions  # noqa: E402


EXPORT_NAME = "frontend_model.pkl"
DEFAULT_DRAWS = 2000
RANDOM_EFFECT_KEYS = ("u_run", "w_day")
CONFIG_KEYS = ("support_scales", "refusal_width_F", "sdt_F", "quantiles", "operating_point", "links", "spline_knots_fts")


def thin_fit(fit: FitResult, n_draws: int) -> FitResult:
    """
    Copy of a fit with evenly spaced draws, no InferenceData and no per-run or per-day effects.

    INPUTS:
        * fit: fitted Bayesian model
        * n_draws: number of draws to keep

    OUTPUTS:
        * FitResult
    """
    keep = np.unique(np.linspace(0, fit.n_draws - 1, min(n_draws, fit.n_draws)).round().astype(int))
    draws = {}
    for name, values in fit.draws.items():
        draws[name] = np.zeros((len(keep), 0)) if name in RANDOM_EFFECT_KEYS else np.asarray(values)[keep]
    return FitResult(fit.model_name, fit.link, fit.design, draws, dict(fit.diagnostics), dict(fit.sampler),
                     None, fit.seconds, None, effect_scale = fit.effect_scale)


def main() -> None:
    """
    Command line entry point.
    """
    parser = argparse.ArgumentParser(description = "Export a compact fitted model for the front end.")
    parser.add_argument("--config", default = str(PACKAGE_FOLDER / "config.yaml"), help = "config used for the fit")
    parser.add_argument("--model", default = "gamm", choices = BAYESIAN_MODELS, help = "model to export")
    parser.add_argument("--draws", type = int, default = DEFAULT_DRAWS, help = "posterior draws kept per link")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    csv_path = resolve_path(config, config["input_csv"])
    cache_path = output_dir(config, "model") / CACHE_FOLDER / FIT_CACHE
    cached = read_cache(cache_path, cache_key(config, csv_path))
    if cached is None:
        raise SystemExit(f"No valid fit cache at {cache_path}. Run python -m mhsit.run_all --config {arguments.config} first.")

    frame = load_injections(csv_path, config["exclude_flagged"])
    fits = {link: thin_fit(cached["fits"][(arguments.model, link)], arguments.draws) for link in config["links"]}
    export = {
        "fits": fits,
        "weights": cached["weights"][arguments.model],
        "runs": run_conditions(frame).to_dict(orient = "records"),
        "config": {key: config.get(key) for key in CONFIG_KEYS},
        "meta": {"model": arguments.model, "effect_scale": model_effect_scale(config), "links": list(fits),
                 "input_csv": csv_path.name, "synthetic": load_truth(config, csv_path) is not None,
                 "n_injections": len(frame), "n_runs": int(frame["run_id"].nunique()),
                 "draws_per_link": {link: fit.n_draws for link, fit in fits.items()},
                 "max_rhat": {link: fit.diagnostics.get("max_rhat") for link, fit in fits.items()},
                 "exported": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")},
    }
    target = output_dir(config, "model") / EXPORT_NAME
    with open(target, "wb") as handle:
        pickle.dump(export, handle)
    print(f"Wrote {target} ({target.stat().st_size / 1e6:.1f} MB): {arguments.model}, links {list(fits)}, "
          f"{arguments.draws} draws each, data {csv_path.name}")


if __name__ == "__main__":
    main()
