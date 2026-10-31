"""
Loads config.yaml, checks the keys every stage relies on and resolves relative paths
against the folder holding the config file.
"""

from pathlib import Path
import copy

import yaml


REQUIRED_KEYS = (
    "input_csv",
    "seed",
    "exclude_flagged",
    "links",
    "spline_knots_fts",
    "sign_constraints",
    "quantiles",
    "support_scales",
    "refusal_width_F",
    "sdt_F",
    "cv_folds",
    "sampler",
    "cv_sampler",
    "staircase_day",
    "staircase_fluid",
    "operating_point",
)
VALID_LINKS = ("logit", "probit")
VALID_REPORT_MODELS = ("auto", "gamm", "mixed_glm")
VALID_EFFECT_SCALES = ("logit", "threshold")
DEFAULT_EFFECT_SCALE = "logit"
THRESHOLD_EFFECT_SCALE = "threshold"
ROOT_KEY = "_root"


def load_config(path: str | Path) -> dict:
    """
    Reads the YAML config, checks required keys and records the config folder so relative paths resolve.

    INPUTS:
        * path: path to config.yaml

    OUTPUTS:
        * config dictionary with an extra "_root" entry holding the config folder
    """
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as handle:
        config = yaml.safe_load(handle)

    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise KeyError(f"Config {config_path} is missing required keys: {', '.join(missing)}")

    unknown_links = [link for link in config["links"] if link not in VALID_LINKS]
    if unknown_links:
        raise ValueError(f"Unknown links {unknown_links}. Allowed: {VALID_LINKS}")

    report_model = config.get("report_model", "auto")
    if report_model not in VALID_REPORT_MODELS:
        raise ValueError(f"report_model must be one of {VALID_REPORT_MODELS}, got {report_model}")

    effect_scale = config.get("effect_scale", DEFAULT_EFFECT_SCALE)
    if effect_scale not in VALID_EFFECT_SCALES:
        raise ValueError(f"effect_scale must be one of {VALID_EFFECT_SCALES}, got {effect_scale}")
    if effect_scale == THRESHOLD_EFFECT_SCALE and "threshold_priors" not in config:
        raise KeyError(f"Config {config_path} sets effect_scale: threshold but has no threshold_priors")

    # YAML may read fluid names such as 5606 as integers. Keys are forced to strings to match the CSV.
    config["sdt_F"] = {str(fluid): value for fluid, value in config["sdt_F"].items()}
    config[ROOT_KEY] = config_path.parent
    return config


def model_effect_scale(config: dict) -> str:
    """
    Scale of the Bayesian models' shared effects: logit (the agreed model, the default) or threshold.

    INPUTS:
        * config: loaded config dictionary

    OUTPUTS:
        * "logit" or "threshold"
    """
    return config.get("effect_scale", DEFAULT_EFFECT_SCALE)


def model_priors(config: dict) -> dict:
    """
    Prior scales for the Bayesian models: priors (logit units) or, for the threshold scale, threshold_priors
    (Ts units, 100 F).

    INPUTS:
        * config: loaded config dictionary

    OUTPUTS:
        * dictionary of prior scales
    """
    if model_effect_scale(config) == THRESHOLD_EFFECT_SCALE:
        return config["threshold_priors"]
    return config["priors"]


def resolve_path(config: dict, relative: str | Path) -> Path:
    """
    Turns a path from the config into an absolute path anchored at the config folder.

    INPUTS:
        * config: loaded config dictionary
        * relative: path as written in the config

    OUTPUTS:
        * absolute Path
    """
    candidate = Path(relative)
    if candidate.is_absolute():
        return candidate
    return (config[ROOT_KEY] / candidate).resolve()


def output_dir(config: dict, name: str) -> Path:
    """
    Returns an output folder named in config["output_dirs"], creating it when missing.

    INPUTS:
        * config: loaded config dictionary
        * name: one of per_run, per_day, model, figures

    OUTPUTS:
        * absolute Path to the folder
    """
    defaults = {"per_run": "../data/output/numerical/mhsit_gamm/per_run", "per_day": "../data/output/numerical/mhsit_gamm/per_day",
                "model": "../data/output/numerical/mhsit_gamm/model", "figures": "../data/output/visual/mhsit_gamm"}
    folders = config.get("output_dirs", defaults)
    folder = resolve_path(config, folders.get(name, defaults[name]))
    folder.mkdir(parents = True, exist_ok = True)
    return folder


def save_resolved_config(config: dict, path: str | Path) -> None:
    """
    Writes the config actually used, with absolute paths, so a run can be traced afterwards.

    INPUTS:
        * config: loaded config dictionary
        * path: destination YAML file

    OUTPUTS:
        * none, writes a file
    """
    resolved = copy.deepcopy(config)
    resolved[ROOT_KEY] = str(config[ROOT_KEY])
    resolved["input_csv_resolved"] = str(resolve_path(config, config["input_csv"]))
    with open(path, "w") as handle:
        yaml.safe_dump(resolved, handle, sort_keys = False)
