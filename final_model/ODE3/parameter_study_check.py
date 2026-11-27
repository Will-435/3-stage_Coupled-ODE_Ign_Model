"""
Fair held-out check of the gate-binding joint fits (H6).

parameter_study_refine.py (H4) found a better optimum for the joint fits by restarting from profile points, and its
held-out folds were warm-started from the full-data optimum. That start was chosen using every series, including the
one held out. Here every fit (all rows and each fold) starts only from a fixed grid that does not look at the data:

    k_d in {0.05, 0.3} 1/s,  k_d t_res0 in {0.1, 0.15, 0.25},  k_ad multiplier in {0.3, 3},  a = 0,  D_d = 3 mm
    log t_g form: t_g0 = 0.5 s, b = 0.5.   hypot form: L_g in {0.57, 2} m
    plus the defaults, ODE3's four base starts and 4 random draws

Run from this folder with the project venv (about 10 min on 14 cores):
    ../../venv/bin/python parameter_study_check.py
Writes parameter_study/check.json.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parameter_study as study  # noqa: E402


def grid_starts(cfg: dict) -> list:
    """
    Data-free start vectors over the region where the film gate binds.
    """
    reference = study.default_vector(cfg)
    starts = []
    lengths = [study.EXTRAS["L_g"]["default"], 2.0] if "L_g" in cfg["free"] else [None]
    for k_d, product, k_ad, length in itertools.product([0.05, 0.3], [0.1, 0.15, 0.25], [0.3, 3.0], lengths):
        natural = {"k_d": k_d, "t_res0": product / k_d, "k_ad_mult": k_ad, "a_res": 0.0, "D_drop": 3e-3,
                   "t_g0": 0.5, "b_g": 0.5, "L_g": length}
        vector = reference.copy()
        for i, name in enumerate(cfg["free"]):
            if name in natural and natural[name] is not None:
                vector[i] = study.to_opt(name, natural[name])
        starts.append(vector.tolist())
    return starts


def main() -> None:
    started = time.time()
    results = json.loads((study.OUT_DIR / "results.json").read_text())
    base_theta = results["meta"]["base_theta"]
    configs = study.joint_configs(base_theta)
    data, groups, _ = study.dataset("jp4")
    jobs = []
    for i, key in enumerate(("D4", "D5", "D6", "D9")):
        cfg = configs[key]
        warm = grid_starts(cfg)
        for j, hold in enumerate([None] + list(np.unique(groups))):
            jobs.append({"key": key, "cfg": cfg, "hold": hold, "n_random": 4, "seed": 9000 + 50 * i + j, "warm": warm})
    blocks = {key: {"cfg": configs[key], "full": None, "folds": {}} for key in ("D4", "D5", "D6", "D9")}
    with ProcessPoolExecutor(max_workers = os.cpu_count()) as pool:
        for out in pool.map(study.probit_job, jobs, chunksize = 1):
            if out["hold"] is None:
                blocks[out["key"]]["full"] = out
            else:
                blocks[out["key"]]["folds"][out["hold"]] = out
    summary = {key: study.summarise(f"H6|{key}", block) for key, block in blocks.items()}
    (study.OUT_DIR / "check.json").write_text(json.dumps(summary, indent = 1, default = float))
    for key, row in summary.items():
        print(key, "post", round(row["neg_log_posterior"], 3), "loglik", round(row["loglik"], 3), "aic", round(row["aic"], 2),
              "held", round(row["brier_held"], 4), "logloss", round(row["logloss_held"], 3), "missed",
              row["missed_fires_5pc"], "table9", round(row["derived"]["table9_rmse_C"], 1),
              {k: round(v, 3) for k, v in row["folds_brier"].items()}, flush = True)
    print(f"Done in {time.time() - started:.0f} s", flush = True)


if __name__ == "__main__":
    main()
