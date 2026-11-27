"""
Transfer of the best JP-4 fits to JP-8 streams at location 5 (part G again, after the restarts).

    G4  JP-8, D9 form, k_s, k_g, sigma refitted, every t_g and gate constant frozen at the best JP-4 D9 optimum
    G5  JP-8, D8 form (log t_g), refitted in full
    G6  JP-8, D9 form, refitted in full from the data-free grid starts of parameter_study_check.py

JP-8 boils at 192 deg C against 99 deg C for JP-4. If the film gate is physical, the same drop constants should give
JP-8 a higher floor at low air speed. G4 tests that directly.

Run from this folder with the project venv after parameter_study_check.py (about 5 min on 14 cores):
    ../../venv/bin/python parameter_study_jp8.py
Writes parameter_study/jp8_transfer.json.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ode3_model as ode3  # noqa: E402
import parameter_study as study  # noqa: E402
import parameter_study_check as check  # noqa: E402


def main() -> None:
    started = time.time()
    results = json.loads((study.OUT_DIR / "results.json").read_text())
    candidates = [results["D_joint"]["D9"], json.loads((study.OUT_DIR / "refine.json").read_text())["H4"]["D9"],
                  json.loads((study.OUT_DIR / "check.json").read_text())["D9"]]
    d9 = min(candidates, key = lambda row: row["neg_log_posterior"])
    data8, groups8, kin8 = study.dataset("jp8")
    base8 = ode3.fit(data8, kin8, {"t_g_form": "hypot"}).x.tolist()
    jp4_configs = study.joint_configs(results["meta"]["base_theta"])
    configs8 = study.joint_configs(base8)
    frozen = {k: v for k, v in d9["extras"].items()}
    items = {
        "G4": (study.make_config("JP-8, D9 constants frozen at the JP-4 optimum", ["log_k_s", "log_k_g", "log_sigma"],
                                 fixed = frozen, scenario = {"t_g_form": "log"}, data_name = "jp8", base_theta = base8),
               None),
        "G5": (dict(configs8["D8"], dataset = "jp8", name = "JP-8, D8 form refitted"), None),
        "G6": (dict(configs8["D9"], dataset = "jp8", name = "JP-8, D9 form refitted from grid starts"),
               check.grid_starts(jp4_configs["D9"]) + [d9["x"]]),
    }
    jobs = []
    for i, (key, (cfg, warm)) in enumerate(items.items()):
        for j, hold in enumerate([None] + list(np.unique(groups8))):
            jobs.append({"key": key, "cfg": cfg, "hold": hold, "n_random": 4, "seed": 7000 + 50 * i + j, "warm": warm})
    blocks = {key: {"cfg": cfg, "full": None, "folds": {}} for key, (cfg, _) in items.items()}
    with ProcessPoolExecutor(max_workers = os.cpu_count()) as pool:
        for out in pool.map(study.probit_job, jobs, chunksize = 1):
            if out["hold"] is None:
                blocks[out["key"]]["full"] = out
            else:
                blocks[out["key"]]["folds"][out["hold"]] = out
    summary = {key: study.summarise(key, block) for key, block in blocks.items()}
    for row in summary.values():
        row.pop("held_out", None)
    (study.OUT_DIR / "jp8_transfer.json").write_text(json.dumps(summary, indent = 1, default = float))
    for key, row in summary.items():
        d = row["derived"]
        print(key, row["name"], "loglik", round(row["loglik"], 2), "aic", round(row["aic"], 1), "held",
              round(row["brier_held"], 4), "missed", row["missed_fires_5pc"], "table9", round(d["table9_rmse_C"], 1),
              "MHSIT50", [round(x) for x in d["MHSIT50_C"]], "T_film", [round(x) for x in d["T_film_C"]], flush = True)
    print(f"Done in {time.time() - started:.0f} s", flush = True)


if __name__ == "__main__":
    main()
