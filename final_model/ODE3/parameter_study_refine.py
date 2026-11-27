"""
Refinement of parameter_study.py around the one region where the film gate helps: a slow drop wall-heating rate k_d
(about 0.01 to 0.04 1/s), where k_ad / k_d is large enough that the film threshold depends on air temperature and speed.

Parts
-----
    H1  k_d alone on a fine grid, k_s, k_g, u0, sigma refitted, held-out Brier by series.
    H2  (k_d, k_ad multiplier) on a fine grid, refitted, held-out Brier.
    H3  The best H2 cell and the base fit side by side: Brier for each held-out series, and the film and chemistry
        thresholds at the Table 9 conditions.
    H4  Joint fits D3 to D6 and D9 restarted from the part E profile points that beat the D6 optimum (the random
        starts in part D missed a region where the gate binds), with held-out Brier.

Run from this folder with the project venv after parameter_study.py (about 10 min on 14 cores):
    ../../venv/bin/python parameter_study_refine.py
Writes parameter_study/refine.json.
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


def main() -> None:
    started = time.time()
    base_theta = json.loads((study.OUT_DIR / "results.json").read_text())["meta"]["base_theta"]
    names = study.BASE_NAMES
    out = {"base_theta": base_theta}
    results = json.loads((study.OUT_DIR / "results.json").read_text())
    profile_points = [row for row in results["E_profiles"] if row["delta_neg_log_posterior"] < -0.5]
    d8 = results["D_joint"]["D8"]["extras"]
    configs = study.joint_configs(base_theta)

    def warm_vector(cfg: dict, row: dict) -> list:
        natural = dict(row["extras"])
        natural.update({k: v for k, v in d8.items() if k not in natural})
        vector = []
        for name in cfg["free"]:
            if name in names:
                vector.append(float(np.log(row["params"][name[4:]])))
            else:
                vector.append(study.to_opt(name, natural.get(name, study.EXTRAS[name]["default"])))
        return vector

    with ProcessPoolExecutor(max_workers = os.cpu_count()) as pool:
        h4 = {}
        for key in ("D3", "D4", "D5", "D6", "D9"):
            cfg = dict(configs[key], name = configs[key]["name"] + ", restarted")
            h4[f"H4|{key}"] = (cfg, [warm_vector(cfg, row) for row in profile_points])
        batch = study.run_batch(pool, h4, cross_validate = True, n_random = 10, label = "H4 joint restarts")
        out["H4"] = {key.split("|")[1]: study.summarise(key, block) for key, block in batch.items()}
        out["H4_profile_points"] = profile_points
        (study.OUT_DIR / "refine_partial.json").write_text(json.dumps(out, indent = 1, default = float))

        h1 = {f"H1|{k!r}": study.make_config(f"k_d={k:.4g}", names, fixed = {"k_d": k}, base_theta = base_theta)
              for k in np.round(np.geomspace(0.006, 0.06, 21), 6).tolist()}
        h1["H1|base"] = study.make_config("base", names, base_theta = base_theta)
        batch = study.run_batch(pool, h1, cross_validate = True, label = "H1 fine k_d")
        out["H1"] = [study.summarise(key, block) for key, block in batch.items()]

        k_grid = np.round(np.geomspace(0.008, 0.04, 9), 6).tolist()
        m_grid = np.round(np.geomspace(0.25, 4.0, 9), 5).tolist()
        h2 = {f"H2|{k!r}|{m!r}": study.make_config(f"k_d={k:.4g},k_ad x{m:.3g}", names,
                                                   fixed = {"k_d": k, "k_ad_mult": m}, base_theta = base_theta)
              for k in k_grid for m in m_grid}
        batch = study.run_batch(pool, h2, cross_validate = True, label = "H2 fine k_d and k_ad")
        out["H2"] = [study.summarise(key, block) for key, block in batch.items()]


    for block in ("H1", "H2"):
        for row in out[block]:
            row.pop("held_out", None)
    for key, row in out["H4"].items():
        print(key, "loglik", round(row["loglik"], 3), "aic", round(row["aic"], 2), "held", round(row["brier_held"], 4),
              "missed", row["missed_fires_5pc"], {k: round(v, 4) for k, v in row["extras"].items()},
              {k: round(v, 3) for k, v in row["params"].items()}, flush = True)
    best = min(out["H2"], key = lambda r: r["brier_held"])
    base = next(r for r in out["H1"] if r["key"] == "H1|base")
    out["H3"] = {"best_key": best["key"], "best": {k: best[k] for k in ("extras", "params", "loglik", "aic", "brier_held",
                                                                          "logloss_held", "missed_fires_5pc",
                                                                          "folds_brier", "derived")},
                 "base": {k: base[k] for k in ("params", "loglik", "aic", "brier_held", "logloss_held",
                                               "missed_fires_5pc", "folds_brier", "derived")}}
    (study.OUT_DIR / "refine.json").write_text(json.dumps(out, indent = 1, default = float))
    print("best H2:", best["key"], round(best["brier_held"], 4), "base", round(base["brier_held"], 4))
    print("folds best", {k: round(v, 3) for k, v in best["folds_brier"].items()})
    print("folds base", {k: round(v, 3) for k, v in base["folds_brier"].items()})
    print(f"Done in {time.time() - started:.0f} s", flush = True)


if __name__ == "__main__":
    main()
