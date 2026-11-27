"""
Profile likelihoods (part E again) around the best optimum found for a joint configuration (default D9), taking the
lowest of part D, the restarts (H4, parameter_study_refine.py) and the data-free grid starts (H6,
parameter_study_check.py).

Part E of parameter_study.py profiled around the D6 fit from part D, but some profile points beat that fit, so part D
had stopped in a worse local optimum. This repeats the profiles from the best optimum, on a finer grid, for every free
parameter including k_s, k_g, u0 and sigma.

Run from this folder with the project venv after the refine and check scripts (about 8 min on 14 cores):
    ../../venv/bin/python parameter_study_profiles.py [D9]
Writes parameter_study/profiles_<key>.json.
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
import parameter_study as study  # noqa: E402


def main() -> None:
    started = time.time()
    results = json.loads((study.OUT_DIR / "results.json").read_text())
    key = sys.argv[1] if len(sys.argv) > 1 else "D9"
    base_theta = results["meta"]["base_theta"]
    config = study.joint_configs(base_theta)[key]
    candidates = {"D": results["D_joint"][key]}
    for source, name, block in (("H4", "refine.json", "H4"), ("H6", "check.json", None)):
        path = study.OUT_DIR / name
        if path.exists():
            loaded = json.loads(path.read_text())
            loaded = loaded[block] if block else loaded
            if key in loaded:
                candidates[source] = loaded[key]
    source = min(candidates, key = lambda s: candidates[s]["neg_log_posterior"])
    optimum = candidates[source]
    box = study.bounds(config)
    items = {}
    for i, name in enumerate(config["free"]):
        low, high = box[i]
        grid = np.linspace(low, high, 13).tolist() + [optimum["x"][i]]
        free = [n for n in config["free"] if n != name]
        warm = [v for n, v in zip(config["free"], optimum["x"]) if n != name]
        for x in grid:
            value = study.from_opt(name, x) if name in study.EXTRAS else float(x)
            fixed = {name: value} if name in study.EXTRAS else {}
            cfg = study.make_config(f"{key} with {name} fixed", free, fixed = fixed, scenario = config["scenario"],
                                    base_theta = [optimum["x"][config["free"].index(n)] if n in config["free"] and n != name
                                                  else (x if n == name else base_theta[k])
                                                  for k, n in enumerate(study.BASE_NAMES)])
            items[f"P|{name}|{value!r}"] = (cfg, warm)
    with ProcessPoolExecutor(max_workers = os.cpu_count()) as pool:
        batch = study.run_batch(pool, items, cross_validate = False, n_random = 4, label = f"profiles from best {key}")
    rows = []
    for item_key, block in batch.items():
        _, name, value = item_key.split("|")
        params, scenario, extras = study.decode(block["full"]["x"], block["cfg"])
        rows.append({"parameter": name, "value": float(value),
                     "delta_neg_log_posterior": block["full"]["fun"] - optimum["neg_log_posterior"],
                     "extras": extras, "params": {k: params[k] for k in ("k_s", "k_g", "u0", "sigma")}})
    best = min(rows, key = lambda r: r["delta_neg_log_posterior"])
    out = {"config": key, "optimum_source": source, "optimum_neg_log_posterior": optimum["neg_log_posterior"],
           "free": config["free"], "optimum_x": optimum["x"],
           "optimum_extras": optimum["extras"], "optimum_params": optimum["params"], "rows": rows,
           "lowest_profile_point": best}
    (study.OUT_DIR / f"profiles_{key}.json").write_text(json.dumps(out, indent = 1, default = float))
    print("optimum from", out["optimum_source"], "lowest profile point", best["parameter"], best["value"],
          round(best["delta_neg_log_posterior"], 3))
    print(f"Done in {time.time() - started:.0f} s", flush = True)


if __name__ == "__main__":
    main()
