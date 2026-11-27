"""
The film floor (part I): the one drop-stage quantity the data can identify, scanned on a fixed grid.

At the best D9 fit the film gate makes MHSIT = max(T_film, T_chem) with T_film almost constant in air speed and air
temperature (k_ad much smaller than k_d). Then

    T_film = T_L + (T_L - T_c) / (exp(k_d t_res) - 1)        so only the product k_d t_res matters.

Here k_d = 1 1/s, k_ad is switched off (multiplier 0.01, its lower bound), a = 0, and t_res0 is set from a grid of
floor temperatures. At each grid value the remaining parameters are refitted. The floor for each held-out fold is
chosen by that fold's training fit only, so the held-out score does not see the held-out series. The grid does not
depend on the data.

    forms:  "log" (D8 gas time, t_g = t_g0 / (1 + b ln(1 + U / U_ref)))   and   "hypot" (D0 gas time)
    fuels:  JP-4 streams at location 5 (78 trials), JP-8 streams at location 5 (89 trials)

Run from this folder with the project venv (about 40 min on 14 cores; --lean, log1p form only and fewer starts,
about 10 min):
    ../../venv/bin/python parameter_study_floor.py [--lean]
Writes parameter_study/floor.json and prints progress.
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

FLOOR_GRID_C = {"jp4": list(range(600, 761, 10)), "jp8": list(range(560, 721, 10))}
K_D = 1.0
NO_FLOOR = None


def t_res_for_floor(floor_C, fuel: str) -> float:
    """
    t_res0 that puts the film threshold at floor_C, with k_d = 1 1/s and no air cooling of the drop.
    """
    liquid = ode3.FUEL_PROPERTIES[fuel]
    T_L = liquid["T_b_C"]
    T_c = ode3.DEFAULT_SCENARIO["fuel_temperature_C"]
    return float(np.log1p((T_L - T_c) / (floor_C - T_L)) / K_D)


def config(form: str, data_name: str, floor_C, base_theta) -> dict:
    """
    Fit configuration for one form, fuel and floor value (None: no floor, t_res0 = 100 s).
    """
    fuel = "JP-4" if data_name == "jp4" else "JP-8"
    t_res0 = 100.0 if floor_C is NO_FLOOR else t_res_for_floor(floor_C, fuel)
    fixed = {"k_d": K_D, "k_ad_mult": 0.01, "a_res": 0.0, "t_res0": t_res0}
    if form == "log":
        free = ["log_k_s", "log_k_g", "log_sigma", "t_g0", "b_g"]
        scenario = {"t_g_form": "log"}
    else:
        free = list(study.BASE_NAMES)
        scenario = {}
    return study.make_config(f"{data_name} {form} floor {floor_C}", free, fixed = fixed, scenario = scenario,
                             data_name = data_name, base_theta = base_theta)


def data_free_starts(cfg: dict) -> list:
    """
    A few start vectors for the gas-time constants that do not depend on the data.
    """
    if "t_g0" not in cfg["free"]:
        return None
    reference = study.default_vector(cfg)
    starts = []
    for t_g0, b in ((0.3, 1.0), (0.6, 0.4), (1.0, 0.2), (2.0, 0.05)):
        vector = reference.copy()
        vector[cfg["free"].index("t_g0")] = study.to_opt("t_g0", t_g0)
        vector[cfg["free"].index("b_g")] = study.to_opt("b_g", b)
        starts.append(vector.tolist())
    return starts


def scores(p, y) -> dict:
    p = np.asarray(p)
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    return {"brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
            "missed_fires_5pc": int(np.sum((y == 1) & (p < 0.05)))}


def main() -> None:
    lean = "--lean" in sys.argv
    if lean:
        os.environ["ODE3_STUDY_QUICK"] = "1"     # workers skip ODE3's four base starts
    forms = ("log",) if lean else ("log", "hypot")
    started = time.time()
    results = json.loads((study.OUT_DIR / "results.json").read_text())
    base_thetas = {"jp4": results["meta"]["base_theta"]}
    data8, _, kin8 = study.dataset("jp8")
    base_thetas["jp8"] = ode3.fit(data8, kin8, {"t_g_form": "hypot"}).x.tolist()
    jobs = []
    for data_name in ("jp4", "jp8"):
        groups = study.dataset(data_name)[1]
        for form in forms:
            for floor in [NO_FLOOR] + FLOOR_GRID_C[data_name]:
                cfg = config(form, data_name, floor, base_thetas[data_name])
                warm = data_free_starts(cfg)
                for hold in [None] + list(np.unique(groups)):
                    jobs.append({"key": (data_name, form, floor), "cfg": cfg, "hold": hold, "n_random": 0 if lean else 2,
                                 "seed": 11000 + len(jobs), "warm": warm})
    fits = {}
    with ProcessPoolExecutor(max_workers = os.cpu_count()) as pool:
        for done, (job, out) in enumerate(zip(jobs, pool.map(study.probit_job, jobs, chunksize = 1)), start = 1):
            fits[(job["key"], out["hold"])] = (job["cfg"], out)
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done} of {len(jobs)} fits, {time.time() - started:.0f} s", flush = True)
    summary = {}
    for data_name in ("jp4", "jp8"):
        data, groups, kin = study.dataset(data_name)
        y = data["y"]
        for form in forms:
            floors = [NO_FLOOR] + FLOOR_GRID_C[data_name]
            profile = []
            for floor in floors:
                cfg, out = fits[((data_name, form, floor), None)]
                fixed_held = np.empty(len(y))
                for group in np.unique(groups):
                    fixed_held[groups == group] = fits[((data_name, form, floor), group)][1]["p_test"]
                profile.append({"floor_C": floor, "neg_log_posterior": out["fun"], "loglik": out["loglik"],
                                "held_out_fixed_floor": scores(fixed_held, y)})
            best = min(profile, key = lambda r: r["neg_log_posterior"])
            none = profile[0]
            inside = [r["floor_C"] for r in profile[1:] if r["neg_log_posterior"] - best["neg_log_posterior"] < 1.92]
            # held out with the floor chosen by each training fold
            held = np.empty(len(y))
            chosen = {}
            for group in np.unique(groups):
                options = [(fits[((data_name, form, floor), group)][1]["fun"], floor) for floor in floors]
                _, pick = min(options, key = lambda o: o[0])
                chosen[group] = pick
                held[groups == group] = fits[((data_name, form, pick), group)][1]["p_test"]
            held_none = np.empty(len(y))
            for group in np.unique(groups):
                held_none[groups == group] = fits[((data_name, form, NO_FLOOR), group)][1]["p_test"]
            cfg, out = fits[((data_name, form, best["floor_C"]), None)]
            params, scenario, extras = study.decode(out["x"], cfg)
            k = len(cfg["free"]) + (0 if best["floor_C"] is NO_FLOOR else 1)
            summary[f"{data_name}|{form}"] = {
                "best_floor_C": best["floor_C"], "floor_95pc_grid_values_C": inside,
                "loglik_best": best["loglik"], "loglik_no_floor": none["loglik"],
                "aic_best": 2 * k - 2 * best["loglik"], "aic_no_floor": 2 * (k - 1) - 2 * none["loglik"],
                "held_out_floor_chosen_per_fold": scores(held, y), "floors_chosen_per_fold": chosen,
                "held_out_no_floor": scores(held_none, y),
                "folds_brier": {g: float(np.mean((held[groups == g] - y[groups == g]) ** 2)) for g in np.unique(groups)},
                "params": {key: params[key] for key in ("k_s", "k_g", "u0", "sigma")}, "extras": extras,
                "derived": study.derived(params, scenario, kin), "profile": profile, "x": out["x"]}
    (study.OUT_DIR / "floor.json").write_text(json.dumps(summary, indent = 1, default = float))
    for key, row in summary.items():
        print(key, "floor", row["best_floor_C"], "95% grid", row["floor_95pc_grid_values_C"][:1],
              row["floor_95pc_grid_values_C"][-1:], "loglik", round(row["loglik_best"], 2), "vs none",
              round(row["loglik_no_floor"], 2), "AIC", round(row["aic_best"], 1), "vs", round(row["aic_no_floor"], 1),
              "held chosen", {k: round(v, 4) for k, v in row["held_out_floor_chosen_per_fold"].items()},
              "held none", {k: round(v, 4) for k, v in row["held_out_no_floor"].items()},
              "chosen", row["floors_chosen_per_fold"], flush = True)
    print(f"Done in {time.time() - started:.0f} s", flush = True)


if __name__ == "__main__":
    main()
