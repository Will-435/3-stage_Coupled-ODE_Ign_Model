"""
Export ODE3's fitted parameters and constants for the Monte Carlo rig, plus reference thresholds for the parity test.

The rig runs in the browser (JavaScript), but its ignition model is ODE3 (../../final_model/ODE3/ode3_model.py).
This script:
    * reads ODE3's cached JP-4 fit (refitting if stale) and fits JP-8 streams at location 5, both with ODE3's default
      log1p gas time,
    * writes js/params.js with those parameters, the report's kinetics and fuel properties, ODE3's constants and the
      Gauss-Legendre nodes, so the JavaScript port uses exactly the same numbers,
    * writes test/reference_cases.json with ODE3 thresholds for drops and sprays, which test/parity.js compares with
      the JavaScript port.

Run from this folder with the project venv (about 2 minutes the first time, while ODE3 refits):
    ../../venv/bin/python export_params.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ODE3_DIR = HERE.parent.parent / "final_model" / "ODE3"
sys.path.insert(0, str(ODE3_DIR))
import ode3_model as ode3  # noqa: E402
import parameter_study as study  # noqa: E402

# Droplet size distributions (see README.md for the sources)
SMD_UM = {"JP-4": 48.0, "JP-8": 54.0}               # Johnson et al. (1988) Table 11, Wagner 621 nozzle, 117 psig
ROSIN_RAMMLER = {"a": 0.4, "b": 2.0}                # DNV (2023) Sec. 2.4.3, Phase III JIP, mechanical break-up
LOGNORMAL_G = 1.85                                  # DNV (2023) Sec. 2.4.2, CCPS RELEASE book: G = 1.8 to 1.9


def fit_summary(params: dict, source: str, extra: dict) -> dict:
    """
    The parameters the rig needs from one ODE3 fit.
    """
    out = {key: float(params[key]) for key in ("k_s", "k_g", "t_g0", "b_g", "sigma")}
    out.update({"source": source}, **extra)
    return out


def main() -> None:
    frame4 = pd.read_csv(ode3.TRIALS_DEFAULT)
    jp4 = ode3.load_or_fit(frame4, ode3.TRIALS_DEFAULT, "JP-4", ode3.RESULTS_DIR / "ode3_fit_jp4.json")
    data8, _ = study.load_jp8()
    kin8 = ode3.kinetics("JP-8")
    jp8_params = ode3.unpack(ode3.fit(data8, kin8).x)
    fits = {
        "JP-4": fit_summary(jp4["params"], "ODE3 default fit, JP-4 streams, location 5 (78 trials)",
                            {"held_out_brier": jp4["brier"], "trials": len(frame4)}),
        "JP-8": fit_summary(jp8_params, "ODE3 default form fitted to JP-8 streams, location 5 (89 trials)",
                            {"held_out_brier": 0.212, "trials": int(len(data8["y"]))}),
    }
    params_js = {
        "fits": fits,
        "kinetics": ode3.KINETICS,
        "fuel": ode3.FUEL_PROPERTIES,
        "constants": {"ZERO_C_IN_K": ode3.ZERO_C_IN_K, "R_KCAL": ode3.R_KCAL, "R_AIR": ode3.R_AIR, "P0_KPA": ode3.P0_KPA,
                      "AIR_PRANDTL": ode3.AIR_PRANDTL, "U_REF": ode3.DEFAULT_SCENARIO["t_res_U_ref"],
                      "FILM_COEFFICIENT": ode3.DEFAULT_SCENARIO["film_coefficient"],
                      "DROP_PATH_M": ode3.DEFAULT_SCENARIO["drop_path_m"], "T_SEARCH_HIGH_K": ode3.T_SEARCH_HIGH_K,
                      "BISECTION_STEPS": ode3.BISECTION_STEPS},
        "gauss_legendre": {"nodes": ode3.NODES.tolist(), "weights": ode3.WEIGHTS.tolist()},
        "droplets": {"smd_um": SMD_UM, "rosin_rammler": ROSIN_RAMMLER, "lognormal_G": LOGNORMAL_G},
    }
    js = ("// Written by export_params.py from ODE3 (../ODE3/ode3_model.py). Do not edit by hand.\n"
          "(function (root) {\n  const PARAMS = " + json.dumps(params_js, indent = 2) + ";\n"
          "  root.MCI_PARAMS = PARAMS;\n"
          "  if (typeof module !== 'undefined' && module.exports) { module.exports = PARAMS; }\n"
          "})(typeof window !== 'undefined' ? window : globalThis);\n")
    (HERE / "js").mkdir(exist_ok = True)
    (HERE / "js" / "params.js").write_text(js)

    # Reference thresholds from ODE3 for the parity test
    rng = np.random.default_rng(3)
    cases = []
    for fuel in ("JP-4", "JP-8"):
        kin = ode3.kinetics(fuel)
        params = jp4["params"] if fuel == "JP-4" else jp8_params
        params = {k: (None if v is None else float(v)) for k, v in params.items()}
        for _ in range(12):
            T_a = float(rng.uniform(15.0, 150.0) + ode3.ZERO_C_IN_K)
            U = float(rng.choice([0.0, 0.3, 0.61, 1.5, 3.35]))
            p = float(rng.uniform(70.0, 101.3))
            T_c_C = float(rng.uniform(10.0, 60.0))
            T_s = float(rng.uniform(550.0, 800.0) + ode3.ZERO_C_IN_K)
            for mode, D in (("drop", float(rng.choice([0.3e-3, 1e-3, 3e-3]))), ("spray", float(rng.choice([20e-6, 48e-6, 150e-6])))):
                scenario = {"mode": mode, "fuel_temperature_C": T_c_C, "flight_time_s": 0.0}
                scenario["drop_diameter_m" if mode == "drop" else "spray_diameter_m"] = D
                stage = ode3.stages(T_s, T_a, U, p, params, kin, scenario)
                cases.append({"fuel": fuel, "mode": mode, "T_a": T_a, "U": U, "p": p, "T_c": T_c_C + ode3.ZERO_C_IN_K,
                              "D": D, "T_s": T_s, "MHSIT": float(stage["MHSIT"][0]), "T_film": float(stage["T_film"][0]),
                              "T_chem": float(stage["T_chem"][0]), "t_g": float(stage["t_g"][0]),
                              "t_evap": float(ode3.evaporation_time(np.array([T_s]), np.array([T_a]), np.array([p]), kin,
                                                                    ode3.scenario_with_defaults({**scenario, "spray_diameter_m": D}))[0])})
    (HERE / "test").mkdir(exist_ok = True)
    (HERE / "test" / "reference_cases.json").write_text(json.dumps(cases, indent = 1))
    print("JP-4", {k: round(v, 4) if isinstance(v, float) else v for k, v in fits["JP-4"].items()})
    print("JP-8", {k: round(v, 4) if isinstance(v, float) else v for k, v in fits["JP-8"].items()})
    print(f"wrote js/params.js and {len(cases)} reference cases")


if __name__ == "__main__":
    main()
