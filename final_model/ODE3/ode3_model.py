"""
ODE3: the fuel drop on its vapour film, then the vapour-air gas next to the hot duct and Zu's induction clock.

The walkthrough, every equation, the assumptions with their defences and the references are in
mdFiles/HotSurfaceIgnitionModel.md (Sections 3 and 4). Section numbers below refer to that file.

Stream or single drop (Sections 4.2 to 4.6)
-------------------------------------------
    Stage 0, flight (C = 0):   dT_d/dt = k_ad(U) (T_a - T_d),                         T_d(0) = min(T_f, T_b)
    Stage 1, on duct (C = 1):  dT_d/dt = k_d (T_s - T_d) + k_ad(U) (T_a - T_d),       until T_d reaches T_L
    Gate:                      the film must form before the fuel leaves the duct:  t_L - t_c < t_res(U)
    Fuel residence:            t_res(U) = t_res0 / (1 + a ln(1 + U / U_ref))   (log1p form, as in the GAMM brief)
    Stage 2, gas:              dT/dt = k_s (T_s - T) + k_g (T_L - T) + k_a (T_a - T),  T = T_L when the film forms
                               heated by the surface, cooled by the droplet (held at its film temperature T_L) and by
                               the ventilation air mixing into the hot layer (default since 27 Nov 2026). With
                               gas_cooling = "air" the old form dT/dt = k_s (T_s - T) + k_g (T_a - T) is used.
    Clock:                     dI/dt = (p / p0)^n exp(-E / (R T)) / f,                 I = 0 when the film forms
    Failure:                   gate open and I reaches 1 within the gas time t_g(U)
    Gas time (default):        t_g(U) = t_g0 / (1 + b ln(1 + U / U_ref))      log1p form, default since 26 Nov 2026
    Gas time ("hypot"):        t_g(U) = L_g / sqrt(U^2 + u0^2)                 ODE2's form, kept as an option

Spray (Section 4.7)
-------------------
    The droplets evaporate in the hot layer next to the duct in t_evap (d^2-law). The gas starts at T_a when the air
    enters the layer, and the clock runs from t_evap to t_g. This generalises the report's Table 11 criterion
    (t_evap + t_chem) / t_transit <= 1. Once the droplets have evaporated there is no liquid left, so the gas is
    heated by the surface and cooled only by the air: dT/dt = k_s (T_s - T) + k_a (T_a - T).

Threshold and probability
-------------------------
    MHSIT = max(T_film, T_chem)        T_film from the gate in closed form, T_chem by bisection on I = 1
    P(fire) = Phi((T_s - MHSIT) / sigma)
    Under the any-ignition rule report a low-probability point, for example MHSIT - 1.645 sigma (5%).

What is fitted
--------------
Default (log1p gas time, droplet and air cooling): log k_s, log k_g, log t_g0, log sigma, b and log k_a. With
gas_cooling = "air": the first five only. With t_g_form = "hypot" (air cooling only): log k_s, log k_g, log u0 and
log sigma. Maximum a posteriori on fire/no-fire outcomes. The default uses Samuel's recommended priors (27 Nov 2026,
see PRIOR_SD_THREE): log k_s, log k_g, log k_a ~ N(0, 2^2), ln t_g0 ~ N(ln 1 s, 1.5^2), log sigma ~ N(ln 30 K, 1^2)
and b ~ half-normal(2). The other forms keep ODE2's weak priors on k_s, k_g (and u0).
Why three terms: with the droplet alone as the sink (held at its boiling point), the air temperature drops out of the
gas stage and the JP-8 held-out Brier rises from 0.212 to 0.226. A 3 mm droplet takes about 5 s to change temperature,
against about 2 s of gas time, so the air cannot reach the gas through the droplet either. The ventilation air mixing
into the hot layer keeps the air-temperature effect (about 30 K lower MHSIT per 100 K hotter air on JP-8).
The log1p form was made the default after the parameter study (PARAMETER_STUDY.md): held-out Brier 0.217 -> 0.185 on
JP-4 location 5, and it carries over to JP-8.
Air velocity acts only through the gas residence time t_g and on the drop (k_ad and t_res). The gas heating terms have
no velocity, because the Strasser refit put that exponent at 0.02 (Section 6.3). The drop constants (k_d, k_ad, t_res)
and the heated path length L_g are scenario values here. parameter_study.py tunes them one at a time and all together.
Naming: t_res(U) is the fuel's time on the duct (renamed from t_drop on 25 Nov 2026). The gas's time next to the wall,
which ODE2 called t_res, is t_g here.

Compatibility with ODE2
-----------------------
kinetics, threshold, probability, residence_time, load_or_fit and fit_and_validate keep ODE2's signatures and return
the same keys. params also carries ODE2's names as aliases (k1 = k_s, k2_ref = k_g, m_velocity = 0), so the dashboard
can switch engines by changing its import. The leak description (stream, drop or spray, fuel temperature, flight time)
is an optional scenario argument whose defaults match the report's tests.

Fitted weights
--------------
fit_results/ode3_fit_jp8.json holds the fitted parameters: JP-8 streams at location 5 from the Appendix A workbook,
77 trials (15 uninformative test rows left out), written by ../integrated-dashboard/export_dashboard_data.py.
load_saved_fit() returns them as a params dict ready for threshold() and probability().

Run:  python ode3_model.py              prints the saved fit
      python ode3_model.py --fit-jp4    fits JP-4 stream location 5 (selected_trials.csv) with each series held out
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from bayes_uncertainty_ode3 import (
    B_PRIOR_SCALE, RATE_PRIOR_WIDTH, SIGMA_PRIOR_MEDIAN_K, SIGMA_PRIOR_WIDTH,
    T_G0_PRIOR_MEDIAN_S, T_G0_PRIOR_WIDTH, implementation_fingerprint, recommended_priors,
)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent             # repository root (this file is in final_model/ODE3)
TRIALS_DEFAULT = PROJECT / "old models" / "3 variables AIR V p T" / "selected_trials.csv"
RESULTS_DIR = HERE / "fit_results"
SAVED_FIT = RESULTS_DIR / "ode3_fit_jp8.json"     # the fitted weights, written by the dashboard export
CACHE_VERSION = 3

ZERO_C_IN_K = 273.15
R_KCAL = 1.9872e-3                       # kcal/(mol K)
R_AIR = 287.05                           # J/(kg K)
P0_KPA = 101.325
L_G_M = 22.5 * 0.0254                    # report Appendix D, projected heated length (Section 4.5)
D_REF_M = 2 * 0.0254                     # reference diameter for the optional diameter term (Section 4.4)
KINETICS = {                             # report Table C-1, from Spadaccini and TeVelde (1980), NASA CR-159886
    "JP-4": {"f_ms_atm2": 1.17e-9, "E_kcal_mol": 43.1, "n_pressure": 2.0},
    "JP-8": {"f_ms_atm2": 1.68e-8, "E_kcal_mol": 37.8, "n_pressure": 2.0},
}
FUEL_PROPERTIES = {                      # report Table 11: boiling point, density, specific heat, latent heat, spray size
    "JP-4": {"T_b_C": 99.0, "rho_l": 760.0, "c_l": 2060.0, "h_fg": 211e3, "spray_diameter_m": 48e-6},
    "JP-8": {"T_b_C": 192.0, "rho_l": 810.0, "c_l": 1950.0, "h_fg": 229e3, "spray_diameter_m": 54e-6},
}
# Table 9 (PDF page 89): MHSIT in deg F at 0, 1, 2, 4, 6, 8, 11 ft/s, stream, location 5, no baffle, 14.4 psia, 120 deg F.
TABLE9_F = {"JP-4": [1250, 1200, 1200, 1250, 1260, 1310, 1320], "JP-8": [1160, 1150, 1150, 1200, 1250, 1260, 1220]}
TABLE9_FT_S = [0, 1, 2, 4, 6, 8, 11]

DEFAULT_SCENARIO = {
    "mode": "stream",              # "stream" (continuous leak), "drop" (single drop pushed off by drag) or "spray"
    "fuel_temperature_C": 20.0,    # T_f, about 20 deg C in all the test data (Section 7, H4)
    "flight_time_s": 0.0,          # t_c, about 0 for the report's drip tubes
    "film_onset_C": None,          # T_L, None means the boiling point T_b (must not exceed T_b)
    "drop_diameter_m": 3e-3,       # drop or rivulet size for streams and drops (assumed, Section 4.2)
    "film_coefficient": 440.0,     # h_d (W m^-2 K^-1), from Tong et al. (2024) lifetimes (Section 6.5)
    "k_d": None,                   # override for the drop's wall-heating rate (1/s), None means 3 h_d / (2 rho_l c_l D_d)
    "k_ad_multiplier": 1.0,        # scales the Ranz-Marshall air-cooling rate of the drop
    "t_res0_s": None,              # t_res at U = 0 (s). None: 10 s for a stream (2 ml/s for 10 s, PDF page 38), or
                                   # matched to the drag estimate at U_ref for a single drop (drag_residence_estimate)
    "t_res_log_coef": None,        # a in t_res(U) = t_res0 / (1 + a ln(1 + U / U_ref)). None: 0 for a stream (the
                                   # injection does not depend on U), 1 for a single drop
    "t_res_U_ref": 0.3048,         # U_ref (m/s) in the log1p form: 1 ft/s, as log1p(V in ft/s) in the GAMM brief
    "drop_path_m": 0.03,           # L_d, distance a single drop travels before leaving the heated surface (drag estimate)
    "spray_diameter_m": None,      # None means the report's Sauter diameter for the fuel
    "gas_path_m": L_G_M,           # L_g, heated path length for the gas residence time
    "t_g_form": "log",             # "log": t_g = t_g0 / (1 + b ln(1 + U / U_ref)).  "hypot": t_g = L_g / sqrt(U^2 + u0^2)
    "t_g0_s": None,                # t_g0 (s) for the log form. None: use the fitted value in params
    "t_g_log_coef": None,          # b for the log form. None: use the fitted value in params
    "duct_diameter_m": None,       # D for the optional diameter term, None switches it off
    "diameter_exponent": 2.1,      # q from the Strasser refit (Section 6.3)
    "gas_start": "film",           # "film" starts the gas at T_L, "air" at T_a (ODE2's choice)
    "gas_cooling": "droplet_and_air",  # "droplet_and_air": the droplet (at T_L) and the air both cool the gas, with
                                   # k_g and k_a. "air": the old form, the air alone cools the gas with k_g
}

NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)
LOG_WEIGHTS = np.log(WEIGHTS)
BISECTION_STEPS = 50
T_SEARCH_HIGH_K = 2500.0
U0_MAX_M_S = 2.0                         # same cap as ODE2, the most a natural-convection floor could plausibly be

NAMES = ["log_k_s", "log_k_g", "log_u0", "log_sigma"]
BOUNDS = [(np.log(1e-3), np.log(1e3)), (np.log(1e-4), np.log(1e3)), (np.log(0.02), np.log(U0_MAX_M_S)),
          (np.log(2.0), np.log(400.0))]
PRIOR_MEAN = np.array([0.0, 0.0, np.log(0.3), 0.0])
PRIOR_SD = np.array([3.0, 3.0, 1.0, np.inf])
STARTS = [np.array([0.0, np.log(0.3), np.log(0.3), np.log(50.0)]),
          np.array([np.log(5.0), np.log(1.0), np.log(0.1), np.log(30.0)]),
          np.array([np.log(0.3), np.log(0.05), np.log(0.6), np.log(80.0)]),
          np.array([np.log(41.0), np.log(6.0), np.log(1.5), np.log(25.0)])]
# The names, bounds, priors and starts above are for t_g_form = "hypot". The log1p form (the default) fits
# [log k_s, log k_g, log t_g0, log sigma, b], with flat priors on t_g0 and b as in the parameter study. Its starts pair
# the base starts with a fixed grid of (t_g0, b), chosen without looking at the data.
NAMES_LOG = ["log_k_s", "log_k_g", "log_t_g0", "log_sigma", "b_g"]
BOUNDS_LOG = [BOUNDS[0], BOUNDS[1], (np.log(0.01), np.log(30.0)), BOUNDS[3], (0.0, 50.0)]
PRIOR_MEAN_LOG = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
PRIOR_SD_LOG = np.array([3.0, 3.0, np.inf, np.inf, np.inf])
STARTS_LOG = [np.array([s[0], s[1], np.log(t_g0), s[3], b])
              for s, (t_g0, b) in zip(STARTS + STARTS[:2], [(0.3, 1.0), (0.6, 0.4), (1.0, 0.2), (2.0, 0.05), (1.0, 0.2),
                                                             (0.6, 0.4)])]
# The default droplet-and-air cooling adds log k_a (the air mixing rate) to the log1p parameters, with the same bounds
# as log k_g. Each log1p start is tried with a weak and a strong air mixing rate.
# Its priors are Samuel's recommended priors (bayes_uncertainty_ode3.py, PR #54), ported on 27 Nov 2026, with log k_a
# given the same prior as log k_g: log k_s, log k_g, log k_a ~ N(0, 2^2), ln t_g0 ~ N(ln 1 s, 1.5^2),
# log sigma ~ N(ln 30 K, 1^2) and b ~ half-normal(2), which is a N(0, 2^2) penalty because b >= 0 by its bound.
# The t_g0 prior matters most. Without it the stream data cannot tell a cool gas held for a long time from a hot gas
# held briefly, and on JP-8 the fit runs to the 30 s bound (a 16 s gas time at 1.22 m/s). Its scale comes from the
# heated length over the air speed (about 0.5 s) and the earlier fits (0.85 s JP-4, 2.9 s JP-8).
# Before 27 Nov the default used log k_s, log k_g, log k_a ~ N(0, 3^2), ln t_g0 ~ N(ln 1 s, 1^2) and flat priors on
# sigma and b.
K_A_STARTS = (0.05, 0.5)
T_G0_INDEX = NAMES_LOG.index("log_t_g0")
NAMES_THREE = NAMES_LOG + ["log_k_a"]
BOUNDS_THREE = BOUNDS_LOG + [BOUNDS[1]]
PRIOR_MEAN_THREE, PRIOR_SD_THREE = recommended_priors(NAMES_THREE)
STARTS_THREE = [np.r_[start, np.log(k_a)] for start in STARTS_LOG for k_a in K_A_STARTS]


# ---------------------------------------------------------------- set-up ---------------------------------------------

def kinetics(fuel: str) -> dict:
    """
    Report kinetics in SI-friendly form, with the fuel's liquid properties attached.

    INPUTS:
        * fuel: "JP-4" or "JP-8"

    OUTPUTS:
        * dict with log_f (log of the prefactor in s atm^n), E_over_R (K), n (pressure order), the raw constants, the
          fuel name and its liquid properties
    """
    if fuel not in KINETICS:
        raise ValueError(f"No ignition kinetics for {fuel}. The report gives them for JP-4 and JP-8 only.")
    k = KINETICS[fuel]
    return {"log_f": float(np.log(k["f_ms_atm2"] * 1e-3)), "E_over_R": k["E_kcal_mol"] / R_KCAL, "n": k["n_pressure"],
            "f_ms_atm2": k["f_ms_atm2"], "E_kcal_mol": k["E_kcal_mol"], "fuel": fuel, "liquid": FUEL_PROPERTIES[fuel]}


def scenario_with_defaults(scenario: dict | None) -> dict:
    """
    The leak description with every missing entry filled from DEFAULT_SCENARIO.

    INPUTS:
        * scenario: partial dict, or None

    OUTPUTS:
        * full scenario dict
    """
    merged = dict(DEFAULT_SCENARIO)
    merged.update(scenario or {})
    if merged["mode"] not in ("stream", "drop", "spray"):
        raise ValueError(f"mode must be stream, drop or spray, not {merged['mode']}")
    if merged["gas_start"] not in ("film", "air"):
        raise ValueError("gas_start must be film or air")
    if merged["t_g_form"] not in ("hypot", "log"):
        raise ValueError("t_g_form must be hypot or log")
    if merged["gas_cooling"] not in ("droplet_and_air", "air"):
        raise ValueError("gas_cooling must be droplet_and_air or air")
    return merged


def unpack(theta) -> dict:
    """
    Optimiser vector to named physical parameters, plus ODE2's names as aliases for the dashboard.

    INPUTS:
        * theta: [log k_s, log k_g, log t_g0, log sigma, b, log k_a] for the default log1p gas time with droplet and
                 air cooling (6 values), [log k_s, log k_g, log t_g0, log sigma, b] for the log1p gas time with air
                 cooling only (5 values), or [log k_s, log k_g, log u0, log sigma] for the hypot gas time (4 values)

    OUTPUTS:
        * dict k_s, k_g, sigma, k_a (None without droplet cooling), and t_g0 and b_g (log form, u0 = None) or u0
          (hypot form), and the aliases k1, k2_ref, m_velocity
    """
    theta = np.asarray(theta, dtype = float)
    k_s, k_g, third, sigma = (float(np.exp(value)) for value in theta[:4])
    params = {"k_s": k_s, "k_g": k_g, "sigma": sigma, "k_a": None, "k1": k_s, "k2_ref": k_g, "m_velocity": 0.0}
    if len(theta) >= 5:
        params.update({"t_g0": third, "b_g": float(theta[4]), "u0": None})
    else:
        params["u0"] = third
    if len(theta) == 6:
        params["k_a"] = float(np.exp(theta[5]))
    return params


def form_setup(scenario: dict | None):
    """
    Names, bounds, prior means, prior standard deviations and starts for the scenario's gas-time form and gas cooling.

    INPUTS:
        * scenario: leak description (t_g_form and gas_cooling decide)

    OUTPUTS:
        * (names, bounds, prior_mean, prior_sd, starts)
    """
    full = scenario_with_defaults(scenario)
    if full["t_g_form"] == "log" and full["gas_cooling"] == "droplet_and_air":
        return NAMES_THREE, BOUNDS_THREE, PRIOR_MEAN_THREE, PRIOR_SD_THREE, STARTS_THREE
    if full["t_g_form"] == "log":
        return NAMES_LOG, BOUNDS_LOG, PRIOR_MEAN_LOG, PRIOR_SD_LOG, STARTS_LOG
    if full["gas_cooling"] == "droplet_and_air":
        raise ValueError("Droplet and air cooling is set up for the log1p gas time only: use gas_cooling 'air' with "
                         "t_g_form 'hypot'")
    return NAMES, BOUNDS, PRIOR_MEAN, PRIOR_SD, STARTS


def film_onset_K(liquid: dict, scenario: dict) -> float:
    """
    T_L, the drop temperature at which the film produces vapour. Defaults to the boiling point and may not exceed it.

    INPUTS:
        * liquid: fuel liquid properties
        * scenario: full scenario

    OUTPUTS:
        * T_L (K)
    """
    T_b = liquid["T_b_C"] + ZERO_C_IN_K
    if scenario["film_onset_C"] is None:
        return T_b
    T_L = scenario["film_onset_C"] + ZERO_C_IN_K
    if T_L > T_b + 1e-9:
        raise ValueError("film_onset_C cannot exceed the boiling point: a liquid cannot get hotter than T_b")
    return T_L


# ---------------------------------------------------------------- air properties -------------------------------------

def air_conductivity(T):
    """
    Thermal conductivity of air (W m^-1 K^-1). Fit to Incropera Table A.4, within about 3% from 300 to 800 K.
    """
    return 2.414e-2 * (np.asarray(T, dtype = float) / ZERO_C_IN_K) ** 0.82


def air_kinematic_viscosity(T, p_kPa):
    """
    Kinematic viscosity of air (m^2/s). Fit to Incropera Table A.4 at 1 atm (within about 4%), scaled by 1/pressure.
    """
    return 1.33e-5 * (np.asarray(T, dtype = float) / ZERO_C_IN_K) ** 1.76 * (P0_KPA / np.asarray(p_kPa, dtype = float))


def air_heat_capacity(T):
    """
    Specific heat of air at constant pressure (J kg^-1 K^-1). Fit to Incropera Table A.4, within about 1%.
    """
    return 1007.0 + 3.7e-4 * (np.asarray(T, dtype = float) - 300.0) ** 2


AIR_PRANDTL = 0.70


# ---------------------------------------------------------------- stages 0 and 1, the drop ---------------------------

def drop_rates(T_a, v, p_kPa, kin: dict, scenario: dict):
    """
    Rate constants of the drop: wall heating through the film and air cooling of the exposed upper half (Section 4.2).

        k_d  = h_d A_d / (m_d c_l)   = 3 h_d  / (2 rho_l c_l D_d)       footprint pi D^2 / 4
        k_ad = h_ad A_ad / (m_d c_l) = 3 h_ad / (rho_l c_l D_d)         upper half pi D^2 / 2
        h_ad = (k_air / D_d) (2 + 0.6 Re^0.5 Pr^(1/3))                  Ranz and Marshall (1952)

    INPUTS:
        * T_a: air temperature (K), array
        * v: air velocity (m/s), array
        * p_kPa: air pressure (kPa absolute), array
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * (k_d, k_ad) arrays (1/s)
    """
    liquid = kin["liquid"]
    D = scenario["drop_diameter_m"]
    heat_capacity = liquid["rho_l"] * liquid["c_l"] * D
    T_film = 0.5 * (np.asarray(T_a, dtype = float) + film_onset_K(liquid, scenario))
    reynolds = np.asarray(v, dtype = float) * D / air_kinematic_viscosity(T_film, p_kPa)
    h_ad = air_conductivity(T_film) / D * (2.0 + 0.6 * np.sqrt(reynolds) * AIR_PRANDTL ** (1.0 / 3.0))
    k_d_value = 1.5 * scenario["film_coefficient"] / heat_capacity if scenario["k_d"] is None else scenario["k_d"]
    k_d = np.full_like(T_film, k_d_value)
    return k_d, scenario["k_ad_multiplier"] * 3.0 * h_ad / heat_capacity


def landing_temperature(T_a, k_ad, kin: dict, scenario: dict):
    """
    Drop temperature on landing, after cooling or warming in flight (Stage 0). A leak hotter than T_b flashes to T_b.

    INPUTS:
        * T_a: air temperature (K), array
        * k_ad: drop air-cooling rate (1/s), array
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * T_c (K), array
    """
    T_b = kin["liquid"]["T_b_C"] + ZERO_C_IN_K
    T_start = min(scenario["fuel_temperature_C"] + ZERO_C_IN_K, T_b)
    return T_a + (T_start - T_a) * np.exp(-k_ad * scenario["flight_time_s"])


def drag_residence_estimate(T_a, v, p_kPa, kin: dict, scenario: dict):
    """
    Time for drag to push a single frictionless drop a distance L_d from rest (Section 4.3, Option B). Used only to set
    the default t_res0 for a single drop.

        t = (1/U) sqrt((8/3) L_d D_d rho_l / (rho_a C_D)),   C_D = (24 / Re)(1 + 0.15 Re^0.687)   (Schiller-Naumann)

    INPUTS:
        * T_a, v, p_kPa: arrays (K, m/s, kPa)
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * array of times (s), infinite at U = 0
    """
    T_a = np.asarray(T_a, dtype = float)
    v = np.asarray(v, dtype = float)
    D = scenario["drop_diameter_m"]
    rho_a = np.asarray(p_kPa, dtype = float) * 1e3 / (R_AIR * T_a)
    reynolds = np.maximum(v * D / air_kinematic_viscosity(T_a, p_kPa), 1e-12)
    drag = 24.0 / reynolds * (1.0 + 0.15 * reynolds ** 0.687)
    with np.errstate(divide = "ignore"):
        pushed = np.sqrt(8.0 / 3.0 * scenario["drop_path_m"] * D * kin["liquid"]["rho_l"] / (rho_a * drag)) / v
    return np.where(v > 0, pushed, np.inf)


def fuel_residence_time(T_a, v, p_kPa, kin: dict, scenario: dict):
    """
    t_res(U): how long the fuel stays on the duct, measured from landing (Section 4.3). Renamed from t_drop.

        t_res(U) = t_res0 / (1 + a ln(1 + U / U_ref))        log1p form, from the GAMM brief

    Defaults: a stream has t_res0 = 10 s (the injection time) and a = 0. A single drop has a = 1 and t_res0 set so that
    t_res(U_ref) equals the drag estimate. The log1p form cannot follow the drag estimate's roughly 1/U fall: between
    U_ref and 10 U_ref it can fall by at most ln 11 / ln 2 = 3.5 times, against about 6 for drag. So at higher speeds the
    default over-estimates t_res, which errs towards predicting ignition. Sprays do not use t_res (infinite).

    INPUTS:
        * T_a, v, p_kPa: arrays (K, m/s, kPa)
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * array of t_res (s)
    """
    T_a, v, p_kPa = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, dtype = float)) for x in (T_a, v, p_kPa)])
    if scenario["mode"] == "spray":
        return np.full_like(T_a, np.inf)
    U_ref = scenario["t_res_U_ref"]
    t_res0, coef = scenario["t_res0_s"], scenario["t_res_log_coef"]
    if coef is None:
        coef = 1.0 if scenario["mode"] == "drop" else 0.0
    if t_res0 is None and scenario["mode"] == "drop":
        drag = float(drag_residence_estimate(T_a.ravel()[:1], np.array([U_ref]), p_kPa.ravel()[:1], kin, scenario)[0])
        t_res0 = drag * (1.0 + coef * np.log(2.0))
    t_res0 = 10.0 if t_res0 is None else t_res0
    return t_res0 / (1.0 + coef * np.log1p(v / U_ref))


def time_to_film(T_s, T_a, v, p_kPa, kin: dict, scenario: dict):
    """
    t_L - t_c: time from landing until the drop reaches T_L (Stage 1). Zero if it lands hot enough, infinite if it
    never gets there.

    INPUTS:
        * T_s, T_a, v, p_kPa: arrays (K, K, m/s, kPa)
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * array of times (s)
    """
    k_d, k_ad = drop_rates(T_a, v, p_kPa, kin, scenario)
    T_c = landing_temperature(T_a, k_ad, kin, scenario)
    T_L = film_onset_K(kin["liquid"], scenario)
    rate = k_d + k_ad
    T_inf = (k_d * np.asarray(T_s, dtype = float) + k_ad * T_a) / rate
    with np.errstate(divide = "ignore", invalid = "ignore"):
        heating = np.log((T_inf - T_c) / (T_inf - T_L)) / rate
    return np.where(T_c >= T_L, 0.0, np.where(T_inf > T_L, heating, np.inf))


def film_threshold(T_a, v, p_kPa, kin: dict, scenario: dict):
    """
    T_film: the lowest surface temperature at which the film forms before the fuel leaves the duct (Section 4.6).

        x = exp(K t_res),   T_inf* = T_L + (T_L - T_c) / (x - 1),   T_film = (K T_inf* - k_ad T_a) / k_d,   K = k_d + k_ad

    Minus infinity for sprays and for fuel that lands at or above T_L (no film gate).

    INPUTS:
        * T_a, v, p_kPa: arrays (K, m/s, kPa)
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * array of T_film (K)
    """
    T_a = np.asarray(T_a, dtype = float)
    if scenario["mode"] == "spray":
        return np.full_like(T_a, -np.inf)
    k_d, k_ad = drop_rates(T_a, v, p_kPa, kin, scenario)
    T_c = landing_temperature(T_a, k_ad, kin, scenario)
    T_L = film_onset_K(kin["liquid"], scenario)
    rate = k_d + k_ad
    t_res = fuel_residence_time(T_a, v, p_kPa, kin, scenario)
    with np.errstate(divide = "ignore", over = "ignore"):
        T_inf = T_L + (T_L - T_c) / np.expm1(rate * t_res)
    return np.where(T_c >= T_L, -np.inf, (rate * T_inf - k_ad * T_a) / k_d)


# ---------------------------------------------------------------- spray ----------------------------------------------

def evaporation_time(T_s, T_a, p_kPa, kin: dict, scenario: dict):
    """
    t_evap for spray droplets in the hot layer next to the duct, by the d^2-law (Section 4.7, Turns 2012):

        t_evap = D0^2 / K,   K = 8 k_air ln(1 + B) / (rho_l c_p),   B = c_p (T_m - T_b) / (h_fg + c_l (T_b - T_d0))

    with air properties at the layer's mean temperature T_m = (T_s + T_a) / 2. Infinite when T_m <= T_b. At the report's
    Table 11 conditions this gives about 10 ms for JP-4 and 28 ms for JP-8, against the report's 7 and 16 ms.

    INPUTS:
        * T_s, T_a, p_kPa: arrays (K, K, kPa)
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * array of t_evap (s)
    """
    liquid = kin["liquid"]
    T_b = liquid["T_b_C"] + ZERO_C_IN_K
    T_d0 = min(scenario["fuel_temperature_C"] + ZERO_C_IN_K, T_b)
    T_m = 0.5 * (np.asarray(T_s, dtype = float) + np.asarray(T_a, dtype = float))
    c_p = air_heat_capacity(T_m)
    transfer = c_p * (T_m - T_b) / (liquid["h_fg"] + liquid["c_l"] * (T_b - T_d0))
    D0 = scenario["spray_diameter_m"] or liquid["spray_diameter_m"]
    with np.errstate(divide = "ignore", invalid = "ignore"):
        rate = 8.0 * air_conductivity(T_m) * np.log1p(transfer) / (liquid["rho_l"] * c_p)
        return np.where(T_m > T_b, D0 ** 2 / rate, np.inf)


# ---------------------------------------------------------------- stage 2, the gas and the clock --------------------

def residence_time(v, params: dict, length_m: float = L_G_M):
    """
    t_g: time the gas spends next to the hot surface (s), the clock's duration. Kept with ODE2's signature for the
    dashboard. Hypot form L_g / sqrt(U^2 + u0^2), or, for a log-form fit (params with t_g0 and no u0), the log1p form
    t_g0 / (1 + b ln(1 + U / U_ref)), when length_m is not used.

    INPUTS:
        * v: ventilation velocity (m/s), array
        * params: output of unpack
        * length_m: heated path length (m), hypot form only

    OUTPUTS:
        * array of t_g (s)
    """
    if params.get("u0") is None and params.get("t_g0") is not None:
        v = np.asarray(v, dtype = float)
        return params["t_g0"] / (1.0 + params["b_g"] * np.log1p(v / DEFAULT_SCENARIO["t_res_U_ref"]))
    return length_m / np.hypot(v, params["u0"])


def gas_time(v, params: dict, scenario: dict):
    """
    t_g for the scenario's chosen form (Section 4.5).

        "hypot":  t_g = L_g / sqrt(U^2 + u0^2)
        "log":    t_g = t_g0 / (1 + b ln(1 + U / U_ref))      the GAMM log1p form, u0 and L_g unused

    INPUTS:
        * v: ventilation velocity (m/s), array
        * params: output of unpack
        * scenario: full scenario

    OUTPUTS:
        * array of t_g (s)
    """
    if scenario["t_g_form"] == "log":
        t_g0 = scenario["t_g0_s"] if scenario["t_g0_s"] is not None else params.get("t_g0")
        b = scenario["t_g_log_coef"] if scenario["t_g_log_coef"] is not None else params.get("b_g")
        if t_g0 is None or b is None:
            raise ValueError("The log1p gas time needs t_g0 and b: fit with t_g_form 'log', or set t_g0_s and "
                             "t_g_log_coef in the scenario, or use t_g_form 'hypot'")
        v = np.asarray(v, dtype = float)
        return t_g0 / (1.0 + b * np.log1p(v / scenario["t_res_U_ref"]))
    return residence_time(v, params, scenario["gas_path_m"])


def diameter_factor(scenario: dict):
    """
    The optional duct-diameter scaling (D / 2 in)^(-q) of the air cooling rate (Section 4.4), 1 when switched off.

    INPUTS:
        * scenario: full scenario

    OUTPUTS:
        * float, or an array when duct_diameter_m is an array (one value per row)
    """
    if scenario["duct_diameter_m"] is None:
        return 1.0
    return (scenario["duct_diameter_m"] / D_REF_M) ** (-scenario["diameter_exponent"])


def gas_rates(params: dict, scenario: dict):
    """
    k_s and k_g of the gas. With gas_cooling "air", k_g is the air cooling rate and carries the optional diameter
    term (Section 4.4). With the default droplet-and-air cooling, k_g is the droplet cooling rate and the diameter
    term moves to k_a (air_mixing_rate).

    INPUTS:
        * params: output of unpack
        * scenario: full scenario

    OUTPUTS:
        * (k_s, k_g) in 1/s: floats, or k_g an array when duct_diameter_m is an array (one value per row)
    """
    if scenario["gas_cooling"] == "droplet_and_air":
        return params["k_s"], params["k_g"]
    return params["k_s"], params["k_g"] * diameter_factor(scenario)


def air_mixing_rate(params: dict, scenario: dict):
    """
    k_a, the rate at which ventilation air mixing into the hot layer cools the gas (droplet-and-air cooling only),
    with the optional diameter term.

    INPUTS:
        * params: output of unpack (must hold k_a)
        * scenario: full scenario

    OUTPUTS:
        * k_a in 1/s: float, or an array when duct_diameter_m is an array
    """
    if params.get("k_a") is None:
        raise ValueError("Droplet and air cooling needs k_a: fit with the default gas_cooling, or set gas_cooling "
                         "'air' in the scenario for parameters without k_a")
    return params["k_a"] * diameter_factor(scenario)


def gas_balance(T_s, T_a, params: dict, kin: dict, scenario: dict):
    """
    The gas stage as dT/dt = rate (T_eq - T): its total rate and the temperature the gas heads towards.

        droplet_and_air, stream or drop:  rate = k_s + k_g + k_a,  T_eq = (k_s T_s + k_g T_L + k_a T_a) / rate
        droplet_and_air, spray:           rate = k_s + k_a,        T_eq = (k_s T_s + k_a T_a) / rate
        air (old form):                   rate = k_s + k_g,        T_eq = (k_s T_s + k_g T_a) / rate

    In a spray the droplets have evaporated before the clock starts, so only the air cools the gas.

    INPUTS:
        * T_s, T_a: surface and air temperature (K), arrays that broadcast together
        * params: output of unpack
        * kin: output of kinetics
        * scenario: full scenario

    OUTPUTS:
        * (rate in 1/s, T_eq in K) as arrays
    """
    k_s, k_g = gas_rates(params, scenario)
    if scenario["gas_cooling"] == "air":
        rate = np.asarray(k_s + k_g, dtype = float)
        return rate, (k_s * T_s + k_g * T_a) / rate
    k_a = air_mixing_rate(params, scenario)
    if scenario["mode"] == "spray":
        rate = np.asarray(k_s + k_a, dtype = float)
        return rate, (k_s * T_s + k_a * T_a) / rate
    T_L = film_onset_K(kin["liquid"], scenario)
    rate = np.asarray(k_s + k_g + k_a, dtype = float)
    return rate, (k_s * T_s + k_g * T_L + k_a * T_a) / rate


def log_progress(T_s, T_a, v, p_kPa, params: dict, kin: dict, scenario: dict | None = None):
    """
    log I at the end of the clock window (Section 4.5). Stream or drop: from film formation, gas starting at T_L
    (or T_a), for t_g. Spray: gas starting at T_a on entering the layer, clock from t_evap to t_g. The gas heats as
    dT/dt = rate (T_eq - T), with rate and T_eq from gas_balance.

    INPUTS:
        * T_s, T_a: surface and air temperature (K), arrays that broadcast together
        * v: air velocity (m/s)
        * p_kPa: air pressure (kPa absolute)
        * params: output of unpack
        * kin: output of kinetics
        * scenario: leak description (defaults to a stream)

    OUTPUTS:
        * array of log I (minus infinity where the window is empty)
    """
    scenario = scenario_with_defaults(scenario)
    T_s, T_a, v, p_kPa = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype = float)) for a in (T_s, T_a, v, p_kPa)])
    t_g = gas_time(v, params, scenario)
    rate, T_eq = gas_balance(T_s, T_a, params, kin, scenario)
    if scenario["mode"] == "spray":
        start = evaporation_time(T_s, T_a, p_kPa, kin, scenario)
        T_start = T_a
    else:
        start = np.zeros_like(T_s)
        T_start = np.full_like(T_s, film_onset_K(kin["liquid"], scenario)) if scenario["gas_start"] == "film" else T_a
    width = t_g - start
    open_window = width > 0
    width = np.where(open_window, width, 0.0)
    start = np.where(np.isfinite(start), start, 0.0)
    times = start[..., None] + width[..., None] * (NODES + 1.0) / 2.0
    T = T_eq[..., None] + (T_start - T_eq)[..., None] * np.exp(-rate[..., None] * times)
    log_rate = kin["n"] * np.log(p_kPa / P0_KPA)[..., None] - kin["log_f"] - kin["E_over_R"] / T
    with np.errstate(divide = "ignore"):
        value = np.log(width / 2.0) + logsumexp(log_rate + LOG_WEIGHTS, axis = -1)
    return np.where(open_window, value, -np.inf)


def chemistry_threshold(T_a, v, p_kPa, params: dict, kin: dict, scenario: dict | None = None):
    """
    T_chem: the surface temperature at which I = 1 at the end of the window, by bisection. Infinite if no root below
    2500 K.

    INPUTS:
        * T_a, v, p_kPa: arrays (K, m/s, kPa)
        * params, kin, scenario: as for log_progress

    OUTPUTS:
        * array of T_chem (K)
    """
    T_a, v, p_kPa = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype = float)) for a in (T_a, v, p_kPa)])
    low = T_a.copy()
    high = np.full_like(T_a, T_SEARCH_HIGH_K)
    never = log_progress(high, T_a, v, p_kPa, params, kin, scenario) < 0.0
    already = log_progress(low, T_a, v, p_kPa, params, kin, scenario) >= 0.0
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (low + high)
        below = log_progress(middle, T_a, v, p_kPa, params, kin, scenario) < 0.0
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    result = np.where(already, T_a, 0.5 * (low + high))
    return np.where(never, np.inf, result)


def threshold(T_a, v, p_kPa, params: dict, kin: dict, scenario: dict | None = None):
    """
    MHSIT = max(T_film, T_chem) in K (50% point of the probit). Same signature as ODE2, plus the optional scenario.

    INPUTS:
        * T_a: air temperature (K), array
        * v: air velocity (m/s)
        * p_kPa: air pressure (kPa absolute)
        * params: output of unpack
        * kin: output of kinetics
        * scenario: leak description (defaults to a stream)

    OUTPUTS:
        * array of MHSIT (K), infinite where the model never ignites below 2500 K
    """
    scenario = scenario_with_defaults(scenario)
    T_a, v, p_kPa = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype = float)) for a in (T_a, v, p_kPa)])
    chem = chemistry_threshold(T_a, v, p_kPa, params, kin, scenario)
    film = film_threshold(T_a, v, p_kPa, kin, scenario)
    return np.maximum(chem, film)


def probability(T_s, T_a, v, p_kPa, params: dict, kin: dict, scenario: dict | None = None):
    """
    P(fire) = Phi((T_s - MHSIT) / sigma).

    INPUTS:
        * T_s, T_a (K), v (m/s), p_kPa (kPa), params, kin, scenario

    OUTPUTS:
        * array of probabilities
    """
    T_star = threshold(T_a, v, p_kPa, params, kin, scenario)
    return norm.cdf((np.asarray(T_s, dtype = float) - T_star) / params["sigma"])


def stages(T_s, T_a, v, p_kPa, params: dict, kin: dict, scenario: dict | None = None) -> dict:
    """
    Every intermediate quantity at one or more operating points, for inspection and for the dashboard.

    INPUTS:
        * T_s, T_a (K), v (m/s), p_kPa (kPa), params, kin, scenario

    OUTPUTS:
        * dict of arrays: T_c, T_L, k_d, k_ad, time_to_film, t_res, gate_open, t_evap, t_g, T_eq, log_I, T_film,
          T_chem, MHSIT
    """
    scenario = scenario_with_defaults(scenario)
    T_s, T_a, v, p_kPa = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype = float)) for a in (T_s, T_a, v, p_kPa)])
    k_d, k_ad = drop_rates(T_a, v, p_kPa, kin, scenario)
    spray = scenario["mode"] == "spray"
    to_film = np.full_like(T_s, np.nan) if spray else time_to_film(T_s, T_a, v, p_kPa, kin, scenario)
    t_res = fuel_residence_time(T_a, v, p_kPa, kin, scenario)
    t_evap = evaporation_time(T_s, T_a, p_kPa, kin, scenario) if spray else np.full_like(T_s, np.nan)
    chem = chemistry_threshold(T_a, v, p_kPa, params, kin, scenario)
    film = film_threshold(T_a, v, p_kPa, kin, scenario)
    return {"T_c": landing_temperature(T_a, k_ad, kin, scenario), "T_L": np.full_like(T_s, film_onset_K(kin["liquid"], scenario)),
            "k_d": k_d, "k_ad": k_ad, "time_to_film": to_film, "t_res": t_res,
            "gate_open": np.ones_like(T_s, dtype = bool) if spray else to_film < t_res,
            "t_evap": t_evap, "t_g": gas_time(v, params, scenario),
            "T_eq": gas_balance(T_s, T_a, params, kin, scenario)[1],
            "log_I": log_progress(T_s, T_a, v, p_kPa, params, kin, scenario),
            "T_film": film, "T_chem": chem, "MHSIT": np.maximum(chem, film)}


# ---------------------------------------------------------------- fitting --------------------------------------------

def as_arrays(frame: pd.DataFrame) -> dict:
    """
    Trial columns of selected_trials.csv in model units.

    INPUTS:
        * frame: trials

    OUTPUTS:
        * dict T_s, T_a (K), v (m/s), p (kPa), y (0/1), mode (stream or spray)
    """
    mode = frame["injection_mode"].fillna("stream").to_numpy() if "injection_mode" in frame else np.full(len(frame), "stream")
    return {"T_s": frame["duct_temperature_C"].to_numpy(dtype = float) + ZERO_C_IN_K,
            "T_a": frame["air_temperature_C"].to_numpy(dtype = float) + ZERO_C_IN_K,
            "v": frame["air_velocity_m_s"].to_numpy(dtype = float),
            "p": frame["air_pressure_kPa_abs"].to_numpy(dtype = float),
            "y": frame["ignition"].to_numpy(dtype = int),
            "mode": np.asarray(mode, dtype = str)}


def threshold_rows(data: dict, params: dict, kin: dict, scenario: dict | None = None):
    """
    MHSIT for each trial, using each trial's own injection mode.

    INPUTS:
        * data: output of as_arrays
        * params, kin: model parameters and kinetics
        * scenario: shared leak settings (the mode is taken from the data)

    OUTPUTS:
        * array of MHSIT (K)
    """
    T_star = np.empty(len(data["T_a"]))
    for mode in np.unique(data["mode"]):
        rows = data["mode"] == mode
        T_star[rows] = threshold(data["T_a"][rows], data["v"][rows], data["p"][rows], params, kin,
                                 dict(scenario or {}, mode = mode))
    return T_star


def neg_log_posterior(theta, data: dict, kin: dict, scenario: dict | None = None) -> float:
    """
    Binary negative log-likelihood plus the shared recommended priors (legacy forms keep ODE2 priors).

    INPUTS:
        * theta: optimiser vector
        * data: output of as_arrays
        * kin: output of kinetics
        * scenario: shared leak settings

    OUTPUTS:
        * float
    """
    params = unpack(theta)
    T_star = np.minimum(threshold_rows(data, params, kin, scenario), T_SEARCH_HIGH_K)
    z = np.clip((data["T_s"] - T_star) / params["sigma"], -30.0, 30.0)
    log_likelihood = np.sum(data["y"] * norm.logcdf(z) + (1 - data["y"]) * norm.logcdf(-z))
    _, _, prior_mean, prior_sd, _ = form_setup(scenario)
    finite = np.isfinite(prior_sd)
    penalty = 0.5 * np.sum(((np.asarray(theta)[finite] - prior_mean[finite]) / prior_sd[finite]) ** 2)
    return float(-log_likelihood + penalty)


def fit(data: dict, kin: dict, scenario: dict | None = None):
    """
    Multi-start bounded fit.

    INPUTS:
        * data: output of as_arrays
        * kin: output of kinetics
        * scenario: shared leak settings

    OUTPUTS:
        * scipy OptimizeResult of the best start
    """
    _, bounds, _, _, starts = form_setup(scenario)
    best = None
    for start in starts:
        result = minimize(neg_log_posterior, start, args = (data, kin, scenario), method = "L-BFGS-B", bounds = bounds,
                          options = {"maxiter": 500})
        if best is None or result.fun < best.fun:
            best = result
    return best


def subset(data: dict, mask) -> dict:
    """
    Rows of a data dict.

    INPUTS:
        * data: output of as_arrays
        * mask: boolean array

    OUTPUTS:
        * dict
    """
    return {key: value[mask] for key, value in data.items()}


def probability_rows(data: dict, params: dict, kin: dict, scenario: dict | None = None):
    """
    P(fire) for each trial.

    INPUTS:
        * data, params, kin, scenario: as for threshold_rows

    OUTPUTS:
        * array of probabilities
    """
    return norm.cdf((data["T_s"] - threshold_rows(data, params, kin, scenario)) / params["sigma"])


def cross_validate(data: dict, groups, kin: dict, scenario: dict | None = None) -> np.ndarray:
    """
    Held-out probabilities with each group (test series) left out in turn.

    INPUTS:
        * data: output of as_arrays
        * groups: array of group labels
        * kin: output of kinetics
        * scenario: shared leak settings

    OUTPUTS:
        * array of held-out probabilities
    """
    groups = np.asarray(groups)
    held_out = np.empty(len(groups))
    for group in np.unique(groups):
        test = groups == group
        result = fit(subset(data, ~test), kin, scenario)
        held_out[test] = probability_rows(subset(data, test), unpack(result.x), kin, scenario)
    return held_out


def constant_held_out(y, groups) -> np.ndarray:
    """
    Baseline: training fire rate with each group left out.

    INPUTS:
        * y: 0/1 outcomes
        * groups: group labels

    OUTPUTS:
        * array of held-out probabilities
    """
    y = np.asarray(y, dtype = float)
    groups = np.asarray(groups)
    out = np.empty(len(y))
    for group in np.unique(groups):
        test = groups == group
        out[test] = y[~test].mean()
    return out


def table9_check(params: dict, kin: dict, fuel: str, scenario: dict | None = None) -> list:
    """
    Model MHSIT against the report's Table 9 summary (stream, location 5, not used in the fit).

    INPUTS:
        * params, kin: fitted parameters and kinetics
        * fuel: "JP-4" or "JP-8"
        * scenario: shared leak settings

    OUTPUTS:
        * list of dicts velocity_ms, table9_C, model_C
    """
    v = np.array(TABLE9_FT_S, dtype = float) * 0.3048
    T_a = np.full_like(v, (120.0 - 32.0) * 5.0 / 9.0 + ZERO_C_IN_K)
    p = np.full_like(v, 14.4 * 6.894757)
    model = threshold(T_a, v, p, params, kin, dict(scenario or {}, mode = "stream")) - ZERO_C_IN_K
    observed = (np.array(TABLE9_F[fuel], dtype = float) - 32.0) * 5.0 / 9.0
    return [{"velocity_ms": float(a), "table9_C": float(b), "model_C": float(c)} for a, b, c in zip(v, observed, model)]


def fingerprint(trials_path: Path, fuel: str, scenario: dict | None = None) -> str:
    """
    Hash of the trials, this script, the fuel and the scenario, so cached fits are refreshed when any changes.

    INPUTS:
        * trials_path: csv of trials
        * fuel: fuel name
        * scenario: shared leak settings

    OUTPUTS:
        * hex string
    """
    digest = hashlib.sha256()
    digest.update(Path(trials_path).read_bytes())
    digest.update(implementation_fingerprint().encode())
    digest.update(f"{fuel}|{CACHE_VERSION}|{json.dumps(scenario_with_defaults(scenario), sort_keys = True)}".encode())
    return digest.hexdigest()


def fit_and_validate(frame: pd.DataFrame, fuel: str, group_column: str = "series_id", scenario: dict | None = None) -> dict:
    """
    Full fit, held-out validation and Table 9 check, as a JSON-ready dict with ODE2's keys.

    INPUTS:
        * frame: trials with the selected_trials.csv columns
        * fuel: "JP-4" or "JP-8"
        * group_column: column used for leave-one-group-out validation
        * scenario: shared leak settings

    OUTPUTS:
        * dict
    """
    kin = kinetics(fuel)
    data = as_arrays(frame)
    groups = frame[group_column].astype(str).to_numpy()
    result = fit(data, kin, scenario)
    params = unpack(result.x)
    held_out = cross_validate(data, groups, kin, scenario)
    constant = constant_held_out(data["y"], groups)
    y = data["y"]
    folds = {}
    for group in np.unique(groups):
        mask = groups == group
        folds[group] = {"brier": float(np.mean((held_out[mask] - y[mask]) ** 2)),
                        "brier_constant": float(np.mean((constant[mask] - y[mask]) ** 2))}
    names, bounds, _, _, _ = form_setup(scenario)
    on_bound = [name for name, value, (low, high) in zip(names, result.x, bounds) if min(value - low, high - value) < 1e-3]
    return {"model": "ODE3", "fuel": fuel, "theta": result.x.tolist(), "params": params,
            "neg_log_posterior": float(result.fun), "converged": bool(result.success), "on_bound": on_bound,
            "kinetics": kin, "scenario": scenario_with_defaults(scenario), "t_g_form": scenario_with_defaults(scenario)["t_g_form"],
            "L_eff_m": scenario_with_defaults(scenario)["gas_path_m"],
            "held_out": held_out.tolist(), "brier": float(np.mean((held_out - y) ** 2)),
            "brier_constant": float(np.mean((constant - y) ** 2)), "folds": folds,
            "table9": table9_check(params, kin, fuel, scenario)}


def load_or_fit(frame: pd.DataFrame, trials_path: Path, fuel: str, cache_path: Path, scenario: dict | None = None) -> dict:
    """
    Cached fit for the dashboard: refits only when the trials, this script, the fuel or the scenario change.

    INPUTS:
        * frame: trials
        * trials_path: csv the frame came from
        * fuel: fuel name
        * cache_path: json file for the cached result
        * scenario: shared leak settings

    OUTPUTS:
        * dict from fit_and_validate
    """
    key = fingerprint(trials_path, fuel, scenario)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("fingerprint") == key:
                return cached
        except ValueError:
            pass
    print(f"Fitting the ODE3 model for {fuel} (cached afterwards)...", flush = True)
    result = fit_and_validate(frame, fuel, scenario = scenario)
    result["fingerprint"] = key
    cache_path.parent.mkdir(parents = True, exist_ok = True)
    cache_path.write_text(json.dumps(result, indent = 1))
    return result


def load_saved_fit(path: Path = SAVED_FIT):
    """
    The saved fitted weights (fit_results/ode3_fit_jp8.json by default), ready to use.

    INPUTS:
        * path: saved fit written by export_dashboard_data.py

    OUTPUTS:
        * (params, kin, record): params as from unpack, the fuel's kinetics, and the whole saved record
    """
    record = json.loads(Path(path).read_text())
    if record.get("bayesian_model", {}).get("implementation_sha256") != implementation_fingerprint():
        raise ValueError("Saved ODE3 fit uses an older Bayesian model: rerun integrated-dashboard/export_dashboard_data.py")
    return unpack(record["theta"]), kinetics(record["fuel"]), record


def main() -> None:
    """
    Command line: print the saved fit, or (--fit-jp4) fit JP-4 stream location 5 and print the results.
    """
    parser = argparse.ArgumentParser(description = "Fit the ODE3 model (drop, vapour film, gas heating and induction clock).")
    parser.add_argument("--fit-jp4", action = "store_true", help = "fit JP-4 from selected_trials.csv (nothing is saved)")
    parser.add_argument("--trials", type = Path, default = TRIALS_DEFAULT)
    arguments = parser.parse_args()
    if not arguments.fit_jp4:
        params, kin, record = load_saved_fit()
        shown = {key: round(params[key], 4) for key in ("k_s", "k_g", "k_a", "t_g0", "b_g", "sigma")}
        print(json.dumps({"fuel": record["fuel"], "data": record["data"], "params": shown,
                          "held_out_brier_by_test_date": record["held_out_brier_by_test_date"]}, indent = 2))
        return
    frame = pd.read_csv(arguments.trials)
    print("Fitting ODE3 to JP-4 with each test series held out in turn (about 2 minutes)...", flush = True)
    result = fit_and_validate(frame, "JP-4")
    shown = {key: result["params"][key] for key in ("k_s", "k_g", "k_a", "u0", "t_g0", "b_g", "sigma")
             if result["params"].get(key) is not None}
    print(json.dumps({"params": shown, "converged": result["converged"], "on_bound": result["on_bound"],
                      "brier": result["brier"], "brier_constant": result["brier_constant"]}, indent = 2))
    print("Held-out Brier by series:", {k: round(v["brier"], 3) for k, v in result["folds"].items()})
    print("Table 9 check (deg C):")
    for row in result["table9"]:
        print(f"  {row['velocity_ms']:.2f} m/s  table {row['table9_C']:.0f}  model {row['model_C']:.0f}")


if __name__ == "__main__":
    main()
