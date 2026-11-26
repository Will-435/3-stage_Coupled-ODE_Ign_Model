"""
Checks for ODE3. Run from this folder with the project venv:

    ../venv/bin/python test_ode3.py

Each test_ function also runs under pytest if it is installed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "old models" / "ODE2"))

import ode3_model as ode3  # noqa: E402
import ode2_model as ode2  # noqa: E402

KIN4 = ode3.kinetics("JP-4")
KIN8 = ode3.kinetics("JP-8")
PARAMS = ode3.unpack(np.log([41.0, 6.0, 2.0, 25.0]))          # k_s, k_g, u0, sigma, close to ODE2's location-5 fit
PARAMS_LOG = ode3.unpack(np.r_[np.log([3.72, 0.436, 0.847, 26.5]), 0.188])   # k_s, k_g, t_g0, sigma, b: the default fit
HYPOT = {"t_g_form": "hypot"}
T_A = (120.0 - 32.0) * 5.0 / 9.0 + ode3.ZERO_C_IN_K           # 120 deg F
P_KPA = 14.4 * 6.894757
VELOCITIES = np.array([0.0, 0.3, 0.61, 1.2, 2.4, 3.35])


def test_reduces_to_ode2():
    """With the gas starting at T_a and no velocity in k_g, ODE3's threshold is ODE2's with m_velocity = 0."""
    ode2_params = {"k1": 41.0, "k2_ref": 6.0, "m_velocity": 0.0, "u0": 2.0, "sigma": 25.0}
    T_a = np.full_like(VELOCITIES, T_A)
    p = np.full_like(VELOCITIES, P_KPA)
    expected = ode2.threshold(T_a, VELOCITIES, p, ode2_params, ode2.kinetics("JP-4"))
    got = ode3.threshold(T_a, VELOCITIES, p, PARAMS, KIN4, {"gas_start": "air", **HYPOT})
    assert np.max(np.abs(got - expected)) < 1e-6, (got, expected)


def test_drop_heating_matches_numerical_solution():
    """Closed-form time to film (flight then contact) against solve_ivp with a step in C at landing."""
    scenario = ode3.scenario_with_defaults({"mode": "drop", "fuel_temperature_C": 60.0, "flight_time_s": 0.4})
    T_s, v = 900.0, 1.5
    k_d, k_ad = (float(x[0]) for x in ode3.drop_rates(np.array([T_A]), np.array([v]), np.array([P_KPA]), KIN4, scenario))
    T_L = ode3.film_onset_K(KIN4["liquid"], scenario)
    t_c = scenario["flight_time_s"]

    def rhs(t, y):
        contact = 1.0 if t >= t_c else 0.0
        return [contact * k_d * (T_s - y[0]) + k_ad * (T_A - y[0])]

    def reach(t, y):
        return y[0] - T_L
    reach.terminal = True
    reach.direction = 1
    solution = solve_ivp(rhs, (0.0, 200.0), [60.0 + ode3.ZERO_C_IN_K], events = reach, max_step = 0.01, rtol = 1e-10,
                         atol = 1e-10)
    numerical = solution.t_events[0][0] - t_c
    closed = float(ode3.time_to_film(np.array([T_s]), np.array([T_A]), np.array([v]), np.array([P_KPA]), KIN4, scenario)[0])
    assert abs(numerical - closed) < 2e-3, (numerical, closed)


def test_film_threshold_is_where_the_gate_closes():
    """At T_s = T_film the drop reaches T_L exactly when it leaves the duct."""
    scenario = ode3.scenario_with_defaults({"mode": "drop", "drop_path_m": 0.02})
    v = np.array([1.0, 2.0, 3.0])
    T_a = np.full_like(v, T_A)
    p = np.full_like(v, P_KPA)
    T_film = ode3.film_threshold(T_a, v, p, KIN4, scenario)
    to_film = ode3.time_to_film(T_film, T_a, v, p, KIN4, scenario)
    t_res = ode3.fuel_residence_time(T_a, v, p, KIN4, scenario)
    assert np.allclose(to_film, t_res, rtol = 1e-9), (to_film, t_res)


def test_progress_and_probability_rise_with_surface_temperature():
    """I and P(fire) increase with T_s, so bisection is valid."""
    T_s = np.linspace(700.0, 1200.0, 40)
    log_I = ode3.log_progress(T_s, T_A, 1.0, P_KPA, PARAMS_LOG, KIN4)
    prob = ode3.probability(T_s, T_A, 1.0, P_KPA, PARAMS_LOG, KIN4)
    assert np.all(np.diff(log_I) > 0)
    assert np.all(np.diff(prob) >= 0)


def test_gate_binds_when_the_drop_is_swept_off_fast():
    """A drop swept off almost at once needs a much hotter duct: MHSIT is the film threshold."""
    scenario = {"mode": "drop", "drop_path_m": 1e-4, "drop_diameter_m": 1e-3}
    stage = ode3.stages(900.0, T_A, 3.0, P_KPA, PARAMS_LOG, KIN4, scenario)
    assert stage["T_film"][0] > stage["T_chem"][0]
    assert stage["MHSIT"][0] == stage["T_film"][0]


def test_hot_leak_forms_film_on_landing():
    """Fuel that lands at or above T_L forms its film at once, so there is no film gate."""
    scenario = {"mode": "drop", "fuel_temperature_C": 150.0}
    stage = ode3.stages(900.0, T_A, 1.0, P_KPA, PARAMS_LOG, KIN4, scenario)
    assert stage["time_to_film"][0] == 0.0
    assert stage["T_film"][0] == -np.inf


def test_film_onset_cannot_exceed_boiling_point():
    """T_L above T_b is rejected: a liquid cannot get hotter than its boiling point."""
    try:
        ode3.threshold(T_A, 1.0, P_KPA, PARAMS_LOG, KIN4, {"film_onset_C": 150.0})
    except ValueError:
        return
    raise AssertionError("T_L above T_b was accepted")


def test_spray_evaporation_time_matches_report_order():
    """d^2-law evaporation times at the report's Table 11 conditions are within a factor 2 of 7 ms (JP-4) and 16 ms (JP-8)."""
    T_s = (1155.0 - 32.0) * 5.0 / 9.0 + ode3.ZERO_C_IN_K
    scenario = ode3.scenario_with_defaults({"mode": "spray"})
    jp4 = float(ode3.evaporation_time(np.array([T_s]), np.array([T_A]), np.array([P_KPA]), KIN4, scenario)[0])
    jp8 = float(ode3.evaporation_time(np.array([T_s]), np.array([T_A]), np.array([P_KPA]), KIN8, scenario)[0])
    assert 0.0035 < jp4 < 0.014, jp4
    assert 0.008 < jp8 < 0.032, jp8


def test_spray_cannot_ignite_when_it_evaporates_too_late():
    """If the droplets take longer to evaporate than the gas stays next to the wall, there is no ignition."""
    tiny_path = {"mode": "spray", "gas_path_m": 1e-4, **HYPOT}
    assert np.isinf(ode3.threshold(T_A, 3.0, P_KPA, PARAMS, KIN4, tiny_path)[0])


def test_gas_starting_at_film_temperature_shifts_mhsit_slightly():
    """Starting the gas at T_L (99 deg C) instead of T_a lowers MHSIT by under 3 K (Section 6.4: 0.4 to 1.0 K)."""
    T_a = np.full_like(VELOCITIES, T_A)
    p = np.full_like(VELOCITIES, P_KPA)
    film = ode3.threshold(T_a, VELOCITIES, p, PARAMS, KIN4, HYPOT)
    air = ode3.threshold(T_a, VELOCITIES, p, PARAMS, KIN4, {"gas_start": "air", **HYPOT})
    shift = film - air
    assert np.all(shift <= 0.0) and np.all(shift > -3.0), shift


def test_fuel_residence_time_log1p_form():
    """t_res(U) = t_res0 / (1 + a ln(1 + U / U_ref)): 10 s and flat for a stream by default, and the given form when set."""
    v = np.array([0.0, 0.3048, 3.048])
    T_a = np.full_like(v, T_A)
    p = np.full_like(v, P_KPA)
    stream = ode3.fuel_residence_time(T_a, v, p, KIN4, ode3.scenario_with_defaults(None))
    assert np.allclose(stream, 10.0), stream
    tuned = ode3.scenario_with_defaults({"t_res0_s": 2.0, "t_res_log_coef": 3.0})
    expected = 2.0 / (1.0 + 3.0 * np.log1p(v / 0.3048))
    assert np.allclose(ode3.fuel_residence_time(T_a, v, p, KIN4, tuned), expected)
    drop = ode3.scenario_with_defaults({"mode": "drop"})
    drag = ode3.drag_residence_estimate(T_a, v, p, KIN4, drop)
    got = ode3.fuel_residence_time(T_a, v, p, KIN4, drop)
    assert np.isclose(got[1], drag[1], rtol = 1e-9) and got[2] >= drag[2], (got, drag)


def test_log_gas_time_form():
    """With t_g_form "log", the clock window is t_g0 / (1 + b ln(1 + U / U_ref)) and ignores u0 and L_g."""
    scenario = ode3.scenario_with_defaults({"t_g_form": "log", "t_g0_s": 0.5, "t_g_log_coef": 2.0})
    expected = 0.5 / (1.0 + 2.0 * np.log1p(VELOCITIES / 0.3048))
    assert np.allclose(ode3.gas_time(VELOCITIES, PARAMS, scenario), expected)


def test_default_gas_time_is_the_fitted_log1p_form():
    """The default t_g is t_g0 / (1 + b ln(1 + U / U_ref)) with t_g0 and b from params, and residence_time agrees."""
    scenario = ode3.scenario_with_defaults(None)
    assert scenario["t_g_form"] == "log"
    expected = 0.847 / (1.0 + 0.188 * np.log1p(VELOCITIES / 0.3048))
    assert np.allclose(ode3.gas_time(VELOCITIES, PARAMS_LOG, scenario), expected)
    assert np.allclose(ode3.residence_time(VELOCITIES, PARAMS_LOG), expected)
    assert PARAMS_LOG["u0"] is None and np.isclose(PARAMS_LOG["b_g"], 0.188)


def test_log_form_without_t_g0_is_rejected():
    """Hypot-form parameters (no t_g0 or b) with the default log1p form raise a clear error."""
    try:
        ode3.threshold(T_A, 1.0, P_KPA, PARAMS, KIN4)
    except ValueError:
        return
    raise AssertionError("log1p gas time ran without t_g0 and b")


def test_default_fit_reproduces_parameter_study_d8():
    """Fitting JP-4 location 5 with the defaults gives the parameter study's D8 optimum (t_g0 0.847 s, b 0.188)."""
    frame = pd.read_csv(ode3.TRIALS_DEFAULT)
    result = ode3.fit(ode3.as_arrays(frame), KIN4)
    params = ode3.unpack(result.x)
    assert abs(params["t_g0"] - 0.847) < 0.01 and abs(params["b_g"] - 0.188) < 0.01, params
    assert abs(params["sigma"] - 26.5) < 0.2, params


def test_k_d_override_and_k_ad_multiplier():
    """The k_d override replaces the film-coefficient estimate and the multiplier scales k_ad."""
    base = ode3.scenario_with_defaults(None)
    k_d0, k_ad0 = ode3.drop_rates(np.array([T_A]), np.array([1.0]), np.array([P_KPA]), KIN4, base)
    tuned = ode3.scenario_with_defaults({"k_d": 2.5, "k_ad_multiplier": 4.0})
    k_d1, k_ad1 = ode3.drop_rates(np.array([T_A]), np.array([1.0]), np.array([P_KPA]), KIN4, tuned)
    assert np.isclose(k_d1[0], 2.5) and np.isclose(k_ad1[0], 4.0 * k_ad0[0]) and not np.isclose(k_d0[0], 2.5)


def test_streams_never_hit_the_film_gate():
    """For the report's 10 s streams the film threshold is far below the chemistry threshold."""
    for params, scenario in ((PARAMS_LOG, None), (PARAMS, HYPOT)):
        stage = ode3.stages(900.0, T_A, VELOCITIES, P_KPA, params, KIN4, scenario)
        assert np.all(stage["T_film"] < stage["T_chem"] - 300.0), (stage["T_film"], stage["T_chem"])


def run_all() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"pass  {test.__name__}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL  {test.__name__}: {error}")
    print(f"{len(tests) - failed} of {len(tests)} passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    run_all()
