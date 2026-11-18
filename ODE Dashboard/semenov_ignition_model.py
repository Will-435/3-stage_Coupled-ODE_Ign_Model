"""
Semenov parcel model for hot surface ignition (MDM3, Rolls-Royce MHSIT project)
================================================================================

What this script does
---------------------
It models one well-mixed parcel of fuel vapour and air sitting next to a hot
duct. The fuel is treated as a gas (group assumption), and fuel use-up before
ignition is ignored, which leaves a single ODE for the parcel temperature:

    dT/dt = G0 * exp(-E / (R * T))  -  k * (T - T0)

    T     parcel temperature (K)
    t     time (s)
    G0    maximum heating rate from the reaction (K/s)
    E     effective activation energy (J/mol)
    R     universal gas constant, 8.314 J/(mol K)
    k     total heat exchange rate, k = k_s + k_a (1/s)
    k_s   heating rate constant from the duct surface (1/s)
    k_a   cooling rate constant to the air (1/s). Grows with air velocity U
    T0    temperature the parcel settles at with no reaction (K),
          T0 = (k_s * T_s + k_a * T_a) / k
    T_s   duct surface temperature (K)
    T_a   air temperature (K)

MHSIT is the lowest T_s at which the parcel temperature runs away.

Methods used (from Scientific Computing and Optimisation)
---------------------------------------------------------
1. Explicit (forward) Euler, Week 1:
       T[n+1] = T[n] + dt * f(T[n])
2. Implicit (backward) Euler, Week 3, with Newton's method, Week 2, at each step:
       solve  g(X) = X - T[n] - dt * f(X) = 0  for X = T[n+1]
       Newton update  X <- X - g(X) / g'(X),   g'(X) = 1 - dt * f'(X)
3. Validation, Weeks 1 to 3:
       - convergence against an exact solution (the no-reaction case,
         T(t) = T0 + (T_init - T0) * exp(-k t)). Error should halve when dt halves
       - stability check: explicit Euler on the no-reaction case blows up when
         dt > 2 / k, implicit Euler does not
       - the numerical MHSIT (bisection on T_s) against the closed-form
         Lambert W result

PARAMETER VALUES ARE ILLUSTRATIVE PLACEHOLDERS, NOT FITTED TO THE 1988 DATA.
They were chosen only so the threshold lands at a plausible temperature
(about 740 K at 1 m/s). E, G0 and the heat transfer constants must be fitted
per fluid before any number from this script is used.

Run:  python3 semenov_ignition_model.py
Figures are written to a "figures" folder next to this file.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.special import lambertw


# ---------------------------------------------------------------------------
# Parameters (illustrative placeholders)
# ---------------------------------------------------------------------------

R_GAS = 8.314          # universal gas constant, J/(mol K)

PARAMS = {
    "E": 1.25e5,       # effective activation energy, J/mol (E / R is about 15,000 K)
    "G0": 1.0e13,      # maximum reaction heating rate, K/s
    "k_s": 8.0,        # heating rate constant from the duct, 1/s
    "k_a_ref": 4.0,    # cooling rate constant to the air at U_ref, 1/s
    "U_ref": 1.0,      # reference air velocity, m/s
    "n_U": 0.5,        # velocity exponent. Laminar forced convection gives about 0.5
    "T_a": 300.0,      # air temperature, K
    "L": 0.3,          # length of the hot region, m (sets residence time L / U)
}

T_RUNAWAY = 1500.0     # if the parcel passes this temperature (K) we call it ignition

FT_PER_S_TO_M_PER_S = 0.3048

FIGURE_DIR = Path(__file__).resolve().parent / "figures"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def cooling_rate(U, params):
    """k_a(U) = k_a_ref * (U / U_ref) ** n_U, the cooling rate to the air (1/s)."""
    return params["k_a_ref"] * (U / params["U_ref"]) ** params["n_U"]


def settle_temperature(T_s, U, params):
    """T0 = (k_s T_s + k_a T_a) / k, the no-reaction settling temperature (K)."""
    k_s = params["k_s"]
    k_a = cooling_rate(U, params)
    return (k_s * T_s + k_a * params["T_a"]) / (k_s + k_a)


def rhs(T, T_s, U, params):
    """f(T) = G0 exp(-E / R T) - k (T - T0), the right-hand side of the ODE (K/s)."""
    k = params["k_s"] + cooling_rate(U, params)
    T0 = settle_temperature(T_s, U, params)
    return params["G0"] * np.exp(-params["E"] / (R_GAS * T)) - k * (T - T0)


def rhs_derivative(T, T_s, U, params):
    """f'(T) = G0 (E / R T^2) exp(-E / R T) - k, used by Newton's method (1/s)."""
    k = params["k_s"] + cooling_rate(U, params)
    E = params["E"]
    return params["G0"] * E / (R_GAS * T ** 2) * np.exp(-E / (R_GAS * T)) - k


# ---------------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------------

def explicit_euler(T_init, T_s, U, params, dt, t_max):
    """
    Forward Euler: T[n+1] = T[n] + dt * f(T[n]).

    Arrays are pre-allocated (Week 1 advice). The run stops early if the
    temperature passes T_RUNAWAY or stops being finite.

    Returns times t, temperatures T, and the ignition time (None if no ignition).
    """
    n_steps = int(round(t_max / dt))
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    T = np.empty(n_steps + 1)
    T[0] = T_init

    for n in range(n_steps):
        T[n + 1] = T[n] + dt * rhs(T[n], T_s, U, params)
        if not np.isfinite(T[n + 1]) or T[n + 1] > T_RUNAWAY:
            return t[: n + 2], T[: n + 2], t[n + 1]

    return t, T, None


def implicit_euler(T_init, T_s, U, params, dt, t_max, newton_tol = 1e-10, newton_max_iter = 50):
    """
    Backward Euler: solve X - T[n] - dt * f(X) = 0 for X = T[n+1] at every step,
    using Newton's method with the old value as the starting guess.

    Newton can fail once runaway starts. The implicit equation X - dt f(X) = T[n]
    stops having a root near T[n] when the reaction heating grows faster than
    1 / dt can absorb. If that happens while the parcel is heating (f(T[n]) > 0)
    the step is treated as ignition. Any other Newton failure is reported.

    A Newton step that jumps past T_RUNAWAY is also treated as ignition, because
    the implicit equation can have a spurious far-away root during runaway.

    Returns times t, temperatures T, the ignition time (None if no ignition)
    and a flag that is True if Newton failed for a reason other than runaway.
    """
    n_steps = int(round(t_max / dt))
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    T = np.empty(n_steps + 1)
    T[0] = T_init

    for n in range(n_steps):
        X = T[n]
        converged = False
        for _ in range(newton_max_iter):
            g = X - T[n] - dt * rhs(X, T_s, U, params)
            g_prime = 1.0 - dt * rhs_derivative(X, T_s, U, params)
            step = g / g_prime
            X = X - step
            if not np.isfinite(X):
                break
            if abs(step) < newton_tol * max(1.0, abs(X)):
                converged = True
                break

        if not converged:
            if rhs(T[n], T_s, U, params) > 0.0:
                return t[: n + 1], T[: n + 1], t[n], False
            return t[: n + 1], T[: n + 1], None, True

        T[n + 1] = X
        if T[n + 1] > T_RUNAWAY:
            return t[: n + 2], T[: n + 2], t[n + 1], False

    return t, T, None, False


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

def mhsit_closed_form(U, params):
    """
    Semenov criterion solved with the Lambert W function.

    Criterion:  (G0 E / (k R T0^2)) exp(-E / R T0) = 1 / e
    With u = E / (R T0) it becomes  u^2 exp(-u) = C,  C = k E / (e G0 R),
    so  u = -2 W_{-1}(-sqrt(C) / 2),  T0 = E / (R u),
    and MHSIT  T_s* = (k T0 - k_a T_a) / k_s.

    This assumes the parcel can stay near the duct for ever (no residence limit).
    """
    k_s = params["k_s"]
    k_a = cooling_rate(U, params)
    k = k_s + k_a
    E = params["E"]
    C = k * E / (np.e * params["G0"] * R_GAS)
    u = -2.0 * lambertw(-0.5 * np.sqrt(C), k = -1).real
    T0_crit = E / (R_GAS * u)
    return (k * T0_crit - k_a * params["T_a"]) / k_s


def mhsit_exact_tangency(U, params):
    """
    Semenov threshold without the T close to T0 approximation.

    At the threshold the heat gain curve just touches the heat loss line:
        G0 exp(-E / R T) = k (T - T0)            (equal values)
        G0 (E / R T^2) exp(-E / R T) = k         (equal slopes)
    Dividing gives T - T0 = R T^2 / E. Substituting back leaves one equation
    in T, solved here with Brent's method (a bracketed root finder).
    """
    k_s = params["k_s"]
    k_a = cooling_rate(U, params)
    k = k_s + k_a
    E = params["E"]
    G0 = params["G0"]

    def tangency_residual(T):
        return G0 * np.exp(-E / (R_GAS * T)) - k * R_GAS * T ** 2 / E

    T_touch = brentq(tangency_residual, 300.0, 2000.0)
    T0_crit = T_touch - R_GAS * T_touch ** 2 / E
    return (k * T0_crit - k_a * params["T_a"]) / k_s


def ignites(T_s, U, params, T_init, dt, t_limit, method = "explicit"):
    """True if the parcel passes T_RUNAWAY before t_limit seconds."""
    if method == "explicit":
        _, _, t_ig = explicit_euler(T_init, T_s, U, params, dt, t_limit)
    else:
        _, _, t_ig, failed = implicit_euler(T_init, T_s, U, params, dt, t_limit)
        if failed:
            raise RuntimeError("Newton failed inside implicit Euler, reduce dt")
    return t_ig is not None


def mhsit_numerical(U, params, T_init, dt, t_limit, T_low = 400.0, T_high = 1400.0, tol = 0.25, method = "explicit"):
    """
    Bisection on the duct temperature T_s: the lowest T_s that ignites
    within t_limit seconds. Tolerance tol is in kelvin.
    """
    if ignites(T_low, U, params, T_init, dt, t_limit, method):
        raise ValueError("T_low already ignites, lower it")
    if not ignites(T_high, U, params, T_init, dt, t_limit, method):
        raise ValueError("T_high does not ignite, raise it")

    while T_high - T_low > tol:
        T_mid = 0.5 * (T_low + T_high)
        if ignites(T_mid, U, params, T_init, dt, t_limit, method):
            T_high = T_mid
        else:
            T_low = T_mid
    return 0.5 * (T_low + T_high)


# ---------------------------------------------------------------------------
# Validation and figures
# ---------------------------------------------------------------------------

def check_convergence(params):
    """
    No-reaction case (G0 = 0) has the exact solution
        T(t) = T0 + (T_init - T0) exp(-k t).
    Halving dt should roughly halve the final error for both Euler methods.
    """
    p = dict(params)
    p["G0"] = 0.0
    T_s, U, T_init, t_end = 700.0, 1.0, 300.0, 0.5
    k = p["k_s"] + cooling_rate(U, p)
    T0 = settle_temperature(T_s, U, p)
    exact = T0 + (T_init - T0) * np.exp(-k * t_end)

    dts = np.array([0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625])
    err_explicit = []
    err_implicit = []
    for dt in dts:
        _, T_e, _ = explicit_euler(T_init, T_s, U, p, dt, t_end)
        _, T_i, _, _ = implicit_euler(T_init, T_s, U, p, dt, t_end)
        err_explicit.append(abs(T_e[-1] - exact))
        err_implicit.append(abs(T_i[-1] - exact))
    err_explicit = np.array(err_explicit)
    err_implicit = np.array(err_implicit)

    slope_explicit = np.polyfit(np.log(dts), np.log(err_explicit), 1)[0]
    slope_implicit = np.polyfit(np.log(dts), np.log(err_implicit), 1)[0]

    fig, ax = plt.subplots(figsize = (6, 4.5))
    ax.loglog(dts, err_explicit, "o-", label = f"Explicit Euler (slope {slope_explicit:.2f})")
    ax.loglog(dts, err_implicit, "s-", label = f"Implicit Euler (slope {slope_implicit:.2f})")
    ax.loglog(dts, err_explicit[0] * dts / dts[0], "k--", alpha = 0.5, label = "First order reference")
    ax.set_xlabel("Time step dt (s)")
    ax.set_ylabel("Error at t = 0.5 s (K)")
    ax.set_title("Convergence against the exact no-reaction solution")
    ax.legend()
    ax.grid(True, which = "both", alpha = 0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "1_convergence.png", dpi = 150)
    plt.close(fig)

    return slope_explicit, slope_implicit


def check_stability(params):
    """
    No-reaction case with dt above and below the explicit limit 2 / k.
    Explicit Euler multiplies the error by (1 - k dt) each step, so it grows
    once k dt > 2. Implicit Euler multiplies by 1 / (1 + k dt), which always shrinks.
    """
    p = dict(params)
    p["G0"] = 0.0
    T_s, U, T_init, t_end = 700.0, 1.0, 300.0, 3.0
    k = p["k_s"] + cooling_rate(U, p)
    dt_limit = 2.0 / k
    T0 = settle_temperature(T_s, U, p)

    fig, ax = plt.subplots(figsize = (6.5, 4.5))
    t_exact = np.linspace(0.0, t_end, 400)
    ax.plot(t_exact, T0 + (T_init - T0) * np.exp(-k * t_exact), "k-", lw = 2, label = "Exact")
    for factor, style in [(0.2, "o-"), (1.1, "^-")]:
        dt = factor * dt_limit
        t_e, T_e, _ = explicit_euler(T_init, T_s, U, p, dt, t_end)
        ax.plot(t_e, T_e, style, ms = 4, label = f"Explicit, dt = {factor} x 2/k")
    t_i, T_i, _, _ = implicit_euler(T_init, T_s, U, p, 1.1 * dt_limit, t_end)
    ax.plot(t_i, T_i, "s--", ms = 4, label = "Implicit, dt = 1.1 x 2/k")
    ax.set_ylim(0, 1400)
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Parcel temperature T (K)")
    ax.set_title(f"Stability: explicit Euler needs dt < 2/k = {dt_limit:.3f} s")
    ax.legend(fontsize = 8)
    ax.grid(True, alpha = 0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "2_stability.png", dpi = 150)
    plt.close(fig)

    return dt_limit


def plot_trajectories(params, T_s_star, U):
    """Parcel temperature for duct temperatures just below and just above MHSIT."""
    fig, ax = plt.subplots(figsize = (6.5, 4.5))
    for offset, colour in [(-10.0, "tab:blue"), (-2.0, "tab:cyan"), (2.0, "tab:orange"), (10.0, "tab:red")]:
        T_s = T_s_star + offset
        t, T, t_ig = explicit_euler(300.0, T_s, U, params, 1e-4, 6.0)
        tag = f"ignites at {t_ig:.2f} s" if t_ig is not None else "settles"
        ax.plot(t, T, color = colour, label = f"T_s = MHSIT {offset:+.0f} K ({tag})")
    ax.set_ylim(250, T_RUNAWAY)
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Parcel temperature T (K)")
    ax.set_title(f"Duct temperature either side of MHSIT = {T_s_star:.1f} K (U = {U} m/s)")
    ax.legend(fontsize = 8)
    ax.grid(True, alpha = 0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "3_trajectories.png", dpi = 150)
    plt.close(fig)


def plot_mhsit_vs_velocity(params):
    """
    MHSIT against air velocity:
      - closed form (no residence limit)
      - numerical, no residence limit (long run), to check the closed form
      - numerical with residence time t_res = L / U, for two starting
        (fluid) temperatures, 25 C and 100 C, matching the kerosene curves
    """
    U_ft = np.array([1.0, 2.0, 4.0, 6.0, 8.0, 11.0])        # 1988 test levels, ft/s
    U = U_ft * FT_PER_S_TO_M_PER_S

    closed = np.array([mhsit_closed_form(u, params) for u in U])
    numerical_long = np.array([
        mhsit_numerical(u, params, 300.0, 1e-3, 30.0) for u in U
    ])
    residence = {}
    for T_init in (298.15, 373.15):
        residence[T_init] = np.array([
            mhsit_numerical(u, params, T_init, 1e-3, params["L"] / u) for u in U
        ])

    fig, ax = plt.subplots(figsize = (6.5, 4.5))
    ax.plot(U_ft, closed, "k-", lw = 2, label = "Closed form (Lambert W), no time limit")
    ax.plot(U_ft, numerical_long, "o", color = "tab:green", label = "Explicit Euler + bisection, no time limit")
    ax.plot(U_ft, residence[298.15], "s--", color = "tab:blue", label = "With residence time L/U, fluid at 25 C")
    ax.plot(U_ft, residence[373.15], "^--", color = "tab:red", label = "With residence time L/U, fluid at 100 C")
    ax.set_xlabel("Air velocity U (ft/s)")
    ax.set_ylabel("MHSIT, T_s* (K)")
    ax.set_title("Illustrative MHSIT vs air velocity (placeholder parameters)")
    ax.legend(fontsize = 8)
    ax.grid(True, alpha = 0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "4_mhsit_vs_velocity.png", dpi = 150)
    plt.close(fig)

    return U_ft, closed, numerical_long, residence


def main():
    FIGURE_DIR.mkdir(exist_ok = True)
    p = PARAMS

    print("1. Convergence against the exact no-reaction solution")
    s_e, s_i = check_convergence(p)
    print(f"   explicit Euler order = {s_e:.3f}, implicit Euler order = {s_i:.3f} (expect about 1)")

    print("2. Stability")
    dt_limit = check_stability(p)
    print(f"   explicit Euler stability limit 2/k = {dt_limit:.4f} s at U = 1 m/s")

    print("3. Threshold at U = 1 m/s")
    U = 1.0
    T_closed = mhsit_closed_form(U, p)
    T_exact = mhsit_exact_tangency(U, p)
    T_explicit = mhsit_numerical(U, p, 300.0, 1e-3, 30.0, tol = 0.05, method = "explicit")
    T_implicit = mhsit_numerical(U, p, 300.0, 1e-3, 30.0, tol = 0.05, method = "implicit")
    print(f"   closed form (Lambert W, T ~ T0 approximation) = {T_closed:.2f} K")
    print(f"   exact tangency condition (Brent root find)    = {T_exact:.2f} K")
    print(f"   explicit Euler + bisection                    = {T_explicit:.2f} K")
    print(f"   implicit Euler + bisection                    = {T_implicit:.2f} K")
    plot_trajectories(p, T_exact, U)

    print("4. MHSIT against velocity (this takes a few seconds)")
    U_ft, closed, numerical_long, residence = plot_mhsit_vs_velocity(p)
    print("   U (ft/s) | closed form | numerical | 25 C, t_res | 100 C, t_res")
    for i in range(len(U_ft)):
        print(f"   {U_ft[i]:7.1f}  | {closed[i]:10.1f}  | {numerical_long[i]:9.1f} |"
              f" {residence[298.15][i]:11.1f} | {residence[373.15][i]:11.1f}")

    print(f"Figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
