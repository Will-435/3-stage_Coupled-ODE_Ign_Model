"""Exploratory JP-8 hot-surface heating and induction model.

The kinetic induction constants are transcribed from INSANEDOC Table C-1.
The effective exposure and heating laws are assumptions, not measured values.
"""

from dataclasses import dataclass
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, least_squares


# INSANEDOC Table C-1 and Appendix D, overall second-order reaction.
F_MS_ATM2 = 1.68e-8  # tau_chem = f exp(E/RT) / p_atm**2, in milliseconds
E_KCAL_MOL = 37.8
R_KCAL_MOL_K = 0.0019872


@dataclass(frozen=True)
class Conditions:
    air_temp_C: float = (120 - 32) * 5 / 9
    air_pressure_kPa_abs: float = 14.4 * 6.894757293
    # The following are deliberately exposed for sensitivity analysis.
    heat_rate_per_s: float = 0.2
    exposure_at_zero_flow_s: float = 12.0
    velocity_scale_m_s: float = 1.0


def exposure_s(v, c):
    if v < 0:
        raise ValueError("Air velocity must be nonnegative")
    return c.exposure_at_zero_flow_s / (1 + v / c.velocity_scale_m_s)


def gas_temperature_K(t, surface_C, v, c):
    """Exact solution of dT/dt = k_h(v) * (T_surface - T), T(0)=T_air.

    Initial effective-mixture temperature equals air temperature as a hypothesis.
    It is not the measured fuel temperature or a spatially resolved flow field.
    """
    t0 = c.air_temp_C + 273.15
    ts = surface_C + 273.15
    k_eff = c.heat_rate_per_s * (1 + v / c.velocity_scale_m_s)
    return ts + (t0 - ts) * np.exp(-k_eff * t)


def progress_at_exit(v, surface_C, c):
    """Integrate dI/dt = 1/tau_chem(T,p) over effective exposure time."""
    if c.air_pressure_kPa_abs <= 0 or c.heat_rate_per_s <= 0:
        raise ValueError("Pressure and heating rate must be positive")
    tau = exposure_s(v, c)
    x, w = np.polynomial.legendre.leggauss(32)
    t = tau * (x + 1) / 2
    # Higher flow may increase convective heat transfer while reducing exposure.
    # Its shared velocity scale is fitted to the JP-8 stream boundary.
    temperature = gas_temperature_K(t, surface_C, v, c)
    p_atm = c.air_pressure_kPa_abs / 101.325
    inverse_induction_s = p_atm**2 / (F_MS_ATM2 * 1e-3) * np.exp(
        -E_KCAL_MOL / (R_KCAL_MOL_K * temperature)
    )
    return float(tau / 2 * np.dot(w, inverse_induction_s))


def threshold_C(v, c, lo_C=250, hi_C=1200):
    """Solve I(exposure)=1. NaN means no root inside the chosen search range."""
    f = lambda surface: progress_at_exit(v, surface, c) - 1
    if f(lo_C) * f(hi_C) > 0:
        return float("nan")
    return brentq(f, lo_C, hi_C)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--air-temp", type=float, default=Conditions.air_temp_C)
    parser.add_argument("--pressure", type=float, default=Conditions.air_pressure_kPa_abs)
    parser.add_argument("--heat-rate", type=float, default=0.2)
    parser.add_argument("--exposure-zero", type=float, default=12)
    parser.add_argument("--velocity-scale", type=float, default=1)
    parser.add_argument("--velocity-max", type=float, default=3.5)
    parser.add_argument("--fit-table9", action="store_true",
                        help="Fit two effective parameters to five JP-8 stream MHSIT points")
    args = parser.parse_args()
    c = Conditions(args.air_temp, args.pressure, args.heat_rate,
                   args.exposure_zero, args.velocity_scale)
    if args.velocity_max <= 0 or c.exposure_at_zero_flow_s <= 0 or c.velocity_scale_m_s <= 0:
        parser.error("Time and velocity scales must be positive")
    points = []
    if args.fit_table9:
        with Path(__file__).with_name("jp8_table9_stream.csv").open(newline="") as file:
            points = list(csv.DictReader(file))
        fit_rows = [row for row in points if row["split"] == "fit"]
        v_fit = np.array([float(row["velocity_ft_s"]) * 0.3048 for row in fit_rows])
        y_fit = np.array([(float(row["mhsit_F"]) - 32) * 5 / 9 for row in fit_rows])

        def residuals(z):
            candidate = Conditions(args.air_temp, args.pressure, np.exp(z[0]),
                                   args.exposure_zero, np.exp(z[1]))
            return np.array([threshold_C(v, candidate) for v in v_fit]) - y_fit

        result = least_squares(residuals, np.log([0.2, 1.0]),
                               bounds=(np.log([0.002, 0.1]), np.log([5.0, 100.0])),
                               max_nfev=120)
        if not result.success or not np.all(np.isfinite(result.fun)):
            raise RuntimeError("Could not fit the JP-8 boundary")
        c = Conditions(args.air_temp, args.pressure, np.exp(result.x[0]),
                       args.exposure_zero, np.exp(result.x[1]))
    velocities = np.linspace(0, args.velocity_max, 81)
    thresholds = np.array([threshold_C(v, c) for v in velocities])
    plt.figure(figsize=(8, 5))
    plt.plot(velocities, thresholds, label="Model boundary: I = 1")
    if points:
        for split, marker in [("fit", "o"), ("holdout", "s")]:
            rows = [row for row in points if row["split"] == split]
            plt.scatter([float(row["velocity_ft_s"]) * 0.3048 for row in rows],
                        [(float(row["mhsit_F"]) - 32) * 5 / 9 for row in rows],
                        marker=marker, label=f"Table 9 {split} points", zorder=3)
    plt.xlabel("Air velocity (m/s)")
    plt.ylabel("Duct temperature (°C)")
    plt.title("JP-8 stream, location 5 — exploratory ODE boundary")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    path = Path(__file__).with_name("jp8_ode_curve.png")
    plt.savefig(path, dpi=170)
    print("Assumed conditions:", c)
    if points:
        print("Calibration: Table 9, first five unbaffled JP-8 stream points;")
        print("last two are held out. MHSIT is method-dependent, not an exact I=1 boundary.")
        holdout_errors = []
        for row in points:
            speed = float(row["velocity_ft_s"]) * 0.3048
            observed = (float(row["mhsit_F"]) - 32) * 5 / 9
            predicted = threshold_C(speed, c)
            print(f"  {row['split']:7} {speed:.2f} m/s: "
                  f"observed {observed:.1f} °C, predicted {predicted:.1f} °C, "
                  f"error {predicted-observed:+.1f} °C")
            if row["split"] == "holdout":
                holdout_errors.append(predicted-observed)
        print(f"Holdout mean absolute error: {np.mean(np.abs(holdout_errors)):.1f} °C "
              "(two points only; not independent engine validation)")
    print("JP-8 induction parameters: f=1.68e-8 ms/atm², E=37.8 kcal/mol")
    for v in [0, 0.5, 1, 2, 3]:
        if v <= args.velocity_max:
            print(f"v={v:>3} m/s: boundary={threshold_C(v, c):.1f} °C")
    print("Output:", path)
    print("Exploratory only. Exposure time fixed arbitrarily; parameters are not uniquely identified.")


if __name__ == "__main__":
    main()
