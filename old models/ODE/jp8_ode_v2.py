"""Exploratory JP-8 stream heating/induction model with explicit length.

This is a conditional model, not a measured local-flow or evaporation model.
The effective path length is a scenario parameter, not a JP-8 location-5 measurement.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from sklearn.metrics import confusion_matrix, roc_auc_score

from jp8_ode import E_KCAL_MOL, F_MS_ATM2, R_KCAL_MOL_K

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Parameters:
    length_m: float = 22.5 * 0.0254  # Report Appendix D: projected high-realism length for spray analysis.
    local_speed_floor_m_s: float = 0.4  # Effective local flow/mixing speed at zero *ventilation* speed.
    heat_rate_s_inv: float = 2.0       # Effective heating rate at zero ventilation.
    heating_velocity_scale_m_s: float = 1.0
    heating_exponent: float = 0.5       # Fixed hypothesis: heat transfer may increase with flow.


def residence_s(v_m_s, params):
    if v_m_s < 0 or params.length_m <= 0 or params.local_speed_floor_m_s <= 0:
        raise ValueError("Velocity must be nonnegative; length and local speed must be positive")
    local_speed = np.hypot(v_m_s, params.local_speed_floor_m_s)
    return params.length_m / local_speed


def heating_rate_s_inv(v_m_s, params):
    return params.heat_rate_s_inv * (1 + v_m_s / params.heating_velocity_scale_m_s) ** params.heating_exponent


def state_at_exit(v_m_s, duct_C, air_C, pressure_kPa_abs, params):
    """Solve dT/dt=k(Tduct-T); dI/dt=1/tau_chem(T,p), T(0)=Tair, I(0)=0.

    Exact T(t), and Gauss-Legendre numerical integration for I(t). The
    temperature is an effective reactive mixture temperature, not a measured
    JP-8 liquid-film, droplet, or flame temperature.
    """
    if pressure_kPa_abs <= 0 or params.heat_rate_s_inv <= 0:
        raise ValueError("Pressure and heating rate must be positive")
    duration = residence_s(v_m_s, params)
    heat = heating_rate_s_inv(v_m_s, params)
    t_nodes, weights = np.polynomial.legendre.leggauss(48)
    times = (t_nodes + 1) * duration / 2
    gas_K = duct_C + 273.15 + (air_C - duct_C) * np.exp(-heat * times)
    p_atm = pressure_kPa_abs / 101.325
    inv_tau_s = p_atm**2 / (F_MS_ATM2 * 1e-3) * np.exp(
        -E_KCAL_MOL / (R_KCAL_MOL_K * gas_K))
    progress = duration / 2 * np.dot(weights, inv_tau_s)
    exit_C = duct_C + (air_C - duct_C) * np.exp(-heat * duration)
    return float(exit_C), float(progress)


def threshold_C(v_m_s, air_C, pressure_kPa_abs, params):
    f = lambda duct_C: state_at_exit(v_m_s, duct_C, air_C, pressure_kPa_abs, params)[1] - 1
    if f(200) >= 0 or f(1200) <= 0:
        return float("nan")
    return float(brentq(f, 200, 1200, xtol=1e-5))


def fit_summary(table, length_m):
    rows = table[table.split.eq("fit")]
    velocities = rows.velocity_ft_s.to_numpy() * 0.3048
    targets = (rows.mhsit_F.to_numpy() - 32) * 5 / 9
    air_C = (120 - 32) * 5 / 9
    pressure = 14.4 * 6.894757293

    def build(z):
        return Parameters(length_m=length_m, local_speed_floor_m_s=np.exp(z[0]),
                          heat_rate_s_inv=np.exp(z[1]))

    def residual(z):
        params = build(z)
        return np.array([threshold_C(v, air_C, pressure, params) for v in velocities]) - targets

    result = least_squares(residual, np.log([0.4, 2]),
                           bounds=(np.log([0.02, 0.02]), np.log([20, 500])),
                           max_nfev=100)
    if not result.success or not np.isfinite(result.fun).all():
        raise RuntimeError("Threshold fit failed")
    return build(result.x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length-m", type=float, default=Parameters.length_m,
                        help="Scenario effective heated path length; default 22.5 in from report spray analysis")
    parser.add_argument("--air-temp-F", type=float, default=120)
    parser.add_argument("--pressure-psia", type=float, default=14.4)
    parser.add_argument("--velocity-ft-s", type=float, default=2)
    parser.add_argument("--duct-temp-F", type=float, default=1200)
    args = parser.parse_args()
    if args.length_m <= 0 or args.pressure_psia <= 0 or args.velocity_ft_s < 0:
        parser.error("length and absolute pressure must be positive; velocity nonnegative")
    table = pd.read_csv(ROOT / "jp8_table9_stream.csv")
    # Calibration conditions are those associated with the source Table 9.
    params = fit_summary(table, args.length_m)
    air_C = (args.air_temp_F - 32) * 5 / 9
    p_kPa_abs = args.pressure_psia * 6.894757293
    v = np.linspace(0, 11 * 0.3048, 90)
    y = np.array([threshold_C(speed, air_C, p_kPa_abs, params) for speed in v])
    reference_air_C = (120 - 32) * 5 / 9
    reference_p_kPa = 14.4 * 6.894757293
    table["predicted_C"] = [threshold_C(vel * 0.3048, reference_air_C, reference_p_kPa, params)
                            for vel in table.velocity_ft_s]
    table["measured_C"] = (table.mhsit_F - 32) * 5 / 9
    table["residual_C"] = table.predicted_C - table.measured_C
    table.to_csv(ROOT / "jp8_ode_v2_table9_comparison.csv", index=False)
    example_v = args.velocity_ft_s * 0.3048
    example_duct = (args.duct_temp_F - 32) * 5 / 9
    example_exit_C, example_progress = state_at_exit(example_v, example_duct, air_C, p_kPa_abs, params)
    example = {"ventilation_velocity_ft_s": args.velocity_ft_s,
               "duct_temperature_F": args.duct_temp_F,
               "effective_residence_s": residence_s(example_v, params),
               "effective_exit_temperature_C": example_exit_C,
               "induction_progress_I": example_progress,
               "I_equals_1_boundary_C": threshold_C(example_v, air_C, p_kPa_abs, params)}
    # Diagnostic on source Appendix A trial records; this is NOT independent
    # of Table 9 because the summary may be derived from the same trials.
    trials = pd.read_csv(ROOT / "jp8_trials_review.csv")
    scores = np.array([state_at_exit(r.air_velocity_ft_s * 0.3048,
                       (r.duct_temp_F - 32) * 5 / 9, (r.air_temp_F - 32) * 5 / 9,
                       r.air_pressure_psia * 6.894757293, params)[1]
                       for r in trials.itertuples()])
    tn, fp, fn, tp = confusion_matrix(trials.fire, scores >= 1).ravel()
    trial_diagnostic = {"n": len(trials), "fires": int(trials.fire.sum()),
                        "roc_auc_for_I": float(roc_auc_score(trials.fire, scores)),
                        "I_at_least_one": {"true_negative": int(tn), "false_positive": int(fp),
                                           "false_negative": int(fn), "true_positive": int(tp)}}
    sensitivity = {}
    for multiplier in [0.5, 1.0, 2.0]:
        scenario = Parameters(length_m=params.length_m * multiplier,
                              local_speed_floor_m_s=params.local_speed_floor_m_s,
                              heat_rate_s_inv=params.heat_rate_s_inv)
        sensitivity[f"length_x{multiplier:g}"] = threshold_C(2 * 0.3048, reference_air_C,
                                                             reference_p_kPa, scenario)
    report = {"parameters": params.__dict__,
              "conditions": {"air_temperature_C": air_C, "pressure_kPa_abs": p_kPa_abs},
              "example_prediction": example, "appendix_trial_diagnostic": trial_diagnostic,
              "length_sensitivity_boundary_at_2_ft_s_C": sensitivity,
              "fit_points": 5, "diagnostic_points": 2,
              "fit_mae_C": float(table.loc[table.split.eq("fit"), "residual_C"].abs().mean()),
              "diagnostic_mae_C": float(table.loc[table.split.eq("holdout"), "residual_C"].abs().mean()),
              "notes": ["The 22.5-inch length in Appendix D concerns projected high-realism spray heating, not measured JP-8 stream location-5 residence path.",
                        "The local speed floor and heating rate are jointly calibrated and not independently identifiable.",
                        "Table 9 is a report-defined MHSIT summary, not a measured deterministic I=1 threshold.",
                        "Appendix A injection trials and Table 9 may overlap; the two diagnostic points are not independent validation.",
                        "The model excludes film boiling, fuel temperature, mixing, geometry, stochasticity and local-velocity measurements."]}
    (ROOT / "jp8_ode_v2_results.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.plot(v, y, label="ODE v2: I = 1 (scenario length)", lw=2.4)
    if args.air_temp_F == 120 and args.pressure_psia == 14.4:
        for split, marker in [("fit", "o"), ("holdout", "s")]:
            part = table[table.split.eq(split)]
            ax.scatter(part.velocity_ft_s * 0.3048, part.measured_C,
                       marker=marker, label=f"Report MHSIT ({split})", zorder=3)
    ax.set(xlabel="Ventilation air velocity (m/s)", ylabel="Reported duct temperature (°C)",
           title="JP-8 stream, location 5: explicit-length ODE prototype")
    ax.grid(alpha=.25)
    ax.legend()
    fig.text(.1, .012, "L=0.5715 m is a scenario proxy from the report's spray analysis, not a measured stream path.\n"
             "MHSIT and I=1 have different definitions; Table 9 points are not independent engine validation.", fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(ROOT / "jp8_ode_v2_curve.png", dpi=180)
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
