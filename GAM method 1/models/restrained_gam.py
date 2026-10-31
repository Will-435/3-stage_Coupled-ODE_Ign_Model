"""Restrained binomial GAM, fitted directly to real binary ignition outcomes.

Theory: logit(p) = intercept + beta_T*Ts + f_V(V) + f_A(Tair) + f_P(log P)
                  + fluid and apparatus/leak-scenario effects.
Each f is a centred cubic B-spline with four knots. Its penalty is lambda times
the squared second differences of its coefficients, plus a small ridge term.
The surface-temperature coefficient is linear and positive; the nonlinear
environmental terms change the conditional transition location. This deliberately
restrains complexity and permits non-monotone airflow effects.

Run: python restrained_gam.py [--fluid JP-8] [--bootstrap 100]
"""
import pandas as pd
from scipy.special import expit
from model_common import (arguments, load_and_split, choose_penalty, fit_penalised,
                          curve_grid, day_bootstrap, save_outputs)


def main():
    args = arguments(__doc__, "gam").parse_args()
    _, train, test, metadata = load_and_split(args)
    strength, cv = choose_penalty(train, gam=True)
    cv.to_csv(args.output / "penalty_selection.csv", index=False)
    design, beta = fit_penalised(train, strength, gam=True)
    grid, neighbours = curve_grid(train)
    draws = day_bootstrap(train, grid, strength, True, args.bootstrap, args.seed, design)
    pd.DataFrame({"basis_term": design.names, "coefficient": beta}).to_csv(args.output / "coefficients.csv", index=False)
    metadata.update({"selected_penalty": strength, "knots_per_smooth": 4,
                     "surface_temperature_monotone": True, "bootstrap_replicates": args.bootstrap,
                     "bootstrap_scope": "Whole training days, conditional on chosen penalty, knots and feature map."})
    save_outputs(args, "Restrained binomial GAM", train, test, metadata,
                 expit(design.transform(test) @ beta), grid,
                 expit(design.transform(grid) @ beta), neighbours, draws,
                 "95% whole-day bootstrap interval" if draws is not None else None)


if __name__ == "__main__":
    main()
