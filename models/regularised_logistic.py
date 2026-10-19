"""Regularised logistic baseline for binary ignition trials.

Theory: logit(p_i) = beta_0 + beta_T * standardised(Ts_i) + beta_x' x_i.
Fit by minimising Bernoulli negative log likelihood + lambda/2 * ||beta||^2.
The intercept is unpenalised. beta_T >= 0 encodes the chosen monotone regime.
Fluid and apparatus/leak scenario have fixed categorical effects. Choose lambda
by grouped cross-validation inside the training data. Resample whole test days
for approximate uncertainty; no new experimental observations are generated.

Run: python regularised_logistic.py [--fluid JP-8] [--bootstrap 100]
"""
import pandas as pd
from scipy.special import expit
from model_common import (arguments, load_and_split, choose_penalty, fit_penalised,
                          curve_grid, day_bootstrap, save_outputs)


def main():
    args = arguments(__doc__, "logistic").parse_args()
    _, train, test, metadata = load_and_split(args)
    strength, cv = choose_penalty(train, gam=False)
    cv.to_csv(args.output / "penalty_selection.csv", index=False)
    design, beta = fit_penalised(train, strength, gam=False)
    grid, neighbours = curve_grid(train)
    draws = day_bootstrap(train, grid, strength, False, args.bootstrap, args.seed, design)
    pd.DataFrame({"term": design.names, "coefficient_log_odds": beta}).to_csv(args.output / "coefficients.csv", index=False)
    metadata.update({"selected_penalty": strength, "surface_temperature_monotone": True,
                     "bootstrap_replicates": args.bootstrap,
                     "bootstrap_scope": "Whole training days, conditional on chosen penalty and feature map."})
    save_outputs(args, "Regularised logistic", train, test, metadata,
                 expit(design.transform(test) @ beta), grid,
                 expit(design.transform(grid) @ beta), neighbours, draws,
                 "95% whole-day bootstrap interval" if draws is not None else None)


if __name__ == "__main__":
    main()
