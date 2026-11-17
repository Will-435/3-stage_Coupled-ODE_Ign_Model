"""Bayesian hierarchical ignition-threshold model with actual NUTS sampling.

Theory: Y_i ~ Bernoulli(logistic((t_i - mu_i)/width)).
t_i=(surface temperature in C - 550)/100. mu_i is a threshold location,
with partially pooled fluid offsets, environmental/scenario effects and a
random experimental-day effect. The positive shared width describes ignition
variability, while posterior uncertainty describes uncertainty in parameters.
New-day predictions integrate over a new random day effect, rather than using
the held-out day's outcomes to estimate it.

Run: python bayesian_hierarchical.py
Defaults: four chains, 1,000 warmup and 1,000 retained draws per chain.
An optional bounded temperature-error sensitivity model uses quadrature;
the reported experimental allowance is not assumed to be a Gaussian SD.
"""
from pathlib import Path
import json
import os
import tempfile
os.environ.setdefault("PYTENSOR_FLAGS", f"compiledir={Path(tempfile.gettempdir()) / 'mdm-pytensor'}")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "mdm-numba"))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from model_common import arguments, load_and_split, curve_grid, save_outputs, ENV


def main():
    parser = arguments(__doc__, "bayesian")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=.95)
    parser.add_argument("--temperature-error-c", type=float, default=0,
                        help="Sensitivity assumption: uniform +/- error in C, integrated by quadrature")
    args = parser.parse_args()
    if args.draws < 50 or args.tune < 50 or args.chains < 2 or args.temperature_error_c < 0:
        parser.error("Use >=50 draws/warmup, >=2 chains and a non-negative temperature-error allowance.")
    import pymc as pm
    import arviz as az
    import pytensor.tensor as pt

    _, train, test, metadata = load_and_split(args)
    grid, neighbours = curve_grid(train)
    fluids = sorted(train.fluid_type.unique())
    fluid_map = {fluid: index for index, fluid in enumerate(fluids)}
    days = sorted(train.test_group.unique())
    day_map = {day: index for index, day in enumerate(days)}
    f = train.fluid_type.map(fluid_map).to_numpy()
    d = train.test_group.map(day_map).to_numpy()
    scaler = StandardScaler().fit(train[ENV])
    environment = scaler.transform(train[ENV])
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False).fit(train[["scenario"]])
    scenario = encoder.transform(train[["scenario"]])
    ts = (train.surface_temp_C.to_numpy() - 550) / 100
    nodes, weights = np.polynomial.legendre.leggauss(9)
    error_nodes = nodes * args.temperature_error_c / 100
    weights = weights / 2
    coords = {"fluid": fluids, "day": days, "environment": ENV,
              "scenario_term": encoder.get_feature_names_out(["scenario"]).tolist()}
    with pm.Model(coords=coords) as model:
        # Priors refer to 100 C threshold units, except dimensionless log width.
        mu0 = pm.Normal("mu0", 0, 1.5)
        tau_fluid = pm.HalfNormal("tau_fluid", 1)
        z_fluid = pm.Normal("z_fluid", 0, 1, dims="fluid")
        fluid_offset = pm.Deterministic("fluid_offset", tau_fluid * (z_fluid - pt.mean(z_fluid)), dims="fluid")
        beta_env = pm.Normal("beta_env", 0, .75, dims="environment")
        beta_scenario = pm.Normal("beta_scenario", 0, .75, dims="scenario_term")
        tau_day = pm.HalfNormal("tau_day", .35)
        z_day = pm.Normal("z_day", 0, 1, dims="day")
        day_offset = tau_day * z_day
        # A median prior width of 25 C; sensitivity to this prior matters in sparse groups.
        width = pm.LogNormal("width", np.log(.25), .6)
        mu = mu0 + fluid_offset[f] + pt.dot(environment, beta_env) + pt.dot(scenario, beta_scenario) + day_offset[d]
        if args.temperature_error_c:
            p = pt.sum(pm.math.sigmoid((ts[:, None] + error_nodes[None, :] - mu[:, None]) / width) * weights, axis=1)
            pm.Bernoulli("fire", p=p, observed=train.ignition.to_numpy())
        else:
            pm.Bernoulli("fire", logit_p=(ts - mu) / width, observed=train.ignition.to_numpy())
        inference = pm.sample(draws=args.draws, tune=args.tune, chains=args.chains,
                              cores=1, target_accept=args.target_accept, random_seed=args.seed,
                              return_inferencedata=True, progressbar=True)
    names = ["mu0", "tau_fluid", "fluid_offset", "beta_env", "beta_scenario", "tau_day", "width"]
    summary = az.summary(inference, var_names=names, ci_prob=.95, ci_kind="hdi")
    summary.to_csv(args.output / "posterior_summary.csv")
    inference.to_netcdf(args.output / "posterior.nc")
    posterior = inference.posterior.ds.stack(sample=("chain", "draw"))
    samples = posterior.sizes["sample"]
    get = lambda name: posterior[name].transpose("sample", ...).values
    generator = np.random.default_rng(args.seed)

    def predict(frame):
        f_index = frame.fluid_type.map(fluid_map).to_numpy()
        base = (get("mu0")[:, None] + get("fluid_offset")[:, f_index]
                + get("beta_env") @ scaler.transform(frame[ENV]).T
                + get("beta_scenario") @ encoder.transform(frame[["scenario"]]).T)
        # One new day offset per posterior draw and group, shared by its observations.
        groups, group_index = np.unique(frame.test_group, return_inverse=True)
        offsets = generator.normal(size=(samples, len(groups))) * get("tau_day")[:, None]
        mu = base + offsets[:, group_index]
        temperature = (frame.surface_temp_C.to_numpy() - 550) / 100
        if args.temperature_error_c:
            probability = sum(weight * expit((temperature[None, :] + node - mu) / get("width")[:, None])
                              for node, weight in zip(error_nodes, weights))
        else:
            probability = expit((temperature[None, :] - mu) / get("width")[:, None])
        return probability

    test_draws = predict(test)
    grid_draws = predict(grid)
    divergences = int(inference.sample_stats.diverging.sum())
    rhat = float(az.rhat(inference, var_names=names).ds.to_array().max())
    ess = float(az.ess(inference, var_names=names, method="bulk").ds.to_array().min())
    converged = divergences == 0 and rhat <= 1.01 and ess >= 400
    diagnostic = {"divergences": divergences, "maximum_rhat": rhat,
                  "minimum_bulk_ess": ess, "diagnostics_pass": converged,
                  "criterion": "No divergences, R-hat <=1.01 and bulk ESS >=400."}
    (args.output / "sampling_diagnostics.json").write_text(json.dumps(diagnostic, indent=2))
    metadata.update({"draws_per_chain": args.draws, "warmup_per_chain": args.tune,
                     "chains": args.chains, "temperature_error_C": args.temperature_error_c,
                     "prediction": "New experimental day, marginal over random day effect.",
                     "sampling_diagnostics": diagnostic, "surface_temperature_monotone": True})
    save_outputs(args, "Bayesian hierarchical threshold", train, test, metadata,
                 test_draws.mean(axis=0), grid, grid_draws.mean(axis=0), neighbours,
                 grid_draws, "95% posterior interval including new-day variability")
    # Separate probability uncertainty from binary predictive outcomes.
    pred = pd.read_csv(args.output / "heldout_predictions.csv")
    pred["lower_95"] = np.quantile(test_draws, .025, axis=0)
    pred["upper_95"] = np.quantile(test_draws, .975, axis=0)
    pred.to_csv(args.output / "heldout_predictions.csv", index=False)
    if not converged:
        print("SAMPLING DIAGNOSTICS NEED ATTENTION: increase warmup/draws or revise the model before interpreting intervals.")
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
