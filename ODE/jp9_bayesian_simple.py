"""JP-8 ignition probability: Bayesian logistic regression vs the ODE + probability model.

Both models get a 95% credible band, drawn as sigmoid curves (probability vs duct temperature)
at several air velocities.
"""


import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import jp8_hybrid as ode   
os.chdir(os.path.dirname(os.path.abspath(__file__)))   


# =============================================================================
# SETTINGS
# =============================================================================

data_file = "JP-8_data.csv"
only_stream_location_5 = True    # the ODE model is written for stream injection at location 5
pressure_psia = 14.4             # fixed conditions for the plots
air_temp_f = 120
velocities_ft_s = [0, 2, 4, 6, 8, 10]    # one panel per velocity
interval = (2.5, 97.5)           # 95% credible interval
n_draws = 2000                   # how many plausible versions of each model to sample
logistic_prior_sd = 1.0          # prior on each logistic coefficient: smaller = more shrinkage
ode_prior_sd = np.array([1.0, 1.0, 5.0, 1.0])   # prior sd for the 4 ODE parameters


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# =============================================================================
# 1. LOAD THE DATA
# Read the csv, turn "F" (fire) into 1 and "N" (no fire) into 0, keep the trials the
# ODE model is written for, and convert everything to the metric units the models use.
# =============================================================================


df = pd.read_csv(data_file)
df = df.rename(columns={"fire_ignite": "fire", "vent_air_velocity_ftps": "air_velocity_ft_s",
                        "vent_air_temp_f": "air_temp_F", "vent_air_press_psia": "air_pressure_psia",
                        "duct_temp_f": "duct_temp_F"})

if df["fire"].dtype == object:
    df["fire"] = (df["fire"].str.strip().str.upper() == "F").astype(int)
if only_stream_location_5 and {"release_method", "location"} <= set(df.columns):
    df = df[(df["release_method"] == "stream") & (df["location"] == 5)]
if "special_condition" in df.columns:
    df = df[df["special_condition"] != "baffle test"]      # baffle tests change the airflow
df = df.dropna(subset=["fire", "air_velocity_ft_s", "air_temp_F", "air_pressure_psia", "duct_temp_F"]).copy()

df["air_pressure_kPa_abs"] = df["air_pressure_psia"] * 6.894757
df["air_velocity_m_s"] = df["air_velocity_ft_s"] * 0.3048
df["air_temperature_C"] = (df["air_temp_F"] - 32) * 5 / 9
df["duct_temperature_C"] = (df["duct_temp_F"] - 32) * 5 / 9
print(f"{len(df)} trials, {int(df['fire'].sum())} fires")

inputs = ["air_pressure_kPa_abs", "air_velocity_m_s", "air_temperature_C", "duct_temperature_C"]
x = df[inputs].to_numpy(float)
y = df["fire"].to_numpy(float)
rng = np.random.default_rng(1)


# =============================================================================
# 2. BAYESIAN LOGISTIC REGRESSION
# The model is P(fire) = sigmoid(b0 + b1*pressure + b2*velocity + b3*air temp + b4*duct temp).
# Instead of one set of b values we want the range of plausible ones given the data:
#   a) find the single best set of b values (the peak of the posterior)
#   b) measure how sharply the posterior drops away from that peak (the curvature)
#   c) treat it as a bell curve with that width, and sample plausible b values from it
# Each sample is one plausible version of the model. This is the Laplace approximation.
# =============================================================================

mean, std = x.mean(axis=0), x.std(axis=0)
design = np.column_stack([np.ones(len(x)), (x - mean) / std])         # standardised inputs
precision = np.diag([1 / 3**2] + [1 / logistic_prior_sd**2] * 4)     # the prior: coefficients are probably small


def logistic_neg_log_posterior(w):
    eta = design @ w
    return -np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * w @ precision @ w


def logistic_gradient(w):
    return design.T @ (sigmoid(design @ w) - y) + precision @ w


best = minimize(logistic_neg_log_posterior, np.zeros(5), jac=logistic_gradient, method="BFGS").x
p = sigmoid(design @ best)
covariance = np.linalg.inv(design.T @ (design * (p * (1 - p))[:, None]) + precision)
samples = rng.multivariate_normal(best, covariance, n_draws)

coefs = samples[:, 1:] / std                          # back to raw units (kPa, m/s, deg C)
intercepts = samples[:, 0] - coefs @ mean


def logistic_probability(points):
    """P(fire) for each condition (rows) under each sampled model (columns)."""
    return sigmoid(points @ coefs.T + intercepts)


# =============================================================================
# 3. ODE + PROBABILITY MODEL
# The ODE turns the conditions into a physical "induction progress" number, and a small
# probability layer turns that into P(fire). Four parameters are fitted: the effective local
# flow speed, the heating rate, and the intercept and slope of the probability layer.
# Same idea as above: find the best parameters, measure the curvature numerically, sample.
# =============================================================================

x_ode = ode.make_inputs(df)
low = np.array([b[0] for b in ode.FIT_BOUNDS])
high = np.array([b[1] for b in ode.FIT_BOUNDS])
prior_centre = np.array([ode.INITIAL[0], ode.INITIAL[1], 0.0, 0.0])


def ode_neg_log_posterior(z):
    if np.any(z < low) or np.any(z > high):
        return 1e100                                   # outside the allowed parameter range
    p = np.clip(ode.probability(x_ode, z), 1e-10, 1 - 1e-10)
    log_likelihood = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    log_prior = -0.5 * np.sum(((z - prior_centre) / ode_prior_sd) ** 2)
    return -(log_likelihood + log_prior)


def numerical_curvature(f, point, step=1e-3):
    """Second derivatives of f, found by nudging each parameter up and down."""
    n = len(point)
    h = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * step, np.eye(n)[j] * step
            h[i, j] = (f(point + ei + ej) - f(point + ei - ej)
                       - f(point - ei + ej) + f(point - ei - ej)) / (4 * step**2)
    return (h + h.T) / 2


fit = minimize(ode_neg_log_posterior, np.array(ode.INITIAL, float), method="L-BFGS-B",
               bounds=list(zip(low, high)))
best_z = fit.x
if np.any(best_z - low < 0.01) or np.any(high - best_z < 0.01):
    print("Warning: an ODE parameter is sitting on its bound, so its uncertainty will be unreliable.")

values, vectors = np.linalg.eigh(numerical_curvature(ode_neg_log_posterior, best_z))
print(f"ODE curvature in each direction: {np.round(values, 3)}  (tiny or negative = poorly determined)")
values = np.maximum(values, 1e-8 * np.abs(values).max())       # keep the covariance valid
ode_covariance = vectors @ np.diag(1 / values) @ vectors.T

z_draws = rng.multivariate_normal(best_z, ode_covariance, 10 * n_draws)
z_draws = z_draws[np.all((z_draws >= low) & (z_draws <= high), axis=1)][:n_draws]
if len(z_draws) == 0:
    raise SystemExit("No ODE samples fell inside the parameter bounds: the Gaussian approximation failed.")
print(f"{len(z_draws)} ODE samples kept inside the parameter bounds")

names = ["log local speed", "log heat rate", "probability intercept", "log probability slope"]
for i, name in enumerate(names):
    lo, mid, hi = np.percentile(z_draws[:, i], [interval[0], 50, interval[1]])
    print(f"  {name:24s} best {best_z[i]: .3g}   95% range [{lo: .3g}, {hi: .3g}]")


def ode_probability(points, n=150):
    """P(fire) for each condition (rows) under n sampled ODE parameter sets (columns)."""
    chosen = z_draws[np.linspace(0, len(z_draws) - 1, min(n, len(z_draws))).astype(int)]
    return np.column_stack([ode.probability(points, z) for z in chosen])


# =============================================================================
# 4. PLOT
# For each velocity: compute both models' probabilities over a range of duct temperatures,
# then shade between the 2.5th and 97.5th percentile of the samples (the 95% credible band)
# and draw the median as the line. Nearby trials are overlaid so you can see the data.
# =============================================================================
low_c, high_c = np.percentile(df["duct_temperature_C"], [1, 99])
duct = np.linspace(low_c - 30, high_c + 30, 150)

fig, axes = plt.subplots(1, len(velocities_ft_s), figsize=(3.6 * len(velocities_ft_s), 4.6),
                         sharex=True, sharey=True, squeeze=False)
for ax, v in zip(axes[0], velocities_ft_s):
    points = np.column_stack([np.full(150, pressure_psia * 6.894757), np.full(150, v * 0.3048),
                              np.full(150, (air_temp_f - 32) * 5 / 9), duct])
    for name, probs, colour in [("Bayesian logistic", logistic_probability(points), "tab:blue"),
                                ("ODE + probability", ode_probability(points), "tab:orange")]:
        lower, middle, upper = np.percentile(probs, [interval[0], 50, interval[1]], axis=1)
        ax.fill_between(duct, lower, upper, color=colour, alpha=0.2)
        ax.plot(duct, middle, color=colour, lw=2, label=name)

    near = df[abs(df["air_velocity_ft_s"] - v) < 1]            # trials within 1 ft/s of this panel
    jitter = rng.uniform(-0.02, 0.02, len(near))
    ax.scatter(near["duct_temperature_C"], near["fire"] + jitter, s=10, c="k", alpha=0.4)
    ax.set(title=f"{v} ft/s", xlabel="Duct temperature (°C)", ylim=(-0.05, 1.05))
    ax.grid(alpha=0.3)

axes[0][0].set_ylabel("Probability of ignition")
axes[0][0].legend(fontsize=8)
fig.suptitle(f"JP-8: {pressure_psia} psia, {air_temp_f} °F air. Shaded = 95% credible band, dots = nearby trials")
fig.tight_layout()
fig.savefig("jp8_bayesian_comparison.png", dpi=150)
plt.show()