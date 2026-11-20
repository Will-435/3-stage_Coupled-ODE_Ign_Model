"""
Bayesian logistic regression engine, taken from Sam's jp8_bayesian_simple.py (section 2) so other code can import it.

Same model and priors as Sam's script:
    P(fire) = sigmoid(b0 + b1 * pressure + b2 * velocity + b3 * air temp + b4 * duct temp), inputs standardised
    prior: b0 ~ N(0, 3^2), each other coefficient ~ N(0, 1^2)
    posterior: Laplace approximation (peak of the posterior plus its curvature), as in Sam's script

Sam's script samples coefficient sets from the Laplace posterior and takes percentiles. Because the log-odds
eta = x.b is a linear function of the coefficients, it is exactly normal under that posterior, with mean x.b_hat and
standard deviation sqrt(x' Sigma x). Percentiles of sigmoid(eta) are sigmoid of the percentiles of eta, so the credible
interval below is the same quantity without sampling noise.

The standard deviation of the log-odds, sd_logit, depends only on where the conditions sit relative to the trials,
not on the outcome there. It grows away from the data, so the dashboard uses it as a data-support (sparsity) field.
It is a linear model's view of support: it widens with distance from the centre of the data along each direction, but
it cannot see a hole in the middle of the tested region.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class BayesianLogistic:
    """
    Laplace-approximated Bayesian logistic regression with standardised inputs.
    """

    def __init__(self, prior_sd: float = 1.0, intercept_sd: float = 3.0):
        self.prior_sd = prior_sd
        self.intercept_sd = intercept_sd

    def _design(self, x):
        x = np.atleast_2d(np.asarray(x, dtype = float))
        return np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])

    def fit(self, x, y):
        """
        Posterior peak and covariance.

        INPUTS:
            * x: array (n, k) of inputs in raw units
            * y: array (n,) of 0/1 outcomes

        OUTPUTS:
            * self
        """
        x = np.asarray(x, dtype = float)
        y = np.asarray(y, dtype = float)
        self.mean, self.std = x.mean(axis = 0), x.std(axis = 0)
        design = self._design(x)
        k = design.shape[1]
        precision = np.diag([1.0 / self.intercept_sd ** 2] + [1.0 / self.prior_sd ** 2] * (k - 1))

        def neg_log_posterior(w):
            eta = design @ w
            return -np.sum(y * eta - np.logaddexp(0.0, eta)) + 0.5 * w @ precision @ w

        def gradient(w):
            return design.T @ (sigmoid(design @ w) - y) + precision @ w

        self.w = minimize(neg_log_posterior, np.zeros(k), jac = gradient, method = "BFGS").x
        p = sigmoid(design @ self.w)
        self.covariance = np.linalg.inv(design.T @ (design * (p * (1 - p))[:, None]) + precision)
        self.n = len(y)
        return self

    def logit_mean_sd(self, x):
        """
        Posterior mean and standard deviation of the log-odds.

        INPUTS:
            * x: array (m, k) of conditions in raw units

        OUTPUTS:
            * (mean, sd) arrays of length m
        """
        design = self._design(x)
        mean = design @ self.w
        sd = np.sqrt(np.einsum("ij,jk,ik->i", design, self.covariance, design))
        return mean, sd

    def probability(self, x, level: float = 0.95):
        """
        Posterior median probability and credible interval.

        INPUTS:
            * x: array (m, k) of conditions in raw units
            * level: credible level

        OUTPUTS:
            * dict of arrays: median, lower, upper, sd_logit
        """
        mean, sd = self.logit_mean_sd(x)
        z = norm.ppf(0.5 + level / 2.0)
        return {"median": sigmoid(mean), "lower": sigmoid(mean - z * sd), "upper": sigmoid(mean + z * sd), "sd_logit": sd}

    def draws(self, n_draws: int = 2000, seed: int = 1):
        """
        Coefficient samples in raw units, for plots in the style of Sam's script.

        INPUTS:
            * n_draws: number of samples
            * seed: random seed

        OUTPUTS:
            * (intercepts, coefficients) arrays
        """
        samples = np.random.default_rng(seed).multivariate_normal(self.w, self.covariance, n_draws)
        coefficients = samples[:, 1:] / self.std
        return samples[:, 0] - coefficients @ self.mean, coefficients
