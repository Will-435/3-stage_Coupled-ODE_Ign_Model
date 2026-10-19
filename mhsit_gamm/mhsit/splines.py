"""
Natural (restricted) cubic spline basis for the velocity smooth.

The basis is curved between the knots and exactly linear outside the boundary knots, so the
velocity effect carries the edge slope forward instead of bending wildly beyond the tested range.
Only the K - 2 non-linear columns are kept, the linear part of velocity has its own coefficient.
"""

from dataclasses import dataclass, field

import numpy as np


MIN_KNOTS = 3


def truncated_cube(values: np.ndarray, knot: float) -> np.ndarray:
    """
    Truncated power function (x - knot)_+^3.

    INPUTS:
        * values: array of x
        * knot: knot location

    OUTPUTS:
        * array of the same shape
    """
    return np.clip(values - knot, 0.0, None) ** 3


def natural_spline_basis(values, knots) -> np.ndarray:
    """
    Non-linear columns of the natural cubic spline basis in truncated-power form.

    Following Hastie, Tibshirani and Friedman (ESL, eqs. 5.4 and 5.5), with K knots xi_1 < ... < xi_K:
        d_k(x) = ((x - xi_k)_+^3 - (x - xi_K)_+^3) / (xi_K - xi_k)
        N_1(x) = 1, N_2(x) = x, N_(k+2)(x) = d_k(x) - d_(K-1)(x) for k = 1..K-2
    N_1 and N_2 are dropped, leaving K - 2 columns. Each column is zero left of xi_1 and linear right of xi_K.

    INPUTS:
        * values: 1-D array of x (here lnv = log1p(velocity))
        * knots: increasing knot locations on the same scale as values, at least 3

    OUTPUTS:
        * array of shape (len(values), K - 2)
    """
    points = np.asarray(values, dtype = float).ravel()
    knot_array = np.asarray(knots, dtype = float).ravel()
    n_knots = len(knot_array)
    if n_knots < MIN_KNOTS:
        raise ValueError(f"A natural spline needs at least {MIN_KNOTS} knots, got {n_knots}")
    if np.any(np.diff(knot_array) <= 0):
        raise ValueError(f"Knots must be strictly increasing, got {knot_array}")

    last_knot = knot_array[-1]

    def d_function(knot_index: int) -> np.ndarray:
        """
        ESL d_k(x) for the knot at knot_index (zero based).

        INPUTS:
            * knot_index: index of xi_k

        OUTPUTS:
            * array of d_k evaluated at points
        """
        knot = knot_array[knot_index]
        return (truncated_cube(points, knot) - truncated_cube(points, last_knot)) / (last_knot - knot)

    d_last = d_function(n_knots - 2)
    columns = [d_function(knot_index) - d_last for knot_index in range(n_knots - 2)]
    return np.column_stack(columns)


@dataclass
class VelocitySpline:
    """
    Fitted velocity basis: knots on the lnv scale plus the fit-time transform applied to the K - 2 columns.

    The raw columns are correlated with lnv, so on their own they would compete with the linear velocity
    coefficient delta_V and the sampler would mix slowly. At fit time each column is regressed on [1, lnv]
    and replaced by its residual, then the residuals are whitened to zero mean, unit SD and zero correlation.
    The spanned function space is unchanged, but delta_V now carries the whole linear trend and the spline
    coefficients carry only curvature. Subtracting a linear function keeps every column linear outside the
    boundary knots.
    """
    knots_fts: list
    knots_lnv: np.ndarray = field(init = False)
    linear_coefficients: np.ndarray = field(init = False, default = None)
    whitening: np.ndarray = field(init = False, default = None)

    def __post_init__(self) -> None:
        """
        Converts the velocity knots to the lnv scale.

        INPUTS:
            * none

        OUTPUTS:
            * none, sets knots_lnv
        """
        self.knots_lnv = np.log1p(np.asarray(self.knots_fts, dtype = float))

    @property
    def n_columns(self) -> int:
        """
        Number of non-linear basis columns, K - 2.

        INPUTS:
            * none

        OUTPUTS:
            * integer
        """
        return len(self.knots_lnv) - 2

    @staticmethod
    def linear_design(lnv_values) -> np.ndarray:
        """
        Columns [1, lnv] that the spline columns are made orthogonal to.

        INPUTS:
            * lnv_values: lnv values

        OUTPUTS:
            * array (n, 2)
        """
        points = np.asarray(lnv_values, dtype = float).ravel()
        return np.column_stack([np.ones_like(points), points])

    def fit(self, lnv_values) -> "VelocitySpline":
        """
        Stores the regression of each column on [1, lnv] and the whitening matrix of the residuals.

        INPUTS:
            * lnv_values: training lnv values

        OUTPUTS:
            * self, fitted
        """
        raw = natural_spline_basis(lnv_values, self.knots_lnv)
        linear = self.linear_design(lnv_values)
        self.linear_coefficients = np.linalg.lstsq(linear, raw, rcond = None)[0]
        residuals = raw - linear @ self.linear_coefficients
        covariance = np.atleast_2d(np.cov(residuals, rowvar = False, bias = True))
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if np.any(eigenvalues <= np.finfo(float).eps * max(1.0, eigenvalues.max())):
            raise ValueError("Spline columns are degenerate on the training data. Check the velocity knots.")
        self.whitening = eigenvectors / np.sqrt(eigenvalues)
        return self

    def transform(self, lnv_values) -> np.ndarray:
        """
        Orthogonalised, whitened basis columns using the stored fit-time transform.

        INPUTS:
            * lnv_values: lnv values to evaluate

        OUTPUTS:
            * array of shape (n, K - 2)
        """
        if self.linear_coefficients is None:
            raise RuntimeError("VelocitySpline.transform called before fit")
        raw = natural_spline_basis(lnv_values, self.knots_lnv)
        residuals = raw - self.linear_design(lnv_values) @ self.linear_coefficients
        return residuals @ self.whitening
