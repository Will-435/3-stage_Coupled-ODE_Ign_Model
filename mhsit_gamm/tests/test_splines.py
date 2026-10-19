"""
Checks the natural spline basis: K - 2 columns, zero curvature outside the boundary knots,
curvature inside them, and standardisation that reuses fit-time statistics.
"""

import numpy as np
import pytest

from mhsit.splines import VelocitySpline, natural_spline_basis


KNOTS_FTS = [0.0, 1.0, 4.0, 11.0]
KNOTS_LNV = np.log1p(KNOTS_FTS)
GRID_POINTS = 200
OUTSIDE_SPAN = 3.0
LINEAR_TOLERANCE = 1e-8


def second_difference(columns: np.ndarray) -> np.ndarray:
    """
    Second difference of each column along an evenly spaced grid.

    INPUTS:
        * columns: basis evaluated on an even grid

    OUTPUTS:
        * array of second differences
    """
    return np.diff(columns, n = 2, axis = 0)


def test_basis_has_k_minus_two_columns():
    """Four knots give two non-linear columns, six knots give four."""
    values = np.linspace(0.0, 3.0, 10)
    assert natural_spline_basis(values, KNOTS_LNV).shape == (10, 2)
    six_knots = np.linspace(0.0, 3.0, 6)
    assert natural_spline_basis(values, six_knots).shape == (10, 4)


def test_basis_linear_beyond_upper_knot():
    """Right of the last knot the cubic terms cancel, so the second difference is zero."""
    grid = np.linspace(KNOTS_LNV[-1], KNOTS_LNV[-1] + OUTSIDE_SPAN, GRID_POINTS)
    curvature = second_difference(natural_spline_basis(grid, KNOTS_LNV))
    assert np.max(np.abs(curvature)) < LINEAR_TOLERANCE


def test_basis_linear_below_lower_knot():
    """Left of the first knot every column is identically zero, which is linear."""
    grid = np.linspace(KNOTS_LNV[0] - OUTSIDE_SPAN, KNOTS_LNV[0], GRID_POINTS)
    basis = natural_spline_basis(grid, KNOTS_LNV)
    assert np.max(np.abs(second_difference(basis))) < LINEAR_TOLERANCE
    assert np.max(np.abs(basis)) < LINEAR_TOLERANCE


def test_basis_curved_between_knots():
    """Inside the knots the basis must bend, otherwise it adds nothing to the linear term."""
    grid = np.linspace(KNOTS_LNV[0], KNOTS_LNV[-1], GRID_POINTS)
    curvature = second_difference(natural_spline_basis(grid, KNOTS_LNV))
    assert np.max(np.abs(curvature)) > LINEAR_TOLERANCE


def test_rejects_bad_knots():
    """Fewer than three knots or unsorted knots raise."""
    with pytest.raises(ValueError):
        natural_spline_basis([0.5], [0.0, 1.0])
    with pytest.raises(ValueError):
        natural_spline_basis([0.5], [0.0, 2.0, 1.0])


def test_standardisation_uses_fit_statistics():
    """
    On training data the transformed columns have zero mean, unit SD, no correlation with each other or
    with lnv, and new data reuse the stored transform. Outside the outer knots they stay linear.
    """
    training = np.log1p(np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 6.0, 8.0, 11.0, 11.0, 1.0, 2.0]))
    spline = VelocitySpline(KNOTS_FTS).fit(training)
    transformed = spline.transform(training)
    assert np.allclose(transformed.mean(axis = 0), 0.0)
    assert np.allclose(np.cov(transformed, rowvar = False, bias = True), np.eye(spline.n_columns))
    assert np.allclose(transformed.T @ (training - training.mean()), 0.0)
    new_point = spline.transform(np.log1p([3.0]))
    raw = natural_spline_basis(np.log1p([3.0]), spline.knots_lnv)
    expected = (raw - spline.linear_design(np.log1p([3.0])) @ spline.linear_coefficients) @ spline.whitening
    assert np.allclose(new_point, expected)
    grid = np.linspace(KNOTS_LNV[-1], KNOTS_LNV[-1] + OUTSIDE_SPAN, GRID_POINTS)
    assert np.max(np.abs(second_difference(spline.transform(grid)))) < LINEAR_TOLERANCE
