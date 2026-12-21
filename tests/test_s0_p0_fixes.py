"""Regression tests for escalated S0/P0 audit fixes in weakSINDY."""
from __future__ import annotations

import numpy as np

from weaksindy import fractional_derivative_gl, multi_order_fractional_derivative


def test_multi_order_fractional_derivative_1d_preserves_length_and_values() -> None:
    x = np.linspace(0.0, 1.0, 101)
    dx = multi_order_fractional_derivative(x, t=0.01, alphas=(0.8,))
    expected = fractional_derivative_gl(x, t=0.01, alpha=0.8)
    assert dx.shape == (101,)
    np.testing.assert_allclose(dx, expected)

    dx_two_scale = multi_order_fractional_derivative(
        x,
        t=0.01,
        alphas=(0.8,),
        second_alphas=(0.4,),
        second_weights=(0.5,),
    )
    expected_two_scale = expected + 0.5 * fractional_derivative_gl(x, t=0.01, alpha=0.4)
    assert dx_two_scale.shape == (101,)
    np.testing.assert_allclose(dx_two_scale, expected_two_scale)

    x_2d = np.column_stack([x, x**2])
    dx_2d = multi_order_fractional_derivative(x_2d, t=0.01, alphas=(0.8, 0.5))
    assert dx_2d.shape == (101, 2)
    np.testing.assert_allclose(dx_2d[:, 0], expected)
    np.testing.assert_allclose(dx_2d[:, 1], fractional_derivative_gl(x**2, t=0.01, alpha=0.5))
