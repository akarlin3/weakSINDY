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


def test_multi_order_fractional_derivative_negative_axis() -> None:
    import pytest

    rng = np.random.default_rng(0)
    X_3d = rng.standard_normal((20, 12, 2))
    d_pos = multi_order_fractional_derivative(X_3d, t=0.1, alphas=(0.6, 0.8), axis=1)
    d_neg = multi_order_fractional_derivative(X_3d, t=0.1, alphas=(0.6, 0.8), axis=-2)
    np.testing.assert_allclose(d_neg, d_pos)

    d_pos_2s = multi_order_fractional_derivative(
        X_3d,
        t=0.1,
        alphas=(0.6, 0.8),
        second_alphas=(0.3, 0.5),
        second_weights=(0.25, 0.5),
        axis=1,
    )
    d_neg_2s = multi_order_fractional_derivative(
        X_3d,
        t=0.1,
        alphas=(0.6, 0.8),
        second_alphas=(0.3, 0.5),
        second_weights=(0.25, 0.5),
        axis=-2,
    )
    np.testing.assert_allclose(d_neg_2s, d_pos_2s)

    X_2d = rng.standard_normal((25, 2))
    np.testing.assert_allclose(
        multi_order_fractional_derivative(X_2d, t=0.1, alphas=(0.7, 0.9), axis=-2),
        multi_order_fractional_derivative(X_2d, t=0.1, alphas=(0.7, 0.9), axis=0),
    )

    x_1d = rng.standard_normal(25)
    np.testing.assert_allclose(
        multi_order_fractional_derivative(x_1d, t=0.1, alphas=(0.7,), axis=-1),
        multi_order_fractional_derivative(x_1d, t=0.1, alphas=(0.7,), axis=0),
    )

    with pytest.raises(ValueError, match="state-variable axis"):
        multi_order_fractional_derivative(X_2d, t=0.1, alphas=(0.7, 0.9), axis=-1)
    with pytest.raises(ValueError, match="state-variable axis"):
        multi_order_fractional_derivative(X_2d, t=0.1, alphas=(0.7, 0.9), axis=1)
    try:
        from numpy.exceptions import AxisError
    except ImportError:  # NumPy < 1.25
        from numpy import AxisError  # type: ignore[attr-defined,no-redef]

    with pytest.raises(AxisError):
        multi_order_fractional_derivative(X_3d, t=0.1, alphas=(0.6, 0.8), axis=-4)


def test_scoring_and_ic_asymmetric_1d_2d_shapes() -> None:
    """Verify issue #10: independent 1D->2D promotion in _mean_r2_score and _compute_aic_bic."""
    import pytest

    from weaksindy import SklearnWeakSINDyRegressor
    from weaksindy.solvers import _compute_aic_bic, _mean_r2_score

    X = np.random.default_rng(42).normal(size=(200, 1))
    y_1d = 2.0 * X[:, 0]
    y_2d = y_1d[:, np.newaxis]

    assert np.isclose(_mean_r2_score(y_1d, y_2d), 1.0)
    assert np.isclose(_mean_r2_score(y_2d, y_1d), 1.0)
    ref_aic, ref_bic = _compute_aic_bic(y_2d, y_2d, n_active=1)
    assert np.allclose(_compute_aic_bic(y_1d, y_2d, n_active=1), (ref_aic, ref_bic))
    assert np.allclose(_compute_aic_bic(y_2d, y_1d, n_active=1), (ref_aic, ref_bic))

    with pytest.raises(ValueError, match="matching shapes"):
        _mean_r2_score(y_1d, np.column_stack([y_1d, y_1d]))
    with pytest.raises(ValueError, match="matching shapes"):
        _compute_aic_bic(y_2d, y_1d[:-1], n_active=1)

    reg_2d = SklearnWeakSINDyRegressor(
        dt=0.01, degree=1, include_bias=False, threshold=0.01
    ).fit(X, y_2d)
    assert np.isclose(reg_2d.score(X, y_1d), 1.0)

    reg_1d = SklearnWeakSINDyRegressor(
        dt=0.01, degree=1, include_bias=False, threshold=0.01
    ).fit(X, y_1d)
    assert np.isclose(reg_1d.score(X, y_2d), 1.0)


def test_weaksindy_dx_override_matches_train_and_predict() -> None:
    """Verify issue #15: dx override on WeakSINDy/fit() applies to both weak and pointwise modes and predict()."""
    from weaksindy import PDELibrary, WeakSINDy

    D_true = 0.2
    nx = 64
    x = np.linspace(0.0, 2.0 * np.pi, nx, endpoint=False)
    dx_true = float(x[1] - x[0])
    t = np.linspace(0.0, 1.0, 101)
    U = (np.exp(-D_true * t[:, None]) * np.sin(x[None, :]))[:, :, None]
    y_true = -D_true * U

    # Weak mode: fit(..., dx=dx_true) must not mutate lib.dx and predict() must match D_true
    lib_weak = PDELibrary(
        dx=1.0,
        poly_degree=0,
        derivative_orders=(2,),
        include_bias=False,
        boundary="periodic",
    )
    model_weak = WeakSINDy(
        library=lib_weak,
        use_weak=True,
        threshold=0.01,
        window_size=20,
        stride=2,
        k_start=0,
    ).fit(t, U, orders=1.0, dx=dx_true)
    assert lib_weak.dx == 1.0
    assert model_weak.library_.dx == dx_true
    assert np.isclose(model_weak.coef_[0, 0], D_true, rtol=0.05)
    pred_weak = model_weak.predict(t, U)
    np.testing.assert_allclose(pred_weak, y_true, rtol=0.05, atol=0.01)

    # Pointwise mode: WeakSINDy(library=lib, dx=dx_true, use_weak=False) must honor dx_true
    lib_pt = PDELibrary(
        dx=1.0,
        poly_degree=0,
        derivative_orders=(2,),
        include_bias=False,
        boundary="periodic",
    )
    model_pt = WeakSINDy(
        library=lib_pt,
        use_weak=False,
        dx=dx_true,
        threshold=0.01,
        k_start=5,
    ).fit(t, U, orders=1.0)
    assert lib_pt.dx == 1.0
    assert model_pt.library_.dx == dx_true
    assert np.isclose(model_pt.coef_[0, 0], D_true, rtol=0.05)
    pred_pt = model_pt.predict(t, U)
    np.testing.assert_allclose(pred_pt, y_true, rtol=0.05, atol=0.01)

