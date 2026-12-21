"""Regression tests for Round 1 S0/P0 audit fixes in weakSINDY."""
from __future__ import annotations

import numpy as np
import pytest

import weaksindy as ws


def test_ws_01_pde_library_interaction_operators_not_fractional_laplacian() -> None:
    t = np.linspace(0, 1.0, 40)
    x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    T, XX = np.meshgrid(t, x, indexing="ij")
    X = (np.sin(XX) * np.exp(-0.1 * T))[..., None]

    lib_burgers = ws.PDELibrary(
        dx=float(x[1] - x[0]),
        poly_degree=0,
        derivative_orders=(),
        include_bias=True,
        include_advection=True,
        include_interaction=True,
        boundary="periodic",
    )
    lib_riesz = ws.PDELibrary(
        dx=float(x[1] - x[0]),
        poly_degree=0,
        derivative_orders=(),
        include_bias=True,
        riesz_orders=(1.0,),
        include_interaction=True,
        boundary="periodic",
    )
    th_b, _ = ws.project_weak_form(
        X, t=t, dx=float(x[1] - x[0]), library=lib_burgers,
        window_size=10, stride=5, spatial_window_size=8, spatial_stride=4,
    )
    th_r, _ = ws.project_weak_form(
        X, t=t, dx=float(x[1] - x[0]), library=lib_riesz,
        window_size=10, stride=5, spatial_window_size=8, spatial_stride=4,
    )
    # Burgers interaction column must NOT equal fractional_laplacian(beta=1.0) interaction column
    assert not np.allclose(th_b[:, -1], th_r[:, -1])


def test_ws_02_two_scale_bounds_validation() -> None:
    t = np.linspace(0, 5.0, 120)
    X = np.column_stack([np.sin(t), np.cos(t)])
    with pytest.raises(ValueError, match="min_order_gap"):
        ws.MultiOrderWeakSINDy(two_scale=True, order_bounds=(0.7, 0.85), min_order_gap=0.20).fit(t, X)


def test_ws_03_rosenstein_lyapunov_constant_signal() -> None:
    lam, curve = ws.rosenstein_lyapunov(np.zeros(200), dt=0.01)
    assert lam == 0.0
    assert curve.ndim == 1
