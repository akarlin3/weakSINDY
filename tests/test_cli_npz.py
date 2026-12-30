from pathlib import Path

import numpy as np
import pytest

from weaksindy.cli import _load_timeseries


@pytest.mark.parametrize("state_key", ["states", "field"])
@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_npz_loads_spatial_fields_instead_of_y_grid(
    tmp_path: Path, state_key: str, spatial_dims: int
) -> None:
    t = np.arange(6) * 0.1
    axes = (np.arange(3) * 0.2, np.arange(4) * 0.3, np.arange(5) * 0.4)[:spatial_dims]
    shape = (t.size, *(axis.size for axis in axes), 1)
    states = np.arange(np.prod(shape)).reshape(shape)
    path = tmp_path / "fields.npz"
    coordinates = dict(zip("xyz", axes))
    np.savez(path, t=t, **coordinates, **{state_key: states})

    loaded_t, loaded, dx, names = _load_timeseries(path, None, None)

    np.testing.assert_array_equal(loaded_t, t)
    np.testing.assert_array_equal(loaded, states)
    assert dx == pytest.approx(tuple(axis[1] - axis[0] for axis in axes))
    assert names is None


def test_npz_preserves_legacy_y_trajectory(tmp_path: Path) -> None:
    t = np.arange(6)
    y = np.arange(6) ** 2
    path = tmp_path / "trajectory.npz"
    np.savez(path, t=t, y=y, x=np.arange(3), other=np.zeros((6, 3, 4, 1)))

    loaded_t, loaded, dx, _ = _load_timeseries(path, None, None)

    np.testing.assert_array_equal(loaded_t, t)
    np.testing.assert_array_equal(loaded, y)
    assert dx is None
