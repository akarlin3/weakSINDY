from types import SimpleNamespace

import click
import numpy as np
import pytest
from click.testing import CliRunner

from weaksindy import cli


@pytest.mark.parametrize("status, expected", [("HALT", 1), ("PASS", 0), ("WARN", 0)])
def test_audit_exit_status(monkeypatch, status, expected):
    report = SimpleNamespace(status=status, summary_line=lambda: status, metrics={})
    monkeypatch.setattr(cli, "run_audit", lambda seed: report)
    result = CliRunner().invoke(cli.main, ["--audit"])
    assert result.output.strip() == status
    assert result.exit_code == expected


@pytest.mark.parametrize("dt", [0.01, [0.01]])
def test_npz_single_time_step(tmp_path, dt):
    path = tmp_path / "data.npz"
    np.savez(path, X=np.zeros((20, 2)), dt=dt)
    assert cli._load_timeseries(path, None, None)[0] == 0.01


def test_npz_rejects_ambiguous_time_step(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, X=np.zeros((20, 2)), dt=[0.01, 0.02])
    with pytest.raises(click.ClickException, match="exactly one"):
        cli._load_timeseries(path, None, None)


def test_csv_requires_state_data(tmp_path):
    path = tmp_path / "time.csv"
    path.write_text("t\n0\n1\n2\n3\n", encoding="utf-8")
    with pytest.raises(click.ClickException, match="state column"):
        cli._load_timeseries(path, None, None)
