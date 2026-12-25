import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from weaksindy.cli import main


@pytest.fixture
def discovery_args(tmp_path: Path) -> list[str]:
    path = tmp_path / "trajectory.csv"
    t = np.linspace(0, 2, 32)
    np.savetxt(path, np.column_stack((t, np.exp(-t))), delimiter=",", header="t,u", comments="")
    return [
        str(path), "--orders", "1", "--no-optimize-order", "--degree", "1",
        "--window-size", "8", "--stride", "4", "--k-start", "2",
    ]


@pytest.mark.parametrize("options", [["--json"], ["--format", "json"], ["--json", "--quiet"]])
def test_discovery_json_stdout(discovery_args: list[str], options: list[str]) -> None:
    result = CliRunner().invoke(main, [*discovery_args, *options])

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["selected_order"] == 1
    assert report["equations"]


def test_json_flag_writes_json_file_without_console_summary(
    discovery_args: list[str], tmp_path: Path
) -> None:
    output = tmp_path / "report.md"
    result = CliRunner().invoke(main, [*discovery_args, "--json", "-o", str(output)])

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert json.loads(output.read_text())["selected_order"] == 1


@pytest.mark.parametrize(
    ("options", "first_line"),
    [([], "weakSINDY"), (["--format", "markdown"], "# weakSINDY Discovery Report")],
)
def test_discovery_human_output_is_unchanged(
    discovery_args: list[str], options: list[str], first_line: str
) -> None:
    result = CliRunner().invoke(main, [*discovery_args, *options])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith(first_line)
