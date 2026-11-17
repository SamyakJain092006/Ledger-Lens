import pytest

import ledgerlens
from ledgerlens.cli import main


def test_version_is_set():
    assert ledgerlens.__version__ == "0.1.0"


def test_cli_runs_without_args(capsys):
    assert main([]) == 0
    assert "ledgerlens" in capsys.readouterr().out


def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "0.1.0" in capsys.readouterr().out
