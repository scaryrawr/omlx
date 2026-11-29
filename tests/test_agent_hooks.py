# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def ruff_stop():
    path = Path(__file__).parents[1] / ".github" / "hooks" / "ruff_stop.py"
    spec = importlib.util.spec_from_file_location("ruff_stop", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("lint_code", "format_code"),
    [(0, 0), (1, 0), (0, 1), (1, 1)],
)
def test_ruff_stop_verdict(ruff_stop, monkeypatch, capsys, lint_code, format_code):
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess([], lint_code, 'F401 "unused"\n', ""),
            subprocess.CompletedProcess(
                [], format_code, "", "Would reformat: file.py\n"
            ),
        ]
    )
    monkeypatch.setattr(ruff_stop.subprocess, "run", run)

    ruff_stop.main()

    verdict = json.loads(capsys.readouterr().out)
    assert [call.args[0] for call in run.call_args_list] == [
        ["uv", "run", "--no-sync", "--python", "3.12", "ruff", "check", "."],
        [
            "uv",
            "run",
            "--no-sync",
            "--python",
            "3.12",
            "ruff",
            "format",
            "--check",
            ".",
        ],
    ]
    if not lint_code and not format_code:
        assert verdict == {"decision": "allow"}
        return
    assert verdict["decision"] == "block"
    assert ('F401 "unused"' in verdict["reason"]) == bool(lint_code)
    assert ("Would reformat: file.py" in verdict["reason"]) == bool(format_code)


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("uv is unavailable"), subprocess.TimeoutExpired("ruff", 60)],
)
def test_ruff_stop_blocks_execution_errors(ruff_stop, monkeypatch, capsys, error):
    monkeypatch.setattr(ruff_stop.subprocess, "run", Mock(side_effect=error))

    ruff_stop.main()

    verdict = json.loads(capsys.readouterr().out)
    assert verdict["decision"] == "block"
    assert str(error) in verdict["reason"]
