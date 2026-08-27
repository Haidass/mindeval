# MIT License

import subprocess
import sys
from unittest.mock import Mock

import pytest
import typer
from typer.testing import CliRunner

from lighteval.__main__ import app


def test_root_cli_import_is_a_pure_control_plane():
    code = """
import sys
import lighteval.__main__
for forbidden in (
    'torch',
    'torch_npu',
    'lighteval.pipeline',
    'lighteval.logging.evaluation_tracker',
    'lighteval.models.megatron.mindspeed_runtime',
):
    assert forbidden not in sys.modules, forbidden
"""

    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("command", [[], ["megatron"], ["custom"], ["eval"], ["bundle"]])
def test_root_and_registered_command_help_remain_available(command):
    result = CliRunner().invoke(app, [*command, "--help"], env={"COLUMNS": "180"})

    assert result.exit_code == 0, result.exception


def test_public_cli_exposes_only_unified_megatron_command():
    runner = CliRunner()
    result = runner.invoke(app, ["megatron", "--help"], env={"COLUMNS": "180"})

    assert result.exit_code == 0, result.exception
    assert "--checkpoint-path" in result.output
    assert "--lighteval-config-path" in result.output
    assert "--nproc-per-node" in result.output
    assert "--range" in result.output
    assert "megatron-batch" not in runner.invoke(app, ["--help"], env={"COLUMNS": "180"}).output


def test_public_cli_requires_positive_runtime_process_count():
    runner = CliRunner()
    common = [
        "megatron",
        "--checkpoint-path",
        "/srv/root",
        "--lighteval-config-path",
        "/srv/eval.yaml",
    ]

    missing = runner.invoke(app, common)
    zero = runner.invoke(app, [*common, "--nproc-per-node", "0"])

    assert missing.exit_code == 2
    assert "--nproc-per-node" in missing.output
    assert zero.exit_code == 2


def test_public_cli_passes_runtime_count_without_overriding_checkpoint_config(monkeypatch):
    import lighteval.main_megatron as module

    run = Mock(return_value=0)
    monkeypatch.setattr(module, "run_megatron_evaluation", run)

    result = CliRunner().invoke(
        app,
        [
            "megatron",
            "--checkpoint-path",
            "/srv/root",
            "--lighteval-config-path",
            "/srv/eval.yaml",
            "--nproc-per-node",
            "4",
            "--range",
            "1000-50000",
        ],
    )

    assert result.exit_code == 0, result.exception
    run.assert_called_once_with(
        "/srv/root",
        "/srv/eval.yaml",
        "1000-50000",
        nproc_per_node=4,
    )


def test_public_cli_returns_summary_failure_code(monkeypatch):
    import lighteval.main_megatron as module

    monkeypatch.setattr(module, "run_megatron_evaluation", Mock(return_value=1))

    with pytest.raises(typer.Exit) as raised:
        module.megatron("/srv/root", "/srv/eval.yaml", 1)

    assert raised.value.exit_code == 1
