# MIT License

# Copyright (c) 2024 The HuggingFace Team

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from lighteval.models.megatron.megatron_runner import (
    Checkpoint,
    _build_pipeline,
    _build_tracker,
    _write_outputs,
    build_worker_command,
    build_worker_model_config,
    run_megatron_evaluation,
    run_worker,
    scan_checkpoints,
)


def _write_root_config(root: Path, model_payload: dict) -> Path:
    path = root / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model_parameters": {
                    "model_provider": model_payload["model_provider"],
                    "megatron_argv": model_payload["megatron_argv"],
                }
            }
        )
    )
    (root / "tokenizer").mkdir(exist_ok=True)
    return path


def _write_eval_config(path: Path, output: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "model_parameters": {
                    "batch_size": None,
                    "max_length": 4096,
                    "max_gen_toks": 256,
                    "add_special_tokens": False,
                    "skip_special_tokens": True,
                    "pairwise_tokenization": False,
                    "move_trailing_context_space": True,
                    "override_chat_template": None,
                    "use_kv_cache": True,
                },
                "logging": {"output_dir": str(output)},
                "tasks": {"tasks": "piqa_local|0"},
            }
        )
    )
    return path


def test_scan_root_returns_direct_checkpoint_directories_in_numeric_order(tmp_path: Path):
    (tmp_path / "iter_10").mkdir()
    (tmp_path / "iter_2").mkdir()
    (tmp_path / "iter_1_extra").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "iter_3").write_text("not a directory")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "iter_1").mkdir()

    checkpoints = scan_checkpoints(tmp_path)

    assert [(checkpoint.id, checkpoint.iteration) for checkpoint in checkpoints] == [
        ("iter_2", 2),
        ("iter_10", 10),
    ]
    assert all(checkpoint.root == tmp_path.resolve() for checkpoint in checkpoints)
    assert [checkpoint.path for checkpoint in checkpoints] == [
        (tmp_path / "iter_2").resolve(),
        (tmp_path / "iter_10").resolve(),
    ]


def test_scan_exact_checkpoint_returns_one_item(tmp_path: Path):
    checkpoint_path = tmp_path / "iter_0007"
    checkpoint_path.mkdir()

    checkpoints = scan_checkpoints(checkpoint_path)

    assert checkpoints == (
        Checkpoint(
            root=tmp_path.resolve(),
            path=checkpoint_path.resolve(),
            id="iter_0007",
            iteration=7,
        ),
    )


def test_scan_range_is_inclusive(tmp_path: Path):
    for iteration in (1, 2, 5, 8):
        (tmp_path / f"iter_{iteration}").mkdir()

    checkpoints = scan_checkpoints(tmp_path, "2-5")

    assert [checkpoint.iteration for checkpoint in checkpoints] == [2, 5]


def test_scan_uses_checkpoint_id_to_order_equal_iterations(tmp_path: Path):
    (tmp_path / "iter_2").mkdir()
    (tmp_path / "iter_02").mkdir()

    checkpoints = scan_checkpoints(tmp_path)

    assert [checkpoint.id for checkpoint in checkpoints] == ["iter_02", "iter_2"]


@pytest.mark.parametrize(
    "checkpoint_range",
    ["", "0-2", "1-0", "01-2", "1-", "-2", "1:2", "1-2-3", " 1-2", "1-2 "],
)
def test_scan_rejects_invalid_range_syntax(tmp_path: Path, checkpoint_range: str):
    (tmp_path / "iter_1").mkdir()

    with pytest.raises(ValueError, match="range"):
        scan_checkpoints(tmp_path, checkpoint_range)


def test_scan_rejects_reversed_range(tmp_path: Path):
    (tmp_path / "iter_1").mkdir()

    with pytest.raises(ValueError, match="range"):
        scan_checkpoints(tmp_path, "3-2")


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_scan_rejects_non_directory_path(tmp_path: Path, kind: str):
    path = tmp_path / kind
    if kind == "file":
        path.write_text("not a directory")

    with pytest.raises(ValueError, match="checkpoint"):
        scan_checkpoints(path)


def test_scan_rejects_empty_root(tmp_path: Path):
    with pytest.raises(ValueError, match="checkpoint"):
        scan_checkpoints(tmp_path)


def test_scan_rejects_range_with_no_checkpoints(tmp_path: Path):
    (tmp_path / "iter_10").mkdir()

    with pytest.raises(ValueError, match="checkpoint"):
        scan_checkpoints(tmp_path, "1-2")


def test_worker_command_changes_only_nproc_count(tmp_path):
    values = {
        "checkpoint_root": tmp_path / "root",
        "checkpoint_config_path": tmp_path / "root" / "config.yaml",
        "lighteval_config_path": tmp_path / "eval.yaml",
        "checkpoint_id": "iter_42",
        "loader_root": tmp_path / "loader",
        "result_pointer": tmp_path / "pointer",
    }

    one = build_worker_command(**values, nproc_per_node=1)
    four = build_worker_command(**values, nproc_per_node=4)

    assert one[:8] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=1",
        "--local-addr=127.0.0.1",
        "-m",
    ]
    assert one[8] == "lighteval.models.megatron.megatron_runner"
    assert four[5] == "--nproc-per-node=4"
    assert one[:5] + one[6:] == four[:5] + four[6:]
    assert "worker" in one
    assert not {"--plan", "--manifest", "--fingerprint"}.intersection(one)

    with pytest.raises(ValueError, match="positive"):
        build_worker_command(**values, nproc_per_node=0)


def test_parent_runs_checkpoints_serially_with_temporary_loader_and_plain_outputs(
    tmp_path, model_payload, monkeypatch
):
    root = tmp_path / "root"
    output = tmp_path / "output"
    root.mkdir()
    _write_root_config(root, {**model_payload, "checkpoint_path": str(root)})
    eval_path = _write_eval_config(tmp_path / "eval.yaml", output)
    for checkpoint_id in ("iter_2", "iter_10"):
        (root / checkpoint_id).mkdir()

    loader_roots = []

    def run(command, check):
        assert check is False
        checkpoint_id = command[command.index("--checkpoint-id") + 1]
        loader_root = Path(command[command.index("--loader-root") + 1])
        pointer = Path(command[command.index("--result-pointer") + 1])
        loader_roots.append(loader_root)
        iteration = int(checkpoint_id.removeprefix("iter_"))
        assert (loader_root / "latest_checkpointed_iteration.txt").read_text() == f"{iteration}\n"
        assert (loader_root / checkpoint_id).resolve() == (root / checkpoint_id).resolve()
        if checkpoint_id == "iter_10":
            assert json.loads((output / "summary.json").read_text()) == [
                {
                    "id": "iter_2",
                    "iteration": 2,
                    "status": "success",
                    "exit_code": 0,
                    "result_path": str((output / "iter_2.json").resolve()),
                }
            ]
            return subprocess.CompletedProcess(command, 3)
        result = output / f"{checkpoint_id}.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps({"results": {"task": {"acc": 0.5}}}))
        pointer.write_text(str(result.resolve()))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("lighteval.models.megatron.megatron_runner.subprocess.run", run)

    exit_code = run_megatron_evaluation(root, eval_path, None, nproc_per_node=2)

    assert exit_code == 1
    assert all(not loader.exists() for loader in loader_roots)
    records = json.loads((output / "summary.json").read_text())
    assert records == [
        {
            "id": "iter_2",
            "iteration": 2,
            "status": "success",
            "exit_code": 0,
            "result_path": str((output / "iter_2.json").resolve()),
        },
        {"id": "iter_10", "iteration": 10, "status": "failed", "exit_code": 3, "result_path": None},
    ]
    assert (output / "trend.csv").is_file()
    assert (output / "trend.png").read_bytes().startswith(b"\x89PNG")


def test_worker_builds_selected_config_with_per_rank_cache(tmp_path, model_payload, monkeypatch):
    root = tmp_path / "root"
    output = tmp_path / "output"
    loader = tmp_path / "loader"
    root.mkdir()
    loader.mkdir()
    config_path = _write_root_config(root, {**model_payload, "checkpoint_path": str(root)})
    eval_path = _write_eval_config(tmp_path / "eval.yaml", output)
    monkeypatch.setenv("RANK", "2")

    config = build_worker_model_config(root, config_path, eval_path, "iter_42", loader)

    assert config.checkpoint_path == str(loader)
    assert config.checkpoint_id == "iter_42"
    assert config.tokenizer_path == str(root / "tokenizer")
    assert config.model_name.endswith("iter_42")
    assert config.cache_dir == str(output / "cache" / "iter_42" / "rank_2")
    assert config.megatron_argv == model_payload["megatron_argv"]


def test_worker_combines_checkpoint_structure_with_evaluation_parameters(tmp_path, model_payload):
    root = tmp_path / "0721"
    output = tmp_path / "output"
    loader = tmp_path / "loader"
    root.mkdir()
    loader.mkdir()
    config_path = _write_root_config(
        root,
        {
            "model_provider": model_payload["model_provider"],
            "megatron_argv": model_payload["megatron_argv"],
        },
    )
    eval_path = tmp_path / "eval.yaml"
    eval_path.write_text(
        yaml.safe_dump(
            {
                "model_parameters": {
                    "batch_size": 7,
                    "max_length": 2048,
                    "max_gen_toks": 48,
                    "add_special_tokens": True,
                    "skip_special_tokens": False,
                    "pairwise_tokenization": True,
                    "move_trailing_context_space": False,
                    "override_chat_template": True,
                    "use_kv_cache": False,
                },
                "logging": {"output_dir": str(output)},
                "tasks": {"tasks": "piqa_local|0"},
            }
        )
    )

    config = build_worker_model_config(root, config_path, eval_path, "iter_42", loader)

    assert config.model_name == "0721-iter_42"
    assert config.checkpoint_path == str(loader.resolve())
    assert config.checkpoint_id == "iter_42"
    assert config.tokenizer_path == str(root.resolve() / "tokenizer")
    assert config.cache_dir == str(output.resolve() / "cache" / "iter_42" / "rank_0")
    assert config.model_provider == model_payload["model_provider"]
    assert config.megatron_argv == model_payload["megatron_argv"]
    assert config.batch_size == 7
    assert config.max_length == 2048
    assert config.max_gen_toks == 48
    assert config.add_special_tokens is True
    assert config.skip_special_tokens is False
    assert config.pairwise_tokenization is True
    assert config.move_trailing_context_space is False
    assert config.override_chat_template is True
    assert config.use_kv_cache is False


def test_pipeline_uses_existing_eval_settings(tmp_path, model_payload, monkeypatch):
    import lighteval.logging.evaluation_tracker as tracker_module
    import lighteval.pipeline as pipeline_module

    root = tmp_path / "root"
    output = tmp_path / "output"
    root.mkdir()
    config_path = _write_root_config(root, model_payload)
    eval_path = _write_eval_config(tmp_path / "eval.yaml", output)
    config = build_worker_model_config(root, config_path, eval_path, "iter_42", tmp_path / "loader")
    captured_tracker = {}
    captured_pipeline = {}

    class FakeTracker:
        def __init__(self, **kwargs):
            captured_tracker.update(kwargs)

    class FakePipeline:
        def __init__(self, **kwargs):
            captured_pipeline.update(kwargs)

    monkeypatch.setattr(tracker_module, "EvaluationTracker", FakeTracker)
    monkeypatch.setattr(pipeline_module, "Pipeline", FakePipeline)
    from lighteval.models.megatron.megatron_config import MegatronRunConfig

    run_config = MegatronRunConfig.from_path(str(eval_path))
    tracker = _build_tracker(run_config)
    pipeline = _build_pipeline(run_config, config, tracker)

    assert isinstance(pipeline, FakePipeline)
    assert captured_tracker["output_dir"] == str(output)
    assert captured_pipeline["tasks"] == "piqa_local|0"
    assert captured_pipeline["pipeline_parameters"].launcher_type is pipeline_module.ParallelismManager.MEGATRON


@pytest.mark.parametrize(("rank", "saves"), [("0", True), ("1", False)])
def test_all_ranks_evaluate_and_cleanup_while_only_rank_zero_publishes(
    tmp_path, model_payload, monkeypatch, rank, saves
):
    import lighteval.models.megatron.megatron_runner as module
    import lighteval.utils.imports as imports_module

    root = tmp_path / "root"
    output = tmp_path / "output"
    loader = tmp_path / "loader"
    root.mkdir()
    loader.mkdir()
    config_path = _write_root_config(root, model_payload)
    eval_path = _write_eval_config(tmp_path / "eval.yaml", output)
    pointer = tmp_path / "pointer"
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setattr(imports_module, "require_modules", Mock())
    monkeypatch.setattr(module, "_build_tracker", Mock(return_value=object()))
    model = SimpleNamespace(cleanup=Mock())
    result_path = output / "result.json"
    pipeline = SimpleNamespace(
        model=model,
        evaluate=Mock(),
        show_results=Mock(),
        save_and_push_results=Mock(return_value=SimpleNamespace(result_json=str(result_path))),
    )
    monkeypatch.setattr(module, "_build_pipeline", Mock(return_value=pipeline))

    run_worker(root, config_path, eval_path, "iter_42", loader, pointer)

    pipeline.evaluate.assert_called_once_with()
    assert (pipeline.show_results.call_count == 1) is saves
    assert (pipeline.save_and_push_results.call_count == 1) is saves
    assert pointer.exists() is saves
    if saves:
        assert pointer.read_text() == str(result_path)
    model.cleanup.assert_called_once_with()


def test_worker_cleanup_runs_after_evaluation_error(tmp_path, model_payload, monkeypatch):
    import lighteval.models.megatron.megatron_runner as module
    import lighteval.utils.imports as imports_module

    root = tmp_path / "root"
    root.mkdir()
    config_path = _write_root_config(root, model_payload)
    eval_path = _write_eval_config(tmp_path / "eval.yaml", tmp_path / "output")
    monkeypatch.setattr(imports_module, "require_modules", Mock())
    monkeypatch.setattr(module, "_build_tracker", Mock(return_value=object()))
    model = SimpleNamespace(cleanup=Mock())
    pipeline = SimpleNamespace(model=model, evaluate=Mock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(module, "_build_pipeline", Mock(return_value=pipeline))

    with pytest.raises(RuntimeError, match="boom"):
        run_worker(root, config_path, eval_path, "iter_42", tmp_path / "loader", tmp_path / "pointer")

    model.cleanup.assert_called_once_with()


def test_plain_trend_outputs_only_finite_metrics_and_blank_failed_rows(tmp_path):
    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "results": {
                    "task": {
                        "acc": 0.5,
                        "acc_stderr": 0.1,
                        "count": 2,
                        "flag": True,
                        "nan": float("nan"),
                        "infinite": float("inf"),
                    },
                    "all": {"acc": 0.5},
                }
            }
        )
    )
    records = [
        {"id": "iter_1", "iteration": 1, "status": "success", "exit_code": 0, "result_path": str(result)},
        {"id": "iter_2", "iteration": 2, "status": "failed", "exit_code": 1, "result_path": str(result)},
        {"id": "iter_3", "iteration": 3, "status": "success", "exit_code": 0, "result_path": None},
    ]

    _write_outputs(tmp_path, records)

    assert json.loads((tmp_path / "summary.json").read_text()) == records
    with (tmp_path / "trend.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["id"], row["metric"], row["value"]) for row in rows] == [
        ("iter_1", "acc", "0.5"),
        ("iter_1", "count", "2.0"),
        ("iter_2", "", ""),
        ("iter_3", "", ""),
    ]
    assert (tmp_path / "trend.png").read_bytes().startswith(b"\x89PNG")
