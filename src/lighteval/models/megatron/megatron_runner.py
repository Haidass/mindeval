# MIT License

# Copyright (c) 2024 The HuggingFace Team

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


_CHECKPOINT_NAME = re.compile(r"iter_([0-9]+)")


@dataclass(frozen=True)
class Checkpoint:
    root: Path
    path: Path
    id: str
    iteration: int


def scan_checkpoints(path: str | Path, checkpoint_range: str | None = None) -> tuple[Checkpoint, ...]:
    checkpoint_path = Path(path).resolve()
    if not checkpoint_path.is_dir():
        raise ValueError("checkpoint path must be a directory")

    bounds = None
    if checkpoint_range is not None:
        parts = checkpoint_range.split("-")
        if len(parts) != 2 or any(
            not part.isascii() or not part.isdecimal() or part.startswith("0") for part in parts
        ):
            raise ValueError("checkpoint range must be positive START-END")
        bounds = int(parts[0]), int(parts[1])
        if bounds[0] > bounds[1]:
            raise ValueError("checkpoint range start must not exceed end")

    match = _CHECKPOINT_NAME.fullmatch(checkpoint_path.name)
    if match:
        root = checkpoint_path.parent
        checkpoints = (
            Checkpoint(root=root, path=checkpoint_path, id=checkpoint_path.name, iteration=int(match.group(1))),
        )
    else:
        root = checkpoint_path
        checkpoints = tuple(
            Checkpoint(root=root, path=child.resolve(), id=child.name, iteration=int(child_match.group(1)))
            for child in root.iterdir()
            if child.is_dir() and (child_match := _CHECKPOINT_NAME.fullmatch(child.name))
        )

    if bounds is not None:
        checkpoints = tuple(checkpoint for checkpoint in checkpoints if bounds[0] <= checkpoint.iteration <= bounds[1])
    checkpoints = tuple(sorted(checkpoints, key=lambda checkpoint: (checkpoint.iteration, checkpoint.id)))
    if not checkpoints:
        raise ValueError("no checkpoints selected")
    return checkpoints


def build_worker_command(
    checkpoint_root: str | Path,
    checkpoint_config_path: str | Path,
    lighteval_config_path: str | Path,
    checkpoint_id: str,
    loader_root: str | Path,
    result_pointer: str | Path,
    *,
    nproc_per_node: int,
) -> list[str]:
    if nproc_per_node < 1:
        raise ValueError("nproc_per_node must be positive")
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={nproc_per_node}",
        "--local-addr=127.0.0.1",
        "-m",
        "lighteval.models.megatron.megatron_runner",
        "worker",
        "--checkpoint-root",
        str(Path(checkpoint_root).resolve()),
        "--checkpoint-config-path",
        str(Path(checkpoint_config_path).resolve()),
        "--lighteval-config-path",
        str(Path(lighteval_config_path).resolve()),
        "--checkpoint-id",
        checkpoint_id,
        "--loader-root",
        str(Path(loader_root).resolve()),
        "--result-pointer",
        str(Path(result_pointer).resolve()),
    ]


def build_worker_model_config(
    checkpoint_root: str | Path,
    checkpoint_config_path: str | Path,
    lighteval_config_path: str | Path,
    checkpoint_id: str,
    loader_root: str | Path,
):
    from lighteval.models.megatron.megatron_config import (
        MegatronCheckpointConfig,
        MegatronModelConfig,
        MegatronRunConfig,
    )

    root = Path(checkpoint_root).resolve()
    checkpoint_config = MegatronCheckpointConfig.from_path(str(checkpoint_config_path))
    run_config = MegatronRunConfig.from_path(str(lighteval_config_path))
    cache = (
        Path(run_config.logging.output_dir).resolve() / "cache" / checkpoint_id / f"rank_{os.environ.get('RANK', '0')}"
    )
    cache.mkdir(parents=True, exist_ok=True)
    return MegatronModelConfig(
        **checkpoint_config.model_dump(),
        **run_config.model_parameters.model_dump(),
        model_name=f"{root.name}-{checkpoint_id}",
        checkpoint_path=str(Path(loader_root).resolve()),
        checkpoint_id=checkpoint_id,
        tokenizer_path=str(root / "tokenizer"),
        cache_dir=str(cache),
    )


def _build_tracker(run_config):
    from lighteval.logging.evaluation_tracker import EvaluationTracker

    logging = run_config.logging
    return EvaluationTracker(
        output_dir=logging.output_dir,
        results_path_template=logging.results_path_template,
        save_details=logging.save_details,
        push_to_hub=logging.push_to_hub,
        push_to_tensorboard=logging.push_to_tensorboard,
        public=logging.public_run,
        hub_results_org=logging.results_org,
        use_wandb=logging.use_wandb,
        tensorboard_metric_prefix=logging.tensorboard_metric_prefix,
    )


def _build_pipeline(run_config, model_config, tracker):
    from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

    tasks = run_config.tasks
    parameters = PipelineParameters(
        launcher_type=ParallelismManager.MEGATRON,
        job_id=int(os.environ.get("SLURM_JOB_ID", "0")),
        dataset_loading_processes=tasks.dataset_loading_processes,
        custom_tasks_directory=tasks.custom_tasks,
        num_fewshot_seeds=tasks.num_fewshot_seeds,
        max_samples=tasks.max_samples,
        remove_reasoning_tags=run_config.remove_reasoning_tags,
        reasoning_tags=run_config.reasoning_tags,
        load_tasks_multilingual=tasks.load_tasks_multilingual,
    )
    return Pipeline(
        tasks=tasks.tasks,
        pipeline_parameters=parameters,
        evaluation_tracker=tracker,
        model_config=model_config,
    )


def run_worker(
    checkpoint_root: str | Path,
    checkpoint_config_path: str | Path,
    lighteval_config_path: str | Path,
    checkpoint_id: str,
    loader_root: str | Path,
    result_pointer: str | Path,
) -> None:
    from lighteval.models.megatron.megatron_config import MegatronRunConfig
    from lighteval.utils.imports import require_modules

    require_modules(("mindspeed_llm", "megatron", "torch_npu"), feature="Megatron backend")
    run_config = MegatronRunConfig.from_path(str(lighteval_config_path))
    model_config = build_worker_model_config(
        checkpoint_root,
        checkpoint_config_path,
        lighteval_config_path,
        checkpoint_id,
        loader_root,
    )
    pipeline = _build_pipeline(run_config, model_config, _build_tracker(run_config))
    try:
        pipeline.evaluate()
        if os.environ.get("RANK", "0") == "0":
            pipeline.show_results()
            artifacts = pipeline.save_and_push_results()
            Path(result_pointer).write_text(artifacts.result_json)
    finally:
        if getattr(pipeline, "model", None) is not None:
            pipeline.model.cleanup()


def _metric_rows(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        checkpoint_rows = []
        if record["status"] == "success" and record["result_path"]:
            results = json.loads(Path(record["result_path"]).read_text()).get("results", {})
            for task, metrics in results.items():
                if task == "all" or not isinstance(metrics, dict):
                    continue
                for metric, value in metrics.items():
                    if "stderr" in metric.lower() or isinstance(value, bool) or not isinstance(value, (int, float)):
                        continue
                    value = float(value)
                    if not math.isfinite(value):
                        continue
                    checkpoint_rows.append(
                        {
                            **record,
                            "task": task,
                            "metric": metric,
                            "value": value,
                        }
                    )
        rows.extend(checkpoint_rows or [{**record, "task": "", "metric": "", "value": ""}])
    return rows


def _render_trend(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    series = sorted({(row["task"], row["metric"]) for row in rows if row["metric"]})
    figure, axes = plt.subplots(max(1, len(series)), 1, figsize=(10, 3.2 * max(1, len(series))), squeeze=False)
    if series:
        for axis, (task, metric) in zip(axes[:, 0], series):
            points = [row for row in rows if (row["task"], row["metric"]) == (task, metric)]
            axis.plot(
                [row["iteration"] for row in points],
                [row["value"] for row in points],
                marker="o",
            )
            axis.set_title(f"{task} · {metric}", loc="left")
            axis.set_ylabel("score")
            axis.grid(True)
        axes[-1, 0].set_xlabel("checkpoint iteration")
    else:
        axes[0, 0].text(0.5, 0.5, "No evaluation results", ha="center", va="center")
        axes[0, 0].set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_outputs(output_dir: str | Path, records: list[dict]) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(records, indent=2))
    rows = _metric_rows(records)
    fields = ["id", "iteration", "status", "exit_code", "result_path", "task", "metric", "value"]
    with (output / "trend.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    _render_trend(output / "trend.png", rows)


def run_megatron_evaluation(
    checkpoint_path: str | Path,
    lighteval_config_path: str | Path,
    checkpoint_range: str | None,
    *,
    nproc_per_node: int,
) -> int:
    from lighteval.models.megatron.megatron_config import MegatronRunConfig

    checkpoints = scan_checkpoints(checkpoint_path, checkpoint_range)
    root = checkpoints[0].root
    config_path = root / "config.yaml"
    run_config = MegatronRunConfig.from_path(str(lighteval_config_path))
    output = Path(run_config.logging.output_dir).resolve()
    records = []

    for checkpoint in checkpoints:
        with TemporaryDirectory(prefix=f"lighteval-{checkpoint.id}-") as temporary:
            loader_root = Path(temporary)
            (loader_root / "latest_checkpointed_iteration.txt").write_text(f"{checkpoint.iteration}\n")
            (loader_root / checkpoint.id).symlink_to(checkpoint.path, target_is_directory=True)
            pointer = loader_root / "result.txt"
            command = build_worker_command(
                root,
                config_path,
                lighteval_config_path,
                checkpoint.id,
                loader_root,
                pointer,
                nproc_per_node=nproc_per_node,
            )
            completed = subprocess.run(command, check=False)
            result_path = pointer.read_text().strip() if pointer.exists() else None
        records.append(
            {
                "id": checkpoint.id,
                "iteration": checkpoint.iteration,
                "status": "success" if completed.returncode == 0 else "failed",
                "exit_code": completed.returncode,
                "result_path": result_path,
            }
        )
        _write_outputs(output, records)

    return 1 if any(record["exit_code"] != 0 for record in records) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Private LightEval Megatron worker")
    subparsers = parser.add_subparsers(dest="command", required=True)
    worker = subparsers.add_parser("worker")
    worker.add_argument("--checkpoint-root", required=True)
    worker.add_argument("--checkpoint-config-path", required=True)
    worker.add_argument("--lighteval-config-path", required=True)
    worker.add_argument("--checkpoint-id", required=True)
    worker.add_argument("--loader-root", required=True)
    worker.add_argument("--result-pointer", required=True)
    arguments = parser.parse_args(argv)
    run_worker(
        arguments.checkpoint_root,
        arguments.checkpoint_config_path,
        arguments.lighteval_config_path,
        arguments.checkpoint_id,
        arguments.loader_root,
        arguments.result_pointer,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
