# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
from typing import Annotated

from typer import Option

from lighteval.utils.imports import require_modules


def megatron(
    checkpoint_config_path: Annotated[
        str,
        Option(help="Path to the Megatron model configuration YAML."),
    ],
    lighteval_config_path: Annotated[
        str,
        Option(help="Path to the LightEval run configuration YAML."),
    ],
):
    require_modules(("mindspeed_llm", "megatron", "torch_npu"), feature="Megatron backend")

    from lighteval.logging.evaluation_tracker import EvaluationTracker
    from lighteval.models.megatron.megatron_config import MegatronModelConfig, MegatronRunConfig
    from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

    model_config = MegatronModelConfig.from_path(checkpoint_config_path)
    run_config = MegatronRunConfig.from_path(lighteval_config_path)
    evaluation_tracker = EvaluationTracker(
        output_dir=run_config.logging.output_dir,
        results_path_template=run_config.logging.results_path_template,
        save_details=run_config.logging.save_details,
        push_to_hub=run_config.logging.push_to_hub,
        push_to_tensorboard=run_config.logging.push_to_tensorboard,
        public=run_config.logging.public_run,
        hub_results_org=run_config.logging.results_org,
        use_wandb=run_config.logging.use_wandb,
        tensorboard_metric_prefix=run_config.logging.tensorboard_metric_prefix,
    )
    pipeline_parameters = PipelineParameters(
        launcher_type=ParallelismManager.MEGATRON,
        job_id=int(os.environ.get("SLURM_JOB_ID", "0")),
        dataset_loading_processes=run_config.tasks.dataset_loading_processes,
        custom_tasks_directory=run_config.tasks.custom_tasks,
        num_fewshot_seeds=run_config.tasks.num_fewshot_seeds,
        max_samples=run_config.tasks.max_samples,
        remove_reasoning_tags=run_config.remove_reasoning_tags,
        reasoning_tags=run_config.reasoning_tags,
        load_tasks_multilingual=run_config.tasks.load_tasks_multilingual,
    )
    pipeline = Pipeline(
        tasks=run_config.tasks.tasks,
        pipeline_parameters=pipeline_parameters,
        evaluation_tracker=evaluation_tracker,
        model_config=model_config,
    )

    pipeline.evaluate()
    pipeline.show_results()
    results = pipeline.get_results()
    details = pipeline.get_details()
    pipeline.save_and_push_results()
    return results, details
