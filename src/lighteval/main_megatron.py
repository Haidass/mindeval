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

from typing import Annotated

import typer
from typer import Option

from lighteval.models.megatron.megatron_runner import run_megatron_evaluation


def megatron(
    checkpoint_path: Annotated[
        str,
        Option(help="Megatron checkpoint root or iter directory."),
    ],
    lighteval_config_path: Annotated[
        str,
        Option(help="LightEval evaluation YAML."),
    ],
    nproc_per_node: Annotated[
        int,
        Option(min=1, help="Worker processes for this runtime launch."),
    ],
    checkpoint_range: Annotated[
        str | None,
        Option("--range", help="Inclusive START-END checkpoint range."),
    ] = None,
) -> None:
    """Evaluate one or all Megatron checkpoints through isolated workers."""

    exit_code = run_megatron_evaluation(
        checkpoint_path,
        lighteval_config_path,
        checkpoint_range,
        nproc_per_node=nproc_per_node,
    )
    if exit_code:
        raise typer.Exit(exit_code)
