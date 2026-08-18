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

from dataclasses import dataclass, replace
from typing import cast

import torch
import torch.nn.functional as F

from lighteval.data import GenerativeTaskDataset, LoglikelihoodDataset
from lighteval.models.abstract_model import LightevalModel
from lighteval.models.megatron.megatron_config import MegatronModelConfig
from lighteval.models.megatron.mindspeed_runtime import MindSpeedRuntime
from lighteval.models.model_output import Batch, ModelResponse
from lighteval.models.utils import uses_chat_template
from lighteval.tasks.prompt_manager import PromptManager
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.cache_management import SampleCache, cached
from lighteval.utils.parallelism import find_executable_batch_size


@dataclass(frozen=True)
class ScoreItem:
    context_ids: list[int]
    continuation_ids: list[int]


@dataclass
class PreparedScoreBatch:
    batch: Batch
    targets: list[list[int]]


@dataclass(frozen=True)
class ScoreResult:
    logprob: float
    exact_match: bool
    input_ids: list[int]
    target_ids: list[int]
    truncated: int
    padded: int


@dataclass(frozen=True)
class _PreparedGeneration:
    split_index: int
    doc: Doc
    prompt: str
    prompt_ids: list[int]
    truncated: int


class MegatronLightevalModel(LightevalModel):
    def __init__(self, config: MegatronModelConfig, *, runtime: MindSpeedRuntime | None = None):
        self.config = config
        self.runtime = runtime or MindSpeedRuntime.load(config)
        self._tokenizer = self.runtime.tokenizer
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        self._tokenizer.model_max_length = config.max_length

        self._add_special_tokens = config.add_special_tokens
        self._max_length = config.max_length
        self.skip_special_tokens = config.skip_special_tokens
        self.pairwise_tokenization = config.pairwise_tokenization
        self.move_trailing_context_space = config.move_trailing_context_space
        self.multichoice_continuations_start_space = config.multichoice_continuations_start_space
        self.batch_size = config.batch_size
        self.device = self.runtime.device

        self.use_chat_template = uses_chat_template(
            tokenizer=self._tokenizer,
            override_chat_template=config.override_chat_template,
        )
        self.prompt_manager = PromptManager(
            use_chat_template=self.use_chat_template,
            tokenizer=self._tokenizer,
            system_prompt=config.system_prompt,
        )
        self._cache = SampleCache(config)
        self._cleaned = False

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def add_special_tokens(self) -> bool:
        return self._add_special_tokens

    @property
    def max_length(self) -> int:
        return self._max_length

    def tok_decode(self, tokens) -> list[str]:
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=self.skip_special_tokens)

    def cleanup(self) -> None:
        if not self._cleaned:
            self.runtime.cleanup()
            self._cleaned = True

    def _prepare_score_batch(self, items: list[ScoreItem]) -> PreparedScoreBatch:
        inputs: list[list[int]] = []
        targets: list[list[int]] = []
        truncated: list[int] = []

        for item in items:
            full = item.context_ids + item.continuation_ids
            window = full[-(self.max_length + 1) :]
            model_input = window[:-1]
            target_count = min(len(item.continuation_ids), len(model_input))
            inputs.append(model_input)
            targets.append(item.continuation_ids[-target_count:] if target_count else [])
            truncated.append(len(full) - len(window))

        padding_length = max(len(tokens) for tokens in inputs)
        tensors: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        lengths: list[int] = []
        padded: list[int] = []
        for tokens in inputs:
            length = len(tokens)
            pad_count = padding_length - length
            tensors.append(
                torch.tensor(
                    tokens + [self.tokenizer.pad_token_id] * pad_count,
                    dtype=torch.long,
                    device=self.device,
                )
            )
            masks.append(
                torch.tensor(
                    [True] * length + [False] * pad_count,
                    dtype=torch.bool,
                    device=self.device,
                )
            )
            lengths.append(length)
            padded.append(pad_count)

        return PreparedScoreBatch(
            batch=Batch(
                input_ids=torch.stack(tensors),
                input_mask=torch.stack(masks),
                input_lengths=lengths,
                truncated=truncated,
                padded=padded,
            ),
            targets=targets,
        )

    def _get_batch_size(self, max_input_length: int, *, starting_batch_size: int = 128) -> int:
        if self.batch_size is not None:
            return self.batch_size

        @find_executable_batch_size(starting_batch_size=starting_batch_size)
        def probe(batch_size: int) -> int:
            input_ids = torch.ones(
                (batch_size, max_input_length),
                dtype=torch.long,
                device=self.device,
            )
            F.log_softmax(self.runtime.forward_logits(input_ids).float(), dim=-1)
            return batch_size

        return probe()

    def _score_items(self, items: list[ScoreItem]) -> list[ScoreResult]:
        results: list[ScoreResult | None] = [None] * len(items)
        scored_indices = [index for index, item in enumerate(items) if item.continuation_ids]

        for index, item in enumerate(items):
            if not item.continuation_ids:
                input_ids = [int(token) for token in item.context_ids[-self.max_length :]]
                results[index] = ScoreResult(
                    logprob=0.0,
                    exact_match=True,
                    input_ids=input_ids,
                    target_ids=[],
                    truncated=max(0, len(item.context_ids) - self.max_length),
                    padded=0,
                )

        if not scored_indices:
            return cast(list[ScoreResult], results)

        prepared = self._prepare_score_batch([items[index] for index in scored_indices])
        logits = self.runtime.forward_logits(prepared.batch.input_ids).float()
        logprobs = F.log_softmax(logits, dim=-1)

        for batch_index, (item_index, target_ids) in enumerate(zip(scored_indices, prepared.targets)):
            input_length = prepared.batch.input_lengths[batch_index]
            target = torch.tensor(target_ids, dtype=torch.long, device=self.device)
            selected = logprobs[batch_index, input_length - len(target) : input_length]
            input_ids = prepared.batch.input_ids[batch_index, :input_length].tolist()
            results[item_index] = ScoreResult(
                logprob=float(selected.gather(1, target.unsqueeze(1)).sum().item()),
                exact_match=bool(torch.equal(selected.argmax(dim=-1), target)),
                input_ids=[int(token) for token in input_ids],
                target_ids=[int(token) for token in target.tolist()],
                truncated=int(prepared.batch.truncated[batch_index]),
                padded=int(prepared.batch.padded[batch_index]),
            )

        return cast(list[ScoreResult], results)

    def _rolling_windows(self, prefix_ids: list[int], target_ids: list[int]) -> list[ScoreItem]:
        if not target_ids:
            return []

        context_ids = prefix_ids[-self.max_length :] or [self.tokenizer.eos_token_id]
        first_window_size = self.max_length - len(context_ids) + 1
        windows = [
            ScoreItem(
                context_ids=context_ids,
                continuation_ids=target_ids[:first_window_size],
            )
        ]
        for start in range(first_window_size, len(target_ids), self.max_length):
            windows.append(
                ScoreItem(
                    context_ids=[target_ids[start - 1]],
                    continuation_ids=target_ids[start : start + self.max_length],
                )
            )
        return windows

    def _prepare_loglikelihood_doc(self, doc: Doc) -> tuple[str, list[ScoreItem]]:
        prompt = self.prompt_manager.prepare_prompt(doc)
        choices = []
        for choice in doc.choices:
            if choice and self.multichoice_continuations_start_space is True and not choice.startswith(" "):
                choice = f" {choice}"
            elif choice and self.multichoice_continuations_start_space is False:
                choice = choice.lstrip()
            choices.append(choice)

        contexts, continuations = self.tok_encode_pair(
            prompt,
            choices,
            pairwise=self.pairwise_tokenization,
        )
        prompt_ids = self.tok_encode(prompt)
        items = []
        for choice, context_ids, continuation_ids in zip(choices, contexts, continuations):
            if choice == "":
                context_ids = prompt_ids
                continuation_ids = []
            if prompt == "":
                context_ids = [self.tokenizer.eos_token_id]
            items.append(
                ScoreItem(
                    context_ids=[int(token) for token in context_ids],
                    continuation_ids=[int(token) for token in continuation_ids],
                )
            )
        return prompt, items

    @cached(SamplingMethod.LOGPROBS)
    def loglikelihood(self, docs: list[Doc]) -> list[ModelResponse]:
        dataset = LoglikelihoodDataset(requests=docs, num_dataset_splits=1)
        responses: list[ModelResponse] = []

        for split in dataset.splits_iterator():
            prepared_docs = [self._prepare_loglikelihood_doc(doc) for doc in split]
            max_input_length = max(
                (
                    min(self.max_length, max(1, len(item.context_ids) + len(item.continuation_ids) - 1))
                    for _, items in prepared_docs
                    for item in items
                    if item.continuation_ids
                ),
                default=1,
            )
            choice_batch_size = self._get_batch_size(max_input_length)
            max_choices = max(len(items) for _, items in prepared_docs)
            doc_batch_size = max(1, choice_batch_size // max_choices)

            for start in range(0, len(prepared_docs), doc_batch_size):
                batch_docs = prepared_docs[start : start + doc_batch_size]
                items = [item for _, doc_items in batch_docs for item in doc_items]
                choice_counts = [len(doc_items) for _, doc_items in batch_docs]
                scored = []
                for choice_start in range(0, len(items), choice_batch_size):
                    scored.extend(self._score_items(items[choice_start : choice_start + choice_batch_size]))

                offset = 0
                for (prompt, _), choice_count in zip(batch_docs, choice_counts):
                    current = scored[offset : offset + choice_count]
                    offset += choice_count
                    responses.append(
                        ModelResponse(
                            input=prompt,
                            input_tokens=current[0].input_ids,
                            output_tokens=[entry.target_ids for entry in current],
                            logprobs=[entry.logprob for entry in current],
                            argmax_logits_eq_gold=[entry.exact_match for entry in current],
                            truncated_tokens_count=max(entry.truncated for entry in current),
                            padded_tokens_count=max(entry.padded for entry in current),
                        )
                    )

        return dataset.get_original_order(responses)

    @cached(SamplingMethod.PERPLEXITY)
    def loglikelihood_rolling(self, docs: list[Doc]) -> list[ModelResponse]:
        responses: list[ModelResponse] = []
        for doc in docs:
            conditioning_doc = replace(doc, query="")
            conditioning_prompt = self.prompt_manager.prepare_prompt(conditioning_doc)
            prefix_ids = [
                int(token)
                for token in self.tok_encode(
                    conditioning_prompt,
                    add_special_tokens=self.add_special_tokens,
                )
            ]
            target_ids = [int(token) for token in self.tok_encode(doc.query, add_special_tokens=False)]
            windows = self._rolling_windows(prefix_ids, target_ids)

            scored: list[ScoreResult] = []
            if windows:
                max_input_length = max(
                    min(self.max_length, len(window.context_ids) + len(window.continuation_ids) - 1)
                    for window in windows
                )
                batch_size = self._get_batch_size(max_input_length)
                for start in range(0, len(windows), batch_size):
                    scored.extend(self._score_items(windows[start : start + batch_size]))

            responses.append(
                ModelResponse(
                    logprobs=[float(sum(entry.logprob for entry in scored))],
                    input_tokens=prefix_ids,
                    output_tokens=[target_ids],
                    truncated_tokens_count=max(0, len(prefix_ids) - self.max_length),
                    padded_tokens_count=max((entry.padded for entry in scored), default=0),
                )
            )
        return responses

    def _trim_generated(
        self,
        token_ids: list[int],
        stop_sequences: list[str],
        *,
        trim_partial_stop: bool = False,
    ) -> tuple[list[int], str, bool]:
        eos_position = next(
            (index for index, token_id in enumerate(token_ids) if token_id == self.tokenizer.eos_token_id),
            len(token_ids),
        )
        candidate = [int(token) for token in token_ids[:eos_position]]
        stopped = eos_position != len(token_ids)
        decoded = self.tokenizer.decode(candidate, skip_special_tokens=self.skip_special_tokens)
        search_text = self.tokenizer.decode(candidate, skip_special_tokens=False)

        stop_positions = [search_text.find(stop) for stop in stop_sequences if stop and stop in search_text]
        trim_position = min(stop_positions) if stop_positions else None
        if trim_position is not None:
            stopped = True
        elif trim_partial_stop:
            partial_positions = [
                len(search_text) - prefix_length
                for stop in stop_sequences
                if stop
                for prefix_length in range(1, min(len(stop) - 1, len(search_text)) + 1)
                if search_text.endswith(stop[:prefix_length])
            ]
            if partial_positions:
                trim_position = min(partial_positions)

        if trim_position is not None:
            retained_count = 0
            for end in range(1, len(candidate) + 1):
                prefix = self.tokenizer.decode(
                    candidate[:end],
                    skip_special_tokens=False,
                )
                if search_text.startswith(prefix) and len(prefix) <= trim_position:
                    retained_count = end
            candidate = candidate[:retained_count]
            decoded = self.tokenizer.decode(candidate, skip_special_tokens=self.skip_special_tokens)

        return candidate, decoded, stopped

    def _greedy_with_logits(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        stop_sequences: list[str],
    ) -> tuple[list[int], str, list[list[float]]]:
        sequence = list(prompt_ids)
        generated: list[int] = []
        rows: list[list[float]] = []
        exhausted = True

        for _ in range(max_new_tokens):
            input_ids = torch.tensor([sequence], dtype=torch.long, device=self.device)
            row = self.runtime.forward_logits(input_ids)[0, -1]
            next_token = int(row.argmax().item())
            rows.append([float(value) for value in row.detach().cpu().tolist()])
            generated, _, stopped = self._trim_generated(
                [*generated, next_token],
                stop_sequences,
                trim_partial_stop=False,
            )
            if stopped:
                exhausted = False
                rows = rows[: len(generated)]
                break
            sequence.append(next_token)

        generated, text, _ = self._trim_generated(
            generated,
            stop_sequences,
            trim_partial_stop=exhausted,
        )
        rows = rows[: len(generated)]
        return generated, text, rows

    def _generation_budget(self, doc: Doc) -> int:
        configured_max = self.config.generation_parameters.max_new_tokens
        max_new_tokens = (
            doc.generation_size
            if doc.generation_size is not None
            else configured_max
            if configured_max is not None
            else self.config.max_gen_toks
        )
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if max_new_tokens >= self.max_length:
            raise ValueError("max_new_tokens must be smaller than max_length")
        return max_new_tokens

    def _group_generation_docs(self, docs: list[Doc]) -> dict[int, list[tuple[int, Doc]]]:
        grouped_docs: dict[int, list[tuple[int, Doc]]] = {}
        for split_index, doc in enumerate(docs):
            grouped_docs.setdefault(self._generation_budget(doc), []).append((split_index, doc))
        return grouped_docs

    def _prepare_generation(
        self,
        split_index: int,
        doc: Doc,
        *,
        max_new_tokens: int,
    ) -> _PreparedGeneration:
        prompt = self.prompt_manager.prepare_prompt(doc)
        original_ids = [
            int(token)
            for token in self.tok_encode(
                prompt,
                add_special_tokens=self.add_special_tokens,
            )
        ]
        prompt_ids = original_ids[-(self.max_length - max_new_tokens) :]
        truncated = max(0, len(original_ids) - len(prompt_ids))
        if not prompt_ids:
            prompt_ids = [self.tokenizer.eos_token_id]
        return _PreparedGeneration(
            split_index=split_index,
            doc=doc,
            prompt=prompt,
            prompt_ids=prompt_ids,
            truncated=truncated,
        )

    def _generation_stop_sequences(self, doc: Doc) -> list[str]:
        return [
            *(self.config.generation_parameters.stop_tokens or []),
            *(doc.stop_sequences or []),
        ]

    def _ordinary_generation_outputs(
        self,
        batch: list[_PreparedGeneration],
        *,
        max_new_tokens: int,
    ) -> list[tuple[list[int], str, None]]:
        generated = (
            [[] for _ in batch]
            if max_new_tokens == 0
            else self.runtime.generate_tokens(
                [prepared.prompt_ids for prepared in batch],
                max_new_tokens=max_new_tokens,
            )
        )
        outputs = []
        for token_ids, prepared in zip(generated, batch):
            generated_ids, text, _ = self._trim_generated(
                token_ids,
                self._generation_stop_sequences(prepared.doc),
                trim_partial_stop=(len(token_ids) >= max_new_tokens and self.tokenizer.eos_token_id not in token_ids),
            )
            outputs.append((generated_ids, text, None))
        return outputs

    def _generation_response(
        self,
        prepared: _PreparedGeneration,
        output: tuple[list[int], str, list[list[float]] | None],
        *,
        padding_length: int,
    ) -> ModelResponse:
        generated_ids, text, logits = output
        return ModelResponse(
            input=prepared.prompt,
            input_tokens=prepared.prompt_ids,
            text=[text],
            output_tokens=[generated_ids],
            logits=logits,
            truncated_tokens_count=prepared.truncated,
            padded_tokens_count=padding_length - len(prepared.prompt_ids),
        )

    def _run_generation_group(
        self,
        indexed_docs: list[tuple[int, Doc]],
        *,
        max_new_tokens: int,
    ) -> list[tuple[int, ModelResponse]]:
        prepared = [
            self._prepare_generation(split_index, doc, max_new_tokens=max_new_tokens)
            for split_index, doc in indexed_docs
        ]
        if max_new_tokens == 0 or prepared[0].doc.use_logits:
            batch_size = 1
        else:
            max_input_length = min(
                self.max_length,
                max(len(item.prompt_ids) for item in prepared) + max_new_tokens,
            )
            batch_size = self._get_batch_size(max_input_length)

        responses = []
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            padding_length = max(len(item.prompt_ids) for item in batch)
            if batch[0].doc.use_logits:
                outputs = [
                    self._greedy_with_logits(
                        item.prompt_ids,
                        max_new_tokens=max_new_tokens,
                        stop_sequences=self._generation_stop_sequences(item.doc),
                    )
                    for item in batch
                ]
            else:
                outputs = self._ordinary_generation_outputs(batch, max_new_tokens=max_new_tokens)

            responses.extend(
                (item.split_index, self._generation_response(item, output, padding_length=padding_length))
                for item, output in zip(batch, outputs)
            )
        return responses

    @cached(SamplingMethod.GENERATIVE)
    def greedy_until(self, docs: list[Doc]) -> list[ModelResponse]:
        if any(doc.num_samples != 1 for doc in docs):
            raise NotImplementedError("The single-NPU Megatron backend supports num_samples=1")
        if not docs:
            return []

        dataset = GenerativeTaskDataset(requests=docs, num_dataset_splits=None)
        responses: list[ModelResponse] = []

        for split in dataset.splits_iterator():
            split_responses: list[ModelResponse | None] = [None] * len(split)
            grouped_docs = self._group_generation_docs(list(split))
            for max_new_tokens, indexed_docs in grouped_docs.items():
                for split_index, response in self._run_generation_group(
                    indexed_docs,
                    max_new_tokens=max_new_tokens,
                ):
                    split_responses[split_index] = response

            responses.extend(cast(list[ModelResponse], split_responses))

        return dataset.get_original_order(responses)
