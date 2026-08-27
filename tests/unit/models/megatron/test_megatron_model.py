# MIT License

from collections import Counter
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lighteval.models.megatron.megatron_config import MegatronModelConfig
from lighteval.models.megatron.megatron_model import MegatronLightevalModel, ScoreItem
from lighteval.tasks.requests import Doc


class CharacterTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    model_max_length = 4096
    chat_template = None

    def __init__(self):
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,! ?"
        self._char_to_id = {character: index + 1 for index, character in enumerate(dict.fromkeys(alphabet))}
        self._id_to_char = {value: key for key, value in self._char_to_id.items()}

    def __len__(self):
        return max(self._id_to_char) + 1

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [self._char_to_id[character] for character in text]

    def decode(self, tokens, skip_special_tokens=True):
        del skip_special_tokens
        return "".join(self._id_to_char[int(token)] for token in tokens if int(token) != self.eos_token_id)

    def batch_decode(self, tokens, skip_special_tokens=True):
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in tokens]


class FakeRuntime:
    def __init__(self):
        self.tokenizer = CharacterTokenizer()
        self.device = torch.device("cpu")
        self.args = SimpleNamespace()
        self.forward_logits = Mock()
        self.generate_tokens = Mock()
        self.cleanup = Mock()


@pytest.fixture
def model_config(tmp_path, model_payload):
    return MegatronModelConfig(
        model_name="qwen-test-iter_0000042",
        model_provider=model_payload["model_provider"],
        megatron_argv=model_payload["megatron_argv"],
        checkpoint_id="iter_0000042",
        checkpoint_path=str(tmp_path / "loader"),
        tokenizer_path=str(tmp_path / "root" / "tokenizer"),
        cache_dir=str(tmp_path / "cache"),
        system_prompt="Answer precisely.",
        batch_size=2,
        max_length=8,
        max_gen_toks=4,
        add_special_tokens=False,
        skip_special_tokens=True,
        pairwise_tokenization=False,
        move_trailing_context_space=True,
        multichoice_continuations_start_space=None,
        override_chat_template=None,
        use_kv_cache=True,
        seed=1234,
    )


@pytest.fixture
def fake_runtime():
    return FakeRuntime()


def test_model_base_uses_runtime_config_and_cleanup_is_idempotent(model_config, fake_runtime):
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)

    assert model.tokenizer is fake_runtime.tokenizer
    assert model.max_length == model_config.max_length
    assert model.batch_size == model_config.batch_size
    assert model.prompt_manager.system_prompt == model_config.system_prompt
    assert model._cache.model_config is model_config

    model.cleanup()
    model.cleanup()
    fake_runtime.cleanup.assert_called_once_with()


def test_prepare_score_batch_preserves_causal_shift_and_padding(model_config, fake_runtime):
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)

    prepared = model._prepare_score_batch(
        [
            ScoreItem(context_ids=[1, 2], continuation_ids=[3, 4]),
            ScoreItem(context_ids=[1], continuation_ids=[5]),
        ]
    )

    assert prepared.batch.input_ids.tolist() == [[1, 2, 3], [1, 0, 0]]
    assert prepared.batch.input_mask.tolist() == [[True, True, True], [True, False, False]]
    assert prepared.batch.input_lengths == [3, 1]
    assert prepared.batch.truncated == [0, 0]
    assert prepared.batch.padded == [0, 2]
    assert prepared.targets == [[3, 4], [5]]


def _causal_logits(runtime):
    def forward(input_ids):
        vocab_size = len(runtime.tokenizer)
        logits = torch.full((*input_ids.shape, vocab_size), -4.0, dtype=torch.float16)
        predicted = (input_ids + 1).clamp(max=vocab_size - 1)
        return logits.scatter(2, predicted.unsqueeze(-1), 4.0)

    runtime.forward_logits = Mock(side_effect=forward)


def test_loglikelihood_batches_choices_and_restores_document_order(model_config, fake_runtime):
    model_config.batch_size = 3
    model_config.system_prompt = None
    _causal_logits(fake_runtime)
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)
    docs = [
        Doc(query="a", choices=["b", "c"], gold_index=0),
        Doc(query="ab", choices=["cd", "ce", "d"], gold_index=0),
    ]

    responses = MegatronLightevalModel.loglikelihood.__wrapped__(model, docs)

    assert [response.input for response in responses] == ["a", "ab"]
    assert [len(response.logprobs) for response in responses] == [2, 3]
    assert responses[0].argmax_logits_eq_gold == [True, False]
    assert responses[1].argmax_logits_eq_gold == [True, False, False]
    assert responses[0].output_tokens == [[2], [3]]
    assert responses[1].output_tokens == [[3, 4], [3, 5], [4]]
    assert [call.args[0].shape[0] for call in fake_runtime.forward_logits.call_args_list] == [3, 2]


def test_loglikelihood_empty_prompt_uses_eos_causal_sentinel(model_config, fake_runtime):
    model_config.system_prompt = None
    _causal_logits(fake_runtime)
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)

    response = MegatronLightevalModel.loglikelihood.__wrapped__(model, [Doc(query="", choices=["a"], gold_index=0)])[0]

    assert response.input_tokens == [model.tokenizer.eos_token_id]
    assert response.output_tokens == [[1]]
    assert response.argmax_logits_eq_gold == [True]


@pytest.mark.parametrize(
    ("max_length_multiple", "extra_tokens"),
    [(0, 0), (0, 1), (1, 0), (1, 1), (2, 3)],
)
def test_rolling_windows_score_each_target_once(model_config, fake_runtime, max_length_multiple, extra_tokens):
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)
    target_ids = list(range(101, 101 + max_length_multiple * model.max_length + extra_tokens))

    windows = model._rolling_windows([], target_ids)

    if not target_ids:
        assert windows == []
        return
    scored_ids = [token for window in windows for token in window.continuation_ids]
    assert scored_ids == target_ids
    assert Counter(scored_ids) == Counter(target_ids)
    assert windows[0].context_ids == [model.tokenizer.eos_token_id]
    assert all(len(window.context_ids) + len(window.continuation_ids) - 1 <= model.max_length for window in windows)
    for previous, current in pairwise(windows):
        assert current.context_ids == [previous.continuation_ids[-1]]


def test_rolling_empty_text_returns_zero_without_runtime(model_config, fake_runtime):
    model_config.system_prompt = None
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)
    model._score_items = Mock()

    response = MegatronLightevalModel.loglikelihood_rolling.__wrapped__(
        model, [Doc(query="", choices=[], gold_index=0)]
    )[0]

    assert response.logprobs == [0.0]
    assert response.output_tokens == [[]]
    model._score_items.assert_not_called()
    fake_runtime.forward_logits.assert_not_called()


def test_ordinary_generation_returns_text_aligned_with_tokens(model_config, fake_runtime):
    model_config.system_prompt = None
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)
    prompt_ids = model.tokenizer.encode("q")
    generated_ids = model.tokenizer.encode("answer")
    fake_runtime.generate_tokens.return_value = [generated_ids]

    response = MegatronLightevalModel.greedy_until.__wrapped__(
        model, [Doc(query="q", choices=[], gold_index=0, generation_size=6)]
    )[0]

    fake_runtime.generate_tokens.assert_called_once_with([prompt_ids], max_new_tokens=6)
    fake_runtime.forward_logits.assert_not_called()
    assert response.text == ["answer"]
    assert response.output_tokens == [generated_ids]
    assert model.tokenizer.decode(response.output_tokens[0]) == response.text[0]


def test_zero_generation_budget_skips_runtime(model_config, fake_runtime):
    model_config.system_prompt = None
    model = MegatronLightevalModel(model_config, runtime=fake_runtime)

    responses = MegatronLightevalModel.greedy_until.__wrapped__(
        model,
        [
            Doc(query="b", choices=[], gold_index=0, generation_size=0),
            Doc(query="aaaa", choices=[], gold_index=0, generation_size=0),
        ],
    )

    fake_runtime.generate_tokens.assert_not_called()
    fake_runtime.forward_logits.assert_not_called()
    assert [response.text for response in responses] == [[""], [""]]
    assert [response.output_tokens for response in responses] == [[[]], [[]]]
