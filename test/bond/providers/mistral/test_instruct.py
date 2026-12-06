"""Tests for bond.providers.mistral.instruct (MistralInstructCapability)."""

from unittest.mock import MagicMock
from uuid import UUID

from returns.result import Success

from bond.conversation.types import AssistantMessage, TextChunk, UsageInfo
from bond.endpoints.chat_completions import CompletionChoice, CompletionResponse
from bond.providers.mistral.instruct import MistralInstructCapability


def make_response(text: str = "ok") -> CompletionResponse:
    return CompletionResponse(
        choices=[
            CompletionChoice(
                finish_reason="stop",  # type: ignore[arg-type]
                message=AssistantMessage(content=[TextChunk(text=text)]),
            )
        ],
        created=1234567890,
        id="chatcmpl-test",
        model="test-model",
        usage=UsageInfo(completion_tokens=10, prompt_tokens=20, total_tokens=30),
    )


def make_capability(**kwargs) -> tuple[MistralInstructCapability, MagicMock]:
    endpoint = MagicMock()
    endpoint.chat_completion.return_value = make_response()
    return MistralInstructCapability(endpoint, **kwargs), endpoint


def sent_options(endpoint: MagicMock, call_index: int = -1) -> dict:
    # chat_completion(model, messages, tools, system, model_options, ...)
    return endpoint.chat_completion.call_args_list[call_index].args[4]


class TestPromptCacheKey:
    def test_defaults_to_uuid4_when_not_provided(self):
        cap, endpoint = make_capability()
        result = cap.run([], "do", model="m")
        assert isinstance(result, Success)
        key = sent_options(endpoint)["prompt_cache_key"]
        assert UUID(key).version == 4  # valid uuid4

    def test_cache_key_stable_across_calls(self):
        cap, endpoint = make_capability()
        cap.run([], "do", model="m")
        cap.run([], "do", model="m")
        assert sent_options(endpoint, 0)["prompt_cache_key"] == sent_options(endpoint, 1)[
            "prompt_cache_key"
        ]

    def test_explicit_model_options_cache_key_preserved(self):
        cap, endpoint = make_capability()
        cap.run([], "do", model="m", model_options={"prompt_cache_key": "my-key"})
        assert sent_options(endpoint)["prompt_cache_key"] == "my-key"

    def test_explicit_cache_key_used(self):
        cap, endpoint = make_capability(cache_key="fixed-key")
        cap.run([], "do", model="m")
        assert sent_options(endpoint)["prompt_cache_key"] == "fixed-key"

    def test_instances_get_different_default_keys(self):
        cap1, _ = make_capability()
        cap2, _ = make_capability()
        assert cap1._cache_key != cap2._cache_key
