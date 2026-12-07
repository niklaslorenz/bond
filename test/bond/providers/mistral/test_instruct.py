"""Tests for bond.providers.mistral.instruct (MistralInstructCapability)."""

from unittest.mock import MagicMock
from uuid import UUID

from returns.result import Success

from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    TextChunk,
    ToolCall,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.endpoints.chat_completions import CompletionChoice, CompletionResponse
from bond.providers.mistral.config import MistralConfig
from bond.providers.mistral.instruct import (
    MistralInstructCapability,
    MistralInstructOptions,
)
from bond.providers.mistral.mistral import Mistral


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


def make_turn(text: str = "hello") -> Turn:
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage.create(text), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text="hi")]), name="assistant"
        ),
        usage=UsageInfo(completion_tokens=1, prompt_tokens=1, total_tokens=2),
    )


def rendered_user_text(cap: MistralInstructCapability, turn: Turn) -> str:
    messages = cap._composer([turn], "do it", None)
    user_messages = [m for m in messages if isinstance(m, UserMessage)]
    return "".join(c.text for c in user_messages[0].content or [] if isinstance(c, TextChunk))


class TestInstructOptions:
    def test_include_turn_ids_defaults_to_false(self):
        assert MistralInstructOptions.model_validate({}).include_turn_ids is False

    def test_extra_config_keys_are_ignored(self):
        options = MistralInstructOptions.model_validate(
            {"type": "ems", "provider": "mistral", "extract_tasks": {"model": "m"}}
        )
        assert options.include_turn_ids is False

    def test_instruct_builds_composer_with_turn_ids(self):
        provider = Mistral(MistralConfig(api_key="test-key"))
        cap = provider.instruct({"include_turn_ids": True})
        turn = make_turn()
        assert f"## Turn: {turn.turn_id}\n" in rendered_user_text(cap, turn)

    def test_instruct_default_composer_has_no_turn_ids(self):
        provider = Mistral(MistralConfig(api_key="test-key"))
        cap = provider.instruct({})
        assert "## Turn:" not in rendered_user_text(cap, make_turn())
