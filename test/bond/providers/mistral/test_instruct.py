"""Tests for bond.providers.mistral.instruct (MistralInstruct)."""

from unittest.mock import MagicMock
from uuid import UUID

from returns.result import Success

from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    TextChunk,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.endpoints.chat_completions import CompletionChoice, CompletionResponse
from bond.providers.mistral.config import MistralConfig
from bond.providers.mistral.instruct import (
    MistralInstruct,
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


def make_capability(**option_kwargs) -> tuple[MistralInstruct, MagicMock]:
    endpoint = MagicMock()
    endpoint.chat_completion.return_value = make_response()
    options = MistralInstructOptions(model="test-model", **option_kwargs)
    return MistralInstruct(endpoint, options), endpoint


def sent_options(endpoint: MagicMock, call_index: int = -1) -> dict:
    # chat_completion(model, messages, tools, system_message, model_options, ...)
    return endpoint.chat_completion.call_args_list[call_index].args[4]


class TestPromptCacheKey:
    def test_defaults_to_uuid4_when_not_provided(self):
        cap, endpoint = make_capability()
        result = cap.run([], "do")
        assert isinstance(result, Success)
        key = sent_options(endpoint)["prompt_cache_key"]
        assert UUID(key).version == 4  # valid uuid4

    def test_cache_key_stable_across_calls(self):
        cap, endpoint = make_capability()
        cap.run([], "do")
        cap.run([], "do")
        assert sent_options(endpoint, 0)["prompt_cache_key"] == sent_options(
            endpoint, 1
        )["prompt_cache_key"]

    def test_explicit_model_options_cache_key_preserved(self):
        cap, endpoint = make_capability(
            model_options={"prompt_cache_key": "my-key"}
        )
        cap.run([], "do")
        assert sent_options(endpoint)["prompt_cache_key"] == "my-key"

    def test_instances_get_different_default_keys(self):
        cap1, _ = make_capability()
        cap2, _ = make_capability()
        key1 = cap1._options.model_options["prompt_cache_key"]
        key2 = cap2._options.model_options["prompt_cache_key"]
        assert key1 != key2

    def test_caller_options_object_is_not_mutated(self):
        endpoint = MagicMock()
        endpoint.chat_completion.return_value = make_response()
        options = MistralInstructOptions(model="test-model")
        MistralInstruct(endpoint, options)
        assert "prompt_cache_key" not in options.model_options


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


def rendered_turn_text(cap: MistralInstruct, turn: Turn) -> str:
    return cap._turn_renderer.render_turn(turn)


class TestInstructOptions:
    def test_model_is_required(self):
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            MistralInstructOptions.model_validate({})

    def test_include_turn_ids_defaults_to_false(self):
        assert (
            MistralInstructOptions.model_validate({"model": "m"}).include_turn_ids
            is False
        )

    def test_extra_config_keys_are_ignored(self):
        options = MistralInstructOptions.model_validate(
            {"model": "m", "type": "ems", "provider": "mistral", "extract_tasks": {}}
        )
        assert options.include_turn_ids is False

    def test_instruct_builds_renderer_with_turn_ids(self):
        provider = Mistral(MistralConfig(api_key="test-key"))
        cap = provider.instruct({"model": "m", "include_turn_ids": True})
        turn = make_turn()
        assert f"## Turn: {turn.turn_id}\n" in rendered_turn_text(cap, turn)

    def test_instruct_default_renderer_has_no_turn_ids(self):
        provider = Mistral(MistralConfig(api_key="test-key"))
        cap = provider.instruct({"model": "m"})
        assert "## Turn:" not in rendered_turn_text(cap, make_turn())


class TestRun:
    def test_instruction_goes_into_separate_system_message(self):
        cap, endpoint = make_capability()
        result = cap.run([make_turn("hello world")], "Summarize this")
        assert isinstance(result, Success)
        call = endpoint.chat_completion.call_args_list[0]
        messages = call.args[1]
        system_message = call.args[3]
        # turns render into the single user message
        assert len(messages) == 1
        assert isinstance(messages[0], UserMessage)
        user_text = "".join(
            c.text for c in messages[0].content or [] if isinstance(c, TextChunk)
        )
        assert "hello world" in user_text
        # instruction is the separately passed system message
        system_text = "".join(
            c.text for c in system_message.content or [] if isinstance(c, TextChunk)
        )
        assert system_text == "Summarize this"
