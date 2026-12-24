"""Tests for bond.subsystems.thought_condensation.system (ThoughtCondensation)."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from returns.result import Failure, Success

from bond.capabilities.instruct import InstructResult
from bond.capabilities.types import TextMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    TextChunk,
    ThinkChunk,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.events import EventBus, TurnCompletedEvent
from bond.subsystems.base import Subsystem
from bond.subsystems.thought_condensation.system import (
    ThoughtCondensation,
    ThoughtCondensationOptions,
)


def make_turn(thoughts: str | None = None, tokens: int = 100) -> Turn:
    content: list = [TextChunk(text="hello")]
    if thoughts is not None:
        content.append(ThinkChunk(thinking=[TextChunk(text=thoughts)]))
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage(content=[TextChunk(text="hi")]), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=content),
            name="assistant",
        ),
        usage=UsageInfo(completion_tokens=40, prompt_tokens=10, total_tokens=tokens),
    )


def make_conversation(turn: Turn | None = None) -> Conversation:
    conv = Conversation()
    if turn is not None:
        conv.add_turn(turn)
    return conv


def make_options(**overrides) -> ThoughtCondensationOptions:
    data: dict[str, Any] = {
        "token_threshold": 50,
        "prompt": "Condense the thoughts.",
    }
    data.update(overrides)
    return ThoughtCondensationOptions.model_validate(data)


class MockInstruct:
    """InstructCapability stand-in; records calls, returns queued results."""

    def __init__(self, results: list | None = None):
        self.calls: list[dict] = []
        self._results = results if results is not None else []

    def run(self, turns, instruction, **kwargs):
        self.calls.append({"turns": list(turns), "instruction": instruction, **kwargs})
        if self._results:
            return self._results.pop(0)
        return Success(InstructResult(text="condensed!", messages=[], tool_calls=[]))


def make_subsystem(instruct: MockInstruct | None = None, **overrides) -> ThoughtCondensation:
    return ThoughtCondensation(make_options(**overrides), instruct or MockInstruct())


VALID_CONFIG = {
    "type": "thought_condensation",
    "provider": "test-provider",
    "token_threshold": 50,
    "model": "m",
    "prompt": "Condense.",
    "model_options": {},
}


class TestThoughtCondensationBasics:
    def test_is_a_subsystem(self):
        assert isinstance(make_subsystem(), Subsystem)

    def test_type_discriminator(self):
        assert ThoughtCondensation.type == "thought_condensation"

    def test_no_system_message_metadata(self):
        assert make_subsystem().get_system_message_metadata(Conversation()) is None


class TestFromConfig:
    def test_from_config_builds_subsystem(self):
        runtime = MagicMock()
        provider = MagicMock()
        instruct = MockInstruct()
        provider.instruct.return_value = instruct
        runtime.get_provider.return_value = provider

        sub = ThoughtCondensation.from_config(VALID_CONFIG, runtime)
        assert isinstance(sub, ThoughtCondensation)
        runtime.get_provider.assert_called_once_with("test-provider")
        provider.instruct.assert_called_once_with(VALID_CONFIG, runtime)
        assert sub._instruct is instruct
        assert sub._options.token_threshold == 50

    def test_from_config_missing_provider_raises(self):
        runtime = MagicMock()
        with pytest.raises(ValueError, match="provider"):
            ThoughtCondensation.from_config(
                {k: v for k, v in VALID_CONFIG.items() if k != "provider"}, runtime
            )

    def test_from_config_provider_without_instruct_raises(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = None
        runtime.get_provider.return_value = provider
        with pytest.raises(ValueError, match="instruct"):
            ThoughtCondensation.from_config(VALID_CONFIG, runtime)

    def test_from_config_invalid_options_raise(self):
        runtime = MagicMock()
        with pytest.raises(Exception):
            ThoughtCondensation.from_config({**VALID_CONFIG, "token_threshold": "x"}, runtime)


class TestCondenseThoughts:
    def test_no_content_returns_none(self):
        turn = make_turn()
        turn.assistant_response.message.content = None
        sub = make_subsystem()
        result = sub.condense_thoughts(make_conversation(turn), turn, force=False)
        assert isinstance(result, Success) and result.unwrap() is None

    def test_no_thoughts_returns_none(self):
        turn = make_turn(thoughts=None)
        sub = make_subsystem()
        result = sub.condense_thoughts(make_conversation(turn), turn, force=False)
        assert isinstance(result, Success) and result.unwrap() is None

    def test_below_threshold_returns_none_and_skips_instruct(self):
        # "short" -> 5 chars -> estimate 1 < 50
        turn = make_turn(thoughts="short")
        instruct = MockInstruct()
        sub = make_subsystem(instruct=instruct)
        result = sub.condense_thoughts(make_conversation(turn), turn, force=False)
        assert isinstance(result, Success) and result.unwrap() is None
        assert instruct.calls == []
        assert turn.assistant_response.condensed_thoughts is None

    def test_above_threshold_condenses_and_sets_message(self):
        thoughts = "x" * 400  # estimate 100 >= 50
        turn = make_turn(thoughts=thoughts)
        instruct = MockInstruct(
            [Success(InstructResult(text="condensed!", messages=[], tool_calls=[]))]
        )
        sub = make_subsystem(instruct=instruct)
        result = sub.condense_thoughts(make_conversation(turn), turn, force=False)
        assert isinstance(result, Success) and result.unwrap() == "condensed!"
        assert turn.assistant_response.condensed_thoughts == "condensed!"
        # one-shot: no turns, prompt as instruction, thoughts as context
        assert len(instruct.calls) == 1
        call = instruct.calls[0]
        assert call["turns"] == []
        assert call["instruction"] == "Condense the thoughts."
        context = call["context"]
        assert context is not None and len(context) == 1
        block = context[0]
        assert isinstance(block, TextMetadata)
        assert block.title == "thoughts"
        assert block.text == thoughts

    def test_usage_adjusted_by_compression_ratio(self):
        thoughts = "x" * 400
        turn = make_turn(thoughts=thoughts, tokens=100)  # completion=40, total=100
        instruct = MockInstruct(
            [Success(InstructResult(text="y" * 40, messages=[], tool_calls=[]))]
        )
        sub = make_subsystem(instruct=instruct)
        sub.condense_thoughts(make_conversation(turn), turn, force=False)
        # ratio 40/400 = 0.1 -> completion 4, total 100 - 40 + 4 = 64
        assert turn.usage.completion_tokens == 4
        assert turn.usage.total_tokens == 64

    def test_force_condenses_below_threshold(self):
        turn = make_turn(thoughts="short")
        instruct = MockInstruct()
        sub = make_subsystem(instruct=instruct)
        result = sub.condense_thoughts(make_conversation(turn), turn, force=True)
        assert isinstance(result, Success) and result.unwrap() == "condensed!"
        assert len(instruct.calls) == 1

    def test_instruct_failure_propagates(self):
        thoughts = "x" * 400
        turn = make_turn(thoughts=thoughts)
        instruct = MockInstruct([Failure("boom")])
        sub = make_subsystem(instruct=instruct)
        result = sub.condense_thoughts(make_conversation(turn), turn, force=False)
        assert isinstance(result, Failure) and result.failure() == "boom"
        assert turn.assistant_response.condensed_thoughts is None

    def test_empty_condensate_is_failure(self):
        thoughts = "x" * 400
        turn = make_turn(thoughts=thoughts)
        instruct = MockInstruct(
            [Success(InstructResult(text="", messages=[], tool_calls=[]))]
        )
        sub = make_subsystem(instruct=instruct)
        result = sub.condense_thoughts(make_conversation(turn), turn, force=False)
        assert isinstance(result, Failure)
        assert turn.assistant_response.condensed_thoughts is None


class TestTurnCompletedEvent:
    """The subsystem subscribes in on_register; emitting TurnCompletedEvent
    on the bus drives condensation."""

    def _fire(self, sub, conv, turn):
        bus = EventBus()
        sub.register(bus)
        bus.emit(TurnCompletedEvent(conversation=conv, turn=turn))

    def test_event_condenses(self):
        thoughts = "x" * 400
        turn = make_turn(thoughts=thoughts)
        instruct = MockInstruct()
        sub = make_subsystem(instruct=instruct)
        self._fire(sub, make_conversation(turn), turn)
        assert turn.assistant_response.condensed_thoughts == "condensed!"

    def test_event_handler_swallows_failure(self):
        thoughts = "x" * 400
        turn = make_turn(thoughts=thoughts)
        instruct = MockInstruct([Failure("boom")])
        sub = make_subsystem(instruct=instruct)
        self._fire(sub, make_conversation(turn), turn)  # logged, not raised
        assert turn.assistant_response.condensed_thoughts is None
