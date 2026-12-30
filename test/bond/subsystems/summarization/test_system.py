"""Tests for bond.subsystems.summarization.system (Summarization)."""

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
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.events import EventBus, TurnCompletedEvent
from bond.subsystems.base import Subsystem
from bond.subsystems.summarization.system import (
    SUMMARY_CREATION_FAILED_TEXT,
    Summarization,
    SummarizationOptions,
)


def make_turn(tokens: int = 100, text: str = "hi") -> Turn:
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage(content=[TextChunk(text=text)]), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text="hello")]),
            name="assistant",
        ),
        usage=UsageInfo(completion_tokens=1, prompt_tokens=2, total_tokens=tokens),
    )


def make_conversation(n_turns: int, tokens: int = 100) -> Conversation:
    conv = Conversation()
    for i in range(n_turns):
        conv.add_turn(make_turn(tokens=tokens, text=f"msg {i}"))
    return conv


def make_options(**overrides) -> SummarizationOptions:
    data: dict[str, Any] = {
        "token_threshold": 50,
        "keep_turns": 1,
        "min_summarized_turns": 1,
        "prompt": "Summarize the turns.",
    }
    data.update(overrides)
    return SummarizationOptions.model_validate(data)


class MockInstruct:
    """InstructCapability stand-in; records calls, returns queued results."""

    def __init__(self, results: list | None = None):
        self.calls: list[dict] = []
        self._results = results if results is not None else []

    def run(self, turns, instruction, **kwargs):
        self.calls.append({"turns": list(turns), "instruction": instruction, **kwargs})
        if self._results:
            return self._results.pop(0)
        return Success(InstructResult(text="the summary", messages=[], tool_calls=[]))


def make_subsystem(instruct: MockInstruct | None = None, **overrides) -> Summarization:
    return Summarization(make_options(**overrides), instruct or MockInstruct())


VALID_CONFIG = {
    "type": "summarization",
    "provider": "test-provider",
    "token_threshold": 50,
    "keep_turns": 1,
    "min_summarized_turns": 1,
    "model": "m",
    "prompt": "Summarize.",
    "model_options": {},
}


class TestSummarizationBasics:
    def test_is_a_subsystem(self):
        assert isinstance(make_subsystem(), Subsystem)

    def test_type_discriminator(self):
        assert Summarization.type == "summarization"

    def test_no_system_message_metadata(self):
        assert make_subsystem().get_system_message_metadata(Conversation()) is None


class TestFromConfig:
    def test_from_config_builds_subsystem(self):
        runtime = MagicMock()
        provider = MagicMock()
        instruct = MockInstruct()
        provider.instruct.return_value = instruct
        runtime.get_provider.return_value = provider

        sub = Summarization.from_config(VALID_CONFIG, runtime)
        assert isinstance(sub, Summarization)
        runtime.get_provider.assert_called_once_with("test-provider")
        provider.instruct.assert_called_once()
        assert sub._instruct is instruct
        assert sub._options.token_threshold == 50

    def test_from_config_missing_provider_raises(self):
        runtime = MagicMock()
        with pytest.raises(ValueError, match="provider"):
            Summarization.from_config({k: v for k, v in VALID_CONFIG.items() if k != "provider"}, runtime)

    def test_from_config_provider_without_instruct_raises(self):
        runtime = MagicMock()
        provider = MagicMock()
        provider.instruct.return_value = None
        runtime.get_provider.return_value = provider
        with pytest.raises(ValueError, match="instruct"):
            Summarization.from_config(VALID_CONFIG, runtime)

    def test_from_config_rejects_bad_options(self):
        runtime = MagicMock()
        bad = {**VALID_CONFIG, "token_threshold": "not-a-number"}
        with pytest.raises(Exception):
            Summarization.from_config(bad, runtime)


class TestSummarizeEpisode:
    def test_no_turns_returns_zero(self):
        instruct = MockInstruct()
        result = make_subsystem(instruct).summarize_episode(Conversation(), force=True)
        assert isinstance(result, Success)
        assert result.unwrap() == 0
        assert instruct.calls == []

    def test_below_threshold_not_forced_returns_zero(self):
        instruct = MockInstruct()
        conv = make_conversation(5, tokens=10)  # threshold is 50
        result = make_subsystem(instruct).summarize_episode(conv, force=False)
        assert result.unwrap() == 0
        assert instruct.calls == []

    def test_forced_summarizes_and_archives(self):
        instruct = MockInstruct()
        conv = make_conversation(4, tokens=10)
        sub = make_subsystem(instruct)
        result = sub.summarize_episode(conv, force=True)
        assert isinstance(result, Success)
        assert result.unwrap() == 3  # 4 turns - keep_turns 1

        # instruct was called with the archived turns and rolling context
        assert len(instruct.calls) == 1
        call = instruct.calls[0]
        assert len(call["turns"]) == 3
        assert call["context"] is None  # no prefix summary yet
        assert call["instruction"] == "Summarize the turns."

        # episode split: finished episode archived, new episode carries the summary
        assert len(conv.episodes) == 2
        archived, active = conv.episodes[0], conv.episodes[1]
        assert archived.is_finished
        assert archived.episode_summary == ""
        assert len(archived.turns) == 3
        assert not active.is_finished
        assert active.prefix_summary == "the summary"
        assert len(active.turns) == 1

    def test_threshold_triggers_without_force(self):
        instruct = MockInstruct()
        conv = make_conversation(3, tokens=999)  # above threshold 50
        result = make_subsystem(instruct).summarize_episode(conv, force=False)
        assert result.unwrap() == 2
        assert len(instruct.calls) == 1

    def test_below_min_summarized_turns_returns_zero(self):
        instruct = MockInstruct()
        conv = make_conversation(2, tokens=999)
        sub = make_subsystem(instruct, min_summarized_turns=5)
        result = sub.summarize_episode(conv, force=True)
        assert result.unwrap() == 0
        assert instruct.calls == []
        assert len(conv.episodes) == 1

    def test_instruct_failure_propagates_after_archiving_with_fallback(self):
        instruct = MockInstruct([Failure("endpoint down")])
        conv = make_conversation(3, tokens=999)
        result = make_subsystem(instruct).summarize_episode(conv, force=True)
        assert isinstance(result, Failure)
        assert "endpoint down" in result.failure()
        assert len(conv.episodes) == 2
        archived, active = conv.episodes
        assert len(archived.turns) == 2
        assert len(active.turns) == 1
        assert active.prefix_summary == SUMMARY_CREATION_FAILED_TEXT

    def test_empty_summary_text_archives_with_fallback(self):
        instruct = MockInstruct(
            [Success(InstructResult(text="", messages=[], tool_calls=[]))]
        )
        conv = make_conversation(3, tokens=999)
        result = make_subsystem(instruct).summarize_episode(conv, force=True)
        assert isinstance(result, Failure)
        assert result.failure() == "Summarization returned empty text"
        assert len(conv.episodes) == 2
        assert conv.last_episode.prefix_summary == SUMMARY_CREATION_FAILED_TEXT

    def test_rolling_context_uses_prefix_summary(self):
        instruct = MockInstruct()
        conv = make_conversation(3, tokens=999)
        conv.last_episode.prefix_summary = "older summary"
        make_subsystem(instruct).summarize_episode(conv, force=True)
        context = instruct.calls[0]["context"]
        assert context is not None and len(context) == 1
        block = context[0]
        assert isinstance(block, TextMetadata)
        assert block.title == "previous-context"
        assert block.text == "older summary"

class TestTurnCompletedEvent:
    """The subsystem subscribes in on_register; emitting TurnCompletedEvent
    on the bus drives summarization."""

    def _fire(self, sub: Summarization, conv: Conversation) -> None:
        bus = EventBus()
        sub.register(bus)
        bus.emit(
            TurnCompletedEvent(
                conversation=conv, turn=conv.last_episode.last_turn
            )
        )

    def test_summarizes_when_threshold_met(self):
        instruct = MockInstruct()
        conv = make_conversation(3, tokens=999)
        sub = make_subsystem(instruct)
        self._fire(sub, conv)
        assert len(instruct.calls) == 1

    def test_skips_below_threshold(self):
        instruct = MockInstruct()
        conv = make_conversation(3, tokens=1)
        sub = make_subsystem(instruct)
        self._fire(sub, conv)
        assert instruct.calls == []

    def test_swallows_failures(self):
        instruct = MockInstruct([Failure("boom")])
        conv = make_conversation(3, tokens=999)
        sub = make_subsystem(instruct)
        self._fire(sub, conv)  # handler failure is logged, not raised
        assert conv.last_episode.prefix_summary == SUMMARY_CREATION_FAILED_TEXT
