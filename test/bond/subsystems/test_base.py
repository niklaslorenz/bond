"""Tests for the Subsystem ABC."""

import pytest

from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.subsystems.base import Subsystem


class TestSubsystemAbstract:
    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            Subsystem()  # pyright: ignore[reportAbstractUsage]

    def test_subclass_must_implement_method(self):
        class Incomplete(Subsystem):
            pass

        with pytest.raises(TypeError):
            Incomplete()  # pyright: ignore[reportAbstractUsage]

    def test_concrete_subclass_works(self):
        class Dummy(Subsystem):
            type = "dummy"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return SystemMessageMetadata(
                    title="dummy", source="test", trust_level="trusted"
                )

        conv = Conversation()
        md = Dummy().get_system_message_metadata(conv)
        assert md is not None
        assert md.title == "dummy"
        assert md.trust_level == "trusted"

    def test_concrete_subclass_may_return_none(self):
        class Empty(Subsystem):
            type = "empty"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return None

        assert Empty().get_system_message_metadata(Conversation()) is None


def _make_turn() -> "Turn":
    from bond.conversation.types import (
        AssistantConversationMessage,
        AssistantMessage,
        TextChunk,
        Turn,
        UsageInfo,
        UserConversationMessage,
        UserMessage,
    )

    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage(content=[TextChunk(text="hi")]), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text="hello")]),
            name="assistant",
        ),
        usage=UsageInfo(completion_tokens=1, prompt_tokens=2, total_tokens=3),
    )


class TestLifecycleHooks:
    def _dummy(self) -> Subsystem:
        class Dummy(Subsystem):
            type = "dummy"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return None

        return Dummy()

    def test_default_hooks_are_noops(self):
        from bond.conversation.types import Episode

        sub = self._dummy()
        conv = Conversation()
        # must not raise
        sub.on_turn_completed(conv, _make_turn())
        sub.on_episode_archived(conv, Episode())

    def test_hooks_can_be_overridden(self):
        from bond.conversation.types import Episode

        calls: list[str] = []

        class Recorder(Subsystem):
            type = "recorder"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return None

            def on_turn_completed(self, conversation, turn):
                calls.append("turn")

            def on_episode_archived(self, conversation, episode):
                calls.append("episode")

        sub = Recorder()
        sub.on_turn_completed(Conversation(), _make_turn())
        sub.on_episode_archived(Conversation(), Episode())
        assert calls == ["turn", "episode"]
