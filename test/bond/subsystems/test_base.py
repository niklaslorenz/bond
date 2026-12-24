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
