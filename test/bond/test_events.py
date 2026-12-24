"""Tests for bond.events (Event, EventBus, lifecycle events)."""

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from bond.conversation.conversation import Conversation
from bond.conversation.types import Episode
from bond.events import (
    EpisodeArchivedEvent,
    Event,
    EventBus,
    TurnCompletedEvent,
)
from bond.subsystems.base import Subsystem


@dataclass
class CustomEvent(Event):
    payload: str


class ExplicitTypeEvent(Event):
    type = "my_explicit_type"


class TestEventType:
    def test_type_defaults_to_qualname(self):
        assert CustomEvent.type == CustomEvent.__qualname__ == "CustomEvent"

    def test_explicit_type_is_respected(self):
        assert ExplicitTypeEvent.type == "my_explicit_type"

    def test_subclass_of_subclass_defaults_to_its_own_qualname(self):
        @dataclass
        class Sub(CustomEvent):
            pass

        assert Sub.type == Sub.__qualname__
        assert Sub.type != CustomEvent.type


class TestEventBus:
    def test_subscribe_and_emit_calls_handler_with_event(self):
        bus = EventBus()
        received = []
        bus.subscribe(CustomEvent, received.append)
        event = CustomEvent(payload="hello")
        bus.emit(event)
        assert received == [event]

    def test_emit_without_subscribers_is_noop(self):
        EventBus().emit(CustomEvent(payload="x"))  # must not raise

    def test_dispatch_is_exact_type_only(self):
        @dataclass
        class OtherEvent(Event):
            pass

        bus = EventBus()
        received = []
        bus.subscribe(CustomEvent, received.append)
        bus.emit(OtherEvent())  # different type -> not dispatched
        assert received == []

    def test_duplicate_subscribe_is_noop(self):
        bus = EventBus()
        received = []
        handler = received.append
        bus.subscribe(CustomEvent, handler)
        bus.subscribe(CustomEvent, handler)  # idempotent
        bus.emit(CustomEvent(payload="x"))
        assert len(received) == 1

    def test_unsubscribe_removes_one_occurrence_and_returns_true(self):
        bus = EventBus()
        handler = lambda e: None  # noqa: E731
        bus.subscribe(CustomEvent, handler)
        assert bus.unsubscribe(CustomEvent, handler) is True
        assert bus.get_subscribers(CustomEvent) == []
        bus.emit(CustomEvent(payload="x"))  # no handlers -> no call, no raise

    def test_unsubscribe_unknown_returns_false(self):
        bus = EventBus()
        assert bus.unsubscribe(CustomEvent, lambda e: None) is False

    def test_get_subscribers_returns_copy(self):
        bus = EventBus()
        handler = lambda e: None  # noqa: E731
        bus.subscribe(CustomEvent, handler)
        subs = bus.get_subscribers(CustomEvent)
        assert subs == [handler]
        subs.append(lambda e: None)  # mutating the copy must not affect the bus
        assert bus.get_subscribers(CustomEvent) == [handler]

    def test_failing_handler_does_not_block_others(self):
        bus = EventBus()
        received = []

        def bad(event):
            raise RuntimeError("boom")

        bus.subscribe(CustomEvent, bad)
        bus.subscribe(CustomEvent, received.append)
        bus.emit(CustomEvent(payload="x"))  # must not raise
        assert len(received) == 1

    def test_handler_error_is_logged(self, caplog):
        import logging

        bus = EventBus()

        def bad(event):
            raise RuntimeError("boom")

        bus.subscribe(CustomEvent, bad)
        with caplog.at_level(logging.ERROR, logger="bond"):
            bus.emit(CustomEvent(payload="x"))
        assert any("boom" in r.message for r in caplog.records)

    def test_unregister_drops_all_handlers_of_one_type(self):
        bus = EventBus()
        received = []
        bus.subscribe(CustomEvent, received.append)
        bus.subscribe(ExplicitTypeEvent, received.append)
        assert bus.unregister(CustomEvent.type) is True
        assert bus.get_subscribers(CustomEvent) == []
        assert bus.get_subscribers(ExplicitTypeEvent) == [received.append]

    def test_clear_drops_all_subscriptions(self):
        bus = EventBus()
        bus.subscribe(CustomEvent, lambda e: None)
        bus.subscribe(ExplicitTypeEvent, lambda e: None)
        bus.clear()
        assert bus.get_names() == []
        bus.emit(CustomEvent(payload="x"))  # no-op, must not raise

    def test_registry_views_work_on_handler_store(self):
        bus = EventBus()
        h = lambda e: None  # noqa: E731
        bus.subscribe(CustomEvent, h)
        assert bus.get(CustomEvent.type) == [h]
        assert bus.get_all() == {CustomEvent.type: [h]}
        assert bus.get_names() == [CustomEvent.type]

    def test_subscribe_during_emit_does_not_corrupt_iteration(self):
        bus = EventBus()
        seen = []

        def late(event):
            seen.append("late")

        def early(event):
            seen.append("early")
            bus.subscribe(CustomEvent, late)  # subscribe mid-dispatch

        bus.subscribe(CustomEvent, early)
        bus.emit(CustomEvent(payload="first"))
        assert seen == ["early"]  # late handler not called in the same emit
        bus.emit(CustomEvent(payload="second"))
        assert seen == ["early", "early", "late"]


class TestLifecycleEvents:
    def test_turn_completed_event_carries_conversation_and_turn(self):
        conv = Conversation()
        turn = MagicMock()
        event = TurnCompletedEvent(conversation=conv, turn=turn)
        assert event.type == "turn_completed"
        assert event.conversation is conv
        assert event.turn is turn

    def test_episode_archived_event_carries_conversation_and_episode(self):
        conv = Conversation()
        episode = Episode()
        event = EpisodeArchivedEvent(conversation=conv, episode=episode)
        assert event.type == "episode_archived"
        assert event.conversation is conv
        assert event.episode is episode

    def test_lifecycle_events_dispatch_through_bus(self):
        bus = EventBus()
        turns, episodes = [], []
        bus.subscribe(TurnCompletedEvent, turns.append)
        bus.subscribe(EpisodeArchivedEvent, episodes.append)
        conv = Conversation()
        bus.emit(TurnCompletedEvent(conversation=conv, turn=MagicMock()))
        bus.emit(EpisodeArchivedEvent(conversation=conv, episode=Episode()))
        assert len(turns) == 1 and turns[0].type == "turn_completed"
        assert len(episodes) == 1 and episodes[0].type == "episode_archived"


class TestRegister:
    def _dummy(self) -> Subsystem:
        class Dummy(Subsystem):
            type = "dummy"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return None

        return Dummy()

    def test_event_bus_is_none_before_register(self):
        assert self._dummy().event_bus is None

    def test_register_stores_bus_and_calls_on_register(self):
        calls = []

        class Dummy(Subsystem):
            type = "dummy"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return None

            def on_register(self, event_bus):
                calls.append(event_bus)

        sub = Dummy()
        bus = EventBus()
        sub.register(bus)
        assert sub.event_bus is bus  # stored by register, no super() needed
        assert calls == [bus]

    def test_on_register_default_is_noop(self):
        self._dummy().register(EventBus())  # must not raise

    def test_subsystem_can_subscribe_in_on_register(self):
        class Dummy(Subsystem):
            type = "dummy"

            @classmethod
            def from_config(cls, config, runtime):
                return cls()

            def get_system_message_metadata(self, conversation):
                return None

            def on_register(self, event_bus):
                event_bus.subscribe(CustomEvent, self._on_custom)

            def _on_custom(self, event):
                self.received.append(event.payload)

        sub = Dummy()
        sub.received = []
        bus = EventBus()
        sub.register(bus)
        bus.emit(CustomEvent(payload="x"))
        assert sub.received == ["x"]
