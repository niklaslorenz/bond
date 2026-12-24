"""Tests for AsyncAgentTurn subsystem wiring: _prompt_response collects
SystemMessageMetadata from persona.subsystems on every generate call and
forwards it positionally; run() post-processes via TurnCompletedEvent /
EpisodeArchivedEvent on the loop's event bus (handlers dispatched in
subscription order = persona config order, failures isolated inside
EventBus.emit, snapshot-based archive detection); summarize() routes to the
summarization subsystem and emits EpisodeArchivedEvent for newly archived
episodes."""

import asyncio
import time
from dataclasses import dataclass
from unittest.mock import MagicMock

from returns.result import Failure, Success

import bond.behaviours.async_turn as async_turn_module
from bond.behaviours.async_turn import AsyncAgentTurn
from bond.capabilities.generation import GenerationTriggers
from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.events import EpisodeArchivedEvent, Event, EventBus, TurnCompletedEvent
from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    TextChunk,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.persona import Persona
from bond.subsystems.base import Subsystem
from bond.subsystems.summarization.system import Summarization
from bond.tools.tool import ToolCallContext


def make_turn(tokens: int = 100) -> Turn:
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage(content=[TextChunk(text="hi")]), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text="hello")]),
            name="assistant",
        ),
        usage=UsageInfo(completion_tokens=1, prompt_tokens=2, total_tokens=tokens),
    )


def make_metadata(title: str) -> SystemMessageMetadata:
    return SystemMessageMetadata(title=title, source="test", trust_level="trusted")


class FakeSubsystem(Subsystem):
    """Returns whatever metadata list `metadatas` currently holds (one entry
    per call, cycling) so tests can observe fresh collection per generate."""

    type = "fake"

    def __init__(self, metadatas: list[SystemMessageMetadata | None]):
        self._metadatas = metadatas
        self.calls: list[Conversation] = []

    @classmethod
    def from_config(cls, config, runtime):
        return cls([])

    def get_system_message_metadata(self, conversation):
        self.calls.append(conversation)
        if not self._metadatas:
            return None
        return self._metadatas.pop(0)


def make_persona(subsystems: list[Subsystem]) -> Persona:
    generation = MagicMock()
    generation.generate.return_value = Success((MagicMock(), MagicMock()))
    config = MagicMock()
    # keep extract_conversation_metadata from emitting feature blocks, so the
    # forwarded metadata list is exactly the subsystem blocks
    config.available_skills = []
    config.active_skills = []
    config.use_local_skills = False
    config.managed_directories = []
    return Persona(
        name="p",
        config=config,
        generation=generation,
        tts=None,
        memory=None,
        toolsets=[],
        runtime=MagicMock(),
        subsystems=subsystems,
    )


def run_prompt(persona: Persona, conversation: Conversation):
    """Run _prompt_response on a real running event loop (run_in_executor
    needs the turn's loop to be the active one). Returns (result, generate_mock)."""

    async def main():
        loop = asyncio.get_running_loop()
        turn = AsyncAgentTurn(
            persona,
            ToolCallContext(None, None, None, False, None, None),
            asyncio.Queue(),
            stream=False,
            allow_shell_executions=False,
            runtime=MagicMock(),
            loop=loop,
        )
        return await turn._prompt_response(conversation, GenerationTriggers(), None)

    result = asyncio.run(main())
    return result, persona.generation.generate


class TestPromptResponseSubsystemMetadata:
    def test_metadata_forwarded_to_generate_as_kwarg(self):
        md1, md2 = make_metadata("a"), make_metadata("b")
        subs = [FakeSubsystem([md1]), FakeSubsystem([md2])]
        persona = make_persona(subs)
        conv = Conversation()

        result, generate = run_prompt(persona, conv)

        assert isinstance(result, Success)
        generate.assert_called_once()
        args, kwargs = generate.call_args
        # positional args: conversation, triggers, callback, tools, metadata
        assert args[0] is conv
        assert isinstance(args[1], GenerationTriggers)
        assert args[2] is None  # no stream callback
        assert args[3] is None  # no tools
        assert args[4] == [md1, md2]  # assembled metadata list, 5th positional
        assert kwargs == {}

    def test_none_metadata_filtered_out(self):
        md = make_metadata("only")
        subs = [FakeSubsystem([None]), FakeSubsystem([md]), FakeSubsystem([])]
        persona = make_persona(subs)

        _, generate = run_prompt(persona, Conversation())

        assert generate.call_args.args[4] == [md]
        # all three subsystems were consulted
        assert all(len(s.calls) == 1 for s in subs)

    def test_no_subsystems_forwards_empty_list(self):
        persona = make_persona([])

        _, generate = run_prompt(persona, Conversation())

        assert generate.call_args.args[4] == []

    def test_fresh_collection_observed_by_generate(self):
        """Two runs: the generate mock must see different metadata lists."""
        md_first, md_second = make_metadata("first"), make_metadata("second")
        sub = FakeSubsystem([md_first, md_second])
        persona = make_persona([sub])
        conv = Conversation()

        run_prompt(persona, conv)
        run_prompt(persona, conv)

        calls = persona.generation.generate.call_args_list
        assert len(calls) == 2
        assert calls[0].args[4] == [md_first]
        assert calls[1].args[4] == [md_second]


class HookSubsystem(Subsystem):
    """Records event deliveries via on_register subscriptions; can be told to
    raise in the turn handler."""

    type = "hook"

    def __init__(
        self,
        name: str = "hook",
        fail_turn: bool = False,
        order: list[str] | None = None,
    ):
        self.name = name
        self.fail_turn = fail_turn
        self.order = order
        self.turn_calls: list[tuple[Conversation, Turn]] = []
        self.archive_calls: list[tuple[Conversation, object]] = []

    @classmethod
    def from_config(cls, config, runtime):
        return cls()

    def get_system_message_metadata(self, conversation):
        return None

    def on_register(self, event_bus):
        event_bus.subscribe(TurnCompletedEvent, self._on_turn_completed)
        event_bus.subscribe(EpisodeArchivedEvent, self._on_episode_archived)

    def _on_turn_completed(self, event: TurnCompletedEvent):
        if self.fail_turn:
            raise RuntimeError("boom")
        if self.order is not None:
            self.order.append(self.name)
        self.turn_calls.append((event.conversation, event.turn))

    def _on_episode_archived(self, event: EpisodeArchivedEvent):
        self.archive_calls.append((event.conversation, event.episode))


def make_turn_runner(persona: Persona, event_bus: EventBus | None = None):
    """Returns an async callable building an AsyncAgentTurn on a real running
    loop, with the persona's subsystems registered on the bus — exactly what
    the agent loop does in _reconcile_state."""

    async def main():
        loop = asyncio.get_running_loop()
        bus = event_bus or EventBus()
        for subsystem in persona.subsystems:
            subsystem.register(bus)
        return AsyncAgentTurn(
            persona,
            ToolCallContext(None, None, None, False, None, None),
            asyncio.Queue(),
            stream=False,
            allow_shell_executions=False,
            runtime=MagicMock(),
            loop=loop,
            event_bus=bus,
        )

    return main


class TestPostTurnProcessing:
    def test_turn_completed_dispatched_in_config_order(self):
        order: list[str] = []
        subs = [
            HookSubsystem("a", order=order),
            HookSubsystem("b", order=order),
            HookSubsystem("c", order=order),
        ]
        persona = make_persona(subs)
        conv = Conversation()
        turn = make_turn()

        async def main():
            at = await make_turn_runner(persona)()
            await at._post_process_turn(conv, turn)

        asyncio.run(main())
        for s in subs:
            assert s.turn_calls == [(conv, turn)]
        assert order == ["a", "b", "c"]  # subscription order = persona order

    def test_failing_handler_does_not_block_others(self):
        subs = [HookSubsystem("a"), HookSubsystem("bad", fail_turn=True), HookSubsystem("c")]
        persona = make_persona(subs)
        conv = Conversation()
        turn = make_turn()

        async def main():
            at = await make_turn_runner(persona)()
            await at._post_process_turn(conv, turn)  # must not raise

        asyncio.run(main())
        assert subs[0].turn_calls == [(conv, turn)]
        assert subs[1].turn_calls == []  # raised before recording
        assert subs[2].turn_calls == [(conv, turn)]

    def test_episode_archived_emitted_only_for_newly_finished(self):
        sub = HookSubsystem()
        persona = make_persona([sub])
        conv = Conversation()
        conv.add_turn(make_turn())
        old_id = conv.last_episode.episode_id
        # archive the current episode, then add a new one
        conv.archive_turns(1, "", "summary")
        conv.add_turn(make_turn())
        assert conv.episodes[0].is_finished
        assert not conv.episodes[1].is_finished

        second_id = conv.episodes[1].episode_id

        async def main():
            at = await make_turn_runner(persona)()
            # snapshot taken AFTER archiving: old episode must not re-fire
            await at._post_process_turn(conv, make_turn())
            assert sub.archive_calls == []
            # archive the second episode; a "before" snapshot without it
            # must detect it as newly archived
            conv.archive_turns(1, "", "summary2")
            before = at._archived_episode_ids(conv) - {second_id}
            await at._emit_archived_events(conv, before)
            assert len(sub.archive_calls) == 1
            assert sub.archive_calls[0][1].episode_id == second_id
            assert sub.archive_calls[0][1].episode_id != old_id

        asyncio.run(main())

    def test_archive_diff_detects_new_finished_episode(self):
        """Simulates a handler that archives (like summarization does): the
        snapshot is taken before the emit, the diff after catches the archive."""

        class ArchivingSub(HookSubsystem):
            type = "archiving"

            def _on_turn_completed(self, event):
                super()._on_turn_completed(event)
                event.conversation.archive_turns(1, "", "auto-summary")

        sub = ArchivingSub()
        persona = make_persona([sub])
        conv = Conversation()
        conv.add_turn(make_turn())

        async def main():
            at = await make_turn_runner(persona)()
            await at._post_process_turn(conv, make_turn())

        asyncio.run(main())
        assert conv.episodes[0].is_finished
        assert len(sub.archive_calls) == 1
        assert sub.archive_calls[0][1] is conv.episodes[0]

    def test_summarize_routes_to_subsystem_and_emits_archive_events(self):
        hook = HookSubsystem()
        summary = MagicMock(spec=Summarization)
        summary.type = "summarization"
        conv = Conversation()
        conv.add_turn(make_turn())
        conv.add_turn(make_turn())

        def fake_summarize(conversation, force):
            conversation.archive_turns(1, "", "manual")
            return Success(1)

        summary.summarize_episode.side_effect = fake_summarize
        persona = make_persona([hook, summary])

        async def main():
            at = await make_turn_runner(persona)()
            return await at.summarize(conv, True)

        result = asyncio.run(main())
        summary.summarize_episode.assert_called_once_with(conv, True)
        assert result == Success(1)
        assert len(hook.archive_calls) == 1
        assert hook.archive_calls[0][1].is_finished

    def test_summarize_without_subsystem_returns_none(self):
        persona = make_persona([HookSubsystem()])
        conv = Conversation()

        async def main():
            at = await make_turn_runner(persona)()
            return await at.summarize(conv, False)

        assert asyncio.run(main()) is None

    def test_summarize_failure_still_emits_events_and_returns_failure(self):
        summary = MagicMock(spec=Summarization)
        summary.type = "summarization"
        summary.summarize_episode.return_value = Failure("provider down")
        hook = HookSubsystem()
        persona = make_persona([summary, hook])
        conv = Conversation()
        conv.add_turn(make_turn())

        async def main():
            at = await make_turn_runner(persona)()
            return await at.summarize(conv, False)

        result = asyncio.run(main())
        assert isinstance(result, Failure)
        assert hook.archive_calls == []  # nothing archived


class SlowEventSubsystem(HookSubsystem):
    """Handler that blocks longer than the (patched-down) emit timeout."""

    type = "slow"

    def __init__(self, block_seconds: float = 0.5):
        super().__init__()
        self._block = block_seconds

    def _on_turn_completed(self, event):
        time.sleep(self._block)  # simulates a hung provider HTTP call
        super()._on_turn_completed(event)


class TestEmitWatchdog:
    def test_hung_handler_times_out_and_does_not_block_others(self, monkeypatch):
        """A hung TurnCompletedEvent handler must not hold the turn forever:
        after the watchdog fires, later handlers still run and the call returns."""
        monkeypatch.setattr(async_turn_module, "EVENT_EMIT_TIMEOUT_SECONDS", 0.05)
        slow = SlowEventSubsystem(block_seconds=0.5)
        subs = [slow, HookSubsystem("after")]
        persona = make_persona(subs)
        conv = Conversation()
        turn = make_turn()

        async def main():
            at = await make_turn_runner(persona)()
            started = time.monotonic()
            await at._post_process_turn(conv, turn)  # must not raise
            return time.monotonic() - started

        elapsed = asyncio.run(main())
        assert elapsed < 0.5  # didn't wait for the hung handler
        assert subs[1].turn_calls == [(conv, turn)]  # later handler still ran
        # the abandoned emit thread still finishes in the background
        # (executor threads can't be killed) — it just no longer holds the turn
        deadline = time.monotonic() + 2.0
        while not subs[0].turn_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert subs[0].turn_calls == [(conv, turn)]  # background thread completed

    def test_summarize_timeout_returns_failure(self, monkeypatch):
        monkeypatch.setattr(async_turn_module, "EVENT_EMIT_TIMEOUT_SECONDS", 0.05)
        summary = MagicMock(spec=Summarization)
        summary.type = "summarization"

        def slow_summarize(conversation, force):
            time.sleep(0.5)
            return Success(1)

        summary.summarize_episode.side_effect = slow_summarize
        persona = make_persona([summary])
        conv = Conversation()
        conv.add_turn(make_turn())

        async def main():
            at = await make_turn_runner(persona)()
            return await at.summarize(conv, True)

        result = asyncio.run(main())
        assert isinstance(result, Failure)
        assert "timed out" in result.failure()


@dataclass
class SubsystemPingEvent(Event):
    payload: str


class TestEventBusWiring:
    """The turn emits TurnCompletedEvent / EpisodeArchivedEvent on the bus
    it was given, and subsystems can talk to each other through that bus."""

    def test_standalone_turn_gets_private_bus(self):
        persona = make_persona([])

        async def main():
            at = await make_turn_runner(persona)()
            return at._event_bus

        bus = asyncio.run(main())
        assert isinstance(bus, EventBus)

    def test_turn_completed_event_carries_conversation_and_turn(self):
        subs = [HookSubsystem()]
        persona = make_persona(subs)
        conv = Conversation()
        turn = make_turn()
        bus = EventBus()
        events: list[TurnCompletedEvent] = []
        bus.subscribe(TurnCompletedEvent, events.append)

        async def main():
            at = await make_turn_runner(persona, event_bus=bus)()
            await at._post_process_turn(conv, turn)

        asyncio.run(main())
        assert subs[0].turn_calls == [(conv, turn)]  # subsystem handler ran
        assert len(events) == 1
        assert events[0].conversation is conv
        assert events[0].turn is turn

    def test_episode_archived_event_emitted_per_newly_archived(self):
        sub = HookSubsystem()
        persona = make_persona([sub])
        conv = Conversation()
        conv.add_turn(make_turn())
        conv.archive_turns(1, "", "summary")
        conv.add_turn(make_turn())
        assert conv.episodes[0].is_finished
        archived_id = conv.episodes[0].episode_id

        bus = EventBus()
        events: list[EpisodeArchivedEvent] = []
        bus.subscribe(EpisodeArchivedEvent, events.append)

        async def main():
            at = await make_turn_runner(persona, event_bus=bus)()
            # snapshot taken after the archive -> the finished episode counts as new
            await at._emit_archived_events(conv, set())

        asyncio.run(main())
        assert len(events) == 1
        assert events[0].episode.episode_id == archived_id
        assert events[0].conversation is conv

    def test_subsystem_to_subsystem_via_bus(self):
        """One subsystem emits a custom event from its TurnCompletedEvent
        handler; another subsystem, subscribed on the same bus, receives it."""

        class Emitter(HookSubsystem):
            type = "emitter"

            def _on_turn_completed(self, event):
                super()._on_turn_completed(event)
                assert self.event_bus is not None
                self.event_bus.emit(SubsystemPingEvent(payload="ping"))

        class Listener(HookSubsystem):
            type = "listener"

            def __init__(self):
                super().__init__()
                self.pings: list[str] = []

            def on_register(self, event_bus):
                super().on_register(event_bus)
                event_bus.subscribe(SubsystemPingEvent, self._on_ping)

            def _on_ping(self, event: SubsystemPingEvent):
                self.pings.append(event.payload)

        listener = Listener()
        emitter = Emitter()
        persona = make_persona([emitter, listener])
        conv = Conversation()
        turn = make_turn()
        bus = EventBus()
        turn_events: list[TurnCompletedEvent] = []
        bus.subscribe(TurnCompletedEvent, turn_events.append)

        async def main():
            # make_turn_runner registers the persona's subsystems on the bus
            at = await make_turn_runner(persona, event_bus=bus)()
            await at._post_process_turn(conv, turn)

        asyncio.run(main())
        assert listener.pings == ["ping"]  # custom event delivered across subsystems
        assert len(turn_events) == 1  # lifecycle event also went out on the same bus

    def test_failing_bus_handler_does_not_break_turn(self):
        persona = make_persona([HookSubsystem()])
        conv = Conversation()
        turn = make_turn()
        bus = EventBus()

        def bad(event):
            raise RuntimeError("boom")

        bus.subscribe(TurnCompletedEvent, bad)

        async def main():
            at = await make_turn_runner(persona, event_bus=bus)()
            await at._post_process_turn(conv, turn)  # must not raise

        asyncio.run(main())
