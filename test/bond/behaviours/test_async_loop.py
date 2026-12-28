"""Tests for AsyncAgentLoop state reconciliation (_reconcile_state).

The loop is constructed with a mocked runtime (personas/skills) and a real
Conversation, ToolCallContext, event queue and (not started) event loop.
"""

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
from returns.result import Failure, Success

from bond.behaviours.async_loop import _CANCELLED_TOOL_RETURN, AsyncAgentLoop
from bond.behaviours.async_turn import AsyncAgentTurn
from bond.capabilities.generation import GenerationTriggers
from bond.conversation.types import (
    LOST_TOOL_RESULT_TEXT,
    ToolConversationMessage,
    ToolMessage,
)
from bond.behaviours.async_turn_event import (
    AsyncTurnErrorEvent,
    AsyncTurnToolCallEvent,
    AsyncTurnToolReturnEvent,
)
from bond.conversation.conversation import Conversation
from bond.events import Event, EventBus
from bond.subsystems.base import Subsystem
from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    FunctionCall,
    TextChunk,
    ToolCall,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.persona import Persona
from bond.skill import Skill
from bond.tools import tool
from bond.tools.self_tools import self_reload
from bond.tools.tool import ToolCallContext
from bond.tools.toolbox import PythonToolset, Toolbox


def run(coro):
    return asyncio.run(coro)


def make_tool(name: str):
    @tool.tool(name=name, description="dummy tool", parameters={}, required=[])
    def t(context):
        return "ok"

    return t


def make_persona(
    name: str,
    available_skills: list[str] | None = None,
    active_skills: list[str] | None = None,
    subsystems: list | None = None,
):
    runtime = MagicMock()
    runtime.build_toolbox = lambda names: Toolbox([PythonToolset(n, []) for n in names])
    config = MagicMock()
    config.available_skills = list(available_skills or [])
    config.active_skills = list(active_skills or [])
    return Persona(
        name=name,
        config=config,
        generation=MagicMock(),
        tts=None,
        memory=MagicMock(),
        toolsets=[],
        runtime=runtime,
        subsystems=subsystems or [],
    )


def make_skill(name: str, tool_name: str) -> Skill:
    skill = Skill(name=name, description="d", instructions="i")
    skill._toolsets = [PythonToolset(f"{name}-tools", [make_tool(tool_name)])]
    return skill


def make_runtime(
    personas: dict[str, Persona], skills: dict[str, Skill] | None = None
) -> MagicMock:
    runtime = MagicMock()

    def get_persona(name: str):
        if name in personas:
            config = MagicMock()
            config.instantiate = lambda: personas[name]
            return Success(config)
        return Failure(f"Unknown persona: {name}")

    def get_skill(name: str):
        if skills and name in skills:
            return Success(skills[name])
        return Failure(f"Unknown skill: {name}")

    runtime.get_persona = get_persona
    runtime.get_skill = get_skill
    return runtime


@pytest.fixture
def make_loop() -> Callable[..., tuple[AsyncAgentLoop, ToolCallContext, asyncio.Queue]]:
    event_loops: list[asyncio.AbstractEventLoop] = []

    def factory(
        runtime, conversation: Conversation, default_persona_id: str = "default"
    ):
        event_loop = asyncio.new_event_loop()
        event_loops.append(event_loop)
        event_queue: asyncio.Queue = asyncio.Queue()
        context = ToolCallContext(None, None, None, False, None, None)
        loop = AsyncAgentLoop(
            runtime,
            conversation,
            context,
            event_queue,
            event_loop,
            default_persona_id,
            stream=False,
            allow_shell_executions=False,
            save_after_turn=False,
            stop_on_failure=False,
        )
        return loop, context, event_queue

    yield factory
    for event_loop in event_loops:
        event_loop.close()


class TestReconcileInit:
    def test_default_persona_derived_and_written_back(self, make_loop):
        p = make_persona("default")
        runtime = make_runtime({"default": p})
        conversation = Conversation()
        assert conversation.persona is None

        loop, context, _ = make_loop(runtime, conversation)

        assert loop.persona is p
        assert conversation.persona == "default"  # explicit write-back
        assert context.persona is p
        assert context.conversation is conversation

    def test_conversation_persona_wins(self, make_loop):
        p_default = make_persona("default")
        p_other = make_persona("other")
        runtime = make_runtime({"default": p_default, "other": p_other})
        conversation = Conversation(persona="other")

        loop, _, _ = make_loop(runtime, conversation)

        assert loop.persona is p_other
        assert conversation.persona == "other"

    def test_invalid_persona_raises_and_emits_error_event(self, make_loop):
        runtime = make_runtime({})  # no personas at all
        conversation = Conversation()
        with pytest.raises(RuntimeError, match="Invalid persona config"):
            make_loop(runtime, conversation)

    def test_reconcile_is_idempotent(self, make_loop):
        p = make_persona("default")
        runtime = make_runtime({"default": p})
        conversation = Conversation()
        loop, _, _ = make_loop(runtime, conversation)

        turn = loop._agent_turn
        toolbox = loop._persona_toolbox
        loop._reconcile_state()
        loop._reconcile_state()

        assert loop._agent_turn is turn  # no rebuild
        assert loop._persona_toolbox is toolbox
        assert not p.memory.release.called


class TestPersonaReload:
    def test_reload_rebuilds_same_persona_and_preserves_conversation(self, make_loop):
        p1 = make_persona("default")
        p2 = make_persona("default")
        personas = {"default": p1}
        runtime = make_runtime(personas)
        conversation = Conversation()
        loop, context, _ = make_loop(runtime, conversation)
        old_toolbox = loop._persona_toolbox
        old_turn = loop._agent_turn
        personas["default"] = p2

        context.request_reload = True
        loop._reconcile_state()

        runtime.clear_caches.assert_called_once_with()
        assert loop.persona is p2
        assert loop.conversation is conversation
        assert conversation.persona == "default"
        assert loop._persona_toolbox is not old_toolbox
        assert loop._agent_turn is not old_turn
        assert context.persona is p2
        assert p1.memory.release.called
        assert context.request_reload is False

    def test_reload_reloads_unchanged_active_skill_toolsets(self, make_loop):
        p1 = make_persona(
            "default", available_skills=["s1"], active_skills=["s1"]
        )
        p2 = make_persona(
            "default", available_skills=["s1"], active_skills=["s1"]
        )
        personas = {"default": p1}
        skills = {"s1": make_skill("s1", "old_tool")}
        runtime = make_runtime(personas, skills)
        loop, context, _ = make_loop(runtime, Conversation())
        assert loop._skill_toolbox.has_tool("old_tool")
        personas["default"] = p2
        skills["s1"] = make_skill("s1", "new_tool")

        context.request_reload = True
        loop._reconcile_state()

        assert not loop._skill_toolbox.has_tool("old_tool")
        assert loop._skill_toolbox.has_tool("new_tool")
        assert set(loop._loaded_skill_toolsets) == {"s1"}

    def test_failed_reload_keeps_current_persona_and_emits_error(self, make_loop):
        p1 = make_persona("default")
        runtime = make_runtime({"default": p1})
        loop, context, event_queue = make_loop(runtime, Conversation())
        old_turn = loop._agent_turn
        runtime.get_persona = MagicMock(return_value=Failure("broken config"))

        context.request_reload = True
        loop._reconcile_state()

        assert loop.persona is p1
        assert loop._agent_turn is old_turn
        assert context.persona is p1
        assert not p1.memory.release.called
        assert context.request_reload is False
        event = event_queue.get_nowait()
        assert isinstance(event, AsyncTurnErrorEvent)
        assert "broken config" in event.reason


class TestSkillToolsetReconciliation:
    def test_stale_active_skill_is_ignored_not_pruned(self, make_loop, caplog):
        p = make_persona("default", available_skills=[])
        s1 = make_skill("s1", "s1_tool")
        runtime = make_runtime({"default": p}, {"s1": s1})
        conversation = Conversation(
            available_skills=["s1"], active_skills=["s1", "stale"]
        )

        with caplog.at_level(logging.WARNING):
            loop, _, _ = make_loop(runtime, conversation)

        # conversation is not mutated...
        assert conversation.active_skills == ["s1", "stale"]
        # ...but only the effective skill got its toolset loaded
        assert loop._skill_toolbox.has_tool("s1_tool")
        assert set(loop._loaded_skill_toolsets) == {"s1"}
        assert "stale" in caplog.text

    def test_persona_available_skills_used_when_conversation_has_none(self, make_loop):
        p = make_persona("default", available_skills=["s1"])
        s1 = make_skill("s1", "s1_tool")
        runtime = make_runtime({"default": p}, {"s1": s1})
        conversation = Conversation(active_skills=["s1"])

        loop, _, _ = make_loop(runtime, conversation)

        assert loop._skill_toolbox.has_tool("s1_tool")

    def test_reconcile_loads_and_unloads_on_active_skills_change(self, make_loop):
        p = make_persona("default")
        s1 = make_skill("s1", "s1_tool")
        s2 = make_skill("s2", "s2_tool")
        runtime = make_runtime({"default": p}, {"s1": s1, "s2": s2})
        conversation = Conversation(available_skills=["s1", "s2"], active_skills=["s1"])

        loop, _, _ = make_loop(runtime, conversation)
        assert loop._skill_toolbox.has_tool("s1_tool")
        assert not loop._skill_toolbox.has_tool("s2_tool")

        conversation.active_skills.append("s2")
        loop._reconcile_state()
        assert loop._skill_toolbox.has_tool("s1_tool")
        assert loop._skill_toolbox.has_tool("s2_tool")
        assert set(loop._loaded_skill_toolsets) == {"s1", "s2"}

        conversation.active_skills.remove("s1")
        loop._reconcile_state()
        assert not loop._skill_toolbox.has_tool("s1_tool")
        assert loop._skill_toolbox.has_tool("s2_tool")
        assert set(loop._loaded_skill_toolsets) == {"s2"}
        # still no mutation of the conversation
        assert conversation.active_skills == ["s2"]

    def test_unknown_active_skill_does_not_crash(self, make_loop, caplog):
        p = make_persona("default")
        runtime = make_runtime({"default": p}, {})
        conversation = Conversation(available_skills=["ghost"], active_skills=["ghost"])

        with caplog.at_level(logging.WARNING):
            loop, _, _ = make_loop(runtime, conversation)

        assert set(loop._loaded_skill_toolsets) == set()
        assert "ghost" in caplog.text


class TestPersonaAndConversationSwitching:
    def test_set_persona_rebuilds_releases_and_syncs_context(self, make_loop):
        p1 = make_persona("default")
        p2 = make_persona("other")
        runtime = make_runtime({"default": p1, "other": p2})
        conversation = Conversation()
        loop, context, _ = make_loop(runtime, conversation)

        old_toolbox = loop._persona_toolbox
        old_toolbox.release = MagicMock()  # type: ignore[method-assign]
        old_turn = loop._agent_turn

        async def scenario():
            await loop.set_persona("other")

        run(scenario())

        assert loop.persona is p2
        assert conversation.persona == "other"
        assert loop._persona_toolbox is not old_toolbox
        assert loop._agent_turn is not old_turn
        assert p1.memory.release.called  # old persona released
        assert old_toolbox.release.called  # old persona toolbox released
        assert context.persona is p2  # tool call context re-synced

    def test_set_persona_same_id_does_not_rebuild(self, make_loop):
        p1 = make_persona("default")
        p2 = make_persona("other")
        runtime = make_runtime({"default": p1, "other": p2})
        conversation = Conversation()
        loop, _, _ = make_loop(runtime, conversation)

        async def scenario():
            await loop.set_persona("other")
            await loop.set_persona("other")  # same id -> no rebuild

        run(scenario())
        assert loop.persona is p2
        assert not p2.memory.release.called

    def test_set_conversation_reconciles_skill_toolsets_by_content(self, make_loop):
        p = make_persona("default")
        s1 = make_skill("s1", "s1_tool")
        s2 = make_skill("s2", "s2_tool")
        runtime = make_runtime({"default": p}, {"s1": s1, "s2": s2})
        conv1 = Conversation(
            persona="default", available_skills=["s1"], active_skills=["s1"]
        )
        conv2 = Conversation(available_skills=["s2"], active_skills=["s2"])

        loop, context, _ = make_loop(runtime, conv1)
        assert loop._skill_toolbox.has_tool("s1_tool")

        async def scenario():
            await loop.set_conversation(conv2)

        run(scenario())

        assert loop.conversation is conv2
        assert conv2.persona == "default"  # write-back on the new conversation
        assert not loop._skill_toolbox.has_tool(
            "s1_tool"
        )  # old conversation's skill gone
        assert loop._skill_toolbox.has_tool("s2_tool")
        assert set(loop._loaded_skill_toolsets) == {"s2"}
        assert context.conversation is conv2


class TestEventBus:
    """The loop owns the event bus, hands it to the persona's subsystems,
    and clears it on persona change so stale subscriptions never fire."""

    @dataclass
    class PingEvent(Event):
        pass

    class BusSubsystem(Subsystem):
        type = "bus_dummy"

        def __init__(self):
            self.bus = None

        @classmethod
        def from_config(cls, config, runtime):
            return cls()

        def get_system_message_metadata(self, conversation):
            return None

        def on_register(self, event_bus):
            self.bus = event_bus

    def test_loop_exposes_event_bus_and_turn_shares_it(self, make_loop):
        p = make_persona("default")
        runtime = make_runtime({"default": p})
        loop, _, _ = make_loop(runtime, Conversation())
        assert isinstance(loop.event_bus, EventBus)
        assert loop._agent_turn._event_bus is loop.event_bus

    def test_subsystems_receive_bus_on_init(self, make_loop):
        sub = TestEventBus.BusSubsystem()
        p = make_persona("default", subsystems=[sub])
        runtime = make_runtime({"default": p})
        loop, _, _ = make_loop(runtime, Conversation())
        assert sub.bus is loop.event_bus

    def test_set_persona_clears_bus_and_hands_it_to_new_subsystems(self, make_loop):
        old_sub = TestEventBus.BusSubsystem()
        new_sub = TestEventBus.BusSubsystem()
        p1 = make_persona("default", subsystems=[old_sub])
        p2 = make_persona("other", subsystems=[new_sub])
        runtime = make_runtime({"default": p1, "other": p2})
        loop, _, _ = make_loop(runtime, Conversation())

        received = []
        loop.event_bus.subscribe(TestEventBus.PingEvent, received.append)

        async def scenario():
            await loop.set_persona("other")

        run(scenario())

        assert new_sub.bus is loop.event_bus
        assert loop._agent_turn._event_bus is loop.event_bus
        # old subscription was cleared by the persona change
        assert loop.event_bus.get_subscribers(TestEventBus.PingEvent) == []
        loop.event_bus.emit(TestEventBus.PingEvent())
        assert received == []

    def test_set_conversation_same_persona_keeps_subscriptions(self, make_loop):
        sub = TestEventBus.BusSubsystem()
        p = make_persona("default", subsystems=[sub])
        runtime = make_runtime({"default": p})
        loop, _, _ = make_loop(runtime, Conversation())

        received = []
        loop.event_bus.subscribe(TestEventBus.PingEvent, received.append)

        async def scenario():
            await loop.set_conversation(Conversation())

        run(scenario())

        assert loop.event_bus.get_subscribers(TestEventBus.PingEvent) == [received.append]
        assert sub.bus is loop.event_bus  # not re-handed, same persona
        loop.event_bus.emit(TestEventBus.PingEvent())
        assert len(received) == 1


class TestGuardsAndRelease:

    def test_release_releases_both_toolboxes(self, make_loop):
        p = make_persona("default")
        s1 = make_skill("s1", "s1_tool")
        runtime = make_runtime({"default": p}, {"s1": s1})
        conversation = Conversation(available_skills=["s1"], active_skills=["s1"])
        loop, _, _ = make_loop(runtime, conversation)

        persona_toolbox = loop._persona_toolbox
        persona_toolbox.release = MagicMock()  # type: ignore[method-assign]
        loop._skill_toolbox.release = MagicMock()  # type: ignore[method-assign]

        loop.release()

        persona_toolbox.release.assert_called_once()
        loop._skill_toolbox.release.assert_called_once()


class TestPersonaActiveSkillsInheritance:
    """``conversation.active_skills=None`` inherits the persona's defaults,
    resolved at read time — the loop never writes the field."""

    def test_fresh_conversation_inherits_persona_defaults(self, make_loop):
        p = make_persona("default", available_skills=["s1"], active_skills=["s1"])
        s1 = make_skill("s1", "s1_tool")
        runtime = make_runtime({"default": p}, {"s1": s1})
        conversation = Conversation()

        loop, _, _ = make_loop(runtime, conversation)

        assert conversation.persona == "default"
        assert conversation.active_skills is None  # stays in inherit mode
        assert loop._skill_toolbox.has_tool("s1_tool")  # ...but s1 is loaded

    def test_fresh_conversation_with_preset_persona_inherits(self, make_loop):
        """A fresh conversation may name its persona upfront (e.g.
        ``:new --to <persona>``); inheritance must still apply."""
        p = make_persona("default", available_skills=["s1"], active_skills=["s1"])
        s1 = make_skill("s1", "s1_tool")
        runtime = make_runtime({"default": p}, {"s1": s1})
        conversation = Conversation(persona="default")

        loop, _, _ = make_loop(runtime, conversation)

        assert conversation.active_skills is None
        assert loop._skill_toolbox.has_tool("s1_tool")

    def test_explicit_conversation_list_wins_over_persona(self, make_loop):
        p = make_persona("default", available_skills=["s1", "s2"], active_skills=["s1"])
        s1 = make_skill("s1", "s1_tool")
        s2 = make_skill("s2", "s2_tool")
        runtime = make_runtime({"default": p}, {"s1": s1, "s2": s2})
        conversation = Conversation(active_skills=["s2"])

        loop, _, _ = make_loop(runtime, conversation)

        assert conversation.active_skills == ["s2"]
        assert loop._skill_toolbox.has_tool("s2_tool")
        assert not loop._skill_toolbox.has_tool("s1_tool")

    def test_persona_switch_changes_inherited_active_skills(self, make_loop):
        p1 = make_persona("default", available_skills=["s1"], active_skills=["s1"])
        p2 = make_persona("other", available_skills=["s2"], active_skills=["s2"])
        s1 = make_skill("s1", "s1_tool")
        s2 = make_skill("s2", "s2_tool")
        runtime = make_runtime({"default": p1, "other": p2}, {"s1": s1, "s2": s2})
        conversation = Conversation()
        loop, _, _ = make_loop(runtime, conversation)
        assert loop._skill_toolbox.has_tool("s1_tool")

        run(loop.set_persona("other"))

        assert conversation.active_skills is None  # still inherit mode
        assert not loop._skill_toolbox.has_tool("s1_tool")
        assert loop._skill_toolbox.has_tool("s2_tool")

    def test_explicit_list_not_clobbered_on_persona_switch(self, make_loop):
        p1 = make_persona("default", available_skills=["s1"], active_skills=["s1"])
        p2 = make_persona("other", available_skills=["s2"], active_skills=["s2"])
        runtime = make_runtime({"default": p1, "other": p2}, {})
        conversation = Conversation(active_skills=["s1"])
        loop, _, _ = make_loop(runtime, conversation)

        run(loop.set_persona("other"))

        assert conversation.persona == "other"
        assert conversation.active_skills == ["s1"]  # explicit list untouched


class TestAvailableTools:
    def test_persona_and_skill_tools_combined(self, make_loop):
        base_tool = make_tool("base_tool")
        persona_runtime = MagicMock()
        persona_runtime.build_toolbox = lambda names: Toolbox(
            [PythonToolset("base", [base_tool])]
        )
        config = MagicMock()
        config.available_skills = []
        p = Persona(
            name="default",
            config=config,
            generation=MagicMock(),
            tts=None,
            memory=MagicMock(),
            toolsets=["base"],
            runtime=persona_runtime,
        )
        s1 = make_skill("s1", "s1_tool")
        runtime = make_runtime({"default": p}, {"s1": s1})
        conversation = Conversation(available_skills=["s1"], active_skills=["s1"])

        loop, _, _ = make_loop(runtime, conversation)

        names = {t.function.name for t in loop._get_available_tools()}
        assert names == {"base_tool", "s1_tool"}


class TestCancelToolCalls:
    """cancel_tool_calls() must stop waiting on running tool calls, emit one
    error tool return per tool call of the batch (conversation stays valid)
    and leave the loop alive for the follow-up generation turn."""

    def _make_loop_with_tools(self, tools):
        """Build an AsyncAgentLoop on the *currently running* event loop.

        Must be called from inside the async scenario (asyncio.run), because
        loop.start() schedules the run task on the loop passed to the
        constructor — a fresh non-running loop (like the make_loop fixture
        creates) would never execute it.
        """
        persona_runtime = MagicMock()
        persona_runtime.build_toolbox = lambda names: Toolbox(
            [PythonToolset("base", tools)]
        )
        config = MagicMock()
        config.available_skills = []
        config.active_skills = []
        p = Persona(
            name="default",
            config=config,
            generation=MagicMock(),
            tts=None,
            memory=MagicMock(),
            toolsets=["base"],
            runtime=persona_runtime,
        )
        runtime = make_runtime({"default": p})
        conversation = Conversation()
        event_loop = asyncio.get_event_loop()
        event_queue: asyncio.Queue = asyncio.Queue()
        context = ToolCallContext(None, None, None, False, None, None)
        loop = AsyncAgentLoop(
            runtime,
            conversation,
            context,
            event_queue,
            event_loop,
            "default",
            stream=False,
            allow_shell_executions=False,
            save_after_turn=False,
            stop_on_failure=False,
        )
        return loop, event_queue

    @staticmethod
    def _tool_call(name: str, call_id: str) -> ToolCall:
        return ToolCall(id=call_id, function=FunctionCall(name=name, arguments={}))

    def _install_fake_turn(self, loop, tool_calls_per_prompt: list[list[ToolCall]]):
        """Replace _agent_turn.run: each prompt pops one entry from
        tool_calls_per_prompt; an entry of None means a plain text turn."""
        calls = list(tool_calls_per_prompt)

        async def fake_run(conversation, signal, tools):
            tool_calls = calls.pop(0) if calls else None
            assistant = AssistantConversationMessage(
                message=AssistantMessage(
                    content=[TextChunk(text="response")], tool_calls=tool_calls
                ),
                name="default",
            )
            turn = Turn(
                tool_messages=signal.tool_messages,
                user_message=signal.user_message,
                assistant_response=assistant,
                usage=UsageInfo(completion_tokens=1, prompt_tokens=1, total_tokens=2),
            )
            conversation.add_turn(turn)  # the real AsyncAgentTurn.run does this
            return Success(turn)

        loop._agent_turn.run = fake_run  # type: ignore[method-assign]

    def test_cancel_running_tool_call_emits_error_return_and_continues(self):
        started = threading.Event()
        release = threading.Event()
        executed = []

        @tool.tool(
            name="hang", description="blocks until released", parameters={}, required=[]
        )
        def hang(context):
            started.set()
            release.wait(timeout=30)
            executed.append("hang")
            return "hang-done"

        @tool.tool(
            name="fast", description="runs immediately", parameters={}, required=[]
        )
        def fast(context):
            executed.append("fast")
            return "fast-done"

        async def scenario():
            loop, event_queue = self._make_loop_with_tools([hang, fast])
            calls = [
                self._tool_call("hang", "call-1"),
                self._tool_call("fast", "call-2"),
            ]
            self._install_fake_turn(loop, [calls, None])
            await loop.start()
            try:
                loop.prompt(
                    UserConversationMessage(
                        message=UserMessage.create("hi"), name="User"
                    )
                )
                # wait until the hanging tool is actually running
                while not started.is_set():
                    await asyncio.sleep(0.01)
                assert len(loop._running_tool_calls) == 1

                n = await loop.cancel_tool_calls()
                assert n == 1
                # cooperative signal is armed for the tools themselves
                assert loop._tool_call_context.request_cancel.is_set()
                # let the loop process the error returns + next turn
                while len(loop.conversation.episodes.last.turns) < 2:
                    await asyncio.sleep(0.01)
            finally:
                release.set()  # unblock the executor thread
                await loop.stop()
            return loop, event_queue

        loop, event_queue = run(scenario())

        # the pending fast tool was never started (batch cancelled); the hung
        # thread itself may still finish in the background after release.set()
        assert "fast" not in executed
        # exactly one tool return per tool call, with the cancellation error
        turns = loop.conversation.episodes.last.turns
        assert len(turns) == 2
        tool_turn = turns[1]
        assert tool_turn.tool_messages is not None
        assert len(tool_turn.tool_messages) == 2
        by_id = {m.message.tool_call_id: m for m in tool_turn.tool_messages}
        assert set(by_id) == {"call-1", "call-2"}
        for m in tool_turn.tool_messages:
            assert m.message.content is not None
            assert isinstance(m.message.content[0], TextChunk)
            assert m.message.content[0].text == _CANCELLED_TOOL_RETURN
        # flag + registry are clean afterwards
        assert loop._tool_calls_cancelled is False
        assert loop._running_tool_calls == {}
        # events: one tool call event and one (error) tool return event per call
        events = []
        while not event_queue.empty():
            events.append(event_queue.get_nowait())
        tool_call_events = [e for e in events if isinstance(e, AsyncTurnToolCallEvent)]
        tool_return_events = [
            e for e in events if isinstance(e, AsyncTurnToolReturnEvent)
        ]
        assert len(tool_call_events) == 2
        assert len(tool_return_events) == 2
        for e in tool_return_events:
            content = e.result.message.content
            assert content is not None
            assert isinstance(content[0], TextChunk)
            assert content[0].text == _CANCELLED_TOOL_RETURN

    def test_cancel_without_running_tool_calls_returns_zero(self):
        async def scenario():
            loop, _ = self._make_loop_with_tools([])
            await loop.start()
            try:
                n = await loop.cancel_tool_calls()
                assert n == 0
                assert loop._tool_calls_cancelled is False
            finally:
                await loop.stop()

        run(scenario())

    def test_cancel_during_generation_does_not_cancel_next_batch(self):
        executed = []

        @tool.tool(name="ok_tool", description="d", parameters={}, required=[])
        def ok_tool(context):
            executed.append("ok_tool")
            # the cooperative signal must be clear for a fresh batch
            assert not context.request_cancel.is_set()
            return "ok"

        async def scenario():
            loop, _ = self._make_loop_with_tools([ok_tool])
            calls = [self._tool_call("ok_tool", "call-1")]
            self._install_fake_turn(loop, [calls, None])
            await loop.start()
            try:
                # cancel while no tool call batch is in progress: the flag
                # must not leak into the next batch
                n = await loop.cancel_tool_calls()
                assert n == 0
                assert loop._tool_calls_cancelled is False
                loop.prompt(
                    UserConversationMessage(
                        message=UserMessage.create("hi"), name="User"
                    )
                )
                while len(loop.conversation.episodes.last.turns) < 2:
                    await asyncio.sleep(0.01)
            finally:
                await loop.stop()
            return loop

        loop = run(scenario())
        assert executed == ["ok_tool"]  # tool ran normally, not cancelled
        turns = loop.conversation.episodes.last.turns
        assert len(turns) == 2
        tool_turn = turns[1]
        assert tool_turn.tool_messages is not None
        first = tool_turn.tool_messages[0].message.content[0]  # type: ignore[union-attr]
        assert isinstance(first, TextChunk)
        assert first.text == "ok"

    def test_cancel_signal_set_during_batch_and_cleared_next_batch(self):
        """The cooperative request_cancel event is set while a batch is
        cancelled and cleared again when the next batch starts."""
        started = threading.Event()
        release = threading.Event()
        seen = {}

        @tool.tool(name="hang", description="d", parameters={}, required=[])
        def hang(context):
            # capture the signal once, per the documented contract
            cancel = context.request_cancel
            started.set()
            release.wait(timeout=30)
            # after the user cancelled, the tool must observe the signal
            seen["during_cancel"] = cancel.is_set()
            return "hang-done"

        @tool.tool(name="ok_tool", description="d", parameters={}, required=[])
        def ok_tool(context):
            # a fresh batch must start with a clear signal
            seen["next_batch"] = context.request_cancel.is_set()
            return "ok"

        async def scenario():
            loop, _ = self._make_loop_with_tools([hang, ok_tool])
            self._install_fake_turn(
                loop,
                [
                    [self._tool_call("hang", "call-1")],
                    [self._tool_call("ok_tool", "call-2")],
                    None,
                ],
            )
            await loop.start()
            try:
                loop.prompt(
                    UserConversationMessage(
                        message=UserMessage.create("hi"), name="User"
                    )
                )
                while not started.is_set():
                    await asyncio.sleep(0.01)
                n = await loop.cancel_tool_calls()
                assert n == 1
                # let the loop finish the cancelled batch + run the next one
                while len(loop.conversation.episodes.last.turns) < 3:
                    await asyncio.sleep(0.01)
            finally:
                release.set()
                await loop.stop()
            return loop

        loop = run(scenario())
        assert seen["during_cancel"] is True
        assert seen["next_batch"] is False

    def test_loop_cancel_during_tool_call_still_shuts_down(self):
        """cancel() (app exit) must still propagate CancelledError instead of
        being swallowed as a user cancellation."""
        started = threading.Event()
        release = threading.Event()

        @tool.tool(name="hang", description="d", parameters={}, required=[])
        def hang(context):
            started.set()
            release.wait(timeout=30)
            return "done"

        async def scenario():
            loop, _ = self._make_loop_with_tools([hang])
            self._install_fake_turn(loop, [[self._tool_call("hang", "call-1")]])
            await loop.start()
            loop.prompt(
                UserConversationMessage(message=UserMessage.create("hi"), name="User")
            )
            while not started.is_set():
                await asyncio.sleep(0.01)
            release.set()
            await loop.cancel()  # must not hang, must stop the loop
            assert not loop.is_running

        run(scenario())


class TestSelfReloadIntegration:
    def test_tool_reloads_persona_before_following_generation(self, monkeypatch):
        def make_reloadable_persona(*, with_new_tool: bool):
            persona_runtime = MagicMock()

            def build_toolbox(names):
                toolsets = []
                for name in names:
                    if name == "self":
                        toolsets.append(PythonToolset("self", [self_reload]))
                    elif name == "marker":
                        toolsets.append(PythonToolset("marker", [make_tool("new_tool")]))
                return Toolbox(toolsets)

            persona_runtime.build_toolbox = build_toolbox
            config = MagicMock()
            config.available_skills = []
            config.active_skills = []
            return Persona(
                name="default",
                config=config,
                generation=MagicMock(),
                tts=None,
                memory=MagicMock(),
                toolsets=["self", *(["marker"] if with_new_tool else [])],
                runtime=persona_runtime,
            )

        p1 = make_reloadable_persona(with_new_tool=False)
        p2 = make_reloadable_persona(with_new_tool=True)
        personas = {"default": p1}
        runtime = make_runtime(personas)
        conversation = Conversation()
        context = ToolCallContext(None, None, None, False, None, None)
        event_queue: asyncio.Queue = asyncio.Queue()

        generations = []
        tool_call = ToolCall(
            id="reload-1", function=FunctionCall(name="self_reload", arguments={})
        )
        responses = iter([[tool_call], None])

        async def fake_run(turn_self, conv, signal, tools):
            generations.append(
                {
                    "persona": turn_self._persona,
                    "tools": {tool.function.name for tool in tools},
                    "signal": signal,
                    "conversation": conv,
                }
            )
            tool_calls = next(responses)
            assistant = AssistantConversationMessage(
                message=AssistantMessage(
                    content=[TextChunk(text="response")], tool_calls=tool_calls
                ),
                name="default",
            )
            turn = Turn(
                tool_messages=signal.tool_messages,
                user_message=signal.user_message,
                assistant_response=assistant,
                usage=UsageInfo(completion_tokens=1, prompt_tokens=1, total_tokens=2),
            )
            conv.add_turn(turn)
            return Success(turn)

        monkeypatch.setattr(AsyncAgentTurn, "run", fake_run)

        async def scenario():
            loop = AsyncAgentLoop(
                runtime,
                conversation,
                context,
                event_queue,
                asyncio.get_event_loop(),
                "default",
                stream=False,
                allow_shell_executions=False,
                save_after_turn=False,
                stop_on_failure=False,
            )
            # The next config load represents the edited on-disk persona. The
            # initial generation must still use the already-instantiated p1.
            personas["default"] = p2
            await loop.start()
            try:
                loop.prompt(
                    UserConversationMessage(
                        message=UserMessage.create("reload"), name="User"
                    )
                )

                async def wait_for_generations():
                    while len(generations) < 2:
                        await asyncio.sleep(0.01)

                await asyncio.wait_for(wait_for_generations(), timeout=5)
            finally:
                await loop.stop()
            return loop

        loop = run(scenario())

        assert len(generations) == 2
        first, second = generations
        assert first["persona"] is p1
        assert first["tools"] == {"self_reload"}
        assert second["persona"] is p2
        assert second["tools"] == {"self_reload", "new_tool"}
        assert second["conversation"] is conversation
        assert loop.conversation is conversation
        assert context.persona is p2
        assert context.request_reload is False
        runtime.clear_caches.assert_called_once_with()
        assert p1.memory.release.called

        tool_messages = second["signal"].tool_messages
        assert tool_messages is not None and len(tool_messages) == 1
        assert tool_messages[0].message.name == "self_reload"
        assert "Reload requested for persona." in (
            tool_messages[0].message.content[0].text
        )


class TestHealLostToolResults:
    """_heal_lost_tool_results: a dangling assistant tail (tool calls without
    tool messages, e.g. after the loop crashed/was restarted between the
    assistant turn and the tool-result turn) must be healed by folding mock
    error returns into the next signal's tool_messages — persisted with the
    next turn and emitted as tool return events."""

    def _make_loop(self):
        # same construction as TestCancelToolCalls._make_loop_with_tools, but
        # with no tools — the heal path never executes real tools
        persona_runtime = MagicMock()
        persona_runtime.build_toolbox = lambda names: Toolbox(
            [PythonToolset("base", [])]
        )
        config = MagicMock()
        config.available_skills = []
        config.active_skills = []
        p = Persona(
            name="default",
            config=config,
            generation=MagicMock(),
            tts=None,
            memory=MagicMock(),
            toolsets=["base"],
            runtime=persona_runtime,
        )
        runtime = make_runtime({"default": p})
        conversation = Conversation()
        event_loop = asyncio.get_event_loop()
        event_queue: asyncio.Queue = asyncio.Queue()
        context = ToolCallContext(None, None, None, False, None, None)
        loop = AsyncAgentLoop(
            runtime,
            conversation,
            context,
            event_queue,
            event_loop,
            "default",
            stream=False,
            allow_shell_executions=False,
            save_after_turn=False,
            stop_on_failure=False,
        )
        return loop, event_queue

    @staticmethod
    def _tool_call(name: str, call_id: str) -> ToolCall:
        return ToolCall(id=call_id, function=FunctionCall(name=name, arguments={}))

    def _seed_dangling_tail(self, conversation: Conversation, calls: list[ToolCall]):
        conversation.add_turn(
            Turn(
                user_message=UserConversationMessage(
                    message=UserMessage.create("hi"), name="User"
                ),
                assistant_response=AssistantConversationMessage(
                    message=AssistantMessage(
                        content=[TextChunk(text="checking")], tool_calls=calls
                    ),
                    name="default",
                ),
                usage=UsageInfo(completion_tokens=1, prompt_tokens=1, total_tokens=2),
            )
        )

    def _capture_signals(self, loop, n_expected_turns: int):
        """Replace _agent_turn.run with a fake that records each signal and
        appends a plain (tool-call-free) turn, like the real run does."""
        signals: list[GenerationTriggers] = []

        async def fake_run(conversation, signal, tools):
            signals.append(signal)
            turn = Turn(
                tool_messages=signal.tool_messages,
                user_message=signal.user_message,
                assistant_response=AssistantConversationMessage(
                    message=AssistantMessage(content=[TextChunk(text="ok")]),
                    name="default",
                ),
                usage=UsageInfo(completion_tokens=1, prompt_tokens=1, total_tokens=2),
            )
            conversation.add_turn(turn)
            return Success(turn)

        loop._agent_turn.run = fake_run  # type: ignore[method-assign]
        return signals

    def test_dangling_tail_healed_on_next_prompt(self):
        async def scenario():
            loop, event_queue = self._make_loop()
            self._seed_dangling_tail(
                loop.conversation, [self._tool_call("read_file", "call-1")]
            )
            signals = self._capture_signals(loop, 2)
            await loop.start()
            try:
                loop.prompt(
                    UserConversationMessage(
                        message=UserMessage.create("are you there?"), name="User"
                    )
                )
                while len(loop.conversation.episodes.last.turns) < 2:
                    await asyncio.sleep(0.01)
            finally:
                await loop.stop()
            return loop, event_queue, signals

        loop, event_queue, signals = run(scenario())

        # the signal carried a mock tool return for the dangling call
        assert len(signals) == 1
        assert signals[0].tool_messages is not None
        assert len(signals[0].tool_messages) == 1
        mock = signals[0].tool_messages[0]
        assert mock.message.tool_call_id == "call-1"
        assert mock.message.name == "read_file"
        assert mock.message.content is not None
        assert isinstance(mock.message.content[0], TextChunk)
        assert mock.message.content[0].text == LOST_TOOL_RESULT_TEXT

        # ...and the completed turn persisted it, healing the conversation
        turns = loop.conversation.episodes.last.turns
        assert len(turns) == 2
        healed = turns[1]
        assert healed.tool_messages is not None
        assert [m.message.tool_call_id for m in healed.tool_messages] == ["call-1"]

        # a tool return event was emitted for the mock
        events = []
        while not event_queue.empty():
            events.append(event_queue.get_nowait())
        tool_return_events = [
            e for e in events if isinstance(e, AsyncTurnToolReturnEvent)
        ]
        assert len(tool_return_events) == 1
        assert isinstance(tool_return_events[0].result.message, ToolMessage)
        assert tool_return_events[0].result.message.tool_call_id == "call-1"

    def test_normal_tool_output_turn_not_healed(self):
        """When the signal already carries the real tool messages (normal
        flow right after a tool-call turn), no mocks may be added."""
        async def scenario():
            loop, _ = self._make_loop()
            self._seed_dangling_tail(
                loop.conversation, [self._tool_call("read_file", "call-1")]
            )
            signals = self._capture_signals(loop, 2)
            await loop.start()
            try:
                # simulate the loop's own signal_tool_outputs after tool calls
                loop._signal_buffer.signal_tool_outputs(
                    [
                        ToolConversationMessage(
                            message=ToolMessage(
                                name="read_file",
                                tool_call_id="call-1",
                                content=[TextChunk(text="real output")],
                            )
                        )
                    ]
                )
                while len(loop.conversation.episodes.last.turns) < 2:
                    await asyncio.sleep(0.01)
            finally:
                await loop.stop()
            return loop, signals

        loop, signals = run(scenario())
        assert len(signals) == 1
        assert signals[0].tool_messages is not None
        assert len(signals[0].tool_messages) == 1
        content = signals[0].tool_messages[0].message.content
        assert content is not None and isinstance(content[0], TextChunk)
        assert content[0].text == "real output"  # untouched, no mock

    def test_partially_answered_tail_gets_mocks_for_missing_only(self):
        async def scenario():
            loop, _ = self._make_loop()
            self._seed_dangling_tail(
                loop.conversation,
                [
                    self._tool_call("read_file", "call-1"),
                    self._tool_call("grep", "call-2"),
                ],
            )
            signals = self._capture_signals(loop, 2)
            await loop.start()
            try:
                loop._signal_buffer.signal_tool_outputs(
                    [
                        ToolConversationMessage(
                            message=ToolMessage(
                                name="read_file",
                                tool_call_id="call-1",
                                content=[TextChunk(text="real output")],
                            )
                        )
                    ]
                )
                loop.prompt(
                    UserConversationMessage(
                        message=UserMessage.create("and now?"), name="User"
                    )
                )
                while len(loop.conversation.episodes.last.turns) < 2:
                    await asyncio.sleep(0.01)
            finally:
                await loop.stop()
            return signals

        signals = run(scenario())
        assert len(signals) == 1
        msgs = signals[0].tool_messages
        assert msgs is not None and len(msgs) == 2
        assert msgs[0].message.tool_call_id == "call-1"  # real one first
        assert msgs[1].message.tool_call_id == "call-2"  # mock appended
        assert msgs[1].message.name == "grep"
        content = msgs[1].message.content
        assert content is not None and isinstance(content[0], TextChunk)
        assert content[0].text == LOST_TOOL_RESULT_TEXT
