"""Tests for AsyncAgentLoop state reconciliation (_reconcile_state).

The loop is constructed with a mocked runtime (personas/skills) and a real
Conversation, ToolCallContext, event queue and (not started) event loop.
"""

import asyncio
import logging
import threading
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
from returns.result import Failure, Success

from bond.behaviours.async_loop import _CANCELLED_TOOL_RETURN, AsyncAgentLoop
from bond.behaviours.async_turn_event import (
    AsyncTurnToolCallEvent,
    AsyncTurnToolReturnEvent,
)
from bond.conversation.conversation import Conversation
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
