import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from returns.result import Failure, Result, Success

from bond.behaviours.async_turn import AsyncAgentTurn, AsyncTurnEvent
from bond.behaviours.async_turn_event import (
    AsyncTurnErrorEvent,
    AsyncTurnMessageInsertedEvent,
    AsyncTurnToolCallEvent,
    AsyncTurnToolReturnEvent,
)
from bond.behaviours.types import (
    AsyncLoopSignalBuffer,
    LoopStatus,
    PauseRequest,
    StopSignal,
    TurnStatus,
)
from bond.capabilities.generation import GenerationTriggers
from bond.conversation.conversation import Conversation
from bond.events import EventBus
from bond.conversation.types import (
    FunctionCall,
    TextChunk,
    ToolCall,
    ToolConversationMessage,
    ToolMessage,
    UserConversationMessage,
)
from bond.observable import Observable
from bond.persona import Persona
from bond.runtime import BondRuntime
from bond.skill import effective_active_skills, effective_available_skills
from bond.tools.shell_tools import allow_shell_commands
from bond.tools.tool import ToolCallContext
from bond.tools.toolbox import Toolbox

logger = logging.getLogger(__name__)


class AsyncAgentLoop:

    def __init__(
        self,
        runtime: BondRuntime,
        conversation: Conversation,
        tool_call_context: ToolCallContext,
        event_queue: asyncio.Queue[AsyncTurnEvent],
        event_loop: asyncio.AbstractEventLoop,
        default_persona_id: str,
        *,
        stream: bool,
        allow_shell_executions: bool,
        save_after_turn: bool,
        stop_on_failure: bool,
    ):
        self._runtime = runtime
        self._conversation = conversation
        self._event_queue = event_queue
        self._event_loop = event_loop
        self._default_persona_id = default_persona_id
        self._save_after_turn = save_after_turn
        self._stop_on_failure = stop_on_failure
        self._stream = stream
        self._allow_shell_executions = allow_shell_executions

        # Loop Run State
        self._signal_buffer = AsyncLoopSignalBuffer()
        self._task: asyncio.Task | None = None
        self._stopped_event = asyncio.Event()

        # Currently running tool calls (task -> tool call), whether a tool
        # call batch is in progress, and the flag set by cancel_tool_calls()
        # so a CancelledError on one of those tasks is turned into an error
        # tool return instead of propagating.
        self._running_tool_calls: dict[asyncio.Task, ToolCall] = {}
        self._handling_tool_calls = False
        self._tool_calls_cancelled = False

        self._pause_owner: asyncio.Task | None = None
        self._pause_lock = asyncio.Lock()
        self._pause_depth = 0
        self._loop_status: Observable[LoopStatus] = Observable("Stopped")

        # Event bus for subsystem-to-subsystem interaction. Cleared in
        # _reconcile_state() whenever the persona changes or is reloaded, so
        # stale subsystems never receive events intended for the new instance.
        self._event_bus = EventBus()

        # Derived state, (re)built by _reconcile_state() from self._conversation
        self._persona_id: str | None = None
        self._persona: Persona | None = None
        self._persona_toolbox: Toolbox[ToolCallContext] | None = None
        self._tool_call_context: ToolCallContext = tool_call_context
        self._loaded_skill_toolsets: dict[str, set[str]] = {}
        self._skill_toolbox: Toolbox[ToolCallContext] = Toolbox([])
        self._agent_turn: AsyncAgentTurn | None = None
        self._in_turn = False
        self._reconcile_state()

    @property
    def is_running(self) -> bool:
        return self._task is not None

    @property
    def conversation(self) -> Conversation:
        return self._conversation

    @property
    def persona(self) -> Persona:
        assert self._persona is not None
        return self._persona

    @property
    def event_bus(self) -> EventBus:
        """The loop's event bus, shared with the current persona's
        subsystems (via ``Subsystem.register``). Cleared on persona
        change or reload."""
        return self._event_bus

    async def set_persona(self, persona_id: str):
        async with self.pause():
            self._conversation.persona = persona_id
            self._reconcile_state()
            self._signal_buffer._clear()

    async def set_conversation(self, conversation: Conversation):
        async with self.pause():
            self._conversation = conversation
            self._reconcile_state()
            self._signal_buffer._clear()

    @property
    def is_idle(self):
        return self._signal_buffer.has_waiter()

    @property
    def loop_status(self):
        return self._loop_status

    def prompt(self, message: UserConversationMessage) -> Result[None, str]:
        return self._signal_buffer.signal_user_input(message)

    async def stop(self, immediate: bool = False):
        if not self.is_running:
            return
        self._signal_buffer.signal_stop(immediate)
        await self._stopped_event.wait()
        assert not self.is_running

    async def cancel(self):
        if self.is_running:
            assert self._task is not None
            task = self._task
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def cancel_tool_calls(self) -> int:
        """Cancel all currently running tool calls.

        Tool calls run in executor threads which cannot be killed, so this
        only stops *waiting* on them: every tracked tool call task is
        cancelled and — via the ``_tool_calls_cancelled`` flag — turned into
        an error tool return, so the conversation stays valid (one tool
        message per tool call) and the loop continues with a normal
        generation turn on those error returns. Tool calls of the current
        batch that have not started yet are skipped with the same error
        return.

        Additionally ``_tool_call_context.request_cancel`` is set, so tools
        that cooperatively poll it (e.g. grep killing its subprocess) can
        actually stop their work instead of running in the background.

        Returns the number of running tool calls that were cancelled.
        """
        if self._handling_tool_calls:
            # Only arm the flag while a tool call batch is in progress, so a
            # !cancel during generation does not cancel the *next* batch.
            self._tool_calls_cancelled = True
            # Cooperative signal for the tools themselves: executor threads
            # poll context.request_cancel and stop (or kill their subprocess)
            # in a consistent state.
            self._tool_call_context.request_cancel.set()
        tasks = list(self._running_tool_calls.keys())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return len(tasks)

    async def start(self):
        if self._task is not None:
            raise RuntimeError("Already running")
        async with self._pause_lock:
            self._signal_buffer = AsyncLoopSignalBuffer()
            self._stopped_event.clear()
            self._pause_owner = None
            self._pause_depth = 0
            # reset tool call tracking (e.g. after a cancel() mid-tool-call)
            self._running_tool_calls.clear()
            self._handling_tool_calls = False
            self._tool_calls_cancelled = False
            self._tool_call_context.request_cancel = asyncio.Event()
            self._task = self._event_loop.create_task(self._run())

    @asynccontextmanager
    async def pause(self):
        task = asyncio.current_task()

        if self._pause_owner is task:
            self._pause_depth += 1
            try:
                yield
            finally:
                self._pause_depth -= 1
            return

        async with self._pause_lock:
            self._pause_owner = task
            self._pause_depth = 1

            request = PauseRequest()
            try:
                if self.is_running:
                    self._signal_buffer.request_pause(request)
                    await request.wait_until_paused()
                    logger.debug("Paused Agent Loop")
                yield
            finally:
                request.resume()
                self._pause_owner = None
                self._pause_depth = 0

    def interrupt(self):
        if not self.is_running:
            raise RuntimeError("Not running")
        self._signal_buffer.interrupt()

    def release(self):
        self._skill_toolbox.release()
        if self._persona_toolbox is not None:
            self._persona_toolbox.release()
        if self.persona is not None:
            self.persona.release()

    async def _run(self):
        try:
            while True:
                self._loop_status.value = "Idle"
                signal = await self._signal_buffer.pull()
                if isinstance(signal, StopSignal):
                    break
                if isinstance(signal, PauseRequest):
                    self._is_paused = True
                    try:
                        signal.paused()
                        self._loop_status.value = "Paused"
                        await signal.wait_until_resume()
                    finally:
                        self._is_paused = False
                    continue
                if not isinstance(signal, GenerationTriggers):
                    raise RuntimeError(f"Invalid signal type: {type(signal)}")

                self._loop_status.value = "Waiting"
                # Heal before the user-message event so the mock tool returns
                # attach to the dangling assistant message in the chat view.
                signal = await self._heal_lost_tool_results(signal)
                if signal.user_message is not None:
                    await self._event_queue.put(
                        AsyncTurnMessageInsertedEvent(message=signal.user_message)
                    )

                self._reconcile_state()
                assert self._agent_turn is not None
                turn = await self._agent_turn.run(
                    self.conversation, signal, self._get_available_tools()
                )
                if isinstance(turn, Failure):
                    logger.error(f"Error during agent turn: {turn.failure()}")
                    await self._event_queue.put(
                        AsyncTurnErrorEvent(
                            "The agent loop has crashed. Please view the logs to see the reason."
                        )
                    )
                    if self._stop_on_failure:
                        break
                    else:
                        continue
                turn = turn.unwrap()
                tool_calls = turn.assistant_response.message.tool_calls
                self._loop_status.value = "Tool Call"
                if tool_calls is not None:
                    tool_messages, _ = await self._handle_tool_calls(tool_calls)
                    self._signal_buffer.signal_tool_outputs(tool_messages)
        finally:
            self._loop_status.value = "Stopped"
            self._task = None
            self._stopped_event.set()
            self._signal_buffer.release()

    async def _heal_lost_tool_results(
        self, signal: GenerationTriggers
    ) -> GenerationTriggers:
        """Fold mock error returns for unanswered tool calls into the signal.

        If the conversation's last turn ends with tool calls that no tool
        message answers — the loop crashed/was restarted between the
        assistant turn and the tool-result turn, or ``!stop`` discarded
        pending tool outputs — strict providers (e.g. Mistral) reject the
        rendered conversation. One mock return per unanswered call is
        appended to ``signal.tool_messages`` so the upcoming turn persists
        them (``Turn.tool_messages``) and the conversation is healed, and a
        tool return event is emitted per mock so frontends can display them.
        """
        last_turn = self._conversation.last_episode.last_turn
        if last_turn is None:
            return signal
        tool_calls = last_turn.assistant_response.message.tool_calls
        if not tool_calls:
            return signal
        answered = {msg.message.tool_call_id for msg in signal.tool_messages or []}
        mocks = [
            ToolConversationMessage.lost_result(tool_call)
            for tool_call in tool_calls
            if tool_call.id not in answered
        ]
        if not mocks:
            return signal
        logger.warning(
            "Healing lost tool results after loop restart: inserting "
            f"{len(mocks)} mock tool return(s) for tool call(s) "
            f"[{', '.join(tc.function.name for tc in tool_calls if tc.id not in answered)}]"
        )
        for mock in mocks:
            await self._event_queue.put(AsyncTurnToolReturnEvent(result=mock))
        return GenerationTriggers(
            user_message=signal.user_message,
            tool_messages=list(signal.tool_messages or []) + mocks,
        )

    async def summarize(self) -> Result[int, str] | None:
        async with self.pause():
            assert self._agent_turn is not None
            return await self._agent_turn.summarize(self.conversation, True)

    def _on_turn_status_update(self, status: TurnStatus):
        if status == "Stopped":
            self._loop_status.value = "Waiting"
        else:
            self._loop_status.value = status
        pass

    def _reconcile_state(self):
        """Derive all loop-held state from ``self._conversation``.

        Called in ``__init__``, at the top of every ``_run()`` iteration
        (strictly between turns) and by ``set_persona``/``set_conversation``
        while paused. Rebuilds the persona/toolbox/turn when the derived
        persona id changed or a reload was requested. Reloads clear runtime
        caches and reconstruct active skill toolsets, then reconcile skills
        against the conversation's effective active skills (see
        ``effective_active_skills``: an explicit conversation list wins,
        ``None`` inherits the persona's defaults). The only conversation
        field this writes is ``persona`` (write-back of the default, so a
        saved conversation resumes with the correct persona); ``active_skills``
        is never seeded or mutated here.
        """

        reload_requested = self._tool_call_context.request_reload
        if reload_requested:
            self._tool_call_context.request_reload = False
            self._runtime.clear_caches()

        conversation = self._conversation
        if conversation.persona is None:
            conversation.persona = self._default_persona_id
        persona_id = conversation.persona

        if reload_requested or persona_id != self._persona_id:
            persona_config = self._runtime.get_persona(persona_id)
            if isinstance(persona_config, Failure):
                self._event_queue.put_nowait(
                    AsyncTurnErrorEvent(persona_config.failure())
                )
                if reload_requested:
                    logger.error(
                        f"Could not reload persona '{persona_id}'; keeping the current persona"
                    )
                    return
                raise RuntimeError(
                    f"Invalid persona config: {persona_config.failure()}"
                )
            try:
                persona = persona_config.unwrap().instantiate()
                persona_toolbox = persona.build_toolbox()
            except Exception as e:
                if not reload_requested:
                    raise
                message = f"Could not reload persona '{persona_id}': {e}"
                logger.error(message)
                self._event_queue.put_nowait(AsyncTurnErrorEvent(message))
                return

            if self._agent_turn is not None:
                self._agent_turn.turn_status.unsubscribe(self._on_turn_status_update)
            if self._persona is not None:
                self._persona.release()
            if self._persona_toolbox is not None:
                self._persona_toolbox.release()
            # Drop subscriptions of the old persona's subsystems before the
            # new subsystems get the bus, so stale handlers never fire.
            self._event_bus.clear()

            for subsystem in persona.subsystems:
                subsystem.register(self._event_bus)

            turn = AsyncAgentTurn(
                persona,
                self._tool_call_context,
                self._event_queue,
                self._stream,
                self._allow_shell_executions,
                self._runtime,
                self._event_loop,
                event_bus=self._event_bus,
            )
            turn.turn_status.subscribe(self._on_turn_status_update)

            self._persona_id = persona_id
            self._persona = persona
            self._persona_toolbox = persona_toolbox
            self._agent_turn = turn

        self._tool_call_context.persona = self._persona
        self._tool_call_context.conversation = self._conversation
        self._tool_call_context.cwd = Path(os.getcwd())

        if reload_requested:
            # Names alone cannot detect changed skill contents or tools. Drop
            # all active skill toolsets so they are loaded from the cleared
            # runtime caches again, even when the effective skill set is unchanged.
            self._skill_toolbox.release()
            self._skill_toolbox = Toolbox([])
            self._loaded_skill_toolsets.clear()
        self._reconcile_skill_toolsets()

    async def _handle_tool_calls(
        self, tool_calls: list[ToolCall]
    ) -> tuple[list[ToolConversationMessage], list[str]]:
        assert self._persona_toolbox is not None
        results = []
        messages = []
        self._handling_tool_calls = True
        # fresh cooperative cancel signal for this batch (swap the object so
        # threads abandoned by a previous cancellation keep their set event)
        self._tool_call_context.request_cancel = asyncio.Event()
        try:
            for tool_call in tool_calls:
                await self._event_queue.put(AsyncTurnToolCallEvent(tool_call))
                if self._tool_calls_cancelled:
                    # cancel_tool_calls() was invoked: skip tool calls that have
                    # not started yet, but still emit an error tool return so
                    # every tool call gets exactly one tool message.
                    res = _CANCELLED_TOOL_RETURN
                else:
                    task = self._event_loop.create_task(self._run_tool_call(tool_call))
                    self._running_tool_calls[task] = tool_call
                    try:
                        res = await task
                    except asyncio.CancelledError:
                        if self._tool_calls_cancelled:
                            res = _CANCELLED_TOOL_RETURN
                        else:
                            raise
                    finally:
                        self._running_tool_calls.pop(task, None)
                results.append(res)
                message = _build_tool_message(tool_call, res)
                messages.append(message)
                await self._event_queue.put(AsyncTurnToolReturnEvent(result=message))
            return messages, results
        finally:
            self._handling_tool_calls = False
            self._tool_calls_cancelled = False

    async def _run_tool_call(self, tool_call: ToolCall) -> str:
        assert self._persona_toolbox is not None
        try:
            if self._allow_shell_executions:
                with allow_shell_commands():
                    result = await self._event_loop.run_in_executor(
                        None,
                        _do_tool_call,
                        self._persona_toolbox,
                        self._skill_toolbox,
                        tool_call.function,
                        self._tool_call_context,
                    )
            else:
                result = await self._event_loop.run_in_executor(
                    None,
                    _do_tool_call,
                    self._persona_toolbox,
                    self._skill_toolbox,
                    tool_call.function,
                    self._tool_call_context,
                )
        except asyncio.CancelledError:
            if self._tool_calls_cancelled:
                # User cancelled the tool call (e.g. via !cancel): return an
                # error message instead of propagating, so the conversation
                # gets one tool return per tool call. The underlying executor
                # thread keeps running in the background; its result is
                # discarded.
                logger.info(f"Tool call '{tool_call.function.name}' cancelled by user")
                return _CANCELLED_TOOL_RETURN
            raise

        return (
            result.unwrap()
            if isinstance(result, Success)
            else f"Failure: {result.failure()}"
        )

    def _reconcile_skill_toolsets(self):
        """Sync ``_skill_toolbox`` with the conversation's *effective* active skills.

        The effective set is ``effective_active_skills(conversation, persona)``
        intersected with the skills available to the current
        persona/conversation — stale entries are ignored (and logged), never
        pruned from the conversation.
        """
        assert self._persona is not None
        effective_available = set(
            effective_available_skills(self.conversation, self._persona)
        )
        active = effective_active_skills(self.conversation, self._persona)
        effective_active = {name for name in active if name in effective_available}
        ignored = set(active) - effective_available
        if ignored:
            logger.warning(
                f"Ignoring active skills not in the available skills: "
                f"{', '.join(sorted(ignored))}"
            )

        saved_skills = set(self._loaded_skill_toolsets.keys())
        for missing in effective_active - saved_skills:
            skill = self._runtime.get_skill(missing)
            if isinstance(skill, Failure):
                logger.warning(f"Could not retrieve skill {missing}: {skill.failure()}")
                continue
            skill = skill.unwrap()
            try:
                toolsets = skill.toolsets
                for toolset in toolsets:
                    self._skill_toolbox.add_toolset(toolset)
                self._loaded_skill_toolsets[missing] = {ts.name for ts in toolsets}
            except Exception as e:
                logger.error(f"Could not get toolsets for skill '{missing}': {e}")
        for old in saved_skills - effective_active:
            old_toolsets = self._loaded_skill_toolsets.get(old, [])
            for toolset in old_toolsets:
                self._skill_toolbox.remove_toolset(toolset)
            del self._loaded_skill_toolsets[old]

    def _get_available_tools(self):
        assert self._persona_toolbox is not None
        persona_tools = self._persona_toolbox.tool_descriptions
        skill_tools = self._skill_toolbox.tool_descriptions
        return persona_tools + skill_tools


# Tool return used for tool calls cancelled via cancel_tool_calls() (e.g. the
# !cancel TUI command). Shaped like other failure returns so the conversation
# stays valid: one tool message per tool call.
_CANCELLED_TOOL_RETURN = "Failure: Tool call cancelled by user"


def _do_tool_call(
    persona_toolbox: Toolbox[ToolCallContext],
    skill_toolbox: Toolbox[ToolCallContext],
    function_call: FunctionCall,
    context: ToolCallContext,
) -> Result[str, str]:
    if persona_toolbox.has_tool(function_call.name):
        result = persona_toolbox.call_tool(
            function_call.name, function_call.arguments, context
        )
    elif skill_toolbox.has_tool(function_call.name):
        result = skill_toolbox.call_tool(
            function_call.name, function_call.arguments, context
        )
    else:
        result = Failure(f"Unknown tool name: {function_call.name}")

    if isinstance(result, Failure):
        logger.info(f"Tool call failed: {result.failure()}")
    return result


def _build_tool_message(
    tool_call: ToolCall, tool_return: str
) -> ToolConversationMessage:
    return ToolConversationMessage(
        message=ToolMessage(
            tool_call_id=tool_call.id,
            name=tool_call.function.name,
            content=[TextChunk(text=tool_return)],
        )
    )
