import asyncio
import logging

from returns.result import Failure, Result, Success

from bond.behaviours.async_turn_event import *
from bond.behaviours.types import TurnStatus
from bond.capabilities.generation import GenerationTriggers
from bond.conversation.conversation import Conversation
from bond.conversation.metadata import extract_conversation_metadata
from bond.conversation.types import (
    AssistantConversationMessage,
    TextChunk,
    Turn,
)
from bond.events import EpisodeArchivedEvent, Event, EventBus, TurnCompletedEvent
from bond.endpoints.chat_completions import CompletionChunk
from bond.observable import Observable
from bond.persona import Persona
from bond.runtime import BondRuntime
from bond.subsystems.summarization.system import Summarization
from bond.tools.tool import Tool, ToolCallContext

logger = logging.getLogger(__name__)

#: Upper bound for a single subsystem lifecycle hook (``on_turn_completed`` /
#: ``on_episode_archived`` / manual ``summarize``). Hooks run in executor
#: threads and cannot be killed, so this only stops *waiting* on them: on
#: timeout the turn completes normally and the abandoned thread is logged.
#: Without it, a hung hook (e.g. a stalled provider HTTP call) would hold
#: the turn lock forever and freeze the whole agent loop in "Post-processing".
SUBSYSTEM_HOOK_TIMEOUT_SECONDS = 900.0


class AsyncAgentTurn:
    def __init__(
        self,
        persona: Persona,
        tool_call_context: ToolCallContext,
        event_queue: asyncio.Queue[AsyncTurnEvent],
        stream: bool,
        allow_shell_executions: bool,
        runtime: BondRuntime | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        event_bus: EventBus | None = None,
    ):
        self._lock = asyncio.Lock()
        self._persona = persona
        self._tool_call_context = tool_call_context
        self._event_queue = event_queue
        self._loop = loop or asyncio.get_event_loop()
        self._runtime = runtime or BondRuntime.get_instance()
        # The loop passes its own bus so subsystem subscriptions survive turn
        # rebuilds; standalone turns (tests) get a private one.
        self._event_bus = event_bus or EventBus()
        self._generation = persona.generation
        self._tts = persona.tts

        self._stream = stream
        self._allow_shell_executions = allow_shell_executions
        self._turn_status: Observable[TurnStatus] = Observable("Stopped")

    @property
    def is_running(self) -> bool:
        return self._lock.locked()

    @property
    def turn_status(self) -> Observable[TurnStatus]:
        return self._turn_status

    async def run(
        self,
        conversation: Conversation,
        triggers: GenerationTriggers,
        tools: list[Tool] | None = None,
    ) -> Result[Turn, str]:
        if self.is_running:
            raise RuntimeError("Already running")
        async with self._lock:
            try:
                logger.debug("Starting agent turn")
                self._turn_status.value = "Receiving"
                response_result = await self._prompt_response(
                    conversation, triggers, tools
                )
                if isinstance(response_result, Failure):
                    return response_result
                message, usage = response_result.unwrap()
                await self._play_tts(message)
                turn = Turn(
                    tool_messages=triggers.tool_messages,
                    user_message=triggers.user_message,
                    assistant_response=message,
                    usage=usage,
                )
                conversation.add_turn(turn)
                self._turn_status.value = "Post-processing"
                await self._fire_turn_completed_hooks(conversation, turn)
                logger.debug("Finished Agent Turn")
                return Success(turn)
            except asyncio.CancelledError:
                logger.info("Agent turn interrupted")
                return Failure("Agent turn cancelled")
            except BaseException as e:
                await self._event_queue.put(AsyncTurnErrorEvent(f"({type(e)}): {e}"))
                logger.error(f"Error during agent turn ({type(e)}): {e}")
                return Failure(f"Error during agent turn ({type(e)}): {e}")
            finally:
                self._turn_status.value = "Stopped"

    async def _play_tts(self, response: AssistantConversationMessage):
        if self._tts is not None:
            text = "".join(
                chunk.text
                for chunk in response.message.content or []
                if isinstance(chunk, TextChunk)
            ).strip()
            if text:
                audio = self._tts(text)
                if isinstance(audio, Success):
                    self._loop.run_in_executor(None, audio.unwrap().play)
                else:
                    logger.error(audio.failure())

    async def _prompt_response(
        self,
        conversation: Conversation,
        triggers: GenerationTriggers,
        tools: list[Tool] | None,
    ) -> Result[tuple[AssistantConversationMessage, UsageInfo], str]:
        if self._stream:
            await self._event_queue.put(
                AsyncTurnResponseStartEvent(author=self._persona.name, role="assistant")
            )

        def insert_chunk(chunk: CompletionChunk):
            asyncio.run_coroutine_threadsafe(
                self._event_queue.put(AsyncTurnResponseChunkEvent(chunk=chunk)),
                self._loop,
            )

        subsystem_metadata = [
            metadata
            for subsystem in self._persona.subsystems
            if (metadata := subsystem.get_system_message_metadata(conversation))
            is not None
        ]
        metadata = extract_conversation_metadata(
            conversation, self._persona, self._runtime, subsystem_metadata
        )
        response = await self._loop.run_in_executor(
            None,
            self._generation.generate,
            conversation,
            triggers,
            insert_chunk if self._stream else None,
            tools,
            metadata,
        )
        if isinstance(response, Failure):
            await self._event_queue.put(AsyncTurnErrorEvent(response.failure()))
            return response
        else:
            message, usage = response.unwrap()
            await self._event_queue.put(
                AsyncTurnResponseEndEvent(usage)
                if self._stream
                else AsyncTurnFullResponseEvent(message=message)
            )
            return Success((message, usage))

    async def _fire_turn_completed_hooks(
        self, conversation: Conversation, turn: Turn
    ) -> None:
        """Run ``on_turn_completed`` on every subsystem in persona config order,
        then fire ``on_episode_archived`` for episodes that became finished.

        Each subsystem runs in the executor and is isolated: a failing hook is
        logged and does not affect the others. Archive detection uses an
        episode-id snapshot diff, not hook return values.
        """
        archived_before = self._archived_episode_ids(conversation)
        for subsystem in self._persona.subsystems:
            try:
                await asyncio.wait_for(
                    self._loop.run_in_executor(
                        None, subsystem.on_turn_completed, conversation, turn
                    ),
                    timeout=SUBSYSTEM_HOOK_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                logger.error(
                    f"on_turn_completed timed out after {SUBSYSTEM_HOOK_TIMEOUT_SECONDS}s "
                    f"for subsystem '{subsystem.type}'; the hook thread may still be "
                    "running in the background"
                )
            except Exception as e:
                logger.error(
                    f"on_turn_completed failed for subsystem '{subsystem.type}': "
                    f"({type(e)}): {e}"
                )
        await self._emit_event(TurnCompletedEvent(conversation=conversation, turn=turn))
        await self._fire_episode_archived_hooks(conversation, archived_before)

    async def _fire_episode_archived_hooks(
        self, conversation: Conversation, archived_before: set[str]
    ) -> None:
        newly_archived = [
            episode
            for episode in conversation.episodes
            if episode.is_finished and episode.episode_id not in archived_before
        ]
        for episode in newly_archived:
            for subsystem in self._persona.subsystems:
                try:
                    await asyncio.wait_for(
                        self._loop.run_in_executor(
                            None, subsystem.on_episode_archived, conversation, episode
                        ),
                        timeout=SUBSYSTEM_HOOK_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    logger.error(
                        f"on_episode_archived timed out after {SUBSYSTEM_HOOK_TIMEOUT_SECONDS}s "
                        f"for subsystem '{subsystem.type}'; the hook thread may still be "
                        "running in the background"
                    )
                except Exception as e:
                    logger.error(
                        f"on_episode_archived failed for subsystem '{subsystem.type}': "
                        f"({type(e)}): {e}"
                    )
            await self._emit_event(
                EpisodeArchivedEvent(conversation=conversation, episode=episode)
            )

    async def _emit_event(self, event: Event) -> None:
        """Dispatch ``event`` on the event bus in an executor thread (handlers
        are sync and may do blocking work), with the same timeout policy as
        the subsystem hooks. Bus handler failures are isolated inside
        ``EventBus.emit`` and never propagate here."""
        try:
            await asyncio.wait_for(
                self._loop.run_in_executor(None, self._event_bus.emit, event),
                timeout=SUBSYSTEM_HOOK_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.error(
                f"emit of '{type(event).type}' timed out after "
                f"{SUBSYSTEM_HOOK_TIMEOUT_SECONDS}s; the emit thread may still "
                "be running in the background"
            )
        except Exception as e:
            logger.error(f"emit of '{type(event).type}' failed: ({type(e)}): {e}")

    @staticmethod
    def _archived_episode_ids(conversation: Conversation) -> set[str]:
        return {
            episode.episode_id
            for episode in conversation.episodes
            if episode.is_finished
        }

    async def summarize(
        self, conversation: Conversation, force: bool
    ) -> Result[int, str] | None:
        """Manually trigger episode summarization via the summarization
        subsystem (the ``/summarize`` command path), then fire archive hooks
        for any newly archived episodes."""
        subsystem = next(
            (s for s in self._persona.subsystems if isinstance(s, Summarization)),
            None,
        )
        if subsystem is None:
            logger.warning(
                "summarize() called but no summarization subsystem configured"
            )
            return None
        archived_before = self._archived_episode_ids(conversation)
        try:
            result = await asyncio.wait_for(
                self._loop.run_in_executor(
                    None, subsystem.summarize_episode, conversation, force
                ),
                timeout=SUBSYSTEM_HOOK_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.error(
                f"summarize_episode timed out after {SUBSYSTEM_HOOK_TIMEOUT_SECONDS}s; "
                "the summarization thread may still be running in the background"
            )
            result = Failure(
                f"Summarization timed out after {SUBSYSTEM_HOOK_TIMEOUT_SECONDS}s"
            )
        if isinstance(result, Failure):
            logger.warning(f"Summarization failed: {result.failure()}")
        await self._fire_episode_archived_hooks(conversation, archived_before)
        return result