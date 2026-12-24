import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Sequence

from pydantic import BaseModel, Field
from returns.result import Failure

from bond.capabilities.instruct import InstructCapability
from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import Episode, Turn
from bond.events import EpisodeArchivedEvent, EventBus
from bond.subsystems.base import Subsystem
from bond.subsystems.ems.tools import create_event, create_task, update_task
from bond.subsystems.ems.types import (
    EmsEntry,
    EMSMetadata,
    EmsSystemMessageMetadata,
    EpisodicEvent,
    EventListContext,
    TaskListContext,
    TaskListItem,
)
from bond.subsystems.ems.util import (
    create_history_context,
    get_fresh_turns,
    resolve_turn_ids,
    turn_order,
)
from bond.tools.toolbox import PythonToolset, Toolbox
from bond.util import resolve_prompts

if TYPE_CHECKING:
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)


class ExtractionOptions(BaseModel):
    prompt: str
    iterations: int

    def resolve(self, runtime: "BondRuntime"):
        self.prompt = resolve_prompts(self.prompt, runtime)


class EmsOptions(BaseModel):
    instruct: dict[str, Any] = Field(default_factory=dict)
    extract_tasks: ExtractionOptions | None = None
    extract_events: ExtractionOptions | None = None

    def resolve(self, runtime: "BondRuntime"):
        if self.extract_tasks is not None:
            self.extract_tasks.resolve(runtime)
        if self.extract_events is not None:
            self.extract_events.resolve(runtime)


class Ems(Subsystem):
    """Episodic memory subsystem (EMS): maintains the conversation's task list
    and, when an ``extract_events`` section is configured, appends extracted
    episodic events to the persona's inbox (``<data_dir>/ems/<persona>/
    inbox.jsonl``) on episode archival."""

    type: ClassVar[str] = "ems"

    def __init__(
        self,
        options: EmsOptions,
        instruct: InstructCapability | None,
        data_dir: Path | None = None,
    ):
        self._options = options
        self._instruct = instruct
        self._data_dir = data_dir

    @classmethod
    def from_config(cls, config: dict[str, Any], runtime: "BondRuntime") -> "Ems":
        options = EmsOptions.model_validate(
            {k: v for k, v in config.items() if k != "type"}
        )
        options.resolve(runtime)
        needs_instruct = (
            options.extract_tasks is not None or options.extract_events is not None
        )
        instruct: InstructCapability | None = None
        if needs_instruct:
            instruct_config = options.instruct
            provider_name = instruct_config.get("provider")
            if provider_name is None:
                raise ValueError(
                    "EMS subsystem config requires an 'instruct' block with a "
                    "'provider' key naming the provider used for extraction"
                )
            provider = runtime.get_provider(provider_name)
            provider_options = {
                k: v for k, v in instruct_config.items() if k != "provider"
            }
            instruct = provider.instruct(provider_options, runtime)
            if instruct is None:
                raise ValueError(
                    f"Provider '{provider_name}' does not support instruct; "
                    "required by the EMS subsystem"
                )
        return cls(options, instruct, data_dir=runtime.get_data_dir())

    def get_system_message_metadata(
        self, conversation: Conversation
    ) -> SystemMessageMetadata | None:
        ems = conversation.metadata.ems
        if ems is None or not ems.task_list:
            return None
        return EmsSystemMessageMetadata(
            title="task-list",
            source="self-maintained",
            trust_level="imperfect",
            content=ems.task_list,
        )

    def on_register(self, event_bus: EventBus) -> None:
        event_bus.subscribe(EpisodeArchivedEvent, self._on_episode_archived)

    def _on_episode_archived(self, event: EpisodeArchivedEvent):
        self.consolidate(event.conversation, episode=event.episode)

    def consolidate(
        self, conversation: Conversation, episode: Episode | None = None
    ) -> None:
        """Preconsolidate the fresh turns and feed the merged entries into the
        memory consolidation step. Newly extracted events are also appended to
        the persona's inbox (see :meth:`_append_inbox`)."""
        entries = self.extract_entries(conversation)
        self._append_inbox(conversation, episode, entries)
        self.consolidate_entries(entries)

    def _append_inbox(
        self,
        conversation: Conversation,
        episode: Episode | None,
        entries: Sequence[EmsEntry],
    ) -> None:
        """Append newly extracted episodic events to the persona's inbox
        (``<data_dir>/ems/<persona>/inbox.jsonl``, one JSON object per line).

        Active only when an ``extract_events`` section is configured and a data
        dir is known. Failures are logged, never raised — the inbox must not
        break turn post-processing.
        """
        if self._options.extract_events is None or self._data_dir is None:
            return
        events = [e for e in entries if isinstance(e, EpisodicEvent)]
        if not events:
            return
        try:
            persona = self._sanitize_persona_name(conversation.persona or "default")
            inbox_path = self._data_dir / "ems" / persona / "inbox.jsonl"
            inbox_path.parent.mkdir(parents=True, exist_ok=True)
            with inbox_path.open("a", encoding="utf-8") as f:
                for event in events:
                    record = {
                        "persona": persona,
                        "conversation": conversation.name,
                        "episode_id": (
                            episode.episode_id if episode is not None else None
                        ),
                        "event": event.model_dump(mode="json"),
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.debug(f"Appended {len(events)} event(s) to inbox {inbox_path}")
        except Exception as e:
            logger.error(f"Failed to append events to EMS inbox: {e}")

    @staticmethod
    def _sanitize_persona_name(name: str) -> str:
        """Make a persona name safe for use as a directory name."""
        return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "default"

    def consolidate_entries(self, entries: Sequence[EmsEntry]):
        # Consolidate preprocessed episodes into the memory
        # TODO: merge entries into the long-term memory store (semantics TBD)
        pass

    def extract_entries(self, conversation: Conversation) -> list[EmsEntry]:
        """Extract task updates and events from the fresh turns and return them
        merged into one chronological entry list (sorted by turn position).
        """
        if (ems_meta := conversation.metadata.ems) is None:
            ems_meta = EMSMetadata()
            conversation.metadata.ems = ems_meta
        fresh = get_fresh_turns(conversation)

        turns = [*fresh.consolidated_turns, *fresh.turns]
        history_metadata = create_history_context(fresh)
        known_turn_ids = [t.turn_id for t in fresh.turns]

        # ------------------
        # Task List Updates
        # ------------------

        task_updates: list[TaskListItem] = []
        if self._options.extract_tasks is not None:
            already_completed_tasks = [
                i
                for i in ems_meta.task_list
                if i.status == "finished" or i.status == "aborted"
            ]

            task_list_metadata = EmsSystemMessageMetadata.create(ems_meta.task_list)

            task_updates = self.extract_tasks(
                turns,
                ems_meta,
                self._options.extract_tasks.iterations,
                context_blocks=history_metadata + [task_list_metadata],
            )

            for update in task_updates:
                update.turn_ids = resolve_turn_ids(update.turn_ids, known_turn_ids)

            for i in already_completed_tasks:
                ems_meta.task_list.remove(i)

        # ------------------
        # Events
        # ------------------

        events: list[EpisodicEvent] = []
        if self._options.extract_events is not None:
            event_context = history_metadata
            if self._options.extract_tasks is not None:
                event_context = history_metadata + [
                    EmsSystemMessageMetadata(
                        title="extracted-task-updates",
                        source="self-maintained",
                        trust_level="imperfect",
                        content=task_updates,
                    )
                ]
            events = self.extract_events(
                turns,
                ems_meta,
                self._options.extract_events.iterations,
                context_blocks=event_context,
            )

        for event in events:
            event.turn_ids = resolve_turn_ids(event.turn_ids, known_turn_ids)

        turn_index = {t.turn_id: i for i, t in enumerate(fresh.turns)}
        entries: list[EmsEntry] = [*task_updates, *events]
        entries.sort(key=lambda e: turn_order(e, turn_index))

        ems_meta.consolidation_pointer = (
            len(conversation.episodes) - 1,
            len(conversation.last_episode.turns),
        )
        return entries

    def extract_tasks(
        self,
        turns: Sequence[Turn],
        ems_meta: EMSMetadata,
        iterations: int = 10,
        max_retries: int = 3,
        context_blocks: Sequence[SystemMessageMetadata] | None = None,
    ) -> list[TaskListItem]:
        assert self._options.extract_tasks is not None
        assert self._instruct is not None
        task_list = ems_meta.task_list
        updates: list[TaskListItem] = []
        context = TaskListContext(task_list, updates)

        task_list_toolset = PythonToolset(
            name="task_list", tools=[create_task, update_task]
        )
        toolbox: Toolbox[TaskListContext] = Toolbox([task_list_toolset])
        result = self._instruct.run(
            turns,
            self._options.extract_tasks.prompt,
            tools=toolbox,
            tool_context=context,
            context=context_blocks or None,
            max_iterations=iterations,
            max_retries=max_retries,
        )
        if isinstance(result, Failure):
            logger.warning(f"Task extraction failed: {result.failure()}")
        return updates

    def extract_events(
        self,
        turns: Sequence[Turn],
        ems_meta: EMSMetadata,
        iterations: int = 10,
        max_retries: int = 3,
        context_blocks: Sequence[SystemMessageMetadata] | None = None,
    ) -> list[EpisodicEvent]:
        assert self._options.extract_events is not None
        assert self._instruct is not None
        context = EventListContext()

        event_toolset = PythonToolset(name="event_list", tools=[create_event])
        toolbox: Toolbox[EventListContext] = Toolbox([event_toolset])
        result = self._instruct.run(
            turns,
            self._options.extract_events.prompt,
            tools=toolbox,
            tool_context=context,
            context=context_blocks or None,
            max_iterations=iterations,
            max_retries=max_retries,
        )
        if isinstance(result, Failure):
            logger.warning(f"Event extraction failed: {result.failure()}")
        ems_meta.events.extend(context.events)
        return context.events
