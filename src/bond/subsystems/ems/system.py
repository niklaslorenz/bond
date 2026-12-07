import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Iterable, Sequence, get_args

from pydantic import BaseModel, Field
from returns.result import Failure

from bond.capabilities.instruct import InstructCapability
from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import Episode, Turn
from bond.providers.general.util.xml_serializer import dict_to_xml
from bond.subsystems.base import Subsystem
from bond.subsystems.ems.task_list_item import TaskListItem, TaskStatus
from bond.subsystems.ems.types import EMSMetadata, EpisodicEvent, SalienceAspect, SalienceTag
from bond.tools.tool import FunctionParameter, tool
from bond.tools.toolbox import PythonToolset, Toolbox
from bond.util import resolve_prompts

if TYPE_CHECKING:
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)

#: A preconsolidated entry: a task update or an episodic event.
EmsEntry = TaskListItem | EpisodicEvent


@dataclass
class TaskListContext:
    current_task_list: list[TaskListItem]
    updates: list[TaskListItem]


@dataclass
class EventListContext:
    events: list[EpisodicEvent] = field(default_factory=list)


def _parse_salience(raw: str) -> dict[SalienceAspect, SalienceTag] | None:
    """Parse ``"importance=high, unexpectedness=low"`` into a salience dict.

    Returns ``None`` on any unknown aspect or tag.
    """
    salience: dict[SalienceAspect, SalienceTag] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        aspect, sep, tag = pair.partition("=")
        aspect, tag = aspect.strip(), tag.strip()
        if not sep or aspect not in get_args(SalienceAspect) or tag not in get_args(SalienceTag):
            return None
        salience[aspect] = tag  # type: ignore[typeddict-item]
    return salience


def _parse_turn_ids(raw: str) -> list[str]:
    """Split a comma-separated turn-id string; empty entries are dropped."""
    return [t.strip() for t in raw.split(",") if t.strip()]


@tool(
    name="create_task",
    description="Create a new task entry",
    parameters={
        "description": FunctionParameter(
            type="string", description="The task description"
        ),
        "status": FunctionParameter(
            type="string",
            description="The task status. Can be one of the following: 'open', 'started', 'finished', 'aborted'. Defaults to 'open'",
        ),
        "progress": FunctionParameter(
            type="string",
            description="An optional, more detailed description of the current progress",
        ),
        "turn_id": FunctionParameter(
            type="string",
            description="The id of the turn (## Turn: <id> heading) this task originates from",
        ),
    },
    required=["description"],
)
def create_task(
    context: TaskListContext,
    description: str,
    status: TaskStatus = "open",
    progress: str | None = None,
    turn_id: str | None = None,
):
    item = TaskListItem(
        description=description,
        status=status,
        progress=progress,
        turn_ids=[turn_id] if turn_id else [],
    )
    context.current_task_list.append(item)
    # snapshot: later update_task calls mutate the live item, but each update
    # in the returned list must reflect the state at its own call
    context.updates.append(item.model_copy(deep=True))
    return "Added the new task with the following id: {id}"


@tool(
    name="update_task",
    description="Update an existing task entry",
    parameters={
        "index": FunctionParameter(
            type="integer", description="The index of the entry that should be updated"
        ),
        "status": FunctionParameter(
            type="string",
            description="The new status of the task. Can be one of 'open', 'started', 'finished', 'aborted'",
        ),
        "description": FunctionParameter(
            type="string", description="The new task description"
        ),
        "progress": FunctionParameter(
            type="string",
            description="The new progress details. Setting this to the empty string will clear the field",
        ),
        "turn_id": FunctionParameter(
            type="string",
            description="The id of the turn (## Turn: <id> heading) that justifies this update",
        ),
    },
    required=["index"],
)
def update_task(
    context: TaskListContext,
    index: int,
    status: TaskStatus | None = None,
    description: str | None = None,
    progress: str | None = None,
    turn_id: str | None = None,
):
    if index < 0:
        return "error: index must be positive or zero"
    if index >= len(context.current_task_list):
        return f"error: index must be smaller than {len(context.current_task_list)} (current task list length)"
    item = context.current_task_list[index]
    if status is not None:
        item.status = status
    if description is not None:
        item.description = description
    if progress is not None:
        item.progress = progress if progress else None
    if turn_id and turn_id not in item.turn_ids:
        item.turn_ids.append(turn_id)
    item.update()
    context.updates.append(item.model_copy(deep=True))
    return f"Updated item at index {index}."


@tool(
    name="create_event",
    description="Record a salient event from the conversation",
    parameters={
        "type": FunctionParameter(
            type="string",
            description="Free-form event category, e.g. 'decision', 'correction', 'tool-use', 'preference'",
        ),
        "salience": FunctionParameter(
            type="string",
            description="Comma-separated aspect=tag pairs. Aspects: importance, unexpectedness, emotional, novelty, relevance. Tags: high, moderate, low, none. Example: 'importance=high, novelty=low'",
        ),
        "summary": FunctionParameter(
            type="string",
            description="One- or two-sentence summary of what happened",
        ),
        "turn_ids": FunctionParameter(
            type="string",
            description="Comma-separated ids of the turns (## Turn: <id> headings) this event was extracted from",
        ),
    },
    required=["type", "salience", "summary", "turn_ids"],
)
def create_event(
    context: EventListContext,
    type: str,
    salience: str,
    summary: str,
    turn_ids: str,
):
    parsed_salience = _parse_salience(salience)
    if parsed_salience is None:
        return (
            "error: invalid salience. Use comma-separated aspect=tag pairs with "
            "aspects in {importance, unexpectedness, emotional, novelty, relevance} "
            "and tags in {high, moderate, low, none}"
        )
    event = EpisodicEvent(
        type=type,
        salience=parsed_salience,
        summary=summary,
        turn_ids=_parse_turn_ids(turn_ids),
    )
    context.events.append(event)
    return f"Recorded event with id: {event.id}"


class ExtractionOptions(BaseModel):
    prompt: str
    """The extraction prompt; may contain ``{PROMPT:name}`` references,
    resolved via :func:`bond.util.resolve_prompts` in ``from_config``."""

    model: str
    model_options: dict[str, Any]
    iterations: int


class ExtractTasksOptions(ExtractionOptions):
    pass


class EmsOptions(BaseModel):
    instruct: dict[str, Any] = Field(default_factory=dict)
    """Instruct-capability config block, e.g. ``{"provider": "mistral",
    "include_turn_ids": True}``. The ``provider`` key names the provider whose
    instruct capability runs extraction; all remaining keys are passed down to
    ``provider.instruct(...)`` unchanged."""

    extract_tasks: ExtractTasksOptions
    extract_events: ExtractionOptions


class EmsSystemMessageMetadata(SystemMessageMetadata):
    """System-message payload produced by the EMS subsystem.

    Carries the raw task list; the system message builder serializes it
    generically (``model_dump`` → ``dict_to_xml``) — no pre-rendering here.
    """

    task_list: list[TaskListItem] = Field(default_factory=list)


class Ems(Subsystem):
    """Episodic memory subsystem (EMS): maintains the conversation's task list."""

    type: ClassVar[str] = "ems"

    def __init__(self, options: EmsOptions, instruct: InstructCapability):
        self._options = options
        self._instruct = instruct

    @classmethod
    def from_config(cls, config: dict[str, Any], runtime: "BondRuntime") -> "Ems":
        """Build from a persona config block, e.g. ``{"type": "ems", "instruct": {"provider": "mistral", ...}, "extract_tasks": {...}}``.

        The ``instruct`` block names the ``provider`` whose instruct capability
        runs the extraction tool loop (same lookup as persona ``generation``
        blocks); its remaining keys are passed down to ``provider.instruct(...)``
        unchanged. Options besides ``type`` are validated as :class:`EmsOptions`.
        """
        options = EmsOptions.model_validate({k: v for k, v in config.items() if k != "type"})
        options.extract_tasks.prompt = resolve_prompts(options.extract_tasks.prompt, runtime) or ""
        options.extract_events.prompt = resolve_prompts(options.extract_events.prompt, runtime) or ""
        instruct_config = options.instruct
        provider_name = instruct_config.get("provider")
        if provider_name is None:
            raise ValueError(
                "EMS subsystem config requires an 'instruct' block with a "
                "'provider' key naming the provider used for task extraction"
            )
        provider = runtime.get_provider(provider_name)
        provider_options = {k: v for k, v in instruct_config.items() if k != "provider"}
        instruct = provider.instruct(provider_options, runtime)
        if instruct is None:
            raise ValueError(
                f"Provider '{provider_name}' does not support instruct; "
                "required by the EMS subsystem"
            )
        return cls(options, instruct)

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
            task_list=ems.task_list,
        )

    def on_episode_archived(self, conversation: Conversation, episode: Episode) -> None:
        self.consolidate(conversation)

    def consolidate(self, conversation: Conversation) -> None:
        """Preconsolidate the fresh turns and feed the merged entries into the
        memory consolidation step."""
        entries = self.preconsolidate_turns(conversation)
        self.consolidate_entries(entries)

    def consolidate_entries(self, entries: Sequence[EmsEntry]):
        # Consolidate preprocessed episodes into the memory
        # TODO: merge entries into the long-term memory store (semantics TBD)
        pass

    def preconsolidate_turns(self, conversation: Conversation) -> list[EmsEntry]:
        """Extract task updates and events from the fresh turns and return them
        merged into one chronological entry list (sorted by turn position).
        """
        # Run different processing steps
        if (ems_meta := conversation.metadata.ems) is None:
            ems_meta = EMSMetadata()
            conversation.metadata.ems = ems_meta
        fresh_turns = _get_fresh_turns(conversation)
        known_turn_ids = [t.turn_id for t in fresh_turns]
        task_updates = self.extract_tasks(
            fresh_turns, ems_meta, self._options.extract_tasks.iterations
        )
        events = self.extract_events(
            fresh_turns,
            task_updates,
            ems_meta,
            self._options.extract_events.iterations,
        )
        # model-generated turn ids are not trusted verbatim — resolve them
        # against the turns actually processed so the sort key never sees garbage
        for update in task_updates:
            update.turn_ids = resolve_turn_ids(update.turn_ids, known_turn_ids)
        for event in events:
            event.turn_ids = resolve_turn_ids(event.turn_ids, known_turn_ids)

        # merge updates and events into one list, ordered by the earliest turn
        # each entry references; entries without a known turn sort last,
        # preserving extraction order among themselves (stable sort)
        turn_index = {t.turn_id: i for i, t in enumerate(fresh_turns)}
        entries: list[EmsEntry] = [*task_updates, *events]
        entries.sort(key=lambda e: _turn_order(e, turn_index))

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
    ) -> list[TaskListItem]:
        """Run the task-extraction tool loop over *turns*.

        Returns **all** updates in call order (including multiple updates of
        the same task), each carrying the ``turn_ids`` it was linked to.
        """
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
            model=self._options.extract_tasks.model,
            model_options=self._options.extract_tasks.model_options,
            tools=toolbox,
            tool_context=context,
            context=_render_task_list(task_list),
            max_iterations=iterations,
            max_retries=max_retries,
        )
        if isinstance(result, Failure):
            logger.warning(f"Task extraction failed: {result.failure()}")
        return updates

    def extract_events(
        self,
        turns: Sequence[Turn],
        task_updates: Sequence[TaskListItem],
        ems_meta: EMSMetadata,
        iterations: int = 10,
        max_retries: int = 3,
    ) -> list[EpisodicEvent]:
        """Run the event-extraction tool loop over *turns*.

        The rendered task updates are passed as the instruct call's context.
        Returns all events in call order; new events are also appended to
        ``ems_meta.events``.
        """
        context = EventListContext()

        event_toolset = PythonToolset(name="event_list", tools=[create_event])
        toolbox: Toolbox[EventListContext] = Toolbox([event_toolset])
        result = self._instruct.run(
            turns,
            self._options.extract_events.prompt,
            model=self._options.extract_events.model,
            model_options=self._options.extract_events.model_options,
            tools=toolbox,
            tool_context=context,
            context=_render_task_updates(task_updates),
            max_iterations=iterations,
            max_retries=max_retries,
        )
        if isinstance(result, Failure):
            logger.warning(f"Event extraction failed: {result.failure()}")
        ems_meta.events.extend(context.events)
        return context.events


#: Max hamming distance (over hex chars, dashes stripped) between a model-provided
#: turn id and the closest known turn id for the id to be accepted as a match.
TURN_ID_HAMMING_THRESHOLD = 8


def _hamming_hex(a: str, b: str) -> int:
    """Hamming distance over hex chars; length difference counts as mismatch."""
    ha, hb = a.replace("-", ""), b.replace("-", "")
    return sum(x != y for x, y in zip(ha, hb)) + abs(len(ha) - len(hb))


def resolve_turn_ids(model_ids: Iterable[str], known_ids: Iterable[str]) -> list[str]:
    """Map model-provided turn ids to known turn ids.

    Exact matches pass through. Otherwise the closest known id by hamming
    distance over hex chars is accepted if the distance is
    ≤ ``TURN_ID_HAMMING_THRESHOLD`` (a few typos, not a different uuid);
    unmatched ids are dropped with a warning.
    """
    known = list(known_ids)
    resolved: list[str] = []
    for raw in model_ids:
        rid = raw.strip()
        if not rid:
            continue
        if rid in known:
            resolved.append(rid)
            continue
        best, best_dist = None, None
        for k in known:
            d = _hamming_hex(rid, k)
            if best_dist is None or d < best_dist:
                best, best_dist = k, d
        if best is not None and best_dist <= TURN_ID_HAMMING_THRESHOLD:
            resolved.append(best)
        else:
            logger.warning(
                f"Dropping unresolvable turn id {rid!r} "
                f"(closest known id distance {best_dist})"
            )
    return resolved


def _render_task_list(task_list: Sequence[TaskListItem]) -> str | None:
    if not task_list:
        return None
    return dict_to_xml(
        {"task_list": [t.model_dump(mode="json") for t in task_list]}
    )


def _render_task_updates(updates: Sequence[TaskListItem]) -> str | None:
    if not updates:
        return None
    return dict_to_xml(
        {"task_updates": [u.model_dump(mode="json") for u in updates]}
    )


def _turn_order(entry: EmsEntry, turn_index: dict[str, int]) -> int:
    """Sort key: index of the earliest referenced turn; unknown/absent → last."""
    positions = [turn_index[t] for t in entry.turn_ids if t in turn_index]
    return min(positions) if positions else len(turn_index)


def _get_fresh_turns(conversation: Conversation) -> list[Turn]:
    ems_meta = conversation.metadata.ems
    assert ems_meta is not None
    if ems_meta.consolidation_pointer is None:
        ems_meta.consolidation_pointer = (len(conversation.episodes) - 1, 0)
    cons_ep, cons_tn = ems_meta.consolidation_pointer
    if cons_ep != len(conversation.episodes) - 1:
        cons_tn = 0
    return conversation.last_episode.turns[cons_tn:]
