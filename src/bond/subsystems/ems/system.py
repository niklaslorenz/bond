from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, OrderedDict, Sequence

from pydantic import BaseModel, Field

from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import (
    Message,
    SystemMessage,
    TextChunk,
    Turn,
    UserMessage,
)
from bond.endpoints.chat_completions import ChatCompletionsEndpoint
from bond.providers.general.util import ToolCallLoop
from bond.providers.general.util.markdown_renderer import MarkdownRenderer
from bond.subsystems.base import Subsystem
from bond.subsystems.ems.task_list_item import TaskListItem, TaskStatus
from bond.subsystems.ems.types import EMSMetadata
from bond.tools.tool import FunctionParameter, tool
from bond.tools.toolbox import PythonToolset, Toolbox

if TYPE_CHECKING:
    from bond.runtime import BondRuntime


@dataclass
class TaskListContext:
    current_task_list: list[TaskListItem]
    updates: list[TaskListItem]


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
    },
    required=["description"],
)
def create_task(
    context: TaskListContext,
    description: str,
    status: TaskStatus = "open",
    progress: str | None = None,
):
    item = TaskListItem(
        description=description,
        status=status,
        progress=progress,
    )
    context.current_task_list.append(item)
    context.updates.append(item)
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
    },
    required=["index"],
)
def update_task(
    context: TaskListContext,
    index: int,
    status: TaskStatus | None = None,
    description: str | None = None,
    progress: str | None = None,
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
    item.update()
    context.updates.append(item.model_copy(deep=True))
    return f"Updated item at index {index}."


class EpisodicEvent(BaseModel):
    pass


class ExtractTasksOptions(BaseModel):
    prompt: str
    model: str
    model_options: dict[str, Any]
    iterations: int


class EmsOptions(BaseModel):
    extract_tasks: ExtractTasksOptions


class EmsSystemMessageMetadata(SystemMessageMetadata):
    """System-message payload produced by the EMS subsystem.

    Carries the raw task list; the system message builder serializes it
    generically (``model_dump`` → ``dict_to_xml``) — no pre-rendering here.
    """

    task_list: list[TaskListItem] = Field(default_factory=list)


class Ems(Subsystem):
    """Episodic memory subsystem (EMS): maintains the conversation's task list."""

    type: ClassVar[str] = "ems"

    def __init__(self, options: EmsOptions, chat_completions: ChatCompletionsEndpoint):
        self._options = options
        self._chat_completions = chat_completions

    @classmethod
    def from_config(cls, config: dict[str, Any], runtime: "BondRuntime") -> "Ems":
        """Build from a persona config block, e.g. ``{"type": "ems", "provider": "mistral", "extract_tasks": {...}}``.

        ``provider`` names the provider whose chat-completions endpoint runs
        the task-extraction loop (same lookup as persona ``generation``
        blocks). Options besides ``type``/``provider`` are validated as
        :class:`EmsOptions`.
        """
        options = EmsOptions.model_validate(
            {k: v for k, v in config.items() if k not in ("type", "provider")}
        )
        provider_name = config.get("provider")
        if provider_name is None:
            raise ValueError(
                "EMS subsystem config requires a 'provider' key naming the "
                "provider used for task extraction"
            )
        provider = runtime.get_provider(provider_name)
        chat_completions = provider.chat_completions()
        if chat_completions is None:
            raise ValueError(
                f"Provider '{provider_name}' does not support chat completions; "
                "required by the EMS subsystem"
            )
        return cls(options, chat_completions)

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

    def consolidate_entries(self, entries: Sequence[EpisodicEvent]):
        # Consolidate preprocessed episodes into the memory
        pass

    def preconsolidate_turns(self, conversation: Conversation):
        # Run different processing steps
        if (ems_meta := conversation.metadata.ems) is None:
            ems_meta = EMSMetadata()
            conversation.metadata.ems = ems_meta
        fresh_turns = _get_fresh_turns(conversation)
        task_updates = self.extract_tasks(
            fresh_turns, ems_meta, self._options.extract_tasks.iterations
        )
        # TODO: link a task update to a particular turn
        # Needs the renderer to include turn ids
        # Return all updates, not only the most recent version of updated tasks
        #
        # Do the same for events
        #
        # By sorting everything by turns, the tempral order of events can be reconstructed independent
        # of the order they were extracted by the llm

        ems_meta.consolidation_pointer = (
            len(conversation.episodes) - 1,
            len(conversation.last_episode.turns),
        )
        pass

    def extract_tasks(
        self,
        turns: Sequence[Turn],
        ems_meta: EMSMetadata,
        iterations: int = 10,
        max_retries: int = 3,
    ) -> list[TaskListItem]:
        task_list = ems_meta.task_list
        updates: list[TaskListItem] = []
        context = TaskListContext(task_list, updates)

        task_list_toolset = PythonToolset(
            name="task_list", tools=[create_task, update_task]
        )
        toolbox: Toolbox[TaskListContext] = Toolbox([task_list_toolset])
        loop = ToolCallLoop(
            toolbox,
            self._chat_completions,
        )
        renderer = MarkdownRenderer(condensed=True)
        rendered_content = "\n".join([renderer.render_turn(turn) for turn in turns])
        messages: list[Message] = [
            UserMessage(content=[TextChunk(text=rendered_content)])
        ]
        loop.run(
            self._options.extract_tasks.model,
            self._options.extract_tasks.model_options,
            messages,
            SystemMessage(content=[TextChunk(text=self._options.extract_tasks.prompt)]),
            context,
            iterations,
            max_retries,
        )
        filtered_updates: OrderedDict[str, TaskListItem] = OrderedDict()
        for update in updates:
            filtered_updates[update.id] = update
            filtered_updates.move_to_end(update.id)
        return list(filtered_updates.values())


def _get_fresh_turns(conversation: Conversation) -> list[Turn]:
    ems_meta = conversation.metadata.ems
    assert ems_meta is not None
    if ems_meta.consolidation_pointer is None:
        ems_meta.consolidation_pointer = (len(conversation.episodes) - 1, 0)
    cons_ep, cons_tn = ems_meta.consolidation_pointer
    if cons_ep != len(conversation.episodes) - 1:
        cons_tn = 0
    return conversation.last_episode.turns[cons_tn:]
