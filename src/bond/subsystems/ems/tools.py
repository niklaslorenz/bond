from bond.subsystems.ems.types import (
    EpisodicEvent,
    EventListContext,
    SalienceAspect,
    TaskListContext,
    TaskListItem,
    TaskStatus,
)
from bond.subsystems.ems.util import parse_salience, parse_turn_ids
from bond.tools.tool import FunctionParameter, tool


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
        "salience_meta": FunctionParameter(
            type="object",
            description="Optional free-form metadata keyed by salience aspect. Use it to explain specific ratings, e.g. {'importance': 'Why this event matters'}. Include only the aspects you want to describe.",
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
    salience_meta: dict[SalienceAspect, str] | None = None,
):
    parsed_salience = parse_salience(salience)
    if parsed_salience is None:
        return (
            "error: invalid salience. Use comma-separated aspect=tag pairs with "
            "aspects in {importance, unexpectedness, emotional, novelty, relevance} "
            "and tags in {high, moderate, low, none}"
        )
    event = EpisodicEvent(
        type=type,
        salience=parsed_salience,
        salience_meta=salience_meta or {},
        summary=summary,
        turn_ids=parse_turn_ids(turn_ids),
    )
    context.events.append(event)
    return f"Recorded event with id: {event.id}"
