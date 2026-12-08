from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import Field

from bond.capabilities.types import SystemMessageMetadata
from bond.subsystems.ems.conversation_metadata import (
    EMSMetadata,
    EpisodicEvent,
    SalienceAspect,
    SalienceTag,
    TaskListItem,
    TaskStatus,
)

__all__ = [
    "EMSMetadata",
    "EmsEntry",
    "EmsSystemMessageMetadata",
    "EpisodicEvent",
    "EventListContext",
    "SalienceAspect",
    "SalienceTag",
    "TaskListContext",
    "TaskListItem",
    "TaskStatus",
]


@dataclass
class TaskListContext:
    current_task_list: list[TaskListItem]
    updates: list[TaskListItem]


@dataclass
class EventListContext:
    events: list[EpisodicEvent] = field(default_factory=list)


EmsEntry = TaskListItem | EpisodicEvent


class EmsSystemMessageMetadata(SystemMessageMetadata):
    content: list[TaskListItem] = Field(default_factory=list)

    @classmethod
    def create(cls, task_list: list[TaskListItem]) -> "EmsSystemMessageMetadata":
        return cls(
            title="task-list",
            source="self-maintained",
            trust_level="imperfect",
            content=task_list,
        )


class HistoryTurnsMetadata(SystemMessageMetadata):
    description: str = (
        "Ids of turns that were already processed by the EMS and consolidated "
        "into the task list / event log. They appear at the start of the "
        "conversation for context only: do NOT extract new tasks or events "
        "from them and do NOT reference them via turn_id(s)."
    )
    history_turn_ids: list[str] = Field(default_factory=list)
