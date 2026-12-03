from pydantic import BaseModel, Field

from bond.subsystems.ems.task_list_item import TaskListItem


class EMSMetadata(BaseModel):
    consolidation_pointer: tuple[int, int] | None = None
    """Points towards the first not consolidated message"""
    task_list: list[TaskListItem] = Field(default_factory=list)
