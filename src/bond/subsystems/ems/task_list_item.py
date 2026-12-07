import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from bond.util import UtcDateTime

TaskStatus = Literal["open", "started", "finished", "aborted"]

_MARKDOWN_STATUS_SYMBOLS: dict[TaskStatus, str] = {
    "open": " ",
    "started": "-",
    "finished": "x",
    "aborted": " ",
}

_UNICODE_STATUS_SYMBOLS: dict[TaskStatus, str] = {
    "open": "⬜",
    "started": "⏳",
    "finished": "✅",
    "aborted": "❌",
}


class TaskListItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str
    status: TaskStatus
    progress: str | None = None
    turn_ids: list[str] = Field(default_factory=list)
    """Ids of the turns this item was created/updated from (EMS extraction)."""
    last_update: UtcDateTime = datetime.datetime.now()

    def update(self):
        self.last_update = datetime.datetime.now()

    def render_markdown(self, detailed: bool = False, index: int | None = None) -> str:
        sym = _MARKDOWN_STATUS_SYMBOLS[self.status]
        desc = (
            self.description if self.status != "aborted" else f"~~{self.description}~~"
        )
        msg = f"- [{sym}] "
        if index is not None:
            msg += f"{index}: "
        msg += desc
        if detailed:
            msg += f" ({self.progress})"
        return msg

    def render_unicode(self, detailed: bool = False, index: int | None = None) -> str:
        sym = _UNICODE_STATUS_SYMBOLS[self.status]
        msg = f"{sym} "
        if index is not None:
            msg += f"{index}: "
        msg += self.description
        if detailed:
            msg += f" ({self.progress})"
        return msg
