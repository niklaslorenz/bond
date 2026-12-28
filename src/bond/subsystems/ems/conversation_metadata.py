"""Leaf module for the EMS state attached to a conversation.

``bond.conversation.types`` imports :class:`EMSMetadata` from here, and
``bond.capabilities.types`` imports the conversation package — so this module
must never import ``bond.capabilities`` (or anything else that loops back into
the conversation package): only ``bond.util`` and third-party libraries.

This file must stay importable through the ``bond.subsystems.ems`` package
init, which is why ``subsystems/ems/__init__.py`` is empty.

The subsystem-side metadata subclass (``EmsSystemMessageMetadata``) lives in
``bond.subsystems.ems.types``, which re-exports the classes defined here.
"""

from __future__ import annotations

import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from bond.util import UtcDateTime

_UNICODE_STATUS_SYMBOLS: dict[TaskStatus, str] = {
    "open": "⬜",
    "started": "⏳",
    "finished": "✅",
    "aborted": "❌",
}

_MARKDOWN_STATUS_SYMBOLS: dict[TaskStatus, str] = {
    "open": " ",
    "started": "-",
    "finished": "x",
    "aborted": " ",
}


TaskStatus = Literal["open", "started", "finished", "aborted"]

SalienceTag = Literal["high", "moderate", "low", "none"]

SalienceAspect = Literal[
    "importance",
    "unexpectedness",
    "emotional",
    "novelty",
    "relevance",
]

SALIENCE_DESCRIPTIONS: dict[SalienceAspect, str] = {
    "importance": "expected long-term value: how likely this is to matter for future goals and decisions, beyond the current task. Judged at extraction time.",
    "unexpectedness": "how surprising / out-of-pattern this was compared to what the agent expected in this run",
    "emotional": "emotional charge involved",
    "novelty": "how new / not-seen-before this is",
    "relevance": "retrospective usefulness: how much this event contributed to the outcome of its task. Filled in after the task ended; absent until then.",
}


class EpisodicEvent(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    type: str
    salience: dict[SalienceAspect, SalienceTag]
    salience_meta: dict[SalienceAspect, str]
    summary: str
    turn_ids: list[str] = Field(default_factory=list)
    created_at: UtcDateTime = Field(default_factory=datetime.datetime.now)


class TaskListItem(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str
    status: TaskStatus
    progress: str | None = None
    turn_ids: list[str] = Field(default_factory=list)
    """Ids of the turns this item was created/updated from (EMS extraction)."""
    last_update: UtcDateTime = Field(default_factory=datetime.datetime.now)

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


class EMSMetadata(BaseModel):
    consolidation_pointer: tuple[int, int] | None = None
    """Points towards the first not consolidated message"""
    task_list: list[TaskListItem] = Field(default_factory=list)
    events: list[EpisodicEvent] = Field(default_factory=list)
    """Events extracted from not-yet-consolidated turns (pre-consolidation)."""
