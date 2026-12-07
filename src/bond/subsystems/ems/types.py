import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from bond.subsystems.ems.task_list_item import TaskListItem
from bond.util import UtcDateTime

SalienceTag = Literal["high", "moderate", "low", "none"]
"""Descriptive salience level for one aspect of an event."""

SalienceAspect = Literal[
    "importance",  # how much this matters for goals / future decisions
    "unexpectedness",  # how surprising / out-of-pattern this was
    "emotional",  # emotional charge involved
    "novelty",  # how new / not-seen-before this is
    "relevance",  # relevance to the current task / context
]
"""Allowed salience aspects. Fixed set so two events can be compared
procedurally (no LLM needed to interpret free-form categories); the dict on
an event only stores the aspects that apply, not all of them."""


class EpisodicEvent(BaseModel):
    """A salient thing that happened during a conversation.

    Extracted from turns by the EMS subsystem's ``extract_events`` loop.
    ``turn_ids`` links the event to the turns it was extracted from, so the
    temporal order of entries can be reconstructed by sorting on turn
    position. ``salience`` is a vector of aspect → tag pairs (e.g.
    ``{"importance": "high", "unexpectedness": "low"}``) recording *why* the
    event caught attention; ``type`` is a free-form model-chosen category
    (decision, correction, tool-use, ...).
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    type: str
    salience: dict[SalienceAspect, SalienceTag]
    summary: str
    turn_ids: list[str] = Field(default_factory=list)
    created_at: UtcDateTime = Field(default_factory=datetime.datetime.now)


class EMSMetadata(BaseModel):
    consolidation_pointer: tuple[int, int] | None = None
    """Points towards the first not consolidated message"""
    task_list: list[TaskListItem] = Field(default_factory=list)
    events: list[EpisodicEvent] = Field(default_factory=list)
    """Events extracted from not-yet-consolidated turns (pre-consolidation)."""
