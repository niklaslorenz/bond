"""Base class for subsystems that contribute data to the agent's system message.

A subsystem (e.g. EMS with its task list) implements
:meth:`Subsystem.get_system_message_metadata` to produce a
:class:`bond.capabilities.types.SystemMessageMetadata` for a conversation.
The agent loop collects these from all its subsystems on every generation and
passes them to ``SystemMessageBuilder.render_system_message``.

This module has no runtime bond imports (``Conversation`` is TYPE_CHECKING
only) so it can be imported from anywhere without import cycles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from bond.capabilities.types import SystemMessageMetadata

if TYPE_CHECKING:
    from bond.conversation.conversation import Conversation
    from bond.runtime import BondRuntime


class Subsystem(ABC):
    """A subsystem that can inject metadata into the system message.

    Subclasses declare a ``type`` discriminator (registered in
    ``BondRuntime._subsystem_type_registry``) and a ``from_config``
    constructor, so personas can list subsystems as config blocks, e.g.
    ``"subsystems": [{"type": "ems", ...}]``.
    """

    type: ClassVar[str]
    """Discriminator used in persona config blocks to select this class."""

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any], runtime: "BondRuntime") -> "Subsystem":
        """Build the subsystem from its persona config block (including the
        ``"type"`` key) and the runtime. Raise ``ValueError`` on invalid
        config."""
        ...

    @abstractmethod
    def get_system_message_metadata(
        self, conversation: Conversation
    ) -> SystemMessageMetadata | None:
        """Return the metadata to inject into the system message for this
        conversation, or ``None`` when the subsystem has nothing to contribute
        (e.g. an empty task list) — ``None`` entries are filtered out by the
        agent loop."""
        ...
