"""Base class for subsystems that contribute data to the agent's system message.

A subsystem (e.g. EMS with its task list) implements
:meth:`Subsystem.get_system_message_metadata` to produce a
:class:`bond.capabilities.types.SystemMessageMetadata` for a conversation.
The agent loop collects these from all its subsystems on every generation and
passes them to ``SystemMessageBuilder.render_system_message``.

Subsystems can also do actual work when events are emitted on the event bus:
the agent loop hands its
:class:`bond.events.EventBus` to every subsystem via :meth:`Subsystem.register`
(called whenever the persona — and thus the subsystem instances — is rebuilt;
the bus is cleared on persona change, so stale subscriptions die with the old
persona). :meth:`Subsystem.register` stores the bus and then calls
:meth:`Subsystem.on_register`, which subclasses override to subscribe to event
classes (:meth:`bond.events.EventBus.subscribe`) and from which they can also
emit (:meth:`bond.events.EventBus.emit`) via :attr:`Subsystem.event_bus`.

This module has no runtime bond imports (``Conversation``/``EventBus`` are
TYPE_CHECKING only) so it can be imported from anywhere without import
cycles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from bond.capabilities.types import SystemMessageMetadata

if TYPE_CHECKING:
    from bond.conversation.conversation import Conversation
    from bond.events import EventBus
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

    def register(self, event_bus: "EventBus") -> None:
        """Called by the agent loop with its event bus whenever this
        subsystem's persona is (re)built. Stores the bus (see
        :attr:`event_bus`) and then calls :meth:`on_register`."""
        self._event_bus = event_bus
        self.on_register(event_bus)

    def on_register(self, event_bus: "EventBus") -> None:
        """Override to register event handlers on ``event_bus`` via
        :meth:`bond.events.EventBus.subscribe`. No need to call ``super()`` —
        :meth:`register` already stored the bus, so :attr:`event_bus` works
        here. Default: no-op."""
        ...

    @property
    def event_bus(self) -> "EventBus | None":
        """The agent loop's event bus, set via :meth:`register`
        (``None`` before the loop assigned one)."""
        return getattr(self, "_event_bus", None)
