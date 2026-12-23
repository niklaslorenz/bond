"""Base class for subsystems that contribute data to the agent's system message.

A subsystem (e.g. EMS with its task list) implements
:meth:`Subsystem.get_system_message_metadata` to produce a
:class:`bond.capabilities.types.SystemMessageMetadata` for a conversation.
The agent loop collects these from all its subsystems on every generation and
passes them to ``SystemMessageBuilder.render_system_message``.

Subsystems can also do actual work via the lifecycle hooks
:meth:`Subsystem.on_turn_completed` and :meth:`Subsystem.on_episode_archived`,
which the agent loop calls (via executor, in persona config order, with
per-subsystem error isolation) after each turn / whenever an episode was
archived (e.g. by summarization).

For subsystem-to-subsystem interaction, subsystems receive the agent loop's
:class:`bond.events.EventBus` via :meth:`Subsystem.set_event_bus` (called by
the loop whenever the persona — and thus the subsystem instances — is
rebuilt; the bus is cleared on persona change, so stale subscriptions die with
the old persona). Subsystems subscribe to event classes
(:meth:`bond.events.EventBus.subscribe`) and emit them
(:meth:`bond.events.EventBus.emit`).

This module has no runtime bond imports (``Conversation``/``Turn``/``Episode``/
``EventBus`` are TYPE_CHECKING only) so it can be imported from anywhere
without import cycles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from bond.capabilities.types import SystemMessageMetadata

if TYPE_CHECKING:
    from bond.conversation.conversation import Conversation
    from bond.conversation.types import Episode, Turn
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

    def on_turn_completed(self, conversation: Conversation, turn: Turn) -> None:
        """Lifecycle hook called after a turn was added to the conversation.

        Runs in an executor, in persona config order, after every completed
        agent turn; exceptions are caught and logged per subsystem so one
        failing subsystem does not break the turn. Default: no-op.
        """
        ...

    def on_episode_archived(
        self, conversation: Conversation, episode: Episode
    ) -> None:
        """Lifecycle hook called when an episode was archived (e.g. its turns
        were summarized and moved out of the active episode into
        ``episode.summary``).

        The agent loop detects archiving by diffing the episode list before
        and after the turn. Default: no-op.
        """
        ...

    def set_event_bus(self, event_bus: "EventBus") -> None:
        """Called by the agent loop with its event bus whenever this
        subsystem's persona is (re)built — the place to subscribe to events
        via :meth:`bond.events.EventBus.subscribe`. Default: store the bus so
        hooks can emit/subscribe through :attr:`event_bus`."""
        self._event_bus = event_bus

    @property
    def event_bus(self) -> "EventBus | None":
        """The agent loop's event bus, set via :meth:`set_event_bus`
        (``None`` before the loop assigned one)."""
        return getattr(self, "_event_bus", None)
