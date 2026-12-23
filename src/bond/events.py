"""Typed event bus for subsystem-to-subsystem interaction.

An :class:`EventBus` is a typed pub/sub: handlers subscribe to an event
*class* and are called when an instance of exactly that class is emitted.
Event classes need no registration — the bus keys subscriptions by the
class's ``type`` string, which defaults to the class's ``__qualname__``
(see :meth:`Event.__init_subclass__`); subclasses may set an explicit
``type: ClassVar[str]``.

The bus reuses :class:`bond.registry.BaseRegistry` as its handler store:
``_entries`` maps event type name -> handler list, so ``get`` / ``get_all`` /
``get_names`` / ``unregister`` (drop all handlers of one type) / ``clear``
(drop all subscriptions) are inherited unchanged. ``clear()`` is what the
agent loop calls when the persona changes, so stale subsystems never receive
events of a different persona.

Handlers are synchronous (matching :class:`bond.observable.Observable` and
the subsystem lifecycle hooks); emitters that must not block the event loop
run ``emit`` in an executor. Subscribing the same handler to the same event
type twice is a no-op. A failing handler is logged and does not affect the
others.

This module is a leaf: ``Conversation`` / ``Turn`` / ``Episode`` are
TYPE_CHECKING-only, so it can be imported from anywhere without import
cycles.
"""

from __future__ import annotations

import threading
from abc import ABC
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Type, cast

from . import logger
from .registry import BaseRegistry

if TYPE_CHECKING:
    from bond.conversation.conversation import Conversation
    from bond.conversation.types import Episode, Turn


class Event(ABC):
    """Base class for bus events. The ``type`` string is the subscription
    key; it defaults to the class's ``__qualname__`` unless the subclass
    declares an explicit ``type: ClassVar[str]``."""

    type: ClassVar[str]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "type" not in cls.__dict__:
            cls.type = cls.__qualname__


class EventBus(BaseRegistry[list[Callable[[Event], None]]]):
    """Typed pub/sub over :class:`Event` subclasses, backed by
    :class:`bond.registry.BaseRegistry`."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()

    def subscribe[E: Event](
        self, event_type: Type[E], handler: Callable[[E], None]
    ) -> None:
        """Subscribe ``handler`` to events of exactly ``event_type``.

        Idempotent: if the handler is already subscribed to this event type,
        this is a no-op.
        """
        key = event_type.type
        with self._lock:
            handlers = self._entries.setdefault(key, [])
            if handler not in handlers:
                # stored as Callable[[Event], None]: the bus dispatches by exact
                # type key, so a handler for E only ever sees E instances
                handlers.append(cast("Callable[[Event], None]", handler))
                logger.debug(f"Subscribed {handler} to event '{key}'")

    def unsubscribe[E: Event](
        self, event_type: Type[E], handler: Callable[[E], None]
    ) -> bool:
        """Remove one occurrence of ``handler`` from ``event_type``.

        Returns:
            True if the handler was subscribed and removed, False otherwise.
        """
        key = event_type.type
        with self._lock:
            handlers = self._entries.get(key)
            if handlers is None:
                return False
            try:
                handlers.remove(cast("Callable[[Event], None]", handler))
            except ValueError:
                return False
            logger.debug(f"Unsubscribed {handler} from event '{key}'")
            return True

    def get_subscribers[E: Event](
        self, event_type: Type[E]
    ) -> list[Callable[[E], None]]:
        """Return a copy of the handler list for ``event_type`` (empty when
        nobody subscribed)."""
        with self._lock:
            return list(self._entries.get(event_type.type, []))

    def emit(self, event: Event) -> None:
        """Dispatch ``event`` to all handlers subscribed to its exact type.

        No subscribers is a no-op. Handlers run on a copy of the handler
        list (safe against subscribe/unsubscribe during dispatch); a failing
        handler is logged and the remaining handlers still run.
        """
        with self._lock:
            handlers = list(self._entries.get(type(event).type, []))
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error(
                    f"Event handler {handler} failed for event "
                    f"'{type(event).type}': ({type(e)}): {e}"
                )


@dataclass
class TurnCompletedEvent(Event):
    """Emitted by the agent turn after a turn was added to the conversation
    and all ``on_turn_completed`` hooks ran."""

    type: ClassVar[str] = "turn_completed"
    conversation: Conversation
    turn: Turn


@dataclass
class EpisodeArchivedEvent(Event):
    """Emitted by the agent turn for each episode that became archived (e.g.
    summarized) during the turn."""

    type: ClassVar[str] = "episode_archived"
    conversation: Conversation
    episode: Episode
