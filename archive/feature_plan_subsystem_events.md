# Feature plan: subsystem event system (event bus)

## Overview

A brand-new, typed event system so subsystems can interact with each other
without holding direct references. The **event bus lives on
`AsyncAgentLoop`** — the instance that owns the conversation and persona —
and is **cleared whenever the persona changes**, so stale subsystems of a
previous persona never receive events for the new one. No event-class
registration is needed: any `Event` subclass can be emitted/subscribed
directly; the bus keys subscriptions by the event class's `type` string
(defaulting to the class's qualified name).

- **Subscribe / emit** — an `EventBus` that reuses `BaseRegistry` for handler
  storage: `dict[event_type_name, list[handler]]`, so `get` / `get_all` /
  `get_names` / `unregister` / `clear` come for free.
- **Lifecycle events** — `TurnCompletedEvent` / `EpisodeArchivedEvent` are
  emitted by `AsyncAgentTurn` (which receives the loop's bus) next to the
  existing subsystem hooks, so subsystems can react through the bus.
- Subsystems get the bus via a new `Subsystem.set_event_bus(bus)` hook, called
  by `AsyncAgentLoop._reconcile_state()` right after the persona (and thus its
  subsystems) was rebuilt; they then call `bus.subscribe(MyEvent, ...)` /
  `bus.emit(...)` themselves.

## What exists today (grounding)

- `src/bond/registry.py`: `BaseRegistry[T]` (`get`, `get_all`, `get_names`,
  `unregister`, `clear`); `NamedEntryRegistry[T].register(name, entry)` raises
  `ValueError` on duplicate names; `MappedEntryRegistry[T](key_fn).register(entry)`
  derives the key from the entry, also `ValueError` on duplicate key.
- `src/bond/runtime/bond_runtime.py`: singleton `BondRuntime` holds the type
  registries (`_subsystem_type_registry = NamedEntryRegistry[Type[Subsystem]]()`,
  `_toolset_registry = MappedEntryRegistry[Toolset](lambda t: t.name)`, ...),
  exposes them via properties, registers builtins via `_register_builtin_*()`
  called from both `initialize_static` and `initialize_dynamic`.
- `src/bond/behaviours/async_loop.py`: `AsyncAgentLoop` owns the conversation
  and persona; `_reconcile_state()` (called in `__init__`, at the top of every
  `_run()` iteration, and by `set_persona`/`set_conversation` while paused)
  rebuilds persona/toolbox/`AsyncAgentTurn` only when the persona id changed,
  releasing the old persona there — that is the natural cleanup point for the
  event bus.
- `src/bond/subsystems/base.py`: `Subsystem` ABC with `type: ClassVar[str]`
  discriminator + `from_config(config, runtime)`. Leaf module: `Conversation` /
  `Turn` / `Episode` are `TYPE_CHECKING`-only so it can be imported anywhere
  without cycles; `bond/subsystems/__init__.py` must stay empty.
- `src/bond/behaviours/async_turn.py`: `_fire_turn_completed_hooks` runs
  `on_turn_completed` per subsystem in persona config order via
  `run_in_executor` + `asyncio.wait_for(SUBSYSTEM_HOOK_TIMEOUT_SECONDS)`,
  per-subsystem try/except isolation; `_fire_episode_archived_hooks` likewise
  for newly archived episodes (id-snapshot diff).
- `src/bond/observable.py`: existing single-value `Observable[T]` pub/sub
  (sync handlers, no type registry) used for loop/turn status — the new bus is
  the typed, multi-event generalization of this, not a replacement.
- `src/bond/behaviours/async_turn_event.py`: `AsyncTurnEvent` hierarchy is
  turn→UI-handler dispatch over an async queue — different concern; no collision.
- `src/bond/plugins/bond_plugin.py`: plugins get the runtime via DI and
  register types through its registries (e.g. `register_persona_type`).
- Tests: `test/bond/test_registry.py`; runtime fixtures in
  `test/bond/test_runtime.py` and `test/bond/test_persona_subsystems.py` save &
  restore registry attributes and `clear()` them before re-initializing.

## Decisions (user-confirmed)

1. **Sync handlers** — matching `Observable` and the lifecycle hooks; the
   turn emits via `run_in_executor`, so handlers never block the event loop.
2. **No event-class registry** — event classes are *not* registered anywhere;
   `EventBus` keys subscriptions by the event class's `type` string, so
   `subscribe`/`emit` work for any `Event` subclass out of the box. This rules
   out fail-fast `ValueError` on unknown types; `emit` on a type with no
   subscribers is simply a no-op.
3. **Exact-type dispatch only** in v1 (no `__mro__` walking).
4. **Bus scope: per `AsyncAgentLoop` instance, not the runtime singleton.**
   The loop manages conversation + persona, so it owns the bus and clears it on
   persona change — stale subsystems of a previous persona must not receive
   events for a different persona.
5. **Builtin lifecycle events in scope**: `TurnCompletedEvent` /
   `EpisodeArchivedEvent` emitted by the turn next to the existing hooks
   (hooks stay; migrating them onto the bus is a follow-up).
6. **Duplicate subscription is a no-op**: if the handler is already
   subscribed to that event type, `subscribe` does nothing (idempotent).
   `unsubscribe` removes one occurrence and returns `True`/`False`.

## Design decisions

### 1. `src/bond/events.py` (new leaf module)

No runtime bond imports (`from . import logger` only; `Conversation` /
`Turn` / `Episode` are `TYPE_CHECKING`-only) — same import-cycle rule as
`subsystems/base.py`, so `behaviours` / `subsystems` can import it anywhere.

```python
class Event(ABC):
    type: ClassVar[str]
    """Subscription key. Subclasses may override; otherwise defaults to
    ``__qualname__`` via ``__init_subclass__`` (module-qualified enough to be
    unique in practice)."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "type" not in cls.__dict__:          # don't override an explicit one
            cls.type = cls.__qualname__


class EventBus(BaseRegistry[list[Callable[[Event], None]]]):
    def subscribe[E: Event](self, event_type: Type[E], handler: Callable[[E], None]) -> None:
        # key = event_type.type; if handler already in the list → no-op;
        # else append. No registration check needed (decision 2).

    def unsubscribe[E: Event](self, event_type: Type[E], handler: Callable[[E], None]) -> bool: ...

    def get_subscribers[E: Event](self, event_type: Type[E]) -> list[Callable[[E], None]]: ...

    def emit(self, event: Event) -> None:
        # key = type(event).type; no subscribers → no-op; dispatch to a *copy*
        # of the handler list (safe against subscribe/unsubscribe during
        # dispatch); per-handler try/except → logger.error, rest still run.
```

- Reuses `BaseRegistry` literally as the handler store: `_entries` maps event
  type name → handler list; `get` / `get_all` / `get_names` / `unregister`
  (clears all handlers of one type) / `clear` (drops all subscriptions) are
  inherited unchanged — `clear()` is exactly what the loop calls on persona
  change.
- `subscribe[E]` is generic so handler signatures stay type-safe at the call
  site; internally handlers are stored as `Callable[[Event], None]` (cast).

### 2. Lifecycle events — `src/bond/events.py`

`events.py` stays leaf (`Conversation` / `Turn` / `Episode` under
`TYPE_CHECKING`), so the dataclasses are importable from anywhere:

```python
@dataclass
class TurnCompletedEvent(Event):
    type: ClassVar[str] = "turn_completed"
    conversation: "Conversation"
    turn: "Turn"

@dataclass
class EpisodeArchivedEvent(Event):
    type: ClassVar[str] = "episode_archived"
    conversation: "Conversation"
    episode: "Episode"
```

Emitted from `AsyncAgentTurn._fire_turn_completed_hooks` /
`_fire_episode_archived_hooks` via the executor, next to the per-subsystem
hooks (same threading model, same `SUBSYSTEM_HOOK_TIMEOUT_SECONDS` budget).

### 3. Loop wiring — `src/bond/behaviours/async_loop.py`

```python
# __init__, before _reconcile_state():
self._event_bus = EventBus()

@property
def event_bus(self) -> EventBus:
    return self._event_bus

# _reconcile_state(), inside `if persona_id != self._persona_id:`
# (i.e. right where the old persona/toolbox are released):
self._event_bus.clear()                      # drop stale subscriptions
...
for subsystem in persona.subsystems:
    subsystem.set_event_bus(self._event_bus) # hand the bus to the new subsystems
...
turn = AsyncAgentTurn(..., event_bus=self._event_bus)
```

- `clear()` on persona change is the cleanup that prevents stale subsystems
  of the old persona from receiving events. `set_conversation` also goes
  through `_reconcile_state`; if only the conversation changed (same persona
  id) the bus is *not* cleared — subsystems stay subscribed across
  conversations of the same persona (decided: cleanup is tied to persona
  change, since that is what swaps the subsystem instances).
- The bus is created once in `__init__` and reused; `event_bus` property for
  read access (tests, frontends).

### 4. Subsystem hook — `src/bond/subsystems/base.py`

```python
class Subsystem(ABC):
    ...
    def set_event_bus(self, event_bus: "EventBus") -> None:
        """Called by the agent loop when the subsystem's persona is (re)built.
        Default: store the bus so hooks/emissions can subscribe/emit."""
        self._event_bus = event_bus

    @property
    def event_bus(self) -> "EventBus | None":
        return getattr(self, "_event_bus", None)
```

- `EventBus` imported under `TYPE_CHECKING` (keeps the leaf-module rule: no
  runtime bond imports in `subsystems/base.py`). Subclasses subscribe in
  `__init__`/`from_config` via the bus they get here, or lazily in their hooks
  via `self.event_bus`.

### 5. Turn wiring — `src/bond/behaviours/async_turn.py`

- `AsyncAgentTurn.__init__` gains an `event_bus: EventBus` parameter (stored).
- `_fire_turn_completed_hooks`: after (or before — order decided: emit
  **after** all `on_turn_completed` hooks ran, so handlers see the
  post-hook state) → `await asyncio.wait_for(self._loop.run_in_executor(
  None, self._event_bus.emit, TurnCompletedEvent(conversation, turn)),
  timeout=SUBSYSTEM_HOOK_TIMEOUT_SECONDS)` with the same try/except logging.
- `_fire_episode_archived_hooks`: same for each newly archived episode with
  `EpisodeArchivedEvent(conversation, episode)`.

### 6. Threading

Hooks run in executor threads, so `emit` iterates over a **copy** of the
handler list; `subscribe`/`unsubscribe`/`emit` under a `threading.Lock`
(cheap; the bus is shared across executor threads by design).

### 7. Tests

- New `test/bond/test_events.py`: subscribe/emit happy path (typed handler
  receives the event); `Event.type` defaults to `__qualname__` and explicit
  `type` is respected; duplicate subscribe is a no-op (handler called once
  per emit); `unsubscribe` removes one occurrence, returns `True`/`False`;
  per-handler exception isolation (failing handler logged, others still
  run); emit with no subscribers is a no-op; `unregister`/`clear` drop
  handlers; subscribe-during-emit does not corrupt iteration; default
  `set_event_bus` stores the bus.
- `test/bond/behaviours/test_async_loop.py`: loop exposes `event_bus`;
  `set_persona` to a different persona clears the bus and hands it to the new
  persona's subsystems (`set_event_bus` called); same-persona
  `set_conversation` does **not** clear.
- `test/bond/behaviours/test_async_turn_subsystems.py`: a subscribing dummy
  subsystem receives `TurnCompletedEvent` / `EpisodeArchivedEvent` exactly
  when the hooks fire; a two-subsystem test (one emits a custom event from
  `on_turn_completed`, the other handles it) proves subsystem-to-subsystem
  interaction end to end.
- No runtime-fixture changes needed anymore (no registries added to
  `BondRuntime`).

### 8. Verification

- Full suite green via `.bond/scripts/run-tests.sh`; basedpyright clean on all
  changed files; import-cycle check (`python -c "import bond.events"` and
  `bond/subsystems/__init__.py` still empty).

## Task list

- [x] 1. `src/bond/events.py`: `Event` ABC with `type` defaulting to `__qualname__` via `__init_subclass__`; `EventBus(BaseRegistry[list[Callable[[Event], None]]])` with idempotent `subscribe`, `unsubscribe`, `get_subscribers`, `emit` (copy-before-iterate, lock, per-handler try/except, no-op without subscribers); `TurnCompletedEvent` / `EpisodeArchivedEvent` dataclasses; leaf-module imports only.
- [x] 2. `src/bond/subsystems/base.py`: `set_event_bus(event_bus)` default hook + `event_bus` property (`TYPE_CHECKING` import of `EventBus`); module docstring updated.
- [x] 3. `src/bond/behaviours/async_loop.py`: `self._event_bus = EventBus()` in `__init__`, `event_bus` property, `clear()` + `set_event_bus` on all new subsystems + pass bus to `AsyncAgentTurn` inside the persona-change branch of `_reconcile_state()`.
- [x] 4. `src/bond/behaviours/async_turn.py`: `event_bus` constructor param (optional; standalone turns get a private bus); `_emit_event` helper (executor + `SUBSYSTEM_HOOK_TIMEOUT_SECONDS`); `TurnCompletedEvent` emitted after `on_turn_completed` hooks, `EpisodeArchivedEvent` per newly archived episode.
- [x] 5. Tests: new `test/bond/test_events.py` (22 tests); `test_async_loop.py` +`TestEventBus` (4 tests: bus exposure/shared with turn, subsystems get bus on init, set_persona clears + re-hands, set_conversation keeps); `test_async_turn_subsystems.py` +`TestEventBusWiring` (5 tests: private bus, turn event after hooks, archive event, subsystem-to-subsystem round trip, failing handler isolation); `make_persona`/`make_turn_runner` gained optional params.
- [x] 6. Verification: full suite **1253 passed, 31 deselected**; basedpyright over the four changed `src/` files: **0 errors** (two handler-variance errors in `events.py` fixed with `cast` at the storage points; test files are not type-gated — they already carry pre-existing `MagicMock`/invariance errors); import-cycle check passed (`bond.events` imports with `bond.conversation` not in `sys.modules`; `bond/subsystems/__init__.py` stays empty).

## Result

The event system is implemented and fully tested:

- `src/bond/events.py` — `Event`, `EventBus`, `TurnCompletedEvent`, `EpisodeArchivedEvent`.
- `Subsystem.set_event_bus()` / `.event_bus` — bus handed over by the loop.
- `AsyncAgentLoop.event_bus` — created per loop, cleared + re-handed on persona change, shared with the current `AsyncAgentTurn`.
- `AsyncAgentTurn` emits `TurnCompletedEvent` (after `on_turn_completed` hooks) and `EpisodeArchivedEvent` (per newly archived episode) through the same bus, so subsystems can subscribe/emit without any registration.

## Not in scope

- Migrating the existing `on_turn_completed` / `on_episode_archived` hooks onto
  the bus (follow-up; hooks stay as-is in this change).
- Async handlers, wildcard/subclass dispatch, persistent event log — possible
  later refinements.
- `Observable[T]` refactoring onto `EventBus` (out of scope; it stays for
  single-value status signals).
- Plugin registration API for event types (no registry exists anymore, so
  there is nothing to register; plugins that want events can use the loop's
  bus if they get access to it — follow-up if needed).
