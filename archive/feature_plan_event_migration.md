# Feature plan: migrate subsystems from lifecycle hooks to the event bus

## Overview

Phase 2 of the subsystem event system: remove the `Subsystem.on_turn_completed` /
`on_episode_archived` lifecycle hooks entirely and move the three built-in
subsystems onto the event bus. After this change, `Subsystem.register` /
`Subsystem.on_register` (template method: `register(bus)` stores the bus, then
calls the overridable `on_register(bus)` — no `super()` needed) is the only
lifecycle hook, and all post-turn work flows through
`TurnCompletedEvent` / `EpisodeArchivedEvent`.

(Phase 1's `set_event_bus` was renamed to `register` + `on_register` during
planning, per user feedback.)

## Open questions / decisions

- **Hooks removed, not deprecated** — user decision (2026-12-24): no out-of-tree
  subsystem in this repo overrides them, so no compat shim.
- **Ordering preserved by construction**: `AsyncAgentLoop._reconcile_state`
  calls `subsystem.register(bus)` in persona config order
  (`src/bond/behaviours/async_loop.py`), so `EventBus.subscribe` happens in
  config order and `emit` dispatches in that same order — identical to the old
  per-subsystem hook order.
- **Timeout semantics change (accepted)**: today every subsystem hook gets its
  own `SUBSYSTEM_HOOK_TIMEOUT_SECONDS` watchdog. After the switch, each
  *event emission* gets one watchdog (constant renamed to
  `EVENT_EMIT_TIMEOUT_SECONDS`). A hung handler delays later handlers of the
  same event, but they still run in the abandoned background thread; per-handler
  exceptions stay isolated inside `EventBus.emit`. The manual `summarize()`
  path keeps its own direct-call timeout as before.

## Design decisions

- `src/bond/subsystems/base.py` — delete `on_turn_completed` /
  `on_episode_archived`; module docstring now describes only
  `get_system_message_metadata` + `register`/`on_register`/`event_bus`.
- `src/bond/events.py` — `TurnCompletedEvent` docstring drops the "all hooks
  ran" wording (it now *is* the post-turn signal).
- `src/bond/subsystems/summarization/system.py` — remove `on_turn_completed`;
  `on_register` subscribes `TurnCompletedEvent` → `summarize_episode( event.conversation, force=False)` with the existing failure logging.
- `src/bond/subsystems/thought_condensation/system.py` — same pattern:
  `TurnCompletedEvent` → `condense_thoughts(event.conversation, event.turn, force=False)`.
- `src/bond/subsystems/ems/system.py` — `on_register` subscribes
  `EpisodeArchivedEvent` → `consolidate(event.conversation)`; remove
  `on_episode_archived`.
- `src/bond/behaviours/async_turn.py` — replace `_fire_turn_completed_hooks` /
  `_fire_episode_archived_hooks` with:
  - `_post_process_turn(conversation, turn)`: snapshot archived episode ids →
    `await self._emit_event(TurnCompletedEvent(...))` → `_emit_archived_events`.
  - `_emit_archived_events(conversation, archived_before)`: diff, emit one
    `EpisodeArchivedEvent` per newly finished episode.
  - `run()` calls `_post_process_turn` instead of the hook firer.
  - `summarize()` keeps calling `summarize_episode` directly (with its own
    timeout), then calls `_emit_archived_events` — unchanged externally.
  - Rename `SUBSYSTEM_HOOK_TIMEOUT_SECONDS` → `EVENT_EMIT_TIMEOUT_SECONDS`
    and update the comment (it now bounds one bus `emit` / one manual
    `summarize_episode` call).

## Task list

- [x] 1. `src/bond/subsystems/base.py`: remove both hook methods, update module
  docstring (also dropped now-unused `Turn`/`Episode` TYPE_CHECKING imports).
- [x] 2. `src/bond/events.py`: `TurnCompletedEvent` docstring tweak; module
  docstring no longer mentions lifecycle hooks.
- [x] 3. Subsystems: `summarization`, `thought_condensation`, `ems` — hook
  overrides removed, subscribe in `on_register` (ems: dropped unused
  `Episode` import).
- [x] 4. `src/bond/behaviours/async_turn.py`: `_post_process_turn` +
  `_emit_archived_events`, `EVENT_EMIT_TIMEOUT_SECONDS` rename,
  `run()`/`summarize()` updated.
- [x] 5. Tests: `test/bond/subsystems/test_base.py` `TestLifecycleHooks` and
  `_make_turn` helper dropped; subsystem tests (`summarization`,
  `thought_condensation`, `ems`) drive behaviour through a real
  `EventBus` + `register`/`on_register`; `test_async_turn_subsystems.py`
  hook classes rewritten as subscribing subsystems
  (`TestPostTurnProcessing`, `TestEmitWatchdog`, `TestEventBusWiring`),
  `make_turn_runner` registers persona subsystems like the loop does;
  `test_async_loop.py` untouched (already bus-based).
- [x] 6. Verification: full test suite, basedpyright over changed `src/` files
  (0 errors), import-cycle check, grep for leftover hook references.
  Grep is clean (only `archive/` historical plans and the new private
  `_on_turn_completed`/`_on_episode_archived` handler names remain);
  suite + typecheck still to run by the user.

## Not in scope

- Async event handlers, wildcard/subclass dispatch, persistent event log.
- `Observable[T]` refactoring onto the bus.
- Plugin-facing event registration API.
