# Feature plan: EMS per-persona directory + event inbox (JSONL)

## Overview

EMS currently extracts `EpisodicEvent`s into `conversation.metadata.ems.events` on
episode archival and drops them into the `consolidate_entries()` stub — nothing is
persisted. This feature gives every persona a directory under the runtime data dir
(`~/.local/share/bond/ems/<persona>/` by default) and appends every extracted event
to `<persona-dir>/inbox.jsonl` (one JSON object per line) when an episode is
archived. This is the first piece of the long-term EMS store decided earlier
(`bond://ffm/bond/ems_subsystem.md`: `events.jsonl` as source of truth — the inbox
is the append-only front end of that).

## Decisions (from user, 2026-12-24)

1. **Per-persona directory**, not a single global file — other persona-scoped data
   can live there later: `<data_dir>/ems/<persona>/`.
1. **JSONL** hardcoded for now — one event per line.
1. **Archival only** — write happens in the `EpisodeArchivedEvent` handler
   (`Ems._on_episode_archived` → `consolidate()`), not per turn.
1. **`extract_tasks` / `extract_events` become optional** in `EmsOptions`. The inbox
   behaviour is active exactly when an `extract_events` section is configured (and a
   data dir is available).

## Design decisions

- **Data dir access**: new `get_data_dir()` on `RuntimeEnvironment` — concrete
  method on the ABC returning the default `~/.local/share/bond`, overridden by
  `StaticRuntimeEnvironment` (`self._data_dir`) and `DynamicRuntimeEnvironment`
  (`self._data_base_dir`). Concrete-on-base (not abstract) so existing direct
  constructions in tests keep working. `BondRuntime.get_data_dir()` delegates to
  `self._get_env().get_data_dir()`.
- **Persona name**: taken from `conversation.persona` (already a `Conversation`
  field), fallback `"default"` when `None`. Sanitized for filesystem safety
  (alnum / `-` / `_` kept, rest → `_`).
- **Inbox path**: always `<data_dir>/ems/<persona>/inbox.jsonl`, created on first
  write (`mkdir(parents=True, exist_ok=True)`). No config key, no escape hatch —
  the inbox is a core part of EMS events; if the user doesn't want it, they don't
  specify an `extract_events` section (user decision 2026-12-24).
- **Line format**: `{"persona": ..., "conversation": ..., "episode_id": ..., "event": <EpisodicEvent JSON>}` — one line per newly extracted event (only events
  from the current extraction run, not all of `ems_meta.events`, so no duplicates
  across archivals).
- **Gating**: inbox write happens iff `options.extract_events is not None` AND
  `data_dir` is known. `Ems.__init__` gains `data_dir: Path | None = None`;
  `from_config` passes `runtime.get_data_dir()`. Direct constructions in existing
  tests (`Ems(options, instruct)`) therefore keep the inbox off — backwards
  compatible.
- **`extract_entries()`**: skips the task-extraction phase when
  `extract_tasks is None` (no tool loop, no task-list context block, no purge);
  skips the event phase when `extract_events is None`. The consolidation pointer is
  still advanced in both cases. `EmsOptions.resolve()` resolves prompts only for
  the sections that are present.
- **`from_config`**: the `instruct.provider` requirement only applies when at
  least one extraction section is configured; with neither section, EMS is a pure
  no-op subsystem (still valid to list in persona config).
- **Failure handling**: inbox write wrapped in try/except → `logger.error`, never
  propagates (consolidation must not break the turn post-processing).
- **Ordering**: `consolidate()` = `extract_entries()` → `_append_inbox()` →
  `consolidate_entries(entries)`. `_on_episode_archived` passes the archived
  episode through so `episode_id` lands in each line
  (`consolidate(conversation, episode=None)` — optional param, existing callers
  unaffected).

## Task list

- [x] 1. `src/bond/runtime/environments.py`: `get_data_dir()` on ABC (default
  `~/.local/share/bond`) + overrides in `StaticRuntimeEnvironment` /
  `DynamicRuntimeEnvironment`.
- [x] 2. `src/bond/runtime/bond_runtime.py`: `BondRuntime.get_data_dir()`.
- [x] 3. `src/bond/subsystems/ems/system.py`:
  \- `EmsOptions`: `extract_tasks`/`extract_events: ExtractionOptions | None`;
  `resolve()` handles `None`.
  \- `Ems.__init__(options, instruct, data_dir=None)`; `from_config` passes
  `runtime.get_data_dir()` and only requires `instruct.provider` when an
  extraction section exists.
  \- `extract_entries()`: conditional task/event phases.
  \- `consolidate(conversation, episode=None)` → `_append_inbox(conversation,        episode, entries)` before `consolidate_entries()`; `_append_inbox` does the
  JSONL append with error isolation + persona sanitization.
  \- `_on_episode_archived` passes `event.episode`.
- [x] 4. Tests:
  \- `test/bond/test_runtime.py` (or environments tests): `get_data_dir()` on
  static (tmp `data_dir`) and dynamic envs; `BondRuntime.get_data_dir()`.
  \- `test/bond/subsystems/ems/test_system.py`: options validate without
  extraction sections; `extract_entries` with only events / only tasks /
  neither (no instruct calls, pointer advanced); inbox written on
  `consolidate()` with correct path/content (tmp `data_dir`, persona from
  `conversation.persona`, fallback `"default"`); no file when
  `extract_events` missing; write failure logged not
  raised; `episode_id` present in lines.
- [x] 5. Verification: full suite passed (1265 passed, 31 deselected); greps
  clean. basedpyright still to be run by the user (no shell in this session).

## Progress / changes

- 2026-12-24: tasks 1–4 implemented. `RuntimeEnvironment.get_data_dir()` (ABC
  default + static/dynamic overrides), `BondRuntime.get_data_dir()`.
  `EmsOptions.extract_tasks`/`extract_events` now optional; `Ems.__init__` takes
  `data_dir`; `from_config` passes `runtime.get_data_dir()` and only requires
  `instruct.provider` when an extraction section exists. `extract_entries()` runs
  each phase only when configured. `consolidate(conversation, episode=None)`
  calls `_append_inbox()` (JSONL at `<data_dir>/ems/<persona>/inbox.jsonl`,
  persona from `conversation.persona` fallback "default", sanitized; write errors
  logged not raised). `_on_episode_archived` passes the episode through.
  Tests: `test_from_config_invalid_options_raises` now uses an invalid
  `extract_events` section (no-sections config is valid now); new
  `TestOptionalExtraction` + `TestInbox` in ems tests; `get_data_dir` tests in
  `test_runtime.py`. EMS + runtime tests: 124 passed. Full suite: 1265 passed.
  Greps: all `extract_*`/`_instruct` accesses in ems/system.py are None-guarded.

## Not in scope

- Reading/backfilling the inbox, semantic index, `consolidate_entries()` semantics
  (still a stub), per-turn extraction, markdown format, inbox rotation/pruning.
