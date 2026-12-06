# Feature plan: EMS event extraction & consolidation (`feature_plan_ems_events.md`)

## Overview

Turn `preconsolidate_turns()` in the EMS subsystem (`src/bond/subsystems/ems/system.py`)
into a real preprocessing step that processes fresh turns into an **actual event list**
plus task updates, in chronological order. Add a new `consolidate()` method triggered on
episode archival (`on_episode_archived`) which calls `preconsolidate_turns()` and feeds the
result to `consolidate_entries()` (whose internal semantics are still TBD — stub for now).

This implements the TODO block at `system.py:195-202`:
- link task updates / events to particular turns (renderer renders turn ids)
- return ALL updates, not just the latest per task id
- "do the same for events"
- sort everything by turn so temporal order is independent of LLM extraction order

## Decisions (from user)

1. **Event schema is detailed**: `EpisodicEvent` gets `type` (what kind of event) and a
   `salience` score (why it was important / unexpected / caught attention), plus
   `summary`, `turn_ids`, `id`, `created_at`.
2. **Extraction is a separate method**: `extract_events()` receives the extracted task
   updates as context (passed via the instruct call's `context` parameter).
3. **Turn ids are rendered** in the extraction transcript — via an opt-in
   `include_turn_ids` flag on `MarkdownRenderer` (default off, so summarization input is
   unchanged), used by an EMS-specific composer.
4. **New `consolidate()` on episode archival** → calls `preconsolidate_turns()` → returns
   task updates + events in chronological order → `consolidate_entries()` processes them
   (semantics still TBD).

## Design decisions

- **`EpisodicEvent`** lives in `subsystems/ems/types.py` (leaf module — the
  import-cycle-safety decision in `bond/decisions/subsystem-metadata-plan.md` requires
  `ems/types.py` to never loop back):
  `id: str` (uuid4), `type: str` (free-form, model-chosen), `salience: float` (0.0–1.0),
  `summary: str`, `turn_ids: list[str]`, `created_at: UtcDateTime`.
  `EMSMetadata` gains `events: list[EpisodicEvent] = []`.
  `TaskListItem` gains `turn_ids: list[str] = []`.
- **Merged chronological entry list**: `preconsolidate_turns()` returns
  `list[TaskListItem | EpisodicEvent]` (alias `EmsEntry`), merged and sorted by turn
  position. Sort key: index of the earliest referenced `turn_id` within the processed
  fresh-turn sequence; unknown/missing ids sort after known ones, preserving extraction
  order among themselves (stable sort).
- **Renderer**: `MarkdownRenderer(condensed=..., include_turn_ids=False)`; when enabled,
  override `render_turn` to prepend `### Turn <turn_id>\n`. Base
  `ConversationRenderer.render_turn` untouched. Default composers in
  `providers/general/instruct.py` keep `include_turn_ids=False`.
- **Composer override per call**: `InstructCapability.run(..., composer: InstructComposer | None = None)`;
  `DefaultInstructCapability` uses `composer or self._composer`. EMS defines
  `ems_extraction_composer` (system-instruction style + `include_turn_ids=True` renderer).
- **Tools**: new `create_event` tool (params: `type`, `salience`, `summary`,
  `turn_ids` as comma-separated string — `FunctionParameter` has no `items` schema, so
  arrays aren't expressible; split Python-side). `create_task`/`update_task` gain an
  optional `turn_id: str` param appended to the item's `turn_ids`.
- **`extract_tasks`** returns **all** updates in call order (drop the `OrderedDict`
  last-write-wins dedup at `system.py:237-241`), each carrying its `turn_ids`.
- **`extract_events(turns, task_updates, ems_meta, iterations)`**: tool loop with
  `EventListContext(events: list[EpisodicEvent])`; the rendered task updates are passed
  as the instruct call's `context` (user decision #2). Returns all events in call order.
  New events are appended to `ems_meta.events`.
- **`EmsOptions`** gains `extract_events: ExtractEventsOptions` with the same shape as
  `ExtractTasksOptions` (prompt / model / model_options / iterations) — introduce a
  shared `ExtractionOptions` base, keep the `extract_tasks` config key unchanged.
- **Hooks**: `Ems.on_episode_archived(conversation, episode)` → `consolidate(conversation, episode)`.
  `consolidate` runs `preconsolidate_turns(conversation)` (fresh turns since the
  consolidation pointer; `_get_fresh_turns` already resets across episodes) and calls
  `consolidate_entries(entries)`. `consolidate_entries` stays a `pass` stub but gets the
  typed signature `Sequence[EmsEntry]`. `on_turn_completed` remains the default no-op
  (live per-turn extraction is a possible follow-up).

## Task list

- [ ] `ems/types.py`: `EpisodicEvent` model; `EMSMetadata.events`
- [ ] `ems/task_list_item.py`: `TaskListItem.turn_ids`
- [ ] `markdown_renderer.py`: `include_turn_ids` flag + `render_turn` override; tests
- [ ] `capabilities/instruct.py` + `providers/general/instruct.py`: per-call `composer`
  override on `run()`; tests
- [ ] `ems/system.py`: `create_event` tool, `EventListContext`, `turn_id` params on
  `create_task`/`update_task`
- [ ] `ems/system.py`: `ExtractionOptions`, `EmsOptions.extract_events`,
  `ems_extraction_composer`
- [ ] `ems/system.py`: `extract_tasks` returns all updates w/ turn ids; new
  `extract_events()`
- [ ] `ems/system.py`: `preconsolidate_turns()` returns merged chronological
  `list[EmsEntry]`; pointer update; `_turn_order` sort helper
- [ ] `ems/system.py`: `consolidate()` + `on_episode_archived` wiring;
  `consolidate_entries` typed stub
- [ ] Tests: `test/bond/subsystems/ems/test_system.py` (events extraction, turn linking,
  ordering, consolidate wiring), renderer test, instruct composer-override test
- [ ] Run full suite; update FFM (`bond/codebase.md` EMS section, decisions file)

## Not in scope

- `consolidate_entries` semantics (long-term memory store merge) — TBD, stub only.
- Per-turn (`on_turn_completed`) EMS processing — follow-up.
- Persona config (`c4.json`) ems block + prompt files under `~/.config/bond/prompts/` —
  manual follow-up on your side.
