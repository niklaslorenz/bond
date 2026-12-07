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
   `salience` **vector of aspect → tag** pairs (aspects restricted to the
   `SalienceAspect` literal — importance / unexpectedness / emotional / novelty /
   relevance — so events compare procedurally; tags: `"high" | "moderate" | "low" |
   "none"`; e.g. `{"importance": "high", "unexpectedness": "low"}` — float idea
   replaced per user), plus `summary`, `turn_ids`, `id`, `created_at`.
2. **Extraction is a separate method**: `extract_events()` receives the extracted task
   updates as context (passed via the instruct call's `context` parameter).
3. **Turn ids are rendered** in the extraction transcript — via an opt-in
   `include_turn_ids` flag on `MarkdownRenderer` (default off, so summarization input is
   unchanged), used by an EMS-specific composer.
4. **New `consolidate()` on episode archival** → calls `preconsolidate_turns()` → returns
   task updates + events in chronological order → `consolidate_entries()` processes them
   (semantics still TBD).

## Design decisions

- **FUTURE REFINEMENT (user note): context-block rendering belongs to the
  provider, not the subsystem.** Today `extract_tasks`/`extract_events` build the
  XML context themselves (`_render_task_list` / `_render_task_updates` via
  `dict_to_xml`) and hand it to `instruct.run(..., context=...)` as a plain string.
  The user wants the provider to define how context blocks are added to the prompt,
  the same way the generate capability does (message-list builder /
  `DefaultSystemMessageBuilder`). Concretely: the instruct `context` parameter (or
  the composer signature) should carry structured blocks, and e.g. Mistral renders
  them in its own format. Deferred — current string+XML approach works for now, but
  do not build more subsystem-side rendering on top of it.
- **`EpisodicEvent`** lives in `subsystems/ems/types.py` (leaf module — the
  import-cycle-safety decision in `bond/decisions/subsystem-metadata-plan.md` requires
  `ems/types.py` to never loop back):
  `id: str` (uuid4), `type: str` (free-form, model-chosen),
  `salience: dict[SalienceAspect, SalienceTag]` with `SalienceTag = Literal["high",
  "moderate", "low", "none"]` and `SalienceAspect` a fixed literal of aspect names
  (importance / unexpectedness / emotional / novelty / relevance) — sparse dict, only
  aspects that apply are stored, keys comparable without an LLM; `summary: str`,
  `turn_ids: list[str]`, `created_at: UtcDateTime`.
  `EMSMetadata` gains `events: list[EpisodicEvent] = []`.
  `TaskListItem` gains `turn_ids: list[str] = []`.
- **Turn-id validation/resolution (user requirement)**: the model-generated
  `turn_ids` are NOT trusted verbatim. A `resolve_turn_ids(model_ids, known_ids)`
  helper (in `ems/system.py` or a small `ems/util.py`) maps each model id to the
  closest known turn id by hamming distance over the hex (dashes stripped);
  accepted only if distance ≤ threshold (suggestion: ≤ 8 of 32 hex chars — a few
  typos, not a different uuid), otherwise the id is dropped and a warning logged.
  Applied when storing events/task-update `turn_ids` in `preconsolidate_turns`,
  so the sort key never sees garbage ids. Full uuids are rendered (no abbreviation
  — decided with user: savings are negligible vs. the resolution round-trip).
- **Merged chronological entry list**: `preconsolidate_turns()` returns
  `list[TaskListItem | EpisodicEvent]` (alias `EmsEntry`), merged and sorted by turn
  position. Sort key: index of the earliest referenced `turn_id` within the processed
  fresh-turn sequence; unknown/missing ids sort after known ones, preserving extraction
  order among themselves (stable sort).
- **Renderer**: `MarkdownRenderer(condensed=..., include_turn_ids=False)`; when enabled,
  override `render_turn` to prepend an h2 heading `## Turn: <turn_id>\n` (final format
  chosen with user — an h2 fits the existing heading scheme, unlike the rejected h3 /
  author-line variants). Base
  `ConversationRenderer.render_turn` untouched. Default composers in
  `providers/general/instruct.py` keep `include_turn_ids=False`.
- **Turn-id rendering via provider config (revised with user — no per-call
  composer override on `run()`)**: the composer stays fixed per capability
  instance; the provider builds it from its config dict.
  `system_instruction_markdown_composer` gained keyword-only
  `include_turn_ids: bool = False`; new `MistralInstructOptions` (in
  `mistral/instruct.py`) reads `include_turn_ids` from the config dict (extra
  keys ignored) and `Mistral.instruct()` passes
  `partial(system_instruction_markdown_composer, include_turn_ids=...)` to the
  capability constructor. EMS no longer passes its whole config dict down;
  `EmsOptions` gained an `instruct: dict[str, Any] = {}` field holding the
  provider name *and* provider-instruct options (user decision):
  `Ems.from_config` reads `instruct.provider` for the provider lookup and passes
  the remaining keys to `provider.instruct(...)`. EMS `c4.json` block:
  `"instruct": {"provider": "mistral", "include_turn_ids": true}`;
  summarization/thought-condensation keep the default (off). No separate
  `ems_extraction_composer` needed.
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

- [x] `ems/types.py`: `EpisodicEvent` model; `EMSMetadata.events`
- [x] `ems/task_list_item.py`: `TaskListItem.turn_ids`
- [x] `markdown_renderer.py`: `include_turn_ids` flag + `render_turn` override; tests
- [x] `system_instruction_markdown_composer(include_turn_ids=...)` +
  `MistralInstructOptions` + `partial(...)` wiring in `Mistral.instruct()`;
  no per-call composer override on `run()`; tests
- [x] `EmsOptions.instruct` field; `Ems.from_config` passes `options.instruct`
  to `provider.instruct(...)` (not the whole config); test
- [x] `Ems.from_config` resolves `{PROMPT:...}` macros in `extract_tasks.prompt`
  via `resolve_prompts` (same as summarization); test
- [x] `extract_tasks.md` prompt drafted at `bond://sandbox/extract_tasks.md`
  (user copies to `~/.config/bond/prompts/mistral-small/extract_tasks.md`)
- [ ] `c4.json`: EMS block becomes `"instruct": {"provider": "mistral", "include_turn_ids": true}`
- [x] `ems/system.py`: `create_event` tool (salience string parsed + validated via
  `get_args`, `turn_ids` comma-separated string), `EventListContext`, `turn_id`
  params on `create_task`/`update_task` (appended to `turn_ids`, deduped; updates
  stored as deep-copy snapshots so call order is preserved faithfully)
- [x] `ems/system.py`: `ExtractionOptions` base; `EmsOptions.extract_tasks` +
  `extract_events`; both prompts resolved via `resolve_prompts` in `from_config`;
  current task list passed as XML `context` to `extract_tasks`
- [x] `ems/system.py`: `extract_tasks` returns all updates in call order (dedup
  removed); new `extract_events()` (task updates as XML `context`, events appended
  to `ems_meta.events`); `preconsolidate_turns` runs both
- [x] `ems/system.py`: `resolve_turn_ids()` helper (hamming over hex chars,
  threshold ≤ 8 of 32, drop+warn on no match) + tests; applied to extracted
  updates/events in `preconsolidate_turns` against the fresh turns' ids
- [x] `ems/system.py`: `preconsolidate_turns()` returns merged chronological
  `list[EmsEntry]` (`EmsEntry = TaskListItem | EpisodicEvent`, alias above the class
  so annotations resolve); `_turn_order` sort helper (earliest referenced turn,
  unknown → last, stable); pointer update; test
- [x] `ems/system.py`: `on_episode_archived` → `consolidate()` →
  `preconsolidate_turns()` → `consolidate_entries(entries)` (typed
  `Sequence[EmsEntry]`, still a stub); wiring test
- [x] Tests: `test/bond/subsystems/ems/test_system.py` (events extraction, turn linking,
  ordering, consolidate wiring, resolve_turn_ids, preconsolidate merge)
- [x] Full suite green (1135 passed); FFM update next

## Not in scope

- `consolidate_entries` semantics (long-term memory store merge) — TBD, stub only.
- Per-turn (`on_turn_completed`) EMS processing — follow-up.
- Persona config (`c4.json`) ems block + prompt files under `~/.config/bond/prompts/` —
  manual follow-up on your side.
