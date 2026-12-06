# Feature plan: subsystem lifecycle hooks + InstructCapability + summarization as a subsystem

## Overview

Subsystems are currently read-only: the agent loop only *pulls* system-message
metadata from them (`Subsystem.get_system_message_metadata`). This feature gives
subsystems a way to do actual work by adding lifecycle hooks, and restructures
summarization accordingly:

1. **`InstructCapability`** — a new provider-implemented capability that runs an
   *instruction* over a list of turns and returns a structured result. It unifies
   one-shot text answers (summarization) and budgeted tool-calling loops (EMS task
   extraction) in a single generic method.
2. **Lifecycle hooks on `Subsystem`** — `on_turn_completed` / `on_episode_archived`,
   invoked by the agent turn so subsystems can mutate conversation state.
3. **Summarization becomes a subsystem** (`type: "summarization"`). The framework
   owns the policy (thresholds, archiving, working-set bookkeeping); the provider
   only owns "turns + instruction → result" via `InstructCapability`.

## Open questions / decisions

- Hooks: `on_turn_completed(conversation, turn)` and `on_episode_archived(conversation, episode)` — both included. (decided)
- Hooks are **sync**, run via `loop.run_in_executor`, sequentially in persona-config
  order; per-subsystem try/except → log + `AsyncTurnErrorEvent`, remaining subsystems
  still run; a subsystem failure never fails the turn. (decided)
- `on_episode_archived` is detected by the turn: snapshot episode ids around the
  `on_turn_completed` phase; episodes that gained an `episode_summary` (i.e. were
  archived) fire the hook. Manual `/summarize` goes through the same detection.
  (decided)
- Capability shape: **one method**, tools optional; one-shot is the degenerate case
  `tools=None` (model cannot emit tool calls → single completion). (decided)
- Budget is **forced**: `max_iterations: int` (no `None`/unlimited). (decided)
- `run` is **generic** over the tool context: `run[T](..., tools: Toolbox[T] | None,
  tool_context: T | None, ...)`. (decided)
- Naming: **`InstructCapability`** returning `Result[InstructResult, str]`. (decided)
- Provider protocol: `Provider.summarization()` renamed to `Provider.instruct()`
  returning `InstructCapability | None`. Only in-repo providers (mistral, ollama) —
  both use the default impl; third-party providers break, accepted.
- No backwards compatibility for config (user decision: simplicity and reliability
  over compat): top-level `"summarization": {...}` persona block is REMOVED —
  personas declare summarization explicitly as `{"type": "summarization", ...}` in
  `"subsystems"`. `task_list_handler` / `working_set_handler` options are dropped
  (task-list handling moves to EMS's `on_episode_archived`; working-set update
  stays as internal bookkeeping in the summarization subsystem).
- `Persona.summarization` field and `PersonaConfig.summarization` are removed;
  `AsyncAgentTurn.summarize` (manual `/summarize` path via
  `AsyncAgentLoop.summarize`) routes to the summarization subsystem's
  `summarize_episode(conversation, force=True)`.
- ThoughtCondensation stays a capability in this change; converting it to a
  subsystem is a follow-up. `ConversationFeatures` removal remains a separate
  follow-up.

## Design decisions

### 1. `InstructCapability` — `src/bond/capabilities/instruct.py` (new)

```python
class InstructResult(BaseModel):
    text: str                                   # final assistant text ("" if none)
    messages: list[Message]                     # produced during the run (assistant + tool msgs)
    tool_calls: list[tuple[ToolCall, ToolMessage]]

class InstructCapability(Protocol):
    def run[T](
        self,
        turns: Sequence[Turn],
        instruction: str,
        *,
        model: str,
        model_options: dict[str, Any] | None = None,
        context: str | None = None,             # e.g. previous summary (roll-forward)
        tools: Toolbox[T] | None = None,        # None → one-shot
        tool_context: T | None = None,          # mutable context tools write into
        max_iterations: int = 1,                # budget, forced; only meaningful with tools
        max_retries: int = 3,
    ) -> Result[InstructResult, str]: ...
```

- `turns` stays in the signature so each provider decides how to render turns for
  its endpoint (markdown renderer in the default impl; a provider may later use its
  `MessageListBuilder` to emit native message objects).
- Result is structured: in tool-loop mode the final text is often empty — the real
  result is the `tool_context` side effects plus the `tool_calls`/`messages` transcript.
- Deletes `src/bond/capabilities/summarization.py` (`SummarizationCapability`).

### 2. Default impl — `src/bond/providers/general/instruct.py` (new)

`DefaultInstructCapability(chat_completions, composer=None)`:
- No internal strategies. `run()` always composes ONE starting message list and
  either does a single completion (one-shot) or a budgeted tool loop.
- The input→message-list translation is **provider-specific**, so it is
  dependency-injected as `InstructComposer = Callable[[Sequence[Turn], str,
  str | None], list[Message]]` (turns, instruction, context). Default:
  `markdown_composer` — `[UserMessage(context)?] + [UserMessage(rendered turns
  via condensed MarkdownRenderer)] + [UserMessage(instruction)]`. A provider
  needing native messages injects its own composer. Composer must return a
  fresh list (the tool loop appends to it).
- `run()`: `message_list = composer(turns, instruction, context)`; if `tools`
  given (requires non-None `tool_context`, else ValueError) →
  `ToolCallLoop(toolbox, chat_completions).run(model, options, message_list,
  None, tool_context, max_iterations, max_retries)`, collect produced slice of
  `message_list` + tool_calls; else single `chat_completion(...)` → extract
  text, empty text = Failure.
- No system message needed for now (prompt travels via `context`/instruction);
  can be extended later.
- `providers/general/summarization.py` (`DefaultSummarizationCapability`) is deleted;
  its policy half moves to the subsystem (below).

### 3. Provider protocol — `src/bond/providers/provider.py`

`summarization(config, runtime) -> SummarizationCapability | None` becomes
`instruct(config, runtime) -> InstructCapability | None`. Update `mistral.py` and
`ollama.py` to build `DefaultInstructCapability` from the config block.

### 4. Summarization subsystem — `src/bond/subsystems/summarization/` (new)

- `type: ClassVar[str] = "summarization"`, registered as builtin in
  `BondRuntime._register_builtin_subsystem_types()` next to `"ems"`.
- Options (`SummarizationOptions`, pydantic): `provider: str`, `model`,
  `model_options`, `prompt` (resolved via `resolve_prompts`), `instruction`,
  `strategy`, `chunk_size`, `token_threshold`, `keep_turns`, `min_summarized_turns`.
- `from_config`: validate options minus `type`/`provider`; resolve provider →
  `provider.instruct(...)` → `InstructCapability` (ValueError if missing/no instruct).
- Policy moved from `DefaultSummarizationCapability.summarize_episode`:
  `summarize_episode(conversation, force) -> Result[int, str]` — threshold checks,
  `n_summarized_turns = len(last_episode.turns) - keep_turns`, build
  `context` from `last_episode.prefix_summary`, call
  `instruct.run(turns=last_episode.turns[:n], instruction=prompt+instruction,
  model=..., context=prefix_summary)`, then `conversation.working_set.update()`
  if present, `conversation.archive_turns(n, "", summary)`.
- Hooks: `on_turn_completed` → `summarize_episode(conversation, force=False)`
  (auto-summarize when thresholds met); `on_episode_archived` → no-op for now.
  `get_system_message_metadata` → `None` (summaries already live in the episode
  structure rendered by the system message builder).

### 5. Subsystem hooks — `src/bond/subsystems/base.py`

```python
class Subsystem(ABC):
    ...
    def on_turn_completed(self, conversation: Conversation, turn: Turn) -> None:
        """Called once per finished turn, after add_turn + thought condensation."""
    def on_episode_archived(self, conversation: Conversation, episode: Episode) -> None:
        """Called for each episode archived during the turn (auto or manual summarize)."""
```
Both default no-op (not abstract) so metadata-only subsystems stay unchanged.

### 6. Turn wiring — `src/bond/behaviours/async_turn.py`

- `run()`: after `conversation.add_turn(turn)` and `_condense_thoughts`, replace the
  direct `await self.summarize(conversation, False)` with:
  1. snapshot `archived_before = {id(ep) for ep in conversation.episodes if ep.episode_summary}`
  2. for each subsystem in `self._persona.subsystems` (config order):
     `await self._loop.run_in_executor(None, sub.on_turn_completed, conversation, turn)`
     wrapped in per-subsystem try/except → `logger.error` + `AsyncTurnErrorEvent`, continue.
  3. diff archived episodes → for each newly archived episode, same per-subsystem
     executor call of `on_episode_archived(conversation, episode)`.
- `summarize(conversation, force)` (manual `/summarize` via `AsyncAgentLoop.summarize`):
  find the `"summarization"`-type subsystem in `persona.subsystems` and run
  `summarize_episode(conversation, force)` in executor; then fire `on_episode_archived`
  for newly archived episodes (same helper as above → factor into
  `_run_subsystem_hooks(conversation, turn=None)` helper).
- `Persona.summarization` field removed; `persona.py` `instantiate()` converts
  top-level `PersonaConfig.summarization` dict into a `{"type": "summarization", ...}`
  entry appended to the subsystems list (only if no summarization subsystem already
  listed explicitly).

### 7. EMS wiring — `src/bond/subsystems/ems/system.py`

- `on_turn_completed` → `self.preconsolidate_turns(conversation)`.
- `on_episode_archived` → `self.consolidate_entries(entries)` (stub stays a stub, but
  is now actually invoked).
- `extract_tasks` migrated to dogfood the new capability: build the task-list
  `Toolbox[TaskListContext]`, call
  `instruct.run(turns=fresh_turns, instruction=prompt, model=..., tools=toolbox,
  tool_context=context, max_iterations=iterations)`; EMS `from_config` resolves
  `provider.instruct(...)` instead of raw `chat_completions()` (keep a fallback?
  no — instruct is required, ValueError otherwise).

### 8. Tests

- New: `test/bond/capabilities/test_instruct.py` (protocol shape) and
  `test/bond/providers/general/test_instruct.py` (default impl: one-shot text,
  tool loop with budget respected, tool_context side effects, retries, failure
  propagation, chunked vs bulk strategy).
- New: `test/bond/subsystems/summarization/` — policy thresholds, force, archive +
  working-set update, hook triggers, auto-conversion of top-level config block.
- New/updated: `test/bond/behaviours/test_async_turn_subsystems.py` — extend to
  hooks: `on_turn_completed` called once with (conversation, turn) via executor,
  config order, `on_episode_archived` fires exactly for newly archived episodes,
  per-subsystem exception isolation, manual `/summarize` path.
- Migrate: summarization tests from `providers/general` → subsystem tests;
  `Persona(...)` constructor call sites in tests drop the `summarization=` kwarg
  (~10 files: test_skill, test_async_loop, tools tests, test_persona_managed_directories, ...);
  provider tests for `instruct()` instead of `summarization()`.
- `test_local.py` fixture already handles `_subsystem_type_registry`; extend for the
  new builtin registration.

### 9. Verification

- Full suite green via `.bond/scripts/run-tests.sh`; basedpyright over changed files
  (via throwaway pytest-subprocess helper as before, deleted afterwards) with zero
  new errors; grep confirms no remaining references to `SummarizationCapability`,
  `DefaultSummarizationCapability`, `Persona.summarization`, `Provider.summarization`.

## Task list

- [x] 1. `capabilities/instruct.py`: `InstructResult` + `InstructCapability` protocol (generic `run[T]`, forced `max_iterations`); delete `capabilities/summarization.py`
- [x] 2. `providers/general/instruct.py`: `DefaultInstructCapability(chat_completions, composer=None)` — no strategies; injected `InstructComposer` (default `markdown_composer`) builds the single starting message list, then one-shot completion or budgeted tool loop; 14 unit tests in `test/bond/providers/general/test_instruct.py` (composer default/custom for one-shot + tool loop, one-shot text/messages/context/options forwarding, empty-text + endpoint-error failures, tool loop side effects/budget/produced messages, tools-without-context ValueError); `ToolCallLoop.run` system_msg relaxed to `SystemMessage | None`; delete `providers/general/summarization.py` (deferred to task 3 cleanup)
- [x] 3. Provider protocol: `provider.py` `summarization()` → `instruct() -> InstructCapability | None`; `mistral.py`/`ollama.py` return `DefaultInstructCapability(chat_completions)` with default markdown composer; deleted `capabilities/summarization.py`, `providers/general/summarization.py`, `providers/general/summarization_fns.py`; `async_turn.summarize` stubbed (warn + None) until the subsystem is wired in task 5 — DEVIATION: legacy `summarize_episode` no longer exists on the protocol, `/summarize` is a no-op until task 5. ALSO DONE EARLY (was task 6): removed `Persona.summarization` field + `PersonaConfig.summarization` key + `instantiate()` wiring entirely — nothing consumed it anymore; old configs with a top-level `summarization` block load fine (pydantic ignores extra keys); removed the 13 `summarization=None` kwargs from test Persona(...) constructors
- [x] 4. `subsystems/base.py`: `on_turn_completed(conversation, turn)` / `on_episode_archived(conversation, episode)` added as default no-op hooks (TYPE_CHECKING-only `Turn`/`Episode` imports, no runtime bond imports preserved); 2 new tests in `test_base.py` (defaults are no-ops, overrides work); existing dummies unchanged (hooks have defaults)
- [x] 5. `subsystems/summarization/` (new `__init__.py` + `system.py`): `Summarization` subsystem with `SummarizationOptions{token_threshold, keep_turns, min_summarized_turns, model, model_options, prompt}` — flat, single options model (no nested `summary`, no `instruction`; fold extras into the prompt); `from_config` strips `type`/`provider`, validates options, resolves prompt via `resolve_prompts`, resolves provider → `provider.instruct()` (ValueError if missing); policy `summarize_episode(conversation, force)` moved from the old capability (threshold/keep/min checks, rolling `prefix_summary` as instruct `context`, working-set `update()`, `archive_turns(n, "", summary)`); `on_turn_completed` hook triggers it with per-call failure logging; `get_system_message_metadata` returns None; registered as builtin `"summarization"` in `runtime._register_builtin_subsystem_types`; 20 new tests in `test/bond/subsystems/summarization/test_system.py` + registration assertion in `test_persona_subsystems.py`
- [x] 6. `persona.py`: `Persona.summarization` + `PersonaConfig.summarization` removed (done together with task 3 — nothing consumed the field after the protocol rename; personas list `{"type": "summarization", ...}` explicitly in `subsystems`); 13 test kwargs removed
- [x] 7. `async_turn.py`: `run()` now calls `_fire_turn_completed_hooks(conversation, turn)` after add_turn/condense (replacing the old `summarize()` call) — snapshots the set of finished episode ids, runs `on_turn_completed` per subsystem in persona config order via `run_in_executor` with per-subsystem try/except isolation, then fires `on_episode_archived` for episodes that became finished since the snapshot (id-diff, NOT return-value based — `summarize_episode` returns `Success(0)` when nothing was archived). `summarize()` (manual `/summarize` path) finds the `Summarization` subsystem via isinstance, runs `summarize_episode(conversation, force)` in the executor, logs failures, fires archive hooks via the same snapshot diff, returns the Result (None + warning if no subsystem). 7 new tests in `test_async_turn_subsystems.py::TestLifecycleHooks` (config order, failure isolation, no-refire for already-finished, diff detection of mid-hook archive, manual summarize routing + archive hooks, missing subsystem → None, failure path). basedpyright clean on changed files (runtime.py:101 `_default_provider_types` protocol error is pre-existing, untouched)
- [x] 8. EMS: `extract_tasks` migrated to `InstructCapability` — `Ems(options, instruct)`, `from_config` resolves `provider.instruct(config, runtime)` (ValueError if None), tool loop now via `instruct.run(turns, prompt, model=..., tools=task_list_toolbox, tool_context=TaskListContext, max_iterations, max_retries)`; `ToolCallLoop`/`MarkdownRenderer`/manual message building removed; Failure logged, collected updates still returned. Hook wiring (`on_turn_completed` → `preconsolidate_turns`, `on_episode_archived` → `consolidate_entries`) SKIPPED per user — EMS is unfinished. 3 new tests in `TestExtractTasks` + from_config tests switched to `provider.instruct`
- [x] 9. Test migration: no `summarization=` kwargs remain in tests (removed with task 6); summarization tests live in `test/bond/subsystems/summarization/test_system.py`; `test_local.py` fixture/`_reinit` already save & clear `_subsystem_type_registry` (verified, no change needed); `/summarize` path verified end-to-end (cli/_interactive → async_loop.summarize → async_turn.summarize(force=True) → subsystem)
- [x] 10. Final verification: full suite 1078 passed; basedpyright clean over ALL changed files with NO filter — the runtime.py:101 error is gone (user fixed the root cause: `subsystem_metadata` was at the wrong position in the generation capability implementations). Whole-tree basedpyright still shows 9 pre-existing errors in untouched files (`conversation/cache/disk_mapped.py`, `tools/web/read_site.py` missing `trafilatura`); grep clean — no references to `capabilities/summarization`, `providers/general/summarization*`, `summarization_fns`, or `Persona.summarization` anywhere in src/ or test/
