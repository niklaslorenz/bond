# Feature plan: thought_condensation as a subsystem

## Overview

Migrate thought condensation from a persona-level capability
(`Persona.thought_condensation` / `Provider.thought_condensation()`) into its
own subsystem `ThoughtCondensation` (`type = "thought_condensation"`), following
the same pattern as the summarization subsystem: flat options model, `from_config`
resolving `provider.instruct(config, runtime)` (per-subsystem instruct — decided:
each subsystem instantiates its own capability from its provider, since the
capability carries endpoint+composer and the model is a per-`run()` argument),
and the actual work done in the `on_turn_completed` lifecycle hook.

Why: uniform subsystem model — persona config only has `generation`/`tts`/
`memory` + a `subsystems` list; `AsyncAgentTurn` no longer needs
capability-specific `_condense_thoughts` logic.

## Open questions / decisions

- **One shared instruct per persona vs. per-subsystem instances?**
  DECIDED: per-subsystem (`provider.instruct(config, runtime)` in each
  subsystem's `from_config`). The capability instance only carries
  (endpoint, composer); model/model_options are per-`run()` args, so model
  choice never requires a separate instance. Per-subsystem blocks can name
  different providers and pass capability-specific keys via their own config.
- **Ordering condensation vs. summarization**: both run in `on_turn_completed`;
  order = persona config order of the subsystem blocks. c4.json will list
  `thought_condensation` BEFORE `summarization` so condensed thoughts +
  adjusted token usage are what summarization sees/archives.
- **Mistral `prompt_cache_key` special-casing**: kept in spirit via
  `Mistral.instruct()` — a `MistralInstructCapability` subclass injects
  `model_options["prompt_cache_key"]` at `run()` time; if the caller didn't
  provide one, it defaults to a newly sampled `uuid4` (sampled once per
  `instruct()` call, i.e. per subsystem instance — replaces the old
  `str(hash(prompt))` key). Users can still set `model_options` explicitly in
  the subsystem config block to override.

## Design decisions

- New `src/bond/subsystems/thought_condensation/` (`__init__.py` + `system.py`):
  - `ThoughtCondensationOptions(BaseModel)`: `token_threshold: int`,
    `model: str`, `model_options: dict | None = None`, `prompt: str`
    (`{PROMPT:...}` resolved via `resolve_prompts` in `from_config`). Flat, like
    `SummarizationOptions`.
  - `ThoughtCondensation(Subsystem)`, `type = "thought_condensation"`;
    `__init__(options, instruct: InstructCapability)`.
  - `from_config(config, runtime)`: strip `type`/`provider`, validate options,
    resolve prompt, `provider = runtime.get_provider(config["provider"])`
    (ValueError if missing), `instruct = provider.instruct(config, runtime)`
    (ValueError if None) — same shape as `Summarization.from_config`.
  - `condense_thoughts(conversation, turn, force=False) -> Result[str | None, str]`
    — policy moved from `DefaultThoughtCondensationCapability.condense_thoughts`:
    - last turn must exist and have content, else `Success(None)`
    - collect `ThinkChunk` text from `turn.assistant_response.message.content`;
      `thought_token_estimate = len(thoughts) // 4`; skip if below
      `token_threshold` and not forced → `Success(None)`
    - call `self._instruct.run([], prompt, model=..., model_options=...,
      context=thoughts)` — one-shot; the thoughts go in as `context` (the
      default `markdown_composer` emits `[UserMessage(context), UserMessage(instruction)]`,
      which matches the old `[UserMessage(thoughts)] + SystemMessage(prompt)` shape)
    - empty condensate → `Failure`; on success set
      `turn.assistant_response.condensed_thoughts = condensate` and adjust
      `turn.usage` (completion_tokens scaled by compression ratio, total_tokens
      adjusted accordingly) — the usage adjustment is policy, so it stays in the
      subsystem
  - `on_turn_completed(conversation, turn)`: calls `condense_thoughts`, logs
    Failure as warning (never raises — hook isolation also catches, but log here
    like Summarization does)
  - `get_system_message_metadata` → None
  - registered as builtin `"thought_condensation"` in
    `runtime._register_builtin_subsystem_types`
- `async_turn.py`: remove `_condense_thoughts()` and its call in `run()` (the
  `message.condensed_thoughts = ...` line there was redundant — the capability
  already sets it on the message); `run()` just does add_turn →
  `_fire_turn_completed_hooks(conversation, turn)`. Turn status label
  "Summarizing" → something generic like "Post-processing".
- `persona.py`: remove `Persona.thought_condensation` field,
  `PersonaConfig.thought_condensation` key and the `instantiate()` wiring
  (`_get_provider(self.thought_condensation, ...)` block).
- Provider protocol: remove `Provider.thought_condensation()` from
  `providers/provider.py`; remove `thought_condensation()` from
  `providers/mistral/mistral.py` and `providers/ollama/ollama.py`; delete
  `capabilities/thought_condensation.py`,
  `providers/general/thought_condensation.py`,
  `providers/mistral/thought_condensation.py`.
- `~/.config/bond/personas/c4.json`: move the top-level `"thought_condensation"`
  block into `"subsystems"` as
  `{"type": "thought_condensation", "provider": "mistral", "model": "mistral-small-latest", "prompt": "{PROMPT:mistral-small/condense_thoughts}", "token_threshold": 1000}`
  listed BEFORE the summarization entry.
- Tests: 12 `thought_condensation=None` kwargs in Persona(...) constructors
  removed (test_async_turn_subsystems, test_persona_managed_directories,
  test_async_loop x2, test_tree x2, test_managed_dir_tools, test_fs_access,
  test_hard_denied_strace, test_hard_denied_dirs, test_skill_tools, test_skill x3);
  new `test/bond/subsystems/thought_condensation/test_system.py` covering
  from_config (ok / missing provider / no instruct / bad options), policy
  (no last turn, no content, below threshold, forced, empty thoughts,
  success sets condensed_thoughts + usage adjustment, instruct failure,
  empty text failure), hook logging, builtin registration in
  test_persona_subsystems.py.

## Task list

- [x] 1. `subsystems/thought_condensation/` (`__init__.py` + `system.py`): options model, `ThoughtCondensation` subsystem with `from_config` (provider → `instruct`), `condense_thoughts` policy via one-shot `instruct.run` (thoughts as `context`), usage adjustment, `on_turn_completed` hook, `get_system_message_metadata` → None; registered builtin `"thought_condensation"` in `runtime._register_builtin_subsystem_types`; tests in `test/bond/subsystems/thought_condensation/test_system.py` + registration assertion in `test_persona_subsystems.py`. Plus `providers/mistral/instruct.py` (`MistralInstructCapability`: uuid4 `prompt_cache_key` default, explicit preserved) wired into `Mistral.instruct()`, tests in `test/bond/providers/mistral/test_instruct.py`. 34 tests pass.
- [x] 2. `async_turn.py`: `_condense_thoughts` + call + redundant `message.condensed_thoughts` assignment removed; `run()` now just add_turn → `_fire_turn_completed_hooks`. Turn status `"Summarizing"` → `"Post-processing"`; `LoopStatus` keeps being a superset of `TurnStatus` (verified: `AsyncAgentLoop._on_turn_status_update` assigns turn status verbatim into loop status) — `"Post-processing"` added there, dead `"Summarizing"` removed. TUI/CLI only special-case Idle/Stopped, rest is displayed raw. 61 behaviour+tui tests pass.
- [x] 3. `persona.py`: `Persona.thought_condensation` field, `PersonaConfig.thought_condensation` key, import and `instantiate()` wiring removed. All 13 `thought_condensation=None` test kwargs removed (one patch per file, after a mangled multi-block patch corrupted 7 test files — restored from git and redone). Added `__init__.py` to `test/bond/subsystems/thought_condensation/` and `test/bond/providers/mistral/` to avoid test-module name clashes. Full suite: 1100 passed.
- [x] 4. Providers: `Provider.thought_condensation()` removed from `provider.py` protocol (with import), `thought_condensation()` removed from `mistral.py` and `ollama.py`; deleted `capabilities/thought_condensation.py`, `providers/general/thought_condensation.py`, `providers/mistral/thought_condensation.py`. (mistral.py got mangled by an empty-REPLACE multi-block patch — recreated cleanly; lesson learned: no empty REPLACE blocks.) Grep clean: only the new subsystem references remain. Full suite: 1100 passed.
- [x] 5. `~/.config/bond/personas/c4.json`: `thought_condensation` block moved into `subsystems` as the FIRST entry (before `summarization`), top-level key removed. Validated via throwaway test (since deleted): parses as `PersonaConfig`, no top-level key, `subsystems == [thought_condensation, summarization]`, both build via `from_config` with threshold 1000 / mistral-small-latest intact.
- [x] 6. Final verification: grep clean for removed symbols (only new subsystem refs remain); full suite 1100 passed. basedpyright not runnable from here (no shell / no typecheck script in `.bond/scripts/`) — please run it + the formatter on your side.
