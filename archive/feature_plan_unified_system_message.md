# Feature plan: unify system-message building across generate & instruct (`feature_plan_unified_system_message.md`)

Resolves the FUTURE REFINEMENT note in `archive/feature_plan_ems_events.md` (lines 36-45):
context-block rendering moves out of subsystems and into the provider layer, by reusing
`SystemMessageBuilder` for the instruct capability and dropping the instruct composers.

## Overview

Today there are two parallel mechanisms for getting structured context into a prompt:

- **generate path**: subsystems emit `SystemMessageMetadata` blocks; `AsyncAgentTurn`
  collects them and passes them to `GenerationCapability.generate(..., subsystem_metadata=...)`;
  `DefaultSystemMessageBuilder.render_system_message(conversation, prompt, subsystem_metadata)`
  renders everything — including conversation features (working set, skills, managed dirs,
  prefix summary) that it derives from the `Conversation` itself.
- **instruct path**: `InstructCapability.run(..., context: str | None)` takes a plain string;
  an injected `InstructComposer` (`system_instruction_markdown_composer` for Mistral) pastes it
  into a system message. EMS renders its own XML (`_render_task_list` / `_render_task_updates`)
  subsystem-side.

Target state:

- `SystemMessageBuilder.render_system_message(prompt, metadata)` — **no `Conversation`**. It is a
  pure renderer: `prompt + "\n\n" + "\n".join(sections)`, each metadata block rendered as an XML
  section where the **title is the parent tag of every other field** (no `<content>` wrapper):
  `<{title}>{dict_to_xml(model_dump(exclude={"title"}))}</{title}>`, i.e.
  `<task-list><reliability>…</reliability><source>…</source><task-list><item index="0">…</item></task-list></task-list>`.
- The conversation features move to the caller: `AsyncAgentTurn._prompt_response` assembles the
  full metadata list (feature blocks + subsystem blocks) via a new helper in
  `conversation/metadata.py` (moved there post-implementation so subsystems can
  import it too) and passes it as `metadata=` to `generate()`.
- The instruct capability reuses the same builder: composers are deleted;
  `DefaultInstructCapability` takes a `SystemMessageBuilder` + a turn renderer
  (`MarkdownRenderer(condensed=True, ...)`), builds
  `system = builder.render_system_message(instruction, context)` and
  `messages = [UserMessage(rendered_turns)]`, and passes `system` through the endpoint's existing
  `system_message` parameter (both Mistral and Ollama endpoints already prepend it →
  **wire-identical** to today).
- `run()` loses `model` / `model_options` — they move into the capability constructor via an
  options object (`DefaultInstructOptions` / `MistralInstructOptions`).
- `context` becomes blocks-only: `Sequence[SystemMessageMetadata] | None`. No raw strings.

## Decisions (from user)

1. **No raw string context** on `InstructCapability.run` — `context: Sequence[SystemMessageMetadata] | None` only.
   Summarization passes `context=[TextMetadata(title="previous-context", source="model generated", trust_level="imperfect", text=prefix_summary)]`,
   thought condensation passes `context=[TextMetadata(title="thoughts", ..., text=thoughts)]`.
2. **Remove `ConversationFeatures` / `conversation_features` from `PersonaConfig`** (dead leftover).
   Feature inclusion flags are hardcoded in `AsyncAgentTurn`'s helper to match what both providers
   configure today: `prefix_summary`, `skills`, `managed_directories` = on; `working_set` = off.
3. **Deleted `tool_loop_runner.py` and `summarizer.py`** (leftovers, unused in `src/`) — done
   post-implementation: both files removed from `providers/general/util/`, `util/__init__.py`
   exports cleaned, and the orphaned `test_tool_loop_runner.py` deleted with them.
4. **Rename `subsystem_metadata` → `metadata`** on `GenerationCapability.generate` (it now carries
   feature blocks too).
5. **`model` / `model_options` move from `run()` to the constructor**: `run()` keeps
   `turns, instruction, context, tools, tool_context, max_iterations, max_retries`.
   `MistralInstructOptions` gains `model: str` + `model_options: dict`; `Mistral.instruct()` validates
   the config dict into the options and passes the options object to the constructor.
   `MistralInstructCapability` is renamed to **`MistralInstruct`**. Same for the general
   `DefaultInstructOptions` / `DefaultInstructCapability` (Ollama path).
   Consequence: per-step model config in subsystems moves into the provider `instruct` config block
   (`ExtractionOptions` / `SummarizationOptions` / `ThoughtCondensationOptions` drop `model` /
   `model_options`; the raw config dict still flows to `provider.instruct(...)`, so e.g.
   `"instruct": {"provider": "mistral", "model": "mistral-small", "model_options": {...}, "include_turn_ids": true}`).

## Design decisions

- **Structured payload subclasses — no `raw_content`, no escape hatch.** Every context block is a
  `SystemMessageMetadata` subclass with typed payload fields; the builder renders all of them through
  one generic path: the section tag is the block's `title` (sanitized), and **all remaining fields —
  `reliability`, `source`, and the payload fields — are injected directly as its children** via
  `dict_to_xml(model_dump(mode="json", exclude={"title"}))` (which escapes text). There is no
  `<content>` sub-tag, so a payload that is a list renders as repeated `<item index="N">` elements
  directly under the section tag. Block types:
  - `TextMetadata(SystemMessageMetadata)` with `text: str` — lives in `capabilities/types.py`, shared by
    the generate path (`previous-context`) and the instruct path (summarization's `previous-context`,
    thought condensation's `thoughts`).
  - Feature blocks in the new `src/bond/conversation/metadata.py` (originally
    `behaviours/conversation_features.py`, moved so subsystems can use it too):
    `AvailableSkillsMetadata(skills: list[SkillSummary], note: str)` (the "use the load_skill tool…"
    footer becomes the `note` payload field),
    `ActiveSkillsMetadata(skills: list[ActiveSkill])` with `ActiveSkill(name, description, instructions)`
    (replaces the raw `render_skill_md` SKILL.md text — instructions render as escaped `<instructions>` text),
    `ManagedDirectoriesMetadata(directories: list[ManagedDirectory])`.
  - `EmsSystemMessageMetadata` stays in `ems/system.py`; new `TaskUpdatesMetadata(updates: list[TaskListItem])` there too.
  - **Consequence:** the generate-path system prompt is *not* byte-identical anymore (e.g. active skills
    render as `<skill><name>…</name><instructions>…</instructions></skill>` instead of SKILL.md
    frontmatter; prefix summary renders as `<text>…</text>`). One-time KV-cache prefix bust — accepted.
- **New module `src/bond/conversation/metadata.py`** (moved from
  `behaviours/conversation_features.py` after implementation — subsystems may want to
  reuse the blocks/helpers):
  `extract_conversation_metadata(conversation, persona, runtime, subsystem_metadata) -> list[SystemMessageMetadata]`
  assembles blocks in today's section order — subsystem blocks +
  [available-skills?] + [active-skills?] + [managed-directories?] + [previous-context?].
  No provider imports → no cycles. Per decision 2 the working set stays off — after the
  move the `WorkingSetMetadata` block was dropped entirely (not emitted, not defined).
- **`capabilities/types.py`**: `SystemMessageBuilder.render_system_message(prompt: str | None, metadata: Sequence[SystemMessageMetadata] | None = None) -> SystemMessage | None`
  (drops the `Conversation` param; ABC docstrings updated).
- **`default_system_message_builder.py`**: stripped to a stateless pure renderer — no include flags,
  no `runtime`, no conversation logic, no special cases. `DefaultSystemMessageBuilder()` renders
  `prompt + "\n\n" + sections`, where each block is
  `<{title}>{dict_to_xml(block.model_dump(mode="json", exclude={"title"}))}</{title}>`
  (title sanitized via `sanitize_tag_name`; reliability/source/payload all land directly under the
  section tag). Provider-specific builders remain possible (that's the provider hook the refinement
  note wanted).
- **`capabilities/instruct.py` protocol**: `run(turns, instruction, *, context=None, tools=None, tool_context=None, max_iterations=1, max_retries=3)`.
- **`providers/general/instruct.py`**: delete `InstructComposer`, `markdown_composer`,
  `system_instruction_markdown_composer`. New `DefaultInstructOptions(BaseModel)` with
  `model: str`, `model_options: dict[str, Any] = {}`. New constructor:
  `DefaultInstructCapability(chat_completions, options, system_message_builder=None, turn_renderer=None)`
  (defaults: `DefaultSystemMessageBuilder()`, `MarkdownRenderer(condensed=True)`).
  `run()` builds the system message via the builder with `context` blocks and
  `message_list = [UserMessage.with_content("\n".join(renderer.render_turn(t) for t in turns))]`;
  one-shot passes `system_message` to `chat_completion(...)` (instead of `None`); the tool loop
  already takes `system_msg` separately (`ToolCallLoop.run` unchanged).
- **`providers/mistral/instruct.py`**: `MistralInstructOptions(BaseModel)` with
  `model: str`, `model_options: dict = {}`, `include_turn_ids: bool = False` (extra config keys ignored).
  `MistralInstruct(DefaultInstructCapability)` constructor takes `(chat_completions, options,
  system_message_builder=None, turn_renderer=None)` and injects the uuid4 `prompt_cache_key` into a
  **copied** `model_options` (per-instance, shared across calls of that subsystem — current behavior);
  `run()` is inherited unchanged. `include_turn_ids` no longer touches a composer — it lives on the
  `MarkdownRenderer` built in `Mistral.instruct()`.
- **Provider wiring**: `Mistral.instruct(config, runtime)` → validate `MistralInstructOptions` →
  `MistralInstruct(chat_completions(), options, DefaultSystemMessageBuilder(), MarkdownRenderer(condensed=True, include_turn_ids=options.include_turn_ids))`.
  `Ollama.instruct(config, runtime)` → `DefaultInstructCapability(chat_completions(), DefaultInstructOptions.model_validate(config))`.
  `Mistral.generation()` / `Ollama.generation()` construct `DefaultSystemMessageBuilder()` with no args.
- **Generation capabilities**: `DefaultGenerationCapability.generate` / `MistralGeneration.generate` /
  the `GenerationCapability` protocol rename `subsystem_metadata` → `metadata` and call
  `render_system_message(self._options.system_prompt, metadata)`.
- **`AsyncAgentTurn._prompt_response`**: collects subsystem metadata as today, then
  `metadata = extract_conversation_metadata(conversation, self._persona, self._runtime, subsystem_metadata)`
  and passes `metadata` to `generate(...)`.
- **EMS (`subsystems/ems/system.py`)**: delete `_render_task_list`, `_render_task_updates` and the
  `dict_to_xml` import — no subsystem-side rendering anymore.
  `extract_tasks` passes `context=[ems_meta_block] if task_list else None` where the block is the
  existing `EmsSystemMessageMetadata(title="task-list", source="self-maintained", trust_level="imperfect", task_list=...)`.
  `extract_events` passes a new `TaskUpdatesMetadata(SystemMessageMetadata)` block
  (`title="task-updates"`, payload field `updates: list[TaskListItem]`) or `None` when empty.
  `ExtractionOptions` keeps `prompt` / `iterations`, drops `model` / `model_options`
  (model now comes from the `instruct` config block).
- **Summarization**: `SummarizationOptions` drops `model` / `model_options` (still in the raw config
  dict → flows to `provider.instruct`). `run(..., context=[TextMetadata(title="previous-context", source="model generated", trust_level="imperfect", text=prefix_summary)] if prefix_summary else None)`.
- **Thought condensation**: same shape — `ThoughtCondensationOptions` drops model fields;
  `context=[TextMetadata(title="thoughts", source="model generated", trust_level="imperfect", text=thoughts)]`.
- **Leftovers** (`providers/general/util/tool_loop_runner.py`, `summarizer.py`): deleted entirely
  post-implementation (files + orphaned `test_tool_loop_runner.py`).
- **Instruct prompt format changes** (intended, decision 1): the system message is now
  `instruction + "\n\n" + XML sections` instead of `instruction + "\n\n# Additional Context:\n<xml string>`.
  The EMS extraction context gains the section wrapper with `reliability`/`source` as direct children —
  uniform with the generate path.

## Task list

- [x] `capabilities/types.py`: add `TextMetadata(SystemMessageMetadata)` with `text: str`; `SystemMessageBuilder.render_system_message(prompt, metadata)` (drop `Conversation`); docstring updates (`subsystems/base.py` too)
- [x] `capabilities/generation.py`, `providers/general/generation.py`, `providers/mistral/generation.py`: rename `subsystem_metadata` → `metadata`; builder call `render_system_message(system_prompt, metadata)`
- [x] `default_system_message_builder.py`: strip to pure generic renderer (one `dict_to_xml` path for every block, no special cases)
- [x] New `src/bond/conversation/metadata.py` (moved from `behaviours/conversation_features.py`) with payload block types (`AvailableSkillsMetadata`, `ActiveSkillsMetadata`, `ManagedDirectoriesMetadata`) + `extract_conversation_metadata(...)` helper (prefix_summary/skills/managed_directories on, working_set off — block dropped in the move)
- [x] `behaviours/async_turn.py`: `_prompt_response` builds the full metadata list via the helper and passes `metadata=` to `generate()`
- [x] `persona.py`: remove `ConversationFeatures` and the `conversation_features` field
- [x] `capabilities/instruct.py`: `run()` drops `model`/`model_options`; `context: Sequence[SystemMessageMetadata] | None`; docstring updates
- [x] `providers/general/instruct.py`: delete composers + `InstructComposer`; `DefaultInstructOptions`; new `DefaultInstructCapability` constructor `(chat_completions, options, system_message_builder=None, turn_renderer=None)`; `run()` builds system via builder + single user message, passes `system_message` to endpoint/tool loop
- [x] `providers/mistral/instruct.py`: `MistralInstructOptions(model, model_options, include_turn_ids)`; rename to `MistralInstruct`; cache key injected into copied options in constructor; `run` inherited
- [x] `providers/mistral/mistral.py` + `providers/ollama/ollama.py`: `instruct()` wires options + `DefaultSystemMessageBuilder()` + `MarkdownRenderer(condensed=True, include_turn_ids=...)`; `generation()` uses flag-less `DefaultSystemMessageBuilder()`
- [x] EMS: remove `_render_task_list`/`_render_task_updates` + `dict_to_xml` import; `TaskUpdatesMetadata` block; `context=[...]` blocks in `extract_tasks`/`extract_events`; `ExtractionOptions` without model fields
- [x] Summarization + thought condensation: drop model fields from options; wrap prefix summary / thoughts in `TextMetadata` blocks
- [x] Leftovers: `tool_loop_runner.py` / `summarizer.py` deleted (src + orphaned test)
- [x] Tests: `test_types.py` (builder signature + `TextMetadata`), rewrite `test_default_system_message_builder.py` (pure generic renderer) and move feature tests to new `test/bond/conversation/test_metadata.py` (payload block types + assembly order), ~~rewrite general + mistral `test_instruct.py`~~ ✅ done (26 tests green), EMS/summarization/thought-condensation tests (block context, options without model), `test_async_turn_subsystems.py` (metadata assembly), generation tests (renamed param)
- [x] Full suite green (1066 passed)
- [ ] Notes: mark the FUTURE REFINEMENT in `archive/feature_plan_ems_events.md` as resolved (pointer to this plan); FFM decision entry; manual follow-up on your side: `c4.json` `instruct` block gains `model`/`model_options` (extract_* blocks lose them)

## Not in scope

- `consolidate_entries` semantics (still a stub, separate topic).
- Persona `c4.json` + prompt files under `~/.config/bond/prompts/` — manual follow-up on your side
  (now also: `instruct` block needs `model`/`model_options`).
- Per-turn (`on_turn_completed`) EMS processing — separate follow-up.
