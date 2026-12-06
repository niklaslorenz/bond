# Feature plan: subsystem metadata in system messages

## Overview

Subsystems (first one: EMS with its task list) need to inject data into the
agent's system message. Instead of hardcoding more sections into
`DefaultSystemMessageBuilder`, we introduce a generic mechanism:

- A `SystemMessageMetadata` model (title / source / trust_level) that a
  subsystem produces for a conversation.
- An abstract `Subsystem` class with
  `get_system_message_metadata(conversation) -> SystemMessageMetadata | None`.
- `SystemMessageBuilder.render_system_message(...)` and
  `GenerationCapability.generate(...)` gain an optional
  `subsystem_metadata: list[SystemMessageMetadata] | None = None` parameter.
- Subsystems are **persona-driven**: `PersonaConfig.subsystems` holds config
  blocks (e.g. `{"type": "ems"}`), `PersonaConfig.instantiate()` builds the
  `list[Subsystem]` onto `Persona.subsystems` via a runtime registry, and
  `AsyncAgentTurn` (which already holds the persona) collects the metadata
  list on every generation and threads it down: turn → generation → builder.
- `DefaultSystemMessageBuilder` renders each metadata entry as an XML section
  (same style as the existing working-set / task-list sections), serializing
  the model's remaining fields via `model_dump()` → dict-to-XML helper.

EMS becomes an `Ems(Subsystem)` whose metadata subclass carries the
task list.

## Open questions / decisions

Asked/decided while planning (recommendations in **bold**):

1. **Legacy `include_task_list` block in the builder?** **Decided: remove it
   in this change**, along with the now-unused `render_tasklist_as_unicode`
   flag — the EMS subsystem renders the `<task-list>` section via metadata
   now. The task-list tests in `test_default_system_message_builder.py` are
   migrated to pass subsystem metadata instead of using the flag.
2. **Content shape for EMS metadata?** **Decided: raw payload, no
   special-casing.** `EmsSystemMessageMetadata` carries the raw
   `list[TaskListItem]` as its `task_list` field; the renderer just
   serializes `model_dump(mode="json")` → `dict_to_xml`. Any subsystem can
   attach arbitrary BaseModel payloads and the renderer decides how to
   handle them generically.
3. **Where does the subsystem list come from?** **Decided: persona-driven
   (user decision).** `PersonaConfig` gains `subsystems: list[dict[str, Any]]`
   (config blocks with a `"type"` discriminator, e.g. `{"type": "ems"}`,
   mirroring how `generation`/`summarization` blocks work). A
   `NamedEntryRegistry[Type[Subsystem]]` on `BondRuntime` resolves types;
   `PersonaConfig.instantiate()` builds the subsystems onto
   `Persona.subsystems: list[Subsystem]`. `AsyncAgentTurn` already holds
   `self._persona`, so it reads `persona.subsystems` directly — **no loop /
   turn constructor params, no CLI/TUI changes**. Persona switches rebuild
   the persona in `_reconcile_state()`, so subsystems are fresh per persona.
   EMS options/endpoint wiring inside `from_config` is still the "not fully
   implemented yet" part.
- **Follow-up (not in this change):** remove `ConversationFeatures` /
  `PersonaConfig.conversation_features` (`task_list`/`working_set` flags)
  completely — unused since the builder rewrite.
4. **Should summarization / tool-loop-runner system messages also get
   subsystem metadata?** **No for now** — they call `render_system_message`
   without the new arg (default `None`). The EMS internal extraction loop in
   particular should not see the task list it maintains.
5. **`trust_level` type?** **Decided: free-form string.** Each subsystem
   describes its reliability as detailed as it sees fit ("imperfect",
   "trusted", or something more specific). Could become a Literal later
   without breaking the rendering.
   Naming note: pydantic v2 uses `model_dump()`, not `object_dump()` (v1);
   we use `model_dump(mode="json")` so datetimes/uuids become strings.

## Design decisions

### 1. `SystemMessageMetadata` in `src/bond/capabilities/types.py` (next to `SystemMessageBuilder`)

```python
class SystemMessageMetadata(BaseModel):
    title: str        # used as the XML section tag, e.g. "task-list"
    source: str       # -> <source> tag
    trust_level: str  # -> <reliability> tag, free-form per subsystem
```

- **Why here (decided with the user):** cohesion — `SystemMessageBuilder`
  lives here, so the metadata it consumes does too. Import-cycle safety is
  preserved by keeping `subsystems/__init__.py` and `subsystems/ems/__init__.py`
  empty: `capabilities/types.py` → `conversation/*` → `subsystems/ems/types.py`
  (leaf) never loops back into `capabilities`.
- Subclasses add payload fields, e.g. `task_list: list[TaskListItem]`.
- The builder renders the section as:
  `<{title}>` + `<reliability>{trust_level}</reliability>` +
  `<source>{source}</source>` + `<content>` + dict_to_xml(payload) +
  `</{title}>`, where payload =
  `md.model_dump(mode="json", exclude={"title", "source", "trust_level"})`.
  This mirrors the existing sections' shape (`<task-list>` stays `<task-list>`).
  Payload dict keys become tag names via `sanitize_tag_name` (snake_case →
  kebab-case: `task_list` → `<task-list>`, `last_update` → `<last-update>`;
  invalid chars → `-`).

### 2. dict→XML helper — `src/bond/providers/general/util/xml_serializer.py` (new)

`dict_to_xml(data: dict[str, Any]) -> str`:

- dict → nested elements, key = tag name (sanitized to a valid XML name)
- list → repeated `<item index="N">` elements (matches the existing
  working-set `<item index=0>` style)
- str/int/float/bool → text content, escaped via `xml.sax.saxutils.escape`
- `None` → element omitted
- Uses only the stdlib; no new dependency.

### 3. `Subsystem` ABC — `src/bond/subsystems/base.py` (new)

```python
class Subsystem(ABC):
    type: ClassVar[str]  # discriminator for the runtime registry, e.g. "ems"

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any], runtime: "BondRuntime") -> "Subsystem": ...

    @abstractmethod
    def get_system_message_metadata(
        self, conversation: "Conversation"
    ) -> SystemMessageMetadata | None: ...
```

- `Conversation` imported under `TYPE_CHECKING` + `from __future__ import
  annotations` so `subsystems/base.py` has no runtime bond imports besides
  the leaf metadata module (no cycles). `BondRuntime` also TYPE_CHECKING.
- `from_config` mirrors the `Provider` pattern: classmethod taking the raw
  config dict + runtime (runtime may be unused for now — EMS options/endpoint
  wiring is a follow-up).
- Returns `None` when the subsystem has nothing to contribute (e.g. empty
  task list) — the loop filters those out.
- Also add `src/bond/subsystems/__init__.py` (currently missing; setuptools
  `packages.find` needs it — editable install currently masks this). It must
  stay EMPTY (no re-exports) — see risks.

### 3b. Persona-driven subsystem construction — `persona.py` + `runtime.py`

- `PersonaConfig.subsystems: list[dict[str, Any]] = Field(default_factory=list)`
  — config blocks like `{"type": "ems", ...}` (same shape as the
  `generation` block). Old persona JSON without the key validates fine.
- `BondRuntime` gains `_subsystem_type_registry: NamedEntryRegistry[Type[Subsystem]]`
  + public `subsystem_type_registry` property + `build_subsystems(configs: list[dict]) -> list[Subsystem]`
  (unknown/missing `type` → `ValueError` listing valid names, same style as
  provider loading). Builtin types registered in
  `_register_builtin_subsystem_types()` with a **lazy import** of
  `bond.subsystems.ems.system` inside the method (avoids load-time cycles;
  `runtime.py` already imports providers eagerly, but ems.system pulls in
  providers.general.util — keep it lazy to be safe).
- `Persona` dataclass gains `subsystems: list[Subsystem] = field(default_factory=list)`;
  `PersonaConfig.instantiate()` passes `runtime.build_subsystems(self.subsystems)`.
- Cycle check (verified): `persona.py` → `subsystems.base` (runtime import OK:
  base → capabilities.types → conversation/* → subsystems.ems.types leaf;
  `conversation.conversation` does NOT import persona at runtime, only stores
  the id string) — no loop. `runtime.py` → `persona.py` already exists.

### 4. Signature changes (all new params optional, default `None` → fully backward compatible)

- `capabilities/types.py` — `SystemMessageBuilder.render_system_message(
  self, conversation, prompt, subsystem_metadata: list[SystemMessageMetadata] | None = None)`
- `capabilities/generation.py` — `GenerationCapability.generate(...,
  subsystem_metadata: list[SystemMessageMetadata] | None = None)`
- Implementations to update:
  - `providers/general/util/default_system_message_builder.py` — accept param,
    render one section per metadata entry (placed where the task-list section
    is now: after working-set, before skills/managed-dirs/previous-context).
  - `providers/general/generation.py` — `DefaultGenerationCapability.generate`
    accepts and forwards to the builder.
  - `providers/mistral/generation.py` — `MistralGeneration.generate` accepts
    and forwards to `super().generate(...)`.
- Test mocks to update (signature hygiene; basedpyright basic will flag
  incompatible overrides): `test/bond/capabilities/test_types.py`
  (`SimpleSystemMessageBuilder`), `test/bond/providers/general/util/
  test_tool_loop_runner.py` (`MockSystemMessageBuilder`).
- All ~60 existing `render_system_message(conv, prompt)` calls in
  `test_default_system_message_builder.py` keep working unchanged thanks to
  the default.

### 5. EMS side — `src/bond/subsystems/ems/system.py`

- `EmsSystemMessageMetadata(SystemMessageMetadata)` with
  `task_list: list[TaskListItem]`. Lives in `system.py` (NOT `types.py` —
  `types.py` is imported by `conversation/types.py` and must stay leaf-ish;
  `system.py` already imports conversation).
- Rename `EpisodicMemorySubsystem` → `Ems(Subsystem)` (nothing
  references it yet, safe rename) with `type: ClassVar[str] = "ems"` and
  `from_config(cls, config, runtime)` (ignores extra options for now),
  and implement:

  ```python
  def get_system_message_metadata(self, conversation) -> SystemMessageMetadata | None:
      ems = conversation.metadata.ems
      if ems is None or not ems.task_list:
          return None
      return EmsSystemMessageMetadata(
          title="task-list", source="self-maintained",
          trust_level="imperfect", task_list=ems.task_list,
      )
  ```

  (`title`/`source`/`trust_level` reuse the exact strings the legacy
  task-list section renders today.)

### 6. Threading through the turn — `behaviours/async_turn.py` only

- No `AsyncAgentLoop` / `AsyncAgentTurn` constructor changes: the turn reads
  `self._persona.subsystems` (persona-driven, see 3b).
- In `_prompt_response`, collect fresh metadata **per generation call** (so
  tool calls mid-turn see updated state, e.g. an updated task list):

  ```python
  subsystem_metadata = [
      md for s in self._persona.subsystems
      if (md := s.get_system_message_metadata(conversation)) is not None
  ]
  response = await self._loop.run_in_executor(
      None,
      functools.partial(self._generation.generate, subsystem_metadata=subsystem_metadata),
      conversation, triggers, insert_chunk if self._stream else None, tools,
  )
  ```

  (`run_in_executor` passes positional args only → `functools.partial` for
  the kwarg.)
- Entry points (`cli/ask.py`, `cli/_interactive.py`, `tui/main.py`) need no
  change — they already go through `runtime.get_persona(...).instantiate()`.

## Potential issues / risks (evaluated)

1. **Import cycles** — solved by keeping `subsystems/__init__.py` and
   `subsystems/ems/__init__.py` empty (they must NOT re-export `base`/`system`,
   which import `capabilities.types`); the `Subsystem` ABC uses `TYPE_CHECKING`
   for `Conversation`. `subsystems/ems/types.py` must stay free of
   `capabilities` imports (it feeds `conversation/types.py`).
2. **XML safety** — task descriptions can contain `<`, `&`, quotes → all
   text escaped via `xml.sax.saxutils.escape`; tag names sanitized. `title`
   becomes a tag, so it must be a valid XML name (`task-list` is valid —
   hyphens allowed after the first char).
3. **Non-JSON scalars in payloads** — `model_dump(mode="json")` turns
   `UtcDateTime` into an ISO string and uuid into str (both already have
   serializers / json-mode support).
4. **Duplicate sections** — resolved: the legacy `include_task_list` block
   (and `render_tasklist_as_unicode`) is removed in this same change, so
   `<task-list>` is rendered only via subsystem metadata.
5. **Protocol/ABC signature drift** — Python won't enforce the new param on
   old subclasses at runtime, but basedpyright (basic) flags incompatible
   overrides → update the two test mocks and both generation impls in the
   same change.
6. **Metadata freshness** — collected per `generate()` call, not per turn,
   so mid-turn tool-call iterations see current subsystem state. Slight
   cost: subsystem method runs once per LLM call — trivial for EMS.
7. **Packaging** — add `src/bond/subsystems/__init__.py`.
8. **Summarization paths** — unchanged (default `None`); EMS's internal
   extraction loop (`ToolLoopRunner`) deliberately does not see the task
   list it maintains.
9. **`trust_level` vocabulary** — free-form strings for now ("imperfect",
   "trusted", …) as requested; can become a `Literal` enum later without
   breaking the rendering.

## Task list

- [x] 1. Add `SystemMessageMetadata(BaseModel)` (title/source/trust_level) to `src/bond/capabilities/types.py`, next to `SystemMessageBuilder` (moved from a leaf module per user decision; `subsystems/__init__.py` must stay empty to avoid cycles)
- [x] 2. Create `src/bond/providers/general/util/xml_serializer.py` with `dict_to_xml()` (nested dicts, lists as `<item index="N">`, escaping, None-skipping) + unit tests in `test/bond/providers/general/util/test_xml_serializer.py`
- [x] 3. Create `src/bond/subsystems/__init__.py` (EMPTY — must not re-export base/system, or `capabilities/types.py` → conversation → subsystems.ems.types would cycle) and `src/bond/subsystems/base.py` with the `Subsystem` ABC (+ tests in `test/bond/subsystems/test_base.py`: can't instantiate ABC / incomplete subclass, concrete subclass works, None allowed)
- [x] 4. Extend `SystemMessageBuilder.render_system_message` in `capabilities/types.py` with `subsystem_metadata: list[SystemMessageMetadata] | None = None`
- [x] 5. Implement generic metadata-section rendering in `DefaultSystemMessageBuilder` (`_render_subsystem_metadata_section`, placed after working-set; header tags reliability/source escaped; content = `dict_to_xml(model_dump(mode="json", exclude={"title","source","trust_level"}))`, wrapper tag = sanitized title); tests in `test_default_system_message_builder.py` (`TestRenderSystemMessageSubsystemMetadata`: multi-section order, placement vs working-set/skills, payload+header escaping, title sanitization, None/empty default)
- [x] 5b. Removed the legacy `include_task_list` block + `render_tasklist_as_unicode` flag from `DefaultSystemMessageBuilder`; migrated task-list tests in `test_default_system_message_builder.py` to pass `subsystem_metadata=[TaskListMetadata(...)]` (test-local subclass with raw `task_list` payload)
- [x] 6. Extended `GenerationCapability.generate` protocol + `DefaultGenerationCapability.generate` (forwards to `render_system_message`) + `MistralGeneration.generate` (forwards to `super().generate`) with `subsystem_metadata: list[SystemMessageMetadata] | None = None`; updated both test mocks (`test_types.py` SimpleSystemMessageBuilder, `test_tool_loop_runner.py` MockSystemMessageBuilder — also records it in `calls`). Summarization/tool-loop-runner call sites intentionally unchanged (default None)
- [x] 7. EMS: `EmsSystemMessageMetadata` (raw `task_list: list[TaskListItem]` payload) + `EpisodicMemorySubsystem` renamed to `Ems(Subsystem)` (user naming decision: the S in EMS already means subsystem; `EMSOptions` → `EmsOptions`, `EMSSystemMessageMetadata` → `EmsSystemMessageMetadata` likewise) with `type="ems"`, `from_config(config, runtime)` (validates options as `EmsOptions`, resolves `"provider"` via `runtime.get_provider(...).chat_completions()`, ValueError on missing/unknown provider or no endpoint), and `get_system_message_metadata` (None when no ems metadata / empty task list; else title="task-list", source="self-maintained", trust_level="imperfect"); 11 tests in `test/bond/subsystems/ems/test_system.py`
- [x] 7b. Persona-driven construction: `Subsystem` ABC gained `type: ClassVar[str]` + abstract `from_config(config, runtime)`; `PersonaConfig.subsystems: list[dict[str, Any]] = []`; `Persona.subsystems: list[Subsystem]`; `BondRuntime._subsystem_type_registry` + `subsystem_type_registry()` property + `build_subsystems()` (missing/unknown type → ValueError listing valid names, whole block incl. "type" passed to `from_config`) + `_register_builtin_subsystem_types()` (lazy `Ems` import, registers "ems", called from both initialize_static and initialize_dynamic); `instantiate()` calls `runtime.build_subsystems(self.subsystems)`; `test_local.py` fixture/`_reinit` now save+clear the new registry too; 10 new tests in `test/bond/test_persona_subsystems.py` (config default/parse/forbid, build_subsystems empty+errors+order+from_config passthrough, builtin ems registration, instantiate wiring incl. real Ems + unknown-type error); `test_base.py` dummies implement from_config
- [x] 8. Wired the turn: `AsyncAgentTurn._prompt_response` collects metadata fresh per generate call from `self._persona.subsystems` (None entries filtered via walrus listcomp) and passes it as the 5th positional arg to `run_in_executor` (which forwards only *args, no kwargs — hence positional, not `functools.partial`; user simplification); no loop/turn constructor changes; 4 tests in `test/bond/behaviours/test_async_turn_subsystems.py` (5th-positional forwarding + other positional args unchanged, None-filtering with all subsystems consulted, empty list when no subsystems, fresh collection across two runs)
- [x] 9. Final verification: full suite green (**1032 passed**); basedpyright 1.39.10 run over all changed files (`subsystems/`, `persona.py`, `runtime.py`, `behaviours/async_turn.py`, `capabilities/`, `providers/general`, `providers/mistral`) reports **zero new errors** — the only diagnostic is the pre-existing `runtime.py:101` `_default_provider_types` protocol-annotation error (untouched code; full-project run also shows pre-existing errors in `conversation/cache/disk_mapped.py` and missing optional dep `trafilatura` in `tools/web/read_site.py`); legacy `include_task_list`/`render_tasklist_as_unicode` fully gone from src; no CLI/TUI entry-point changes. Throwaway basedpyright-via-pytest helper used and deleted.