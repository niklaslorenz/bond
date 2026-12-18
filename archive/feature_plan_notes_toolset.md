# Feature plan: `notes` toolset — project-local key-value notes for the agent

## Overview

A new builtin toolset `notes` that gives the agent a persistent, project-local
key-value store for "mental notes" — e.g. how symbols interact, why a design
decision was made, pointers to detailed docs. Notes live in
`<closest .bond>/notes/notes.json` and are keyed by a free-form string
(typically a symbol like `bond.tools.tool.ToolCallContext.request_cancel`).

This moves usage/interaction notes out of code docstrings (where they don't
belong) into a store the agent can read and search cheaply after reading a
file. Values are free-form markdown, so a note can link into the ffm managed
directory (`bond://ffm/...`) for long-form content.

## Open questions / decisions

| Question | Decision |
|---|---|
| Storage location | Always `<closest .bond>/notes/` — **no global fallback** (a fallback would silently strand content if a `.bond` dir is added later). If there is no `.bond` dir, all tools return an error (same convention as `list_local_scripts`). |
| Fuzzy matching | No embeddings/KNN for now. Lookup pipeline: **exact (case-insensitive) → prefix (case-insensitive) → string-fuzzy (`difflib`)**. |
| Key case sensitivity | Matching is case-insensitive (`casefold`); the originally stored key casing is preserved and displayed. |
| Value format | Free-form markdown string. `append_note` joins with a newline. |
| Tool list | `get_note`, `set_note` (with `overwrite` flag), `append_note`, `remove_note`, `rename_note`, `search_notes`, `list_notes`. |
| `list_notes` output size | Limited: `max_items` parameter, default 50, with a "… and N more" trailer. |

## Design decisions

1. **Package layout, one file per tool.** `src/bond/tools/notes/` mirrors the
   `file_system/` package convention:
   - `store.py` — `NoteStore` helper (atomic JSON load/save, casefold index,
     exact → prefix → fuzzy matching pipeline)
   - `util.py` — shared helpers (runtime getter with the function-local import
     workaround, `.bond`-missing error string)
   - `get_note.py`, `set_note.py`, `append_note.py`, `remove_note.py`,
     `rename_note.py`, `search_notes.py`, `list_notes.py` — one
     `@tool.tool` function each
   - `__init__.py` — re-exports all seven tools

2. **Storage format.** One JSON file, `.bond/notes/notes.json`, mapping
   `key -> value` (both strings). Writes are atomic (write temp file in the
   same directory, then `os.replace`). The store is loaded from disk on each
   tool call — files are small and this avoids stale in-memory state across
   processes / `:cd` into another project.

3. **New runtime accessor.** `BondRuntime.get_local_notes_path()` mirroring
   `get_local_conversations_path()` (`src/bond/runtime/bond_runtime.py`):
   `bond_dir / "notes" if bond_dir is not None else None`. Tools resolve the
   store via `BondRuntime.get_instance()` (function-local import, same
   circular-import workaround as `local_tools._get_runtime`).

4. **Writes bypass `fs_access`.** The note tools write to `.bond/notes/`
   through the store directly, not via `create_file` (which refuses `.bond`
   paths) — same pattern as `lsave` writing into `.bond/conversations/`.
   No confirmation prompt: notes are agent-internal state, and a project that
   tracks `.bond` in git gets free undo.

5. **Matching pipeline** (used by `get_note` and `search_notes`):
   - exact: `casefold(key) == casefold(query)` → hit
   - prefix: stored keys whose `casefold` starts with `casefold(query)`
   - fuzzy: `difflib.get_close_matches(query, keys, n=k, cutoff=0.6)`
   `get_note` returns the exact hit directly; on prefix/fuzzy it returns the
   single best candidate if unambiguous, otherwise a ranked candidate list
   asking the caller to disambiguate.
   **Mutations** (`set_note` / `append_note` / `remove_note` / `rename_note`)
   only ever resolve keys *exactly* (case-insensitively) — no fuzzy writes,
   so the agent never overwrites the wrong entry by accident.

6. **Key collision handling.** `set_note`/`rename_note` on an existing
   casefold-equal key: with `overwrite=True` the value is replaced and the
   stored key's casing is updated to the latest write; with
   `overwrite=False` (default) it's an error. `rename_note` errors if the
   new key already exists.

7. **Tool semantics.**
   - `get_note(key)` → the note value, or an error / candidate list.
   - `set_note(key, value, overwrite=False)` → create or (with flag) replace.
   - `append_note(key, text)` → append with `\n`; **creates the note if
     missing** (convenience, documented in the tool description).
   - `remove_note(key)` → delete; error if missing.
   - `rename_note(old_key, new_key)` → move; errors as above.
   - `search_notes(query, k=10)` → ranked `key — score` lines across the
     prefix+fuzzy stages (exact match listed first).
   - `list_notes(prefix=None, max_items=50)` → keys (optionally prefix
     filtered), truncated with a "… and N more" trailer.
   - Return convention: plain-text strings like `local_tools` (note content
     raw for `get_note`; line-based lists for search/list; short
     confirmations/errors for mutations).

8. **Registration.** `PythonToolset("notes", [...])` added to
   `_default_toolsets` in `src/bond/runtime/bond_runtime.py`. Opt-in per
   persona via `"toolsets": ["notes"]` — same as `pdf` / `skills`, so personas
   that don't need it don't pay for the extra tool descriptions.

9. **Docs.** `docs/local-bond-dir.md`: add `notes/` to the `.bond` tree and a
   short section on the `notes` toolset. `src/bond/runtime/local.py` module
   docstring: add the `notes/` line.

## Task list

- [x] Add `get_local_notes_path()` to `BondRuntime` (next to
      `get_local_conversations_path()`), including the `notes/` line in the
      `runtime/local.py` docstring.
- [x] Create `src/bond/tools/notes/` package: `store.py` (`NoteStore`: atomic
      JSON load/save, casefold index, exact → prefix → fuzzy pipeline),
      `util.py` (runtime getter, `.bond`-missing error), one file per tool
      (`get_note.py`, `set_note.py`, `append_note.py`, `remove_note.py`,
      `rename_note.py`, `search_notes.py`, `list_notes.py`), and `__init__.py`
      re-exporting the seven tools.
- [x] Register `PythonToolset("notes", [...])` in `_default_toolsets` in
      `src/bond/runtime/bond_runtime.py`, importing from `bond.tools.notes`.
- [x] Add `test/bond/tools/test_notes_tools.py` (fixture style copied from
      `test_local_tools.py`: tmp `.bond` + mocked runtime singleton):
      no-`.bond` errors, CRUD roundtrip + persistence across store instances,
      case-insensitive exact/prefix/fuzzy resolution, ambiguous-candidate
      disambiguation, `overwrite` flag, append-creates-if-missing, rename
      rules, remove, `search_notes` ranking, `list_notes` truncation,
      toolset registration in `_default_toolsets`.
- [x] Update `docs/local-bond-dir.md` (`.bond` tree + `notes` toolset
      section).
- [x] Run the new tests plus `test_local_tools.py` / `test_toolbox.py` to
      check nothing regressed. (First run: 29/29 notes tests pass;
      `test_runtime.py::test_default_toolsets_have_expected_names` needed
      `"notes"` added to its expected set — updated. Full suite re-run:
      1210 passed, 31 deselected.)
- [x] Move this plan to `archive/feature_plan_notes_toolset.md` once done.
