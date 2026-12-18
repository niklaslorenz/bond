# Project-local configuration: the `.bond` directory

A `.bond` directory in your project extends bond with project-local skills,
scripts, and conversations:

```
.bond/
  skills/<name>/SKILL.md    # local skills, same format as global ones
  scripts/                  # scripts runnable via the `local` toolset
  conversations/            # local conversation store (lsave / lload)
  notes/                    # project-local key-value notes (`notes` toolset)
```

## Discovery rule

When bond starts (and whenever it needs the local directory), it searches
**from the current working directory upwards** for the *closest* `.bond`
directory. If several parents up the tree have one, the nearest one wins and
the others are ignored — there is no merging.

Because discovery is based on the current working directory, it follows `:cd`
(and any other directory change) during a session: the tools always see the
`.bond` of the project you are currently in.

## Opting out: `--disable-local-config`

All entry points accept `--disable-local-config` (`talk`, `chat`, `ask`,
`followup`). With it, any `.bond` directory is ignored completely: no local
skills, no local scripts, and `lsave` / `lload` report that they need a
`.bond` directory.

## Local skills

Skills in `.bond/skills/` use the exact same format as global skills
(`~/.config/bond/skills/`, see [Skills](./skills.md)). A local skill
**shadows** a global skill of the same name — `get_skill` checks the local
directory first. Local skills are cached by their absolute path (not by
name), so switching between two projects that both define a skill called
`shared` resolves correctly. `bond skills` lists local skills together with
global ones.

To make **all** local skills available without listing them individually, set
`"use_local_skills": true` in the persona config — see
[Skills](./skills.md#use_local_skills-make-all-project-local-skills-available).
A conversation-level `available_skills` list still takes precedence.

## Local scripts: the `local` toolset

The builtin `local` toolset lets the agent discover and run the scripts your
project ships in `.bond/scripts/`:

- `list_local_scripts()` — lists the scripts with a one-line description taken
  from the first `# ...` comment (shebang skipped).
- `run_local_script(script_name, args?, timeout?)` — runs one of them.

Safety properties:

- Only **plain file names directly inside `.bond/scripts/`** are accepted —
  path separators, `..`, and symlinks resolving outside the directory are
  rejected.
- Execution always uses `subprocess` with `shell=False`; arguments are passed
  as-is and never shell-interpreted. `.py` files run with the current Python
  interpreter, `.sh` files with `sh`, executable files directly.
- Because `.bond/scripts/` is an explicit, user-controlled allowlist, scripts
  run **without a per-call confirmation**.
- The script runs with the **project root** (the directory containing `.bond`)
  as its working directory. Output is capped at the last 50 lines of
  stdout/stderr; `timeout` defaults to 60s.

## Local conversations: `lsave` / `lload`

- `:lsave <name>` saves the current conversation into `.bond/conversations/`
  (instead of the global store used by `:save`).
- `:lload <name>` loads a conversation from `.bond/conversations/`.

Both exist in the TUI and in the interactive CLI (`:`-commands), and both
require a `.bond` directory — otherwise they print an error instead of
falling back to the global store. `lsave` also requires a name (or an already
named conversation), same as `save`.

## Local notes: the `notes` toolset

The builtin `notes` toolset gives the agent a persistent key-value store for
project-local "mental notes" (e.g. how symbols interact, why a design decision
was made). Notes live in `.bond/notes/notes.json` — one JSON file mapping
key → value — and follow the closest-`.bond` rule like everything else, so they
switch with `:cd` into another project.

Enable it per persona via `"toolsets": ["notes"]` (opt-in like `pdf`/`skills`).
The tools:

- `get_note(key)` — retrieve a note. Keys match case-insensitively:
  exact → prefix → string-similar. Unambiguous fuzzy matches resolve
  automatically; ambiguous ones return a candidate list.
- `set_note(key, value, overwrite?)` — create a note (markdown value), or
  replace an existing one with `overwrite=true`. Refuses to overwrite by
  default.
- `append_note(key, text)` — append a line; creates the note if missing.
- `remove_note(key)` / `rename_note(old_key, new_key)` — delete / re-key.
  Writes always resolve keys exactly (case-insensitive), never fuzzily.
- `search_notes(query, k?)` — ranked key candidates (exact, prefix, fuzzy).
- `list_notes(prefix?, max_items?)` — sorted keys, capped at 50 by default.

Like `lsave`/`lload`, all note tools require a `.bond` directory and report
an error otherwise (no global fallback, so notes are never silently stranded
when a `.bond` directory is added later). Note values are free-form markdown,
so long-form content can live in a file (e.g. a managed directory such as
`bond://ffm/`) and be linked from the note.

## Write protection

`.bond` and `.git` directories are **read-only for agent tools**: the write
tools (`create_file`, `apply_patch`, `remove_file`) refuse to write or delete
any path inside a `.bond` or `.git` folder (no matter which project is
currently active), while reading (`read_file`, …) stays allowed. `.bond` is
managed by you, `.git` by git — not by the agent.

## Hard-denied directories

Directories named `.ssh`, `.gnupg`, `.aws`, `.azure`, `.kube` or `.docker`
are **never accessible to agent tools** — reads *and* writes are denied without
prompting, everywhere: inside the current working directory (so running bond
from your home directory does not expose `~/.ssh`), inside managed directories,
and anywhere else. The check matches the directory name at any path depth, and
recursive tools (`grep`, `tree`, `list_directory`) skip or mark these
directories instead of descending into them, because they typically contain
secrets.
