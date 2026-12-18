"""``get_note`` tool: retrieve a note, with case-insensitive fuzzy resolution."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="get_note",
    description="""
    Retrieve a note from the project-local note store (`.bond/notes/`).

    The key is matched case-insensitively: first exactly, then by prefix,
    then by string similarity. If the key resolves unambiguously to a single
    note, its content is returned. If several notes match, a ranked candidate
    list is returned instead — call again with one of the exact keys shown.
    Returns an error if there is no `.bond` directory or no matching note.
    """,
    parameters={
        "key": tool.FunctionParameter(
            type="string",
            description="The note key, typically a symbol like "
            "'bond.tools.tool.ToolCallContext.request_cancel'. Matched "
            "case-insensitively with prefix/fuzzy fallback.",
        ),
    },
    required=["key"],
)
def get_note(context: ToolCallContext, key: str) -> str:
    """Return the note value for ``key``, resolving fuzzy matches."""
    store, err = open_store()
    if store is None:
        return err

    exact = store.find_key_exact(key)
    if exact is not None:
        return store.entries[exact]

    prefix_hits = store.find_prefix(key)
    if len(prefix_hits) == 1:
        return f"(resolved '{key}' to '{prefix_hits[0]}')\n{store.entries[prefix_hits[0]]}"
    if len(prefix_hits) > 1:
        lines = [f"Multiple notes match '{key}':"] + [f"  - {k}" for k in prefix_hits]
        lines.append("Call get_note again with one of these exact keys.")
        return "\n".join(lines)

    fuzzy_hits = store.find_fuzzy(key)
    if not fuzzy_hits:
        return f"Error: no note matching '{key}'. Use search_notes to list candidates."
    if len(fuzzy_hits) == 1 or fuzzy_hits[0][1] > fuzzy_hits[1][1]:
        best = fuzzy_hits[0][0]
        return (
            f"(resolved '{key}' to '{best}' by similarity "
            f"{fuzzy_hits[0][1]:.2f})\n{store.entries[best]}"
        )
    lines = [f"Multiple notes are similar to '{key}':"]
    lines += [f"  - {k} (similarity {s:.2f})" for k, s in fuzzy_hits]
    lines.append("Call get_note again with one of these exact keys.")
    return "\n".join(lines)
