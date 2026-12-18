"""``list_notes`` tool: list note keys, optionally prefix-filtered, truncated."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext

_DEFAULT_MAX_ITEMS = 50


@tool.tool(
    name="list_notes",
    description="""
    List the keys of all notes in the project-local note store
    (`.bond/notes/`), sorted alphabetically. Optionally only list keys
    starting with `prefix` (case-insensitive). The output is capped at
    `max_items` entries (default 50) with a '… and N more' trailer — increase
    `max_items` to see more. Returns an error if there is no `.bond`
    directory.
    """,
    parameters={
        "prefix": tool.FunctionParameter(
            type="string",
            description="Optional key prefix filter (case-insensitive).",
        ),
        "max_items": tool.FunctionParameter(
            type="integer",
            description=f"Maximum number of keys to list (default: {_DEFAULT_MAX_ITEMS}).",
        ),
    },
    required=[],
)
def list_notes(
    context: ToolCallContext,
    prefix: str | None = None,
    max_items: int = _DEFAULT_MAX_ITEMS,
) -> str:
    """List note keys, optionally prefix-filtered, truncated to ``max_items``."""
    store, err = open_store()
    if store is None:
        return err
    keys = sorted(store.entries)
    if prefix is not None:
        keys = [k for k in keys if k.casefold().startswith(prefix.casefold())]
    if not keys:
        return "No notes stored yet." if prefix is None else f"No notes with prefix '{prefix}'."
    if len(keys) > max_items:
        shown = keys[:max_items]
        return "\n".join(shown) + f"\n… and {len(keys) - max_items} more (increase max_items to see them)"
    return "\n".join(keys)
