"""``append_note`` tool: append text to a note, creating it if missing."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="append_note",
    description="""
    Append text to a note in the project-local note store (`.bond/notes/`).
    The text is added on a new line at the end of the existing content. If no
    note with this key exists yet, it is created with the given text.
    Keys are matched case-insensitively (exact match only — no fuzzy
    resolution on writes). Returns an error if there is no `.bond` directory.
    """,
    parameters={
        "key": tool.FunctionParameter(
            type="string",
            description="The note key to append to (created if missing).",
        ),
        "text": tool.FunctionParameter(
            type="string",
            description="The text to append (free-form markdown).",
        ),
    },
    required=["key", "text"],
)
def append_note(context: ToolCallContext, key: str, text: str) -> str:
    """Append ``text`` to the note ``key``, creating it if missing."""
    store, err = open_store()
    if store is None:
        return err
    existed = store.find_key_exact(key) is not None
    stored = store.append(key, text)
    verb = "Appended to" if existed else "Created"
    return f"{verb} note '{stored}' (now {len(store.entries[stored])} chars)."
