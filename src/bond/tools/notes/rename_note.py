"""``rename_note`` tool: change a note's key."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="rename_note",
    description="""
    Rename a note in the project-local note store (`.bond/notes/`): change its
    key from `old_key` to `new_key`, keeping the content. Both keys are
    matched case-insensitively, exactly (no fuzzy resolution on writes).
    Returns an error if `old_key` does not exist, if `new_key` is already
    taken, or if there is no `.bond` directory.
    """,
    parameters={
        "old_key": tool.FunctionParameter(
            type="string",
            description="The current key of the note.",
        ),
        "new_key": tool.FunctionParameter(
            type="string",
            description="The new key for the note.",
        ),
    },
    required=["old_key", "new_key"],
)
def rename_note(context: ToolCallContext, old_key: str, new_key: str) -> str:
    """Rename the note ``old_key`` to ``new_key``."""
    store, err = open_store()
    if store is None:
        return err
    existing = store.find_key_exact(old_key)
    error = store.rename(old_key, new_key)
    if error is not None:
        return error
    return f"Renamed note '{existing}' to '{new_key}'."
