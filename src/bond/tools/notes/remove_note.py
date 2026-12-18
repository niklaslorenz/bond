"""``remove_note`` tool: delete a note."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="remove_note",
    description="""
    Delete a note from the project-local note store (`.bond/notes/`).
    The key is matched case-insensitively, exactly (no fuzzy resolution on
    writes). Returns an error if the note does not exist or there is no
    `.bond` directory.
    """,
    parameters={
        "key": tool.FunctionParameter(
            type="string",
            description="The key of the note to delete.",
        ),
    },
    required=["key"],
)
def remove_note(context: ToolCallContext, key: str) -> str:
    """Remove the note ``key`` from the store."""
    store, err = open_store()
    if store is None:
        return err
    error = store.remove(key)
    if error is not None:
        return error
    return f"Removed note '{key}'."
