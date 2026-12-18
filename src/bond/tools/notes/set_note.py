"""``set_note`` tool: create or (with overwrite) replace a note."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="set_note",
    description="""
    Create a note in the project-local note store (`.bond/notes/`), or replace
    an existing one when `overwrite` is true. Keys are matched
    case-insensitively; the casing you pass is stored. The value is free-form
    markdown — long-form content can live in a file (e.g. in a managed
    directory like `bond://ffm/`) and be linked from the note.
    Returns an error if a note with the same key exists and `overwrite` is
    not set, or if there is no `.bond` directory.
    """,
    parameters={
        "key": tool.FunctionParameter(
            type="string",
            description="The note key, typically a symbol like "
            "'bond.tools.tool.ToolCallContext.request_cancel'.",
        ),
        "value": tool.FunctionParameter(
            type="string",
            description="The note content (free-form markdown).",
        ),
        "overwrite": tool.FunctionParameter(
            type="boolean",
            description="Replace the note if a note with this key already "
            "exists (default: false, which is an error).",
        ),
    },
    required=["key", "value"],
)
def set_note(context: ToolCallContext, key: str, value: str, overwrite: bool = False) -> str:
    """Create or overwrite the note ``key`` with ``value``."""
    store, err = open_store()
    if store is None:
        return err
    existed = store.find_key_exact(key) is not None
    error = store.set(key, value, overwrite=overwrite)
    if error is not None:
        return error
    verb = "Replaced" if existed else "Saved"
    return f"{verb} note '{key}' ({len(value)} chars) in {store.file}."
