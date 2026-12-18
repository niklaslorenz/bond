"""``search_notes`` tool: ranked key search (exact, prefix, fuzzy)."""

from bond.tools import tool
from bond.tools.notes.util import open_store
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="search_notes",
    description="""
    Search the keys of the project-local note store (`.bond/notes/`) for a
    query, ranked: exact (case-insensitive) match first, then prefix matches,
    then string-similarity matches. Returns up to `k` lines of
    'key (match kind, score)' so you can pick the right key for get_note.
    Returns an error if there is no `.bond` directory.
    """,
    parameters={
        "query": tool.FunctionParameter(
            type="string",
            description="The key fragment or symbol to search for.",
        ),
        "k": tool.FunctionParameter(
            type="integer",
            description="Maximum number of candidate keys to return (default: 10).",
        ),
    },
    required=["query"],
)
def search_notes(context: ToolCallContext, query: str, k: int = 10) -> str:
    """Return ranked matching note keys for ``query``."""
    store, err = open_store()
    if store is None:
        return err
    if not store.entries:
        return "No notes stored yet."

    lines: list[str] = []
    seen: set[str] = set()

    exact = store.find_key_exact(query)
    if exact is not None:
        lines.append(f"{exact} (exact)")
        seen.add(exact)

    for key in store.find_prefix(query):
        if key not in seen:
            lines.append(f"{key} (prefix)")
            seen.add(key)

    for key, score in store.find_fuzzy(query, k=k):
        if key not in seen:
            lines.append(f"{key} (fuzzy, {score:.2f})")
            seen.add(key)

    if not lines:
        return f"No note keys match '{query}'."
    if len(lines) > k:
        omitted = len(lines) - k
        lines = lines[:k] + [f"… and {omitted} more (increase k to see them)"]
    return "\n".join(lines)
