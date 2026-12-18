"""Shared helpers for the ``notes`` toolset package."""

import logging
from pathlib import Path

from bond.tools.notes.store import NoteStore

logger = logging.getLogger(__name__)

NO_BOND_DIR_ERROR = (
    "Error: no local `.bond` directory found (searched from the current "
    "working directory upwards). The `notes` toolset stores its data in "
    "`.bond/notes/`, so it needs a `.bond` directory in the project."
)


def get_notes_dir() -> Path | None:
    """Return the ``.bond/notes`` directory of the closest project, or None."""
    # Function-local import: bond.runtime imports this package for the builtin
    # toolset, so a module-level import of bond.runtime would be circular.
    from bond.runtime import BondRuntime

    return BondRuntime.get_instance().get_local_notes_path()


def open_store() -> tuple[NoteStore | None, str]:
    """Open the note store; returns ``(store, "")`` or ``(None, error)``."""
    directory = get_notes_dir()
    if directory is None:
        return None, NO_BOND_DIR_ERROR
    try:
        return NoteStore(directory), ""
    except (OSError, ValueError) as e:
        return None, f"Error: could not load notes from {directory}: {e}"
