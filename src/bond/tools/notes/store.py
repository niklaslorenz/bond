"""Persistent key-value note store for the ``notes`` toolset.

Notes live in a single JSON file (``notes.json``) inside the project-local
``.bond/notes/`` directory. Keys are matched case-insensitively; the stored
casing is preserved for display. Writes are atomic (temp file + ``os.replace``).
"""

import difflib
import json
import os
import tempfile
from pathlib import Path

NOTES_FILE_NAME = "notes.json"
FUZZY_CUTOFF = 0.6


def norm(key: str) -> str:
    """Normalization used for all key comparisons (case-insensitive)."""
    return key.casefold()


class NoteStore:
    """In-memory view of ``.bond/notes/notes.json`` with case-insensitive keys."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.file = directory / NOTES_FILE_NAME
        self.entries: dict[str, str] = {}
        if self.file.exists():
            data = json.loads(self.file.read_text(encoding="utf-8"))
            self.entries = {str(k): str(v) for k, v in data.items()}

    def save(self) -> None:
        """Write entries atomically (temp file in the same dir + os.replace)."""
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.directory, prefix=".notes-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp_name, self.file)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    # -- lookups (reads may be fuzzy) --------------------------------------

    def find_key_exact(self, key: str) -> str | None:
        """Return the stored key equal to ``key`` case-insensitively, or None."""
        target = norm(key)
        for stored in self.entries:
            if norm(stored) == target:
                return stored
        return None

    def find_prefix(self, prefix: str) -> list[str]:
        """Stored keys starting with ``prefix`` (case-insensitive), sorted."""
        p = norm(prefix)
        return sorted(k for k in self.entries if norm(k).startswith(p))

    def find_fuzzy(
        self, query: str, k: int = 10, cutoff: float = FUZZY_CUTOFF
    ) -> list[tuple[str, float]]:
        """Ranked ``(stored_key, similarity)`` fuzzy matches, best first."""
        q = norm(query)
        scored = [
            (key, difflib.SequenceMatcher(None, q, norm(key)).ratio())
            for key in self.entries
        ]
        scored = [(key, score) for key, score in scored if score >= cutoff]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

    # -- mutations (exact keys only) ----------------------------------------

    def set(self, key: str, value: str, overwrite: bool = False) -> str | None:
        """Create/replace a note. Returns an error string or None on success."""
        existing = self.find_key_exact(key)
        if existing is not None:
            if not overwrite:
                return (
                    f"Error: a note named '{existing}' already exists. "
                    "Pass overwrite=true to replace it."
                )
            del self.entries[existing]
        self.entries[key] = value
        self.save()
        return None

    def append(self, key: str, text: str) -> str:
        """Append ``text`` to the note (creating it if missing).

        Returns the stored key the text was appended to.
        """
        existing = self.find_key_exact(key)
        if existing is None:
            self.entries[key] = text
            stored = key
        else:
            current = self.entries[existing]
            self.entries[existing] = f"{current}\n{text}" if current else text
            stored = existing
        self.save()
        return stored

    def remove(self, key: str) -> str | None:
        """Delete a note. Returns an error string or None on success."""
        existing = self.find_key_exact(key)
        if existing is None:
            return f"Error: no note named '{key}'."
        del self.entries[existing]
        self.save()
        return None

    def rename(self, old_key: str, new_key: str) -> str | None:
        """Move a note to a new key. Returns an error string or None on success."""
        existing = self.find_key_exact(old_key)
        if existing is None:
            return f"Error: no note named '{old_key}'."
        if self.find_key_exact(new_key) is not None:
            return f"Error: a note named '{new_key}' already exists."
        self.entries[new_key] = self.entries.pop(existing)
        self.save()
        return None
