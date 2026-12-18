"""Tests for the bond.tools.notes package (the `notes` toolset)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bond.runtime import BondRuntime, _default_toolsets
from bond.tools.notes import (
    append_note,
    get_note,
    list_notes,
    remove_note,
    rename_note,
    search_notes,
    set_note,
)
from bond.tools.notes.store import NoteStore
from bond.tools.tool import ToolCallContext


def make_context(cwd: Path | None) -> ToolCallContext:
    return ToolCallContext(
        persona=None,
        stdout=None,
        stdin=None,
        is_interactive=False,
        cwd=cwd,
        logger=None,
        confirmation_prompt=None,
        conversation=None,
    )


@pytest.fixture
def project(tmp_path: Path, monkeypatch):
    """A fake project with .bond/notes, served by a mocked runtime singleton."""
    bond_dir = tmp_path / ".bond"
    notes_dir = bond_dir / "notes"
    notes_dir.mkdir(parents=True)
    runtime = MagicMock()
    runtime.get_local_bond_dir.return_value = bond_dir
    runtime.get_local_notes_path.return_value = notes_dir
    monkeypatch.setattr(BondRuntime, "get_instance", MagicMock(return_value=runtime))
    return tmp_path, bond_dir, notes_dir, runtime


class TestToolsetRegistered:
    def test_notes_toolset_is_builtin(self, project):
        toolset_names = [toolset.name for toolset in _default_toolsets]
        assert "notes" in toolset_names

    def test_notes_toolset_contains_all_tools(self, project):
        toolset = next(t for t in _default_toolsets if t.name == "notes")
        names = [t.function.name for t in toolset.tool_descriptions]
        assert names == [
            "get_note",
            "set_note",
            "append_note",
            "remove_note",
            "rename_note",
            "search_notes",
            "list_notes",
        ]


class TestNoBondDir:
    def test_get_note_errors(self, project):
        _, _, _, runtime = project
        runtime.get_local_notes_path.return_value = None
        result = get_note(make_context(project[0]), "some.key")
        assert "no local `.bond`" in result

    def test_set_note_errors(self, project):
        _, _, _, runtime = project
        runtime.get_local_notes_path.return_value = None
        result = set_note(make_context(project[0]), "some.key", "value")
        assert "no local `.bond`" in result


class TestSetAndGet:
    def test_roundtrip_and_persistence(self, project):
        tmp_path, _, notes_dir, _ = project
        ctx = make_context(tmp_path)
        assert "Saved note 'MyKey'" in set_note(ctx, "MyKey", "hello notes")
        # A fresh store instance sees the same data (persisted to disk).
        store = NoteStore(notes_dir)
        assert store.entries == {"MyKey": "hello notes"}
        data = json.loads((notes_dir / "notes.json").read_text(encoding="utf-8"))
        assert data == {"MyKey": "hello notes"}
        assert get_note(ctx, "MyKey") == "hello notes"

    def test_get_is_case_insensitive_and_preserves_casing(self, project):
        tmp_path, _, notes_dir, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "Toolbox.call_tool", "content")
        assert get_note(ctx, "toolbox.CALL_TOOL") == "content"
        assert "Toolbox.call_tool" in list_notes(ctx)

    def test_set_without_overwrite_errors(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "k", "v1")
        result = set_note(ctx, "k", "v2")
        assert "already exists" in result
        assert get_note(ctx, "k") == "v1"

    def test_set_with_overwrite_replaces(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "k", "v1")
        result = set_note(ctx, "k", "v2", overwrite=True)
        assert "Replaced note 'k'" in result
        assert get_note(ctx, "k") == "v2"

    def test_no_tmp_files_left_behind(self, project):
        tmp_path, _, notes_dir, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "k", "v")
        leftovers = [p for p in notes_dir.iterdir() if p.name != "notes.json"]
        assert leftovers == []


class TestFuzzyResolution:
    def test_prefix_single_hit_resolves(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "bond.tools.toolbox.Toolbox.call_tool", "the content")
        result = get_note(ctx, "bond.tools.toolbox")
        assert "resolved" in result
        assert "the content" in result

    def test_prefix_multiple_hits_lists_candidates(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "alpha.one", "1")
        set_note(ctx, "alpha.two", "2")
        result = get_note(ctx, "alpha")
        assert "Multiple notes match" in result
        assert "alpha.one" in result and "alpha.two" in result

    def test_fuzzy_single_best_resolves(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "bond.tools.toolbox.Toolbox.call_tool", "fuzzy content")
        result = get_note(ctx, "toolbox.call_tool")  # not a prefix of the stored key
        assert "resolved" in result
        assert "fuzzy content" in result

    def test_fuzzy_tie_lists_candidates(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "alpha.one", "1")
        set_note(ctx, "alpha.uno", "2")
        result = get_note(ctx, "alpha.ono")
        assert "Multiple notes are similar" in result
        assert "alpha.one" in result and "alpha.uno" in result

    def test_no_match_errors(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "something", "x")
        result = get_note(ctx, "zzzzzzzz")
        assert "no note matching" in result


class TestAppend:
    def test_append_creates_if_missing(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        result = append_note(ctx, "new.key", "first")
        assert "Created note 'new.key'" in result
        assert get_note(ctx, "new.key") == "first"

    def test_append_adds_newline(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "k", "line1")
        result = append_note(ctx, "k", "line2")
        assert "Appended to note 'k'" in result
        assert get_note(ctx, "k") == "line1\nline2"


class TestRemoveAndRename:
    def test_remove(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "k", "v")
        assert "Removed note 'k'" in remove_note(ctx, "k")
        assert "no note matching" in get_note(ctx, "k")

    def test_remove_missing_errors(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        assert "no note named" in remove_note(ctx, "nope")

    def test_rename(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "old", "content")
        assert "Renamed note 'old' to 'new'" in rename_note(ctx, "old", "new")
        assert get_note(ctx, "new") == "content"
        assert "no note matching" in get_note(ctx, "old")

    def test_rename_missing_old_errors(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        assert "no note named" in rename_note(ctx, "nope", "new")

    def test_rename_onto_existing_errors(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "a", "1")
        set_note(ctx, "b", "2")
        assert "already exists" in rename_note(ctx, "a", "b")
        assert get_note(ctx, "a") == "1"


class TestSearch:
    def test_search_ranks_exact_prefix_fuzzy(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "bond.tools.Toolbox.call_tool", "x")
        set_note(ctx, "bond.tools.Toolbox.call_tools", "y")
        set_note(ctx, "unrelated", "z")
        result = search_notes(ctx, "bond.tools.toolbox")
        lines = result.splitlines()
        # both stored keys prefix-match and come first, before any fuzzy hits
        assert lines[0].startswith("bond.tools.Toolbox.call_tool")
        assert lines[0].endswith("(prefix)")
        assert lines[1].startswith("bond.tools.Toolbox.call_tools")
        assert "unrelated" not in result

    def test_search_no_match(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "abc", "x")
        assert "No note keys match" in search_notes(ctx, "zzzzzzzz")

    def test_search_k_truncates(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        for i in range(5):
            set_note(ctx, f"key{i}", "v")
        result = search_notes(ctx, "key", k=2)
        assert "… and" in result

    def test_search_empty_store(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        assert "No notes stored yet" in search_notes(ctx, "anything")


class TestList:
    def test_list_sorted(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "b.key", "1")
        set_note(ctx, "a.key", "2")
        assert list_notes(ctx) == "a.key\nb.key"

    def test_list_prefix_filter(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        set_note(ctx, "bond.alpha", "1")
        set_note(ctx, "bond.beta", "2")
        set_note(ctx, "other", "3")
        assert list_notes(ctx, prefix="BOND.") == "bond.alpha\nbond.beta"

    def test_list_truncates(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        for i in range(10):
            set_note(ctx, f"k{i:02d}", "v")
        result = list_notes(ctx, max_items=3)
        lines = result.splitlines()
        assert lines[:3] == ["k00", "k01", "k02"]
        assert lines[3] == "… and 7 more (increase max_items to see them)"

    def test_list_empty(self, project):
        tmp_path, _, _, _ = project
        ctx = make_context(tmp_path)
        assert "No notes stored yet" in list_notes(ctx)
