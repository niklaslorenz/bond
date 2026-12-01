"""Tests for hard-denied directories (HARD_DENIED_DIR_NAMES, e.g. ~/.ssh).

These directories are denied for reads AND writes everywhere — inside the cwd
(even a git repo), inside managed directories, and outside — without ever
prompting, because they typically contain secrets.
"""

from pathlib import Path
from unittest.mock import MagicMock

from returns.result import Failure

from bond.fs_access import (
    AccessMode,
    Denied,
    classify,
    hard_denied_reason,
    path_is_in_hard_denied_dir,
    request_fs_access,
)
from bond.persona import ManagedDirectory, Persona, PersonaConfig
from bond.tools.file_system import (
    apply_patch,
    create_file,
    grep,
    list_directory,
    read_file,
    remove_file,
    tree,
)
from bond.tools.tool import ToolCallContext


def make_context(
    cwd: Path | None,
    is_interactive: bool = False,
    confirm: bool = False,
    prompts: list[str] | None = None,
    persona: Persona | None = None,
) -> ToolCallContext:
    def confirmation_prompt(prompt: str) -> bool:
        if prompts is not None:
            prompts.append(prompt)
        return confirm

    return ToolCallContext(
        persona=persona,
        stdout=None,
        stdin=None,
        is_interactive=is_interactive,
        cwd=cwd,
        logger=None,
        confirmation_prompt=confirmation_prompt,
        conversation=None,
    )


def make_persona(root: Path) -> Persona:
    sandbox = root / "sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)
    return Persona(
        name="p",
        config=PersonaConfig(name="p", generation={}),
        generation=None,  # type: ignore[arg-type]
        summarization=None,
        thought_condensation=None,
        tts=None,
        memory=None,
        toolsets=[],
        runtime=MagicMock(),
        managed_directories=[ManagedDirectory(name="sandbox", path=str(sandbox))],
    )


def make_home(tmp_path: Path) -> Path:
    """A fake home directory used as cwd, containing a secrets dir."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("SECRET-KEY", encoding="utf-8")
    (home / ".git").mkdir()  # git repo, so cwd writes would be pre-authorized
    (home / "notes.txt").write_text("hello", encoding="utf-8")
    return home


# ---------------------------------------------------------------------------
# path_is_in_hard_denied_dir / reason
# ---------------------------------------------------------------------------


class TestPathCheck:
    def test_matches_component(self, tmp_path: Path):
        assert path_is_in_hard_denied_dir(tmp_path / ".ssh")
        assert path_is_in_hard_denied_dir(tmp_path / ".ssh" / "id_rsa")
        assert path_is_in_hard_denied_dir(tmp_path / "a" / ".gnupg" / "b")

    def test_does_not_match_similar_names(self, tmp_path: Path):
        assert not path_is_in_hard_denied_dir(tmp_path / ".ssh_key")
        assert not path_is_in_hard_denied_dir(tmp_path / "ssh")
        assert not path_is_in_hard_denied_dir(tmp_path / "notes.txt")

    def test_reason_names_the_dir(self, tmp_path: Path):
        msg = hard_denied_reason(tmp_path / ".ssh" / "id_rsa")
        assert ".ssh" in msg
        assert "never accessible" in msg


# ---------------------------------------------------------------------------
# classify() — denied everywhere, reads and writes, no prompting
# ---------------------------------------------------------------------------


class TestClassifyHardDenied:
    def test_read_denied_inside_git_cwd(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        grant = classify(ctx, home / ".ssh" / "id_rsa", AccessMode.READ)
        assert isinstance(grant, Denied)
        assert ".ssh" in grant.reason

    def test_write_denied_inside_git_cwd(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        grant = classify(ctx, home / ".ssh" / "new_key", AccessMode.WRITE)
        assert isinstance(grant, Denied)

    def test_denied_inside_managed_dir(self, tmp_path: Path):
        persona = make_persona(tmp_path)
        sandbox = tmp_path / "sandbox"
        (sandbox / ".aws").mkdir()
        ctx = make_context(None, is_interactive=True, persona=persona)
        grant = classify(ctx, sandbox / ".aws" / "creds", AccessMode.READ)
        assert isinstance(grant, Denied)

    def test_sibling_files_still_allowed(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        from bond.fs_access import PreAuthorized

        assert isinstance(
            classify(ctx, home / "notes.txt", AccessMode.READ), PreAuthorized
        )
        assert isinstance(
            classify(ctx, home / "notes.txt", AccessMode.WRITE), PreAuthorized
        )
        # a similarly named file is NOT denied
        (home / ".ssh_key.pub").write_text("pub", encoding="utf-8")
        assert isinstance(
            classify(ctx, home / ".ssh_key.pub", AccessMode.READ), PreAuthorized
        )


# ---------------------------------------------------------------------------
# request_fs_access — Failure without prompting, even interactively
# ---------------------------------------------------------------------------


class TestRequestFsAccessHardDenied:
    def test_read_never_prompts(self, tmp_path: Path):
        home = make_home(tmp_path)
        prompts: list[str] = []
        ctx = make_context(home, is_interactive=True, prompts=prompts)
        res = request_fs_access(ctx, ".ssh/id_rsa", AccessMode.READ)
        assert isinstance(res, Failure)
        assert ".ssh" in res.failure()
        assert prompts == []

    def test_write_never_prompts(self, tmp_path: Path):
        home = make_home(tmp_path)
        prompts: list[str] = []
        ctx = make_context(home, is_interactive=True, prompts=prompts)
        res = request_fs_access(ctx, ".ssh/id_rsa", AccessMode.WRITE)
        assert isinstance(res, Failure)
        assert prompts == []

    def test_recursive_grant_does_not_cover_denied_children(self, tmp_path: Path):
        """A recursive grant on ~ must not let derived children reach ~/.ssh."""
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        res = request_fs_access(ctx, ".", AccessMode.READ, recursive=True)
        authorized = res.unwrap()
        # the wrapper for .ssh can be derived, but child() into it and every
        # content op on it are denied — without any filesystem access
        ssh = authorized.child(".ssh").unwrap()
        assert isinstance(ssh.iterdir(), Failure)
        assert ".ssh" in ssh.iterdir().failure()
        key = ssh.child("id_rsa")
        assert isinstance(key, Failure)
        assert ".ssh" in key.failure()
        # normal children still work
        child = authorized.child("notes.txt")
        assert child.unwrap().read_text().unwrap() == "hello"

    def test_iterdir_child_into_denied_dir_fails_content_ops(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        authorized = request_fs_access(ctx, ".", AccessMode.READ, recursive=True).unwrap()
        children = authorized.iterdir().unwrap()
        ssh_entry = next(c for c in children if c.path.name == ".ssh")
        # listing the .ssh directory itself is denied
        assert isinstance(ssh_entry.iterdir(), Failure)
        key = ssh_entry.child("id_rsa")
        assert isinstance(key, Failure)
        assert ".ssh" in key.failure()


# ---------------------------------------------------------------------------
# Tool-level behavior
# ---------------------------------------------------------------------------


class TestToolsHardDenied:
    def test_read_file_denied(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = read_file(ctx, ".ssh/id_rsa")
        assert "Permission denied" in result
        assert ".ssh" in result

    def test_create_file_denied(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = create_file(ctx, ".ssh/new", "x")
        assert "Permission denied" in result
        assert not (home / ".ssh" / "new").exists()

    def test_apply_patch_denied(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        patch = ".ssh/id_rsa\n<<<<<<< SEARCH\nSECRET-KEY\n=======\nhacked\n>>>>>>> REPLACE"
        result = apply_patch(ctx, patch)
        assert "Permission denied" in result
        assert (home / ".ssh" / "id_rsa").read_text(encoding="utf-8") == "SECRET-KEY"

    def test_remove_file_denied(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = remove_file(ctx, ".ssh/id_rsa")
        assert "Permission denied" in result
        assert (home / ".ssh" / "id_rsa").exists()

    def test_grep_recursive_skips_denied_dir(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = grep(ctx, "SECRET-KEY", ".")
        assert "No matches found" in result or "id_rsa" not in result
        # sanity: the non-secret file is found
        result2 = grep(ctx, "hello", ".")
        assert "hello" in result2

    def test_grep_directly_on_denied_dir_denied(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = grep(ctx, "SECRET-KEY", ".ssh")
        assert "Permission denied" in result

    def test_tree_marks_denied_dir_without_listing(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = tree(ctx, ".")
        assert ".ssh/ [access denied]" in result
        assert "id_rsa" not in result

    def test_list_directory_marks_denied_entry(self, tmp_path: Path):
        home = make_home(tmp_path)
        ctx = make_context(home, is_interactive=True)
        result = list_directory(ctx, ".")
        assert "[access denied]" in result
        assert "id_rsa" not in result
        assert "notes.txt" in result

    def test_denied_inside_managed_dir(self, tmp_path: Path):
        persona = make_persona(tmp_path)
        sandbox = tmp_path / "sandbox"
        (sandbox / ".ssh").mkdir()
        (sandbox / ".ssh" / "id_rsa").write_text("SECRET-KEY", encoding="utf-8")
        (sandbox / "ok.txt").write_text("hello", encoding="utf-8")
        prompts: list[str] = []
        ctx = make_context(None, is_interactive=True, prompts=prompts, persona=persona)
        result = read_file(ctx, "bond://sandbox/.ssh/id_rsa")
        assert "Permission denied" in result
        assert prompts == []
        # but the rest of the managed dir still works prompt-free
        assert read_file(ctx, "bond://sandbox/ok.txt") == "1:hello"
