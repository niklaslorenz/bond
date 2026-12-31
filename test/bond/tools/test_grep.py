"""Tests for bond.tools.file_system.grep — cooperative cancellation & timeout."""

import importlib
import os
import signal
import sys
import threading
import time
from pathlib import Path

from bond.tools.file_system.grep import _run_grep_process, grep
from bond.tools.tool import ToolCallContext

# the package re-exports the *tool object* as `grep`; get the real module
grep_module = importlib.import_module("bond.tools.file_system.grep")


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


def sleep_cmd(seconds: float) -> list[str]:
    return [sys.executable, "-c", f"import time; time.sleep({seconds})"]


class TestRunGrepProcess:
    def test_completes_normally(self, tmp_path):
        ctx = make_context(tmp_path)
        rc, out, err, error = _run_grep_process(
            [sys.executable, "-c", "print('hello')"],
            tmp_path,
            ctx.request_cancel,
            timeout=10,
        )
        assert error is None
        assert rc == 0
        assert out.strip() == "hello"

    def test_timeout_kills_process(self, tmp_path):
        ctx = make_context(tmp_path)
        start = time.monotonic()
        rc, out, err, error = _run_grep_process(
            sleep_cmd(30), tmp_path, ctx.request_cancel, timeout=1
        )
        elapsed = time.monotonic() - start
        assert error is not None and "timed out after 1s" in error
        assert elapsed < 10  # did not wait for the full 30s sleep
        if os.name == "posix":
            assert rc == -signal.SIGKILL

    def test_zero_timeout_waits_indefinitely(self, tmp_path):
        ctx = make_context(tmp_path)
        rc, out, err, error = _run_grep_process(
            [sys.executable, "-c", "print('done')"],
            tmp_path,
            ctx.request_cancel,
            timeout=0,
        )
        assert error is None
        assert rc == 0

    def test_timeout_keeps_partial_output(self, tmp_path):
        """On timeout the process is killed, but output it already wrote is
        not lost: communicate() accumulates partials across TimeoutExpired,
        and we surface them in the error message."""
        ctx = make_context(tmp_path)
        cmd = [
            sys.executable, "-c",
            "print('match-line-1', flush=True); "
            "print('match-line-2', flush=True); "
            "import time; time.sleep(30)",
        ]
        rc, out, err, error = _run_grep_process(
            cmd, tmp_path, ctx.request_cancel, timeout=1
        )
        assert error is not None and "timed out after 1s" in error
        assert "match-line-1" in error and "match-line-2" in error
        assert "Partial output" in error
        assert "match-line-1" in out  # also returned as stdout
        if os.name == "posix":
            assert rc == -signal.SIGKILL

    def test_cancel_event_kills_process(self, tmp_path):
        ctx = make_context(tmp_path)
        result = {}

        def run():
            result["res"] = _run_grep_process(
                sleep_cmd(30), tmp_path, ctx.request_cancel, timeout=0
            )

        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.5)  # let the subprocess start
        ctx.request_cancel.set()
        t.join(timeout=10)
        assert not t.is_alive(), "runner did not return after cancel"
        rc, out, err, error = result["res"]
        assert error is not None and "cancelled" in error
        if os.name == "posix":
            assert rc == -signal.SIGKILL


class TestGrepTool:
    def test_finds_match(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello world\n")
        ctx = make_context(tmp_path)
        result = grep(ctx, pattern="hello", path=str(tmp_path))
        assert "hello world" in result

    def test_no_match(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello world\n")
        ctx = make_context(tmp_path)
        result = grep(ctx, pattern="zzz-not-there", path=str(tmp_path))
        assert result == "No matches found."

    def test_output_paths_are_relative_to_search_root(self, tmp_path):
        root = tmp_path / "project"
        src = root / "src"
        src.mkdir(parents=True)
        (src / "a.txt").write_text("before\nhello world\nafter\n")
        ctx = make_context(tmp_path)

        result = grep(ctx, pattern="hello", path=str(root), context_lines=1)

        assert str(root) not in result
        assert "src/a.txt" in result
        assert "before" in result
        assert "hello world" in result
        assert "after" in result

    def test_single_file_output_uses_file_name(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_text("hello world\n")
        ctx = make_context(tmp_path)

        result = grep(ctx, pattern="hello", path=str(path))

        assert result == "a.txt:1:hello world"

    def test_recursive_search_skips_bond_but_explicit_search_allows_it(
        self, tmp_path
    ):
        conversations = tmp_path / ".bond" / "conversations"
        conversations.mkdir(parents=True)
        (conversations / "saved.json").write_text("repeated pattern\n")
        (tmp_path / "source.txt").write_text("repeated pattern\n")
        ctx = make_context(tmp_path)

        recursive_result = grep(ctx, pattern="repeated pattern", path=".")
        explicit_result = grep(
            ctx, pattern="repeated pattern", path=".bond/conversations"
        )

        assert "source.txt" in recursive_result
        assert ".bond" not in recursive_result
        assert "saved.json" in explicit_result

    def test_recursive_search_skips_nested_bond(self, tmp_path):
        nested = tmp_path / "project" / ".bond" / "conversations"
        nested.mkdir(parents=True)
        (nested / "saved.json").write_text("repeated pattern\n")
        (tmp_path / "project" / "source.txt").write_text("repeated pattern\n")
        ctx = make_context(tmp_path)

        result = grep(ctx, pattern="repeated pattern", path="project")

        assert "source.txt" in result
        assert ".bond" not in result

    def test_file_collector_skips_bond(self, tmp_path, monkeypatch):
        bond_dir = tmp_path / ".bond" / "conversations"
        bond_dir.mkdir(parents=True)
        (bond_dir / "saved.json").write_text("repeated pattern\n")
        (tmp_path / "source.txt").write_text("repeated pattern\n")
        ctx = make_context(tmp_path)
        monkeypatch.setattr(
            grep_module.shutil,
            "which",
            lambda name: "/usr/bin/grep" if name == "grep" else None,
        )
        monkeypatch.setattr(grep_module.platform, "system", lambda: "Darwin")

        result = grep(ctx, pattern="repeated pattern", path=".")

        assert "source.txt" in result
        assert ".bond" not in result

    def test_file_collector_allows_explicit_bond_search(self, tmp_path, monkeypatch):
        conversations = tmp_path / ".bond" / "conversations"
        conversations.mkdir(parents=True)
        (conversations / "saved.json").write_text("repeated pattern\n")
        ctx = make_context(tmp_path)
        monkeypatch.setattr(
            grep_module.shutil,
            "which",
            lambda name: "/usr/bin/grep" if name == "grep" else None,
        )
        monkeypatch.setattr(grep_module.platform, "system", lambda: "Darwin")

        result = grep(
            ctx, pattern="repeated pattern", path=".bond/conversations"
        )

        assert "saved.json" in result

    def test_output_is_capped_by_line_count(self, tmp_path):
        line_count = grep_module._MAX_OUTPUT_LINES + 20
        (tmp_path / "a.txt").write_text(
            "".join(f"match {i}\n" for i in range(line_count))
        )
        ctx = make_context(tmp_path)

        result = grep(ctx, pattern="match", path=str(tmp_path))

        lines = result.splitlines()
        assert len(lines) == grep_module._MAX_OUTPUT_LINES + 1
        assert lines[-1].startswith("... Output truncated")
        assert f"match {line_count - 1}" not in result

    def test_output_is_capped_by_character_count(self, tmp_path):
        (tmp_path / "a.txt").write_text(
            "match " + "x" * (grep_module._MAX_OUTPUT_CHARS + 100)
        )
        ctx = make_context(tmp_path)

        result = grep(ctx, pattern="match", path=str(tmp_path))

        assert len(result) <= grep_module._MAX_OUTPUT_CHARS
        assert "Output truncated" in result

    def test_timeout_parameter_kills_slow_search(self, tmp_path, monkeypatch):
        (tmp_path / "a.txt").write_text("hello\n")
        ctx = make_context(tmp_path)
        monkeypatch.setattr(
            grep_module, "_build_grep_command", lambda **kwargs: sleep_cmd(30)
        )
        start = time.monotonic()
        result = grep(ctx, pattern="hello", path=str(tmp_path), timeout=1)
        elapsed = time.monotonic() - start
        assert "timed out after 1s" in result
        assert elapsed < 10

    def test_cancel_event_kills_running_search(self, tmp_path, monkeypatch):
        (tmp_path / "a.txt").write_text("hello\n")
        ctx = make_context(tmp_path)
        monkeypatch.setattr(
            grep_module, "_build_grep_command", lambda **kwargs: sleep_cmd(30)
        )
        result = {}

        def run():
            result["r"] = grep(ctx, pattern="hello", path=str(tmp_path), timeout=0)

        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.5)  # let the subprocess start
        ctx.request_cancel.set()
        t.join(timeout=10)
        assert not t.is_alive()
        assert "cancelled" in result["r"]

    def test_cancelled_during_file_listing(self, tmp_path, monkeypatch):
        """Recursive search on BSD-grep enumerates files itself; a cancel set
        during that walk aborts early with a clear message."""
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "a.txt").write_text("x\n")
        ctx = make_context(tmp_path)
        ctx.request_cancel.set()
        # force the enumerate-files path: no rg, "Darwin" grep
        monkeypatch.setattr(
            grep_module.shutil,
            "which",
            lambda name: "/usr/bin/grep" if name == "grep" else None,
        )
        monkeypatch.setattr(grep_module.platform, "system", lambda: "Darwin")
        result = grep(ctx, pattern="x", path=str(tmp_path), recursive=True)
        assert result == "Search cancelled by user while listing files."

    def test_timeout_parameter_is_advertised(self):
        props = grep.description.function.parameters.properties
        assert "timeout" in props
        assert props["timeout"].type == "integer"
