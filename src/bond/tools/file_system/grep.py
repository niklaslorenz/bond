"""Multi-file grep-like search tool using system grep/ripgrep."""

import asyncio
import os
import platform
import shutil
import signal
import subprocess
import time
from pathlib import Path

from returns.result import Failure

from bond.fs_access import (
    HARD_DENIED_DIR_NAMES,
    AccessMode,
    AuthorizedPath,
    path_is_in_hard_denied_dir,
)
from bond.tools import tool

# Batch size when passing explicit file lists to grep/rg, to stay well below
# ARG_MAX on large trees.
_FILE_BATCH_SIZE = 200

# Default per-call timeout for the grep/rg subprocess (0 = no limit).
_DEFAULT_TIMEOUT_S = 60

# Keep tool results bounded so a broad search cannot flood the model context.
_MAX_OUTPUT_LINES = 200
_MAX_OUTPUT_CHARS = 20_000

# How often the runner polls the subprocess while waiting, so a cancellation
# request (context.request_cancel) is noticed quickly.
_POLL_INTERVAL_S = 0.25


_RECURSIVE_EXCLUDED_DIR_NAMES = HARD_DENIED_DIR_NAMES | {".bond"}


def _recursive_exclusion_globs() -> list[str]:
    """Return rg globs that prune internal and hard-denied directories.

    ``.bond`` contains local conversation history and notes, which would
    otherwise repeatedly match searches for patterns from earlier turns.
    Explicit searches rooted inside ``.bond`` remain allowed.
    """
    return [f"!{name}" for name in sorted(_RECURSIVE_EXCLUDED_DIR_NAMES)]


def _build_grep_command(
    pattern: str,
    paths: list[Path],
    use_regex: bool,
    case_sensitive: bool,
    recursive: bool,
    context_lines: int,
    show_line_numbers: bool,
    use_ripgrep: bool,
    search_dir: bool,
) -> list[str]:
    """Build the grep/rg command line arguments.

    ``search_dir`` means ``paths`` holds a single directory that the backend
    should recurse into itself (with hard-denied dirs excluded). Otherwise the
    paths are explicit files passed to the backend.
    """
    cmd = []

    if use_ripgrep:
        cmd.append("rg")
        if search_dir:
            # Ripgrep is recursive by default; prune internal and secret dirs.
            for glob in _recursive_exclusion_globs():
                cmd.extend(["-g", glob])
        else:
            cmd.append("--max-depth=0")  # explicit files only
        if use_regex:
            cmd.append("-P")  # PCRE regex
        if not case_sensitive:
            cmd.append("-i")
        if show_line_numbers:
            cmd.append("-n")
        if context_lines > 0:
            cmd.append(f"-C{context_lines}")
        # Always show filenames and disable color
        cmd.extend(["--hidden", "-H"])
    else:
        cmd.append("grep")
        # -r is needed to accept directory arguments; with explicit file lists
        # it is harmless. Internal and hard-denied dirs are excluded either via
        # --exclude-dir (GNU) or by enumerating files ourselves (BSD).
        cmd.append("-r")
        if search_dir:
            for name in sorted(_RECURSIVE_EXCLUDED_DIR_NAMES):
                cmd.append(f"--exclude-dir={name}")
        if use_regex:
            # Use Perl-compatible regex if available, otherwise extended
            cmd.append("-P")
        if not case_sensitive:
            cmd.append("-i")
        if show_line_numbers:
            cmd.append("-n")
        if context_lines > 0:
            cmd.append(f"-C{context_lines}")
        # Always show filenames and disable color
        cmd.extend(["-H"])

    # -e + -- so the pattern and paths starting with '-' are not parsed as flags
    cmd.extend(["-e", pattern, "--"])
    cmd.extend(str(p) for p in paths)

    return cmd


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Kill the process and all its children (best effort, cross-platform)."""
    try:
        if os.name == "posix":
            # start_new_session=True made the child a process group leader,
            # so killing the group also reaps e.g. pipeline children.
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


# After killing a subprocess we still drain its pipes — but with a cap, so a
# process stuck in uninterruptible sleep (D-state, e.g. a dead NAS) cannot
# block the tool thread forever while reading the pipes.
_DRAIN_TIMEOUT_S = 5

# How many trailing lines of partial output to include in timeout/cancel
# error messages (grep output lines are independent, so partials are still
# useful matches).
_PARTIAL_OUTPUT_LINES = 50


def _kill_and_drain(proc: subprocess.Popen) -> str:
    """Kill the process group, then drain whatever output it already wrote.

    ``communicate()`` accumulates partial output internally across
    ``TimeoutExpired`` retries, so calling it again after the kill returns
    everything the process wrote up to that point (as bytes on POSIX even in
    text mode — decoded here). Returns "" if draining fails or times out.
    """
    _kill_process_group(proc)
    try:
        out, _ = proc.communicate(timeout=_DRAIN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)  # maybe the first SIGKILL raced the D-state
        try:
            proc.wait(timeout=_DRAIN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return ""
        return ""
    if isinstance(out, bytes):
        out = out.decode(errors="replace")
    return out or ""


def _format_partial(partial: str) -> str:
    lines = partial.rstrip().splitlines()
    shown = lines[-_PARTIAL_OUTPUT_LINES:]
    omitted = len(lines) - len(shown)
    note = f" (+{omitted} earlier lines omitted)" if omitted > 0 else ""
    body = "\n".join(shown)
    return f"Partial output before it was stopped:{note}\n{body}" if body else ""


def _format_results(results: list[str]) -> str:
    """Join batch output and enforce the model-context output budget."""
    output = "\n".join(results)
    lines = output.split("\n")
    if len(lines) <= _MAX_OUTPUT_LINES and len(output) <= _MAX_OUTPUT_CHARS:
        return output

    notice = (
        f"... Output truncated (limit: {_MAX_OUTPUT_LINES} lines, "
        f"{_MAX_OUTPUT_CHARS} characters). Narrow the path/pattern or reduce "
        "context_lines."
    )
    limited = "\n".join(lines[:_MAX_OUTPUT_LINES])
    budget = max(0, _MAX_OUTPUT_CHARS - len(notice) - 1)
    limited = limited[:budget]
    return f"{limited}\n{notice}" if limited else notice


def _run_grep_process(
    cmd: list[str],
    cwd: Path | None,
    cancel: asyncio.Event,
    timeout: int,
) -> tuple[int, str, str, str | None]:
    """Run a grep/rg command cooperatively.

    Polls the subprocess so that the ``cancel`` event (captured from
    ``context.request_cancel``; set on user cancellation, e.g. ``!cancel``)
    and the per-call ``timeout`` are honoured by killing the whole process
    group. Returns ``(returncode, stdout, stderr, error)`` where ``error`` is
    a user-facing message if the process was cancelled or timed out; partial
    output written before the kill is kept in ``stdout`` and also appended to
    the error message (the exit code is then meaningless).
    """
    popen_kwargs = {}
    if os.name == "posix":
        # own process group -> killpg reaches pipeline children too
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
        **popen_kwargs,
    )
    deadline = time.monotonic() + timeout if timeout > 0 else None
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=_POLL_INTERVAL_S)
            return proc.returncode, stdout, stderr, None
        except subprocess.TimeoutExpired:
            if cancel.is_set():
                partial = _kill_and_drain(proc)
                msg = "Search cancelled by user (grep process killed)."
                extra = _format_partial(partial)
                if extra:
                    msg = f"{msg}\n{extra}"
                return proc.returncode, partial, "", msg
            if deadline is not None and time.monotonic() >= deadline:
                partial = _kill_and_drain(proc)
                msg = (
                    f"Error: search timed out after {timeout}s and was killed. "
                    "Try a narrower path, recursive=false, timeout=0 to wait "
                    "indefinitely, or ripgrep if available."
                )
                extra = _format_partial(partial)
                if extra:
                    msg = f"{msg}\n{extra}"
                return proc.returncode, partial, "", msg


def _collect_files(root: AuthorizedPath, cancel: asyncio.Event) -> list[Path]:
    """Recursively collect searchable files under ``root``.

    ``.bond`` and hard-denied directories (``.ssh`` etc.) are skipped when
    encountered below the search root; symlinks are not followed (matching
    ``grep -r``). Polls ``cancel``
    so a walk over a huge/slow tree (e.g. a NAS mount) stops early on user
    cancellation.
    """
    files: list[Path] = []

    def walk(node: AuthorizedPath) -> bool:
        if cancel.is_set():
            return False
        children_res = node.iterdir()
        if isinstance(children_res, Failure):
            return True
        for child in children_res.unwrap():
            if path_is_in_hard_denied_dir(child.path):
                continue
            if child.is_symlink():
                continue
            # Compare the child name, not the absolute path: an explicit search
            # rooted inside .bond must not exclude its own descendants.
            if child.is_dir() and child.path.name == ".bond":
                continue
            if child.is_dir():
                if not walk(child):
                    return False
            elif child.is_file():
                files.append(child.path)
        return True

    walk(root)
    return files


@tool.tool(
    name="grep",
    description="""
    Search for a pattern across multiple files using system grep or ripgrep.
    You are only expected to access locations inside the current working directory.
    When accessing paths outside of the current working directory, the user has to manually grant access.
    
    Requires grep or ripgrep (rg) to be installed on the system.
    Supports literal string matching and regular expressions.
    Searches recursively through directories by default, skipping .bond
    directories. An explicit path inside .bond can still be searched.
    Output paths are relative to the search root. Results are capped at
    200 lines and 20,000 characters; narrow the search if truncated.
    """,
    parameters={
        "pattern": tool.FunctionParameter(
            type="string", description="The text or regex pattern to search for."
        ),
        "path": tool.FunctionParameter(
            type="string", description="File or directory path to search in."
        ),
        "use_regex": tool.FunctionParameter(
            type="boolean",
            description="Whether to treat pattern as a regular expression. Default is False.",
        ),
        "case_sensitive": tool.FunctionParameter(
            type="boolean",
            description="Whether the search should be case-sensitive. Default is True.",
        ),
        "recursive": tool.FunctionParameter(
            type="boolean",
            description="Whether to search recursively in directories. Default is True.",
        ),
        "context_lines": tool.FunctionParameter(
            type="integer",
            description="Number of lines before/after each match to show for context. Default is 0.",
        ),
        "show_line_numbers": tool.FunctionParameter(
            type="boolean",
            description="Whether to prepend line numbers to matching lines. Default is True.",
        ),
        "timeout": tool.FunctionParameter(
            type="integer",
            description=(
                f"Maximum seconds to wait for the search before killing it "
                f"(default {_DEFAULT_TIMEOUT_S}, 0 = wait indefinitely). Useful "
                f"on slow filesystems (e.g. network mounts)."
            ),
        ),
    },
    required=["pattern", "path"],
)
def grep(
    context: tool.ToolCallContext,
    pattern: str,
    path: str,
    use_regex: bool = False,
    case_sensitive: bool = True,
    recursive: bool = True,
    context_lines: int = 0,
    show_line_numbers: bool = True,
    timeout: int = _DEFAULT_TIMEOUT_S,
) -> str:
    grant = context.request_fs_access(path, AccessMode.READ, recursive=recursive)
    if isinstance(grant, Failure):
        return grant.failure()
    authorized = grant.unwrap()
    search_path = authorized.path
    timeout = max(0, int(timeout))
    # Capture the cooperative cancel signal once: the loop replaces the event
    # object at the start of each batch, so polling this reference keeps
    # working even if this call is cancelled and abandoned mid-flight.
    cancel = context.request_cancel

    if not authorized.exists():
        return f"Error: path does not exist: {search_path}"

    # Check for ripgrep first, then grep
    use_ripgrep = shutil.which("rg") is not None
    use_grep = not use_ripgrep and shutil.which("grep") is not None

    if not use_ripgrep and not use_grep:
        return (
            "Error: Neither ripgrep (rg) nor grep is available on this system. "
            "Please install ripgrep (recommended) or grep to use this tool."
        )

    # BSD grep (macOS) supports neither --exclude-dir nor --max-depth, so
    # there we always enumerate the files ourselves and pass explicit lists.
    bsd_grep = (
        use_grep and platform.system() == "Darwin" and shutil.which("grep") is not None
    )
    # GNU grep supports --exclude-dir and --max-depth; ripgrep supports globs.
    native_dir_search = not bsd_grep

    # Decide what to search: either a single directory (backend recurses,
    # with hard-denied dirs excluded) or an explicit list of files.
    search_dir = False
    paths_to_search: list[Path] = []
    if authorized.is_file():
        search_root = search_path.parent
        paths_to_search.append(search_path)
    elif authorized.is_dir():
        search_root = search_path
        if recursive and native_dir_search:
            search_dir = True
            paths_to_search.append(search_path)
        else:
            # Non-recursive directory search, or BSD grep: enumerate files
            # through the gated wrapper so hard-denied directories (e.g.
            # ~/.ssh under a grant on ~) are skipped.
            if recursive:
                paths_to_search = _collect_files(authorized, cancel)
                if cancel.is_set():
                    return "Search cancelled by user while listing files."
            else:
                children_res = authorized.iterdir()
                if isinstance(children_res, Failure):
                    return f"Error: Cannot read directory: {search_path}"
                paths_to_search = [
                    c.path
                    for c in children_res.unwrap()
                    # denied check first: no stat on hard-denied entries
                    if not path_is_in_hard_denied_dir(c.path) and c.is_file()
                ]
    else:
        return f"Error: path is neither file nor directory: {search_path}"

    if not paths_to_search:
        return "No files found to search."

    # Run from the search root so grep/rg emit short relative paths instead of
    # repeating a long absolute path on every match and context line.
    if search_dir:
        paths_to_search = [Path(".")]
    else:
        paths_to_search = [path.relative_to(search_root) for path in paths_to_search]

    # Build and execute commands, batching explicit file lists to stay below
    # ARG_MAX on large trees.
    batches: list[list[Path]] = (
        [paths_to_search]
        if search_dir
        else [
            paths_to_search[i : i + _FILE_BATCH_SIZE]
            for i in range(0, len(paths_to_search), _FILE_BATCH_SIZE)
        ]
    )
    results: list[str] = []
    for batch in batches:
        cmd = _build_grep_command(
            pattern=pattern,
            paths=batch,
            use_regex=use_regex,
            case_sensitive=case_sensitive,
            recursive=recursive,
            context_lines=context_lines,
            show_line_numbers=show_line_numbers,
            use_ripgrep=use_ripgrep,
            search_dir=search_dir,
        )

        try:
            returncode, stdout, stderr, error = _run_grep_process(
                cmd,
                search_root,
                cancel,
                timeout,
            )
        except Exception as e:
            return f"Error: Failed to execute grep/rg: {str(e)}"

        if error is not None:
            # cancelled by user or timed out — abort the whole call
            return error

        if returncode == 0:
            if stdout:
                results.append(stdout.rstrip())
        elif returncode == 1:
            # grep/rg returns 1 when no matches found - this is fine
            pass
        else:
            return f"Error: grep/rg failed with exit code {returncode}: {stderr}"

    if not results:
        return "No matches found."

    return _format_results(results)
