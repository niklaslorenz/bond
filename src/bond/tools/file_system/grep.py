"""Multi-file grep-like search tool using system grep/ripgrep."""

import platform
import shutil
import subprocess
from pathlib import Path

from returns.result import Failure

from bond.fs_access import (
    AccessMode,
    AuthorizedPath,
    HARD_DENIED_DIR_NAMES,
    path_is_in_hard_denied_dir,
)
from bond.tools import tool

# Batch size when passing explicit file lists to grep/rg, to stay well below
# ARG_MAX on large trees.
_FILE_BATCH_SIZE = 200


def _hard_denied_globs() -> list[str]:
    """rg exclusion globs pruning hard-denied directories (``.ssh`` etc.).

    ``-g '!.ssh'`` matches the directory name at any depth, so rg never
    descends into it — even under a recursive grant on an ancestor like the
    home directory.
    """
    return [f"!{name}" for name in sorted(HARD_DENIED_DIR_NAMES)]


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
            # ripgrep is recursive by default; exclusion globs prune the
            # hard-denied secrets directories.
            for glob in _hard_denied_globs():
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
        # it is harmless. Hard-denied dirs are excluded either via
        # --exclude-dir (GNU) or by enumerating files ourselves (BSD).
        cmd.append("-r")
        if search_dir:
            for name in sorted(HARD_DENIED_DIR_NAMES):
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


def _collect_files(root: AuthorizedPath) -> list[Path]:
    """Recursively collect searchable files under ``root``.

    Hard-denied directories (``.ssh`` etc.) are skipped entirely; symlinks
    are not followed (matches the behavior of ``grep -r``).
    """
    files: list[Path] = []

    def walk(node: AuthorizedPath) -> None:
        children_res = node.iterdir()
        if isinstance(children_res, Failure):
            return
        for child in children_res.unwrap():
            if path_is_in_hard_denied_dir(child.path):
                continue
            if child.is_symlink():
                continue
            if child.is_dir():
                walk(child)
            elif child.is_file():
                files.append(child.path)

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
    Searches recursively through directories by default.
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
) -> str:
    grant = context.request_fs_access(path, AccessMode.READ, recursive=recursive)
    if isinstance(grant, Failure):
        return grant.failure()
    authorized = grant.unwrap()
    search_path = authorized.path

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
        use_grep
        and platform.system() == "Darwin"
        and shutil.which("grep") is not None
    )
    # GNU grep supports --exclude-dir and --max-depth; ripgrep supports globs.
    native_dir_search = not bsd_grep

    # Decide what to search: either a single directory (backend recurses,
    # with hard-denied dirs excluded) or an explicit list of files.
    search_dir = False
    paths_to_search: list[Path] = []
    if authorized.is_file():
        paths_to_search.append(search_path)
    elif authorized.is_dir():
        if recursive and native_dir_search:
            search_dir = True
            paths_to_search.append(search_path)
        else:
            # Non-recursive directory search, or BSD grep: enumerate files
            # through the gated wrapper so hard-denied directories (e.g.
            # ~/.ssh under a grant on ~) are skipped.
            if recursive:
                paths_to_search = _collect_files(authorized)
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

    # Build and execute commands, batching explicit file lists to stay below
    # ARG_MAX on large trees.
    batches: list[list[Path]] = (
        [paths_to_search] if search_dir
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
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(context.cwd) if context.cwd is not None else None,
            )

            if result.returncode == 0:
                if result.stdout:
                    results.append(result.stdout.rstrip())
            elif result.returncode == 1:
                # grep/rg returns 1 when no matches found - this is fine
                pass
            else:
                return f"Error: grep/rg failed with exit code {result.returncode}: {result.stderr}"

        except Exception as e:
            return f"Error: Failed to execute grep/rg: {str(e)}"

    if not results:
        return "No matches found."

    if len(results) > 100:
        results.append(f"Found {len(results)} results. Output has been truncated")
        results = results[:100]

    return "\n".join(results)
