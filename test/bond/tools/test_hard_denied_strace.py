"""Syscall-level audit: no file syscall may ever touch a hard-denied directory.

Runs all file tools against a fake home directory containing ``.ssh`` under
``strace`` and asserts that no open/stat/readlink/unlink/... syscall targets
the denied directory or anything inside it. The fake home is created *before*
strace starts, so only tool syscalls are traced. Skipped when strace is not
installed.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("strace") is None, reason="strace not installed"
)

PROBE = r'''
import os
from pathlib import Path
from unittest.mock import MagicMock
from bond.persona import Persona, PersonaConfig
from bond.tools.file_system import (
    apply_patch, create_file, grep, list_directory, read_file, remove_file, search_file, tree,
)
from bond.tools.tool import ToolCallContext

persona = Persona(
    name="c4", config=PersonaConfig(name="c4", generation={}), generation=None,
    summarization=None, thought_condensation=None, tts=None, memory=None,
    toolsets=[], runtime=MagicMock(), managed_directories=[],
)
home = Path(os.environ["FAKE_HOME"])  # created by the parent, outside strace
c = ToolCallContext(
    persona=persona, stdout=None, stdin=None, is_interactive=True, cwd=home,
    logger=None, confirmation_prompt=lambda p: False, conversation=None,
)
read_file(c, ".ssh/id_rsa")
read_file(c, ".ssh")
create_file(c, ".ssh/new_key", "x")
apply_patch(c, ".ssh/id_rsa\n<<<<<<< SEARCH\nSECRET-KEY-DO-NOT-LEAK\n=======\nhacked\n>>>>>>> REPLACE")
remove_file(c, ".ssh/id_rsa")
grep(c, "SECRET", ".")
grep(c, "SECRET", ".ssh")
search_file(c, ".ssh/id_rsa", "SECRET")
tree(c, ".")
list_directory(c, ".")
read_file(c, "notes.txt")
grep(c, "hello", ".")
print("PROBE_DONE")
'''


def test_no_syscall_touches_hard_denied_dir(tmp_path: Path):
    # fake home created OUTSIDE strace so only tool syscalls are traced
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("SECRET-KEY-DO-NOT-LEAK", encoding="utf-8")
    (home / ".git").mkdir()
    (home / "notes.txt").write_text("hello notes SECRET", encoding="utf-8")

    env = dict(os.environ, FAKE_HOME=str(home))
    trace = tempfile.mktemp(prefix="strace.", suffix=".log")
    try:
        r = subprocess.run(
            [
                "strace", "-f", "-qq",
                "-e", "trace=openat,newfstatat,stat,statx,lstat,lstat64,getdents64,"
                       "readlink,readlinkat,unlink,unlinkat,mkdir,mkdirat,rename,renameat",
                "-o", trace,
                sys.executable, "-c", PROBE,
            ],
            capture_output=True, text=True, cwd=str(Path(__file__).parents[3]), env=env,
        )
        assert "PROBE_DONE" in r.stdout, r.stdout + r.stderr[-3000:]

        lines = Path(trace).read_text(errors="replace").splitlines()
        # any file syscall whose path argument targets the denied dir or inside it
        # (getdents64 on the PARENT only lists the name; opening/reading .ssh
        # itself would show up here)
        hits = [
            line for line in lines
            if re.search(r'"[^"]*/\.ssh(/|")', line) and "getdents64" not in line
        ]
        assert hits == [], "syscalls touched a hard-denied path:\n" + "\n".join(hits[:20])
    finally:
        Path(trace).unlink(missing_ok=True)
