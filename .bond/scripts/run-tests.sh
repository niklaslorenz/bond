#!/bin/sh
# Run the bond test suite with the project venv (extra args go to pytest, e.g. run-tests.sh test/bond/test_local.py -v)
# Slow integration tests (TUI) are deselected by default via addopts in pyproject.toml.
# Include them with:  run-tests.sh -m slow                (only the slow ones)
#                     run-tests.sh -m "slow or not slow"  (everything)
exec .venv/bin/python -m pytest "$@"
