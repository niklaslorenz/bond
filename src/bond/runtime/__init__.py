"""Bond Runtime - Central singleton for managing Bond's core registries, state, and environment.

This package is split into:

- :mod:`bond.runtime.local` — discovery of the project-local ``.bond`` directory
- :mod:`bond.runtime.environments` — the :class:`RuntimeEnvironment` ABC and its
  static/dynamic implementations
- :mod:`bond.runtime.bond_runtime` — the :class:`BondRuntime` singleton

All public names are re-exported here, so ``from bond.runtime import BondRuntime``
(and the environment classes) keep working unchanged.
"""

from bond.runtime.bond_runtime import (
    BondRuntime,
    _default_provider_types,
    _default_toolsets,
)
from bond.runtime.environments import (
    DynamicRuntimeEnvironment,
    RuntimeEnvironment,
    StaticRuntimeEnvironment,
)
from bond.runtime.local import LOCAL_DIR_NAME, find_local_bond_dir

__all__ = [
    "BondRuntime",
    "RuntimeEnvironment",
    "StaticRuntimeEnvironment",
    "DynamicRuntimeEnvironment",
    "LOCAL_DIR_NAME",
    "find_local_bond_dir",
    "_default_toolsets",
    "_default_provider_types",
]
