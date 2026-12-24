"""Runtime environments: where BondRuntime gets its config, personas,
providers, prompts, skills and plugins from.

Two implementations:

- :class:`StaticRuntimeEnvironment` — everything is passed in memory
  (used by tests and embedded use).
- :class:`DynamicRuntimeEnvironment` — everything is loaded on demand
  from a config directory on disk (``~/.config/bond`` by default).
"""

from __future__ import annotations

import glob
import importlib.metadata
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from returns.result import Result

from bond.config import BondConfig
from bond.persona import PersonaConfig
from bond.plugins.bond_plugin import BondPlugin
from bond.providers.provider import Provider
from bond.skill import Skill

if TYPE_CHECKING:
    from bond.runtime.bond_runtime import BondRuntime

logger = logging.getLogger(__name__)


class RuntimeEnvironment(ABC):
    @abstractmethod
    def get_bond_config(self) -> BondConfig: ...
    @abstractmethod
    def get_conversations_path(self) -> Path | None: ...
    @abstractmethod
    def get_cache_path(self) -> Path | None: ...
    @abstractmethod
    def list_providers(self) -> list[str]: ...
    @abstractmethod
    def list_personas(self) -> list[str]: ...
    @abstractmethod
    def list_prompts(self) -> list[str]: ...
    @abstractmethod
    def list_skills(self) -> list[str]: ...
    @abstractmethod
    def get_plugins(self) -> dict[str, BondPlugin]: ...
    @abstractmethod
    def load_provider(self, name: str, runtime: "BondRuntime") -> Provider: ...
    @abstractmethod
    def load_persona(
        self, name: str, runtime: "BondRuntime"
    ) -> Result[PersonaConfig, str]: ...
    @abstractmethod
    def load_prompt(self, name: str, runtime: "BondRuntime") -> str: ...
    @abstractmethod
    def load_skill(self, name: str, runtime: "BondRuntime") -> Result[Skill, str]: ...
    @abstractmethod
    def get_plugin_data_base_dir(self) -> Path: ...
    @abstractmethod
    def get_vector_stores_path(self) -> Path: ...

    def get_data_dir(self) -> Path:
        """Base data directory (``~/.local/share/bond`` by default) for
        persona-scoped and other persisted runtime data. Overridden by both
        implementations to return the configured directory; the default keeps
        direct constructions of the subclasses working without a data dir."""
        return Path("~/.local/share/bond").expanduser().absolute()


class StaticRuntimeEnvironment(RuntimeEnvironment):
    def __init__(
        self,
        bond_config: BondConfig,
        providers: dict[str, Provider],
        personas: dict[str, PersonaConfig],
        plugins: dict[str, BondPlugin],
        prompts: dict[str, str],
        data_dir: Path | None = None,
        conversations_path: Path | None = None,
        cache_path: Path | None = None,
        skills: dict[str, Skill] | None = None,
    ):
        self._bond_config = bond_config
        self._providers = providers
        self._personas = personas
        self._plugins = plugins
        self._prompts = prompts
        self._skills = skills or {}
        self._data_dir = data_dir or Path("~/.local/share/bond").expanduser().absolute()
        self._conversations_path = conversations_path
        self._cache_path = cache_path

    def get_bond_config(self) -> BondConfig:
        return self._bond_config

    def get_conversations_path(self) -> Path | None:
        return self._conversations_path

    def get_cache_path(self) -> Path | None:
        return self._cache_path

    def list_providers(self) -> list[str]:
        return list(self._providers.keys())

    def list_personas(self) -> list[str]:
        return list(self._personas.keys())

    def list_prompts(self) -> list[str]:
        return list(self._prompts.keys())

    def list_skills(self) -> list[str]:
        return list(self._skills.keys())

    def get_plugins(self) -> dict[str, BondPlugin]:
        return self._plugins.copy()

    def load_provider(self, name: str, runtime: "BondRuntime") -> Provider:
        return self._providers[name]

    def load_persona(
        self, name: str, runtime: "BondRuntime"
    ) -> Result[PersonaConfig, str]:
        return Result.from_value(self._personas[name])

    def load_prompt(self, name: str, runtime: "BondRuntime") -> str:
        return self._prompts[name]

    def load_skill(self, name: str, runtime: "BondRuntime") -> Result[Skill, str]:
        if name not in self._skills:
            return Result.from_failure(f"Invalid skill name: {name}")
        return Result.from_value(self._skills[name])

    def get_plugin_data_base_dir(self) -> Path:
        return self._data_dir

    def get_vector_stores_path(self) -> Path:
        return self._data_dir / "vector_stores"

    def get_data_dir(self) -> Path:
        return self._data_dir


class DynamicRuntimeEnvironment(RuntimeEnvironment):
    def __init__(self, config_dir: Path, data_base_dir: Path):
        self._config_dir = config_dir
        self._data_base_dir = data_base_dir
        self._bond_config = BondConfig.load_from(config_dir / "config.json")

    def get_bond_config(self) -> BondConfig:
        return self._bond_config

    def get_conversations_path(self) -> Path:
        return self._data_base_dir / "conversations"

    def get_cache_path(self) -> Path:
        return self._data_base_dir

    def list_providers(self) -> list[str]:
        return [
            f[:-5]
            for f in glob.glob(
                "*.json", root_dir=(self._config_dir / "providers").as_posix()
            )
        ]

    def list_personas(self) -> list[str]:
        return [
            f[:-5]
            for f in glob.glob(
                "*.json", root_dir=(self._config_dir / "personas").as_posix()
            )
        ]

    def list_prompts(self) -> list[str]:
        return [
            f[:-3]
            for f in glob.glob(
                "*.md", root_dir=(self._config_dir / "prompts").as_posix()
            )
        ]

    def list_skills(self) -> list[str]:
        skills_dir = self._config_dir / "skills"
        if not skills_dir.is_dir():
            return []
        return sorted(
            entry.name
            for entry in skills_dir.iterdir()
            if entry.is_dir() and (entry / "SKILL.md").is_file()
        )

    def get_plugins(self) -> dict[str, BondPlugin]:
        try:
            logger.debug("Discovering Plugins")
            entry_points = importlib.metadata.entry_points()
            bond_plugins = entry_points.select(group="bond.plugins")
            if not bond_plugins:
                logger.debug("No plugins found in entry points.")
                return {}
            plugins: dict[str, BondPlugin] = {}
            for plugin_ep in bond_plugins:
                try:
                    plugin_class = plugin_ep.load()
                    # Lazy import: bond.runtime's package __init__ imports this
                    # module, so a module-level import would be circular.
                    from bond.runtime import BondRuntime

                    plugins[plugin_ep.name] = plugin_class(
                        BondRuntime.get_instance(),
                        self.get_plugin_data_base_dir() / f"plugins/{plugin_ep.name}",
                    )
                except Exception as e:
                    logger.error(f"Failed to load plugin {plugin_ep.name}: {e}")
            logger.debug(
                "Found Plugins: " + ", ".join(name for name, _ in plugins.items())
            )
            return plugins
        except Exception as e:
            logger.error(f"Failed to load plugins: {e}")
        return {}

    def load_provider(self, name: str, runtime: "BondRuntime") -> Provider:
        path = self._config_dir / f"providers/{name}.json"
        if not path.exists():
            raise ValueError(f"Invalid provider name: {name}. Path does not exist.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if (provider_type_name := data.get("type")) is None:
            raise ValueError(
                f"Missing provider type in {path}. Valid values are {runtime._provider_type_registry.get_names()}"
            )
        if (
            provider_type := runtime._provider_type_registry.get(provider_type_name)
        ) is None:
            raise ValueError(
                f"Unknown provider type in {path}: {provider_type_name}. Valid values are {runtime._provider_type_registry.get_names()}"
            )
        return provider_type.from_config(
            provider_type.get_config_type().model_validate(data, extra="forbid")
        )

    def load_persona(
        self, name: str, runtime: "BondRuntime"
    ) -> Result[PersonaConfig, str]:
        path = self._config_dir / f"personas/{name}.json"
        return PersonaConfig.from_file_safe(path, runtime)

    def load_prompt(self, name: str, runtime: "BondRuntime") -> str:
        path = self._config_dir / f"prompts/{name}.md"
        if not path.exists():
            raise ValueError(f"Invalid prompt name: {name}. Path does not exist.")
        return path.read_text(encoding="utf-8")

    def load_skill(self, name: str, runtime: "BondRuntime") -> Result[Skill, str]:
        skill_path = self._config_dir / "skills" / name
        return Skill.load_from(skill_path, fallback_name=name)

    def get_plugin_data_base_dir(self) -> Path:
        return self._data_base_dir / "plugins"

    def get_vector_stores_path(self) -> Path:
        return self._data_base_dir / "vector_stores"

    def get_data_dir(self) -> Path:
        return self._data_base_dir
