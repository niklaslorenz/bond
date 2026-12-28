"""Tests for the bond.runtime package.

Covers all three modules self-contained:

- bond.runtime.local — .bond directory discovery
- bond.runtime.environments — Static/DynamicRuntimeEnvironment
- bond.runtime.bond_runtime — the BondRuntime singleton

(Including the local-.bond integration tests formerly in test_local.py.)
"""

import importlib.metadata
import sys
import types
from pathlib import Path
from typing import Any, Type
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel
from returns.result import Failure, Success

from bond.config import (
    BondConfig,
    McpHttpServerConfig,
    McpStdioServerConfig,
)
from bond.persona import PersonaConfig
from bond.plugins.bond_plugin import BondPlugin
from bond.registry import NamedEntryRegistry
from bond.runtime import (
    LOCAL_DIR_NAME,
    BondRuntime,
    DynamicRuntimeEnvironment,
    RuntimeEnvironment,
    StaticRuntimeEnvironment,
    _default_toolsets,
    find_local_bond_dir,
)
from bond.subsystems.base import Subsystem
from bond.tools.mcp_toolset import McpToolset
from bond.tools.toolbox import Toolbox


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def runtime():
    """A fresh BondRuntime singleton for the duration of one test.

    The previous singleton (possibly shared with other test files) is
    restored afterwards so this file does not leak state.
    """
    old = BondRuntime._instance
    BondRuntime._instance = None
    rt = BondRuntime.get_instance()
    yield rt
    BondRuntime._instance = old


@pytest.fixture
def runtime_env(runtime: BondRuntime, tmp_path: Path):
    """Install a fresh dynamic environment in tmp_path on the runtime singleton
    and restore the previous state afterwards."""
    saved = {
        "_environment": runtime._environment,
        "_disable_local_config": runtime._disable_local_config,
        "_local_skill_cache": runtime._local_skill_cache,
        "_loaded_skills": runtime._loaded_skills,
        "_toolset_registry": runtime._toolset_registry,
        "_provider_type_registry": runtime._provider_type_registry,
        "_subsystem_type_registry": runtime._subsystem_type_registry,
    }
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    (config_dir / "skills").mkdir(parents=True)
    runtime._environment = DynamicRuntimeEnvironment(config_dir, data_dir)
    runtime._disable_local_config = False
    runtime._local_skill_cache = {}
    runtime._loaded_skills = NamedEntryRegistry()
    yield runtime, config_dir, data_dir
    for attr, value in saved.items():
        setattr(runtime, attr, value)


def _reinit(runtime: BondRuntime, config_dir: Path, data_dir: Path, **kwargs):
    """Re-run initialize_dynamic on the singleton without duplicate-registration
    errors (the builtin registries are cleared first, as initialize_dynamic
    does not clear them itself)."""
    runtime._toolset_registry.clear()
    runtime._provider_type_registry.clear()
    runtime._subsystem_type_registry.clear()
    return runtime.initialize_dynamic(
        config_dir=config_dir, data_dir=data_dir, enable_plugins=False, **kwargs
    )


def _write_skill(skills_dir: Path, name: str, instructions: str):
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: test skill\n---\n{instructions}\n",
        encoding="utf-8",
    )


def _make_static_env(**overrides) -> StaticRuntimeEnvironment:
    kwargs: dict[str, Any] = {
        "bond_config": BondConfig(),
        "providers": {},
        "personas": {},
        "plugins": {},
        "prompts": {},
    }
    kwargs.update(overrides)
    return StaticRuntimeEnvironment(**kwargs)


class _FakeProvider:
    """Minimal Provider-protocol implementation for load_provider tests."""

    class Config(BaseModel):
        type: str = "fake"
        url: str = ""

    @classmethod
    def get_config_type(cls) -> Type[BaseModel]:
        return cls.Config

    @classmethod
    def from_config(cls, config: BaseModel):
        self = cls()
        self.config = config
        return self


class _FakeSubsystem(Subsystem):
    type = "fake"

    @classmethod
    def from_config(cls, config: dict[str, Any], runtime) -> "_FakeSubsystem":
        return cls()

    def get_system_message_metadata(self, conversation):
        return None


class _GoodPlugin(BondPlugin):
    def on_enable(self):
        self.enabled = True


class _BadPlugin(BondPlugin):
    def on_enable(self):
        raise RuntimeError("cannot enable")


# ---------------------------------------------------------------------------
# bond.runtime.local — find_local_bond_dir
# ---------------------------------------------------------------------------


class TestFindLocalBondDir:
    def test_finds_in_start_dir(self, tmp_path: Path):
        (tmp_path / LOCAL_DIR_NAME).mkdir()
        assert find_local_bond_dir(tmp_path) == tmp_path / LOCAL_DIR_NAME

    def test_finds_in_parent(self, tmp_path: Path):
        (tmp_path / LOCAL_DIR_NAME).mkdir()
        sub = tmp_path / "sub"
        sub.mkdir()
        assert find_local_bond_dir(sub) == tmp_path / LOCAL_DIR_NAME

    def test_closest_wins(self, tmp_path: Path):
        outer = tmp_path / "outer"
        inner = outer / "inner"
        deep = outer / "deep"
        inner.mkdir(parents=True)
        deep.mkdir()
        (outer / LOCAL_DIR_NAME).mkdir()
        (inner / LOCAL_DIR_NAME).mkdir()
        assert find_local_bond_dir(inner) == inner / LOCAL_DIR_NAME
        assert find_local_bond_dir(deep) == outer / LOCAL_DIR_NAME

    def test_none_when_absent(self, tmp_path: Path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert find_local_bond_dir(empty) is None

    def test_file_start_uses_parent(self, tmp_path: Path):
        (tmp_path / LOCAL_DIR_NAME).mkdir()
        file = tmp_path / "file"
        file.touch()
        assert find_local_bond_dir(file) == tmp_path / LOCAL_DIR_NAME

    def test_oserror_on_candidate_is_skipped(self, tmp_path: Path, monkeypatch):
        (tmp_path / LOCAL_DIR_NAME).mkdir()
        sub = tmp_path / "sub"
        sub.mkdir()
        real_is_dir = Path.is_dir

        def fake_is_dir(self, *a, **k):
            if self.name == LOCAL_DIR_NAME:
                raise OSError("boom")
            return real_is_dir(self)

        monkeypatch.setattr(Path, "is_dir", fake_is_dir)
        # every .bond candidate raises -> walked to the root -> None
        assert find_local_bond_dir(sub) is None


# ---------------------------------------------------------------------------
# bond.runtime.environments — StaticRuntimeEnvironment
# ---------------------------------------------------------------------------


class TestStaticRuntimeEnvironment:
    def test_all_getters(self, tmp_path: Path):
        config = BondConfig()
        provider = _FakeProvider()
        persona = PersonaConfig(name="p", generation={})
        plugin = _GoodPlugin(MagicMock(), tmp_path / "plug")
        env = StaticRuntimeEnvironment(
            bond_config=config,
            providers={"prov": provider},
            personas={"pers": persona},
            plugins={"plug": plugin},
            prompts={"prompt": "hello"},
            data_dir=tmp_path / "data",
            conversations_path=tmp_path / "convos",
            cache_path=tmp_path / "cache",
            skills={"sk": MagicMock()},
        )
        rt = MagicMock()
        assert env.get_bond_config() is config
        assert env.get_conversations_path() == tmp_path / "convos"
        assert env.get_cache_path() == tmp_path / "cache"
        assert env.list_providers() == ["prov"]
        assert env.list_personas() == ["pers"]
        assert env.list_prompts() == ["prompt"]
        assert env.list_skills() == ["sk"]
        assert env.load_provider("prov", rt) is provider
        assert env.load_persona("pers", rt).unwrap() is persona
        assert env.load_prompt("prompt", rt) == "hello"
        assert env.load_skill("sk", rt).unwrap() is not None
        assert env.get_plugin_data_base_dir() == tmp_path / "data"
        assert env.get_vector_stores_path() == tmp_path / "data" / "vector_stores"

    def test_defaults_when_optional_args_omitted(self, tmp_path: Path):
        env = _make_static_env()
        assert env.get_conversations_path() is None
        assert env.get_cache_path() is None
        # default data dir is ~/.local/share/bond (absolute, expanded)
        assert env.get_plugin_data_base_dir().is_absolute()
        assert env.get_plugin_data_base_dir().name == "bond"
        assert env.get_vector_stores_path().parent == env.get_plugin_data_base_dir()

    def test_get_plugins_returns_a_copy(self, tmp_path: Path):
        plugin = _GoodPlugin(MagicMock(), tmp_path / "plug")
        env = _make_static_env(plugins={"plug": plugin})
        plugins = env.get_plugins()
        assert plugins == {"plug": plugin}
        plugins.clear()
        assert env.get_plugins() == {"plug": plugin}

    def test_load_skill_unknown_name_fails(self):
        env = _make_static_env()
        result = env.load_skill("nope", MagicMock())
        assert isinstance(result, Failure)
        assert "nope" in result.failure()

    def test_skills_default_to_empty(self):
        assert _make_static_env().list_skills() == []


# ---------------------------------------------------------------------------
# bond.runtime.environments — DynamicRuntimeEnvironment
# ---------------------------------------------------------------------------


class TestDynamicRuntimeEnvironment:
    def _make_env(self, tmp_path: Path) -> DynamicRuntimeEnvironment:
        config_dir = tmp_path / "config"
        config_dir.mkdir(parents=True)
        return DynamicRuntimeEnvironment(config_dir, tmp_path / "data")

    def test_constructor_loads_config_and_creates_missing(self, tmp_path: Path):
        # no config.json yet -> default BondConfig, parent dir created
        env = self._make_env(tmp_path)
        assert env.get_bond_config() == BondConfig()
        assert (tmp_path / "config").is_dir()

    def test_constructor_reads_existing_config(self, tmp_path: Path):
        config_dir = tmp_path / "config"
        config_dir.mkdir(parents=True)
        (config_dir / "config.json").write_text(
            '{"mcp": [{"type": "http", "name": "h", "uri": "http://x"}]}',
            encoding="utf-8",
        )
        env = DynamicRuntimeEnvironment(config_dir, tmp_path / "data")
        assert env.get_bond_config().mcp[0].name == "h"

    def test_path_getters(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        assert env.get_conversations_path() == tmp_path / "data" / "conversations"
        assert env.get_cache_path() == tmp_path / "data"
        assert env.get_plugin_data_base_dir() == tmp_path / "data" / "plugins"
        assert env.get_vector_stores_path() == tmp_path / "data" / "vector_stores"

    def test_list_providers_personas_prompts(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        (tmp_path / "config" / "providers").mkdir()
        (tmp_path / "config" / "providers" / "b.json").write_text("{}", encoding="utf-8")
        (tmp_path / "config" / "providers" / "a.json").write_text("{}", encoding="utf-8")
        (tmp_path / "config" / "providers" / "ignore.txt").write_text("x", encoding="utf-8")
        (tmp_path / "config" / "personas").mkdir()
        (tmp_path / "config" / "personas" / "p.json").write_text("{}", encoding="utf-8")
        (tmp_path / "config" / "prompts").mkdir()
        (tmp_path / "config" / "prompts" / "intro.md").write_text("hi", encoding="utf-8")

        assert sorted(env.list_providers()) == ["a", "b"]
        assert env.list_personas() == ["p"]
        assert env.list_prompts() == ["intro"]

    def test_list_providers_personas_prompts_empty_dirs(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        assert env.list_providers() == []
        assert env.list_personas() == []
        assert env.list_prompts() == []

    def test_list_skills(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        skills_dir = tmp_path / "config" / "skills"
        _write_skill(skills_dir, "b-skill", "b")
        _write_skill(skills_dir, "a-skill", "a")
        (skills_dir / "not-a-skill").mkdir()  # no SKILL.md -> skipped
        assert env.list_skills() == ["a-skill", "b-skill"]

    def test_list_skills_missing_dir_returns_empty(self, tmp_path: Path):
        env = DynamicRuntimeEnvironment(tmp_path / "config", tmp_path / "data")
        assert env.list_skills() == []

    def test_load_prompt(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        (tmp_path / "config" / "prompts").mkdir()
        (tmp_path / "config" / "prompts" / "p.md").write_text("content", encoding="utf-8")
        assert env.load_prompt("p", MagicMock()) == "content"

    def test_load_prompt_missing_raises(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        with pytest.raises(ValueError, match="Invalid prompt name: nope"):
            env.load_prompt("nope", MagicMock())

    def test_load_persona(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        (tmp_path / "config" / "personas").mkdir()
        (tmp_path / "config" / "personas" / "p.json").write_text(
            '{"name": "p", "generation": {}}', encoding="utf-8"
        )
        result = env.load_persona("p", MagicMock())
        assert isinstance(result, Success)
        assert result.unwrap().name == "p"

    def test_load_persona_missing_is_failure(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        result = env.load_persona("nope", MagicMock())
        assert isinstance(result, Failure)

    def test_load_skill(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        _write_skill(tmp_path / "config" / "skills", "pdf", "Use pdf tools.")
        result = env.load_skill("pdf", MagicMock())
        assert isinstance(result, Success)
        assert result.unwrap().instructions == "Use pdf tools."

    def test_load_skill_missing_is_failure(self, tmp_path: Path):
        env = self._make_env(tmp_path)
        result = env.load_skill("nope", MagicMock())
        assert isinstance(result, Failure)
        assert "nope" in result.failure()

    # -- load_provider ------------------------------------------------------

    def test_load_provider_missing_file(self, tmp_path: Path, runtime: BondRuntime):
        env = self._make_env(tmp_path)
        with pytest.raises(ValueError, match="Invalid provider name: nope"):
            env.load_provider("nope", runtime)

    def test_load_provider_missing_type(self, tmp_path: Path, runtime: BondRuntime):
        env = self._make_env(tmp_path)
        (tmp_path / "config" / "providers").mkdir()
        (tmp_path / "config" / "providers" / "p.json").write_text(
            '{"url": "x"}', encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Missing provider type"):
            env.load_provider("p", runtime)

    def test_load_provider_unknown_type(self, tmp_path: Path, runtime: BondRuntime):
        env = self._make_env(tmp_path)
        (tmp_path / "config" / "providers").mkdir()
        (tmp_path / "config" / "providers" / "p.json").write_text(
            '{"type": "nope"}', encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Unknown provider type"):
            env.load_provider("p", runtime)

    def test_load_provider_success(self, tmp_path: Path, runtime: BondRuntime):
        runtime._provider_type_registry.register("fake", _FakeProvider)
        env = self._make_env(tmp_path)
        (tmp_path / "config" / "providers").mkdir()
        (tmp_path / "config" / "providers" / "p.json").write_text(
            '{"type": "fake", "url": "http://x"}', encoding="utf-8"
        )
        provider = env.load_provider("p", runtime)
        assert isinstance(provider, _FakeProvider)
        assert provider.config.url == "http://x"

    # -- get_plugins (entry-point discovery) --------------------------------

    def _patch_entry_points(self, monkeypatch, eps):
        """eps: list of fake entry points, or an Exception to raise."""
        if isinstance(eps, Exception):
            monkeypatch.setattr(
                importlib.metadata, "entry_points", lambda *a, **k: (_ for _ in ()).throw(eps)
            )
            return

        class FakeEntryPoints:
            def select(self, group=None):
                assert group == "bond.plugins"
                return eps

        monkeypatch.setattr(
            importlib.metadata, "entry_points", lambda *a, **k: FakeEntryPoints()
        )

    def test_get_plugins_no_entry_points(self, tmp_path: Path, monkeypatch):
        self._patch_entry_points(monkeypatch, [])
        env = self._make_env(tmp_path)
        assert env.get_plugins() == {}

    def test_get_plugins_loads_and_instantiates(self, tmp_path: Path, monkeypatch):
        ep = MagicMock()
        ep.name = "my-plugin"
        ep.load.return_value = _GoodPlugin
        self._patch_entry_points(monkeypatch, [ep])

        env = self._make_env(tmp_path)
        plugins = env.get_plugins()
        assert list(plugins.keys()) == ["my-plugin"]
        plugin = plugins["my-plugin"]
        assert isinstance(plugin, _GoodPlugin)
        assert plugin.data_directory == (
            tmp_path / "data" / "plugins" / "plugins" / "my-plugin"
        )
        assert isinstance(plugin.runtime, BondRuntime)

    def test_get_plugins_skips_failing_entry_point(self, tmp_path: Path, monkeypatch):
        bad = MagicMock()
        bad.name = "bad"
        bad.load.side_effect = RuntimeError("broken")
        good = MagicMock()
        good.name = "good"
        good.load.return_value = _GoodPlugin
        self._patch_entry_points(monkeypatch, [bad, good])

        env = self._make_env(tmp_path)
        plugins = env.get_plugins()
        assert list(plugins.keys()) == ["good"]

    def test_get_plugins_entry_points_call_fails(self, tmp_path: Path, monkeypatch):
        self._patch_entry_points(monkeypatch, RuntimeError("no metadata"))
        env = self._make_env(tmp_path)
        assert env.get_plugins() == {}


# ---------------------------------------------------------------------------
# bond.runtime.bond_runtime — BondRuntime singleton & initialization
# ---------------------------------------------------------------------------


class TestBondRuntimeSingleton:
    def test_new_returns_same_instance(self, runtime: BondRuntime):
        assert BondRuntime() is runtime
        assert BondRuntime.get_instance() is runtime

    def test_get_instance_creates_when_missing(self):
        old = BondRuntime._instance
        BondRuntime._instance = None
        try:
            rt = BondRuntime.get_instance()
            assert rt is BondRuntime._instance
        finally:
            BondRuntime._instance = old

    def test_init_runs_only_once(self, runtime: BondRuntime):
        registry = runtime._toolset_registry
        runtime.__init__()
        assert runtime._toolset_registry is registry

    def test_get_env_asserts_when_not_initialized(self, runtime: BondRuntime):
        with pytest.raises(AssertionError, match="Runtime not initialized"):
            runtime.get_bond_config()


class TestInitializeStatic:
    def test_returns_static_env_and_registers_builtins(self, runtime: BondRuntime, tmp_path: Path):
        plugin = _GoodPlugin(runtime, tmp_path / "plug")
        env = runtime.initialize_static(
            config=BondConfig(),
            providers={},
            personas={},
            plugins={"plug": plugin},
            prompts={},
        )
        assert isinstance(env, StaticRuntimeEnvironment)
        assert runtime._environment is env
        # builtin toolsets / provider types / subsystem types registered
        names = runtime.list_toolsets()
        for expected in (
            "web", "file", "pdf", "shell", "local", "write", "test", "memory",
            "skills", "self",
        ):
            assert expected in names
        assert runtime.provider_type_registry.get("mistral") is not None
        assert runtime.provider_type_registry.get("ollama") is not None
        assert runtime.subsystem_type_registry().get("ems") is not None
        assert runtime.subsystem_type_registry().get("summarization") is not None
        assert runtime.subsystem_type_registry().get("thought_condensation") is not None
        # plugin registered and enabled
        assert runtime.list_plugins() == ["plug"]
        assert plugin.enabled is True
        assert runtime._loaded_plugins.get("plug") is plugin

    def test_default_toolsets_have_expected_names(self):
        assert {t.name for t in _default_toolsets} == {
            "web", "file", "pdf", "shell", "local", "write", "test", "memory",
            "notes", "skills", "self",
        }

    def test_disable_local_config_is_stored(self, runtime: BondRuntime, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / LOCAL_DIR_NAME).mkdir()
        runtime.initialize_static(
            config=BondConfig(),
            providers={},
            personas={},
            plugins={},
            prompts={},
            disable_local_config=True,
        )
        assert runtime.get_local_bond_dir() is None

    def test_mcp_toolsets_registered(self, runtime: BondRuntime):
        config = BondConfig(
            mcp=[
                McpStdioServerConfig(name="stdio-srv", command="run", args=["--x"]),
                McpHttpServerConfig(name="http-srv", uri="http://localhost:1"),
            ]
        )
        runtime.initialize_static(
            config=config, providers={}, personas={}, plugins={}, prompts={}
        )
        stdio = runtime.get_toolset("stdio-srv")
        http = runtime.get_toolset("http-srv")
        assert isinstance(stdio, McpToolset)
        assert isinstance(http, McpToolset)

    def test_mcp_entry_of_unknown_kind_reuses_previous_server_parameter(
        self, runtime: BondRuntime, monkeypatch
    ):
        # an mcp entry that is neither Stdio nor Http falls through both
        # isinstance checks; the loop keeps the previous server_parameter
        stdio = McpStdioServerConfig(name="stdio-srv", command="run", args=[])
        alien = MagicMock()
        alien.name = "alien-srv"
        config = MagicMock()
        config.mcp = [stdio, alien]
        monkeypatch.setattr(runtime, "get_bond_config", lambda: config)
        runtime._register_mcp_toolsets()
        assert isinstance(runtime.get_toolset("alien-srv"), McpToolset)

    def test_plugin_enable_failure_is_logged_not_raised(self, runtime: BondRuntime, tmp_path: Path):
        bad = _BadPlugin(runtime, tmp_path / "bad")
        runtime.initialize_static(
            config=BondConfig(),
            providers={},
            personas={},
            plugins={"bad": bad},
            prompts={},
        )
        # registered but not enabled
        assert runtime.list_plugins() == ["bad"]
        assert runtime._loaded_plugins.get("bad") is None

    def test_load_plugins_disabled_skips_on_enable(self, runtime: BondRuntime, tmp_path: Path):
        plugin = _GoodPlugin(runtime, tmp_path / "plug")
        runtime._environment = _make_static_env(plugins={"plug": plugin})
        runtime._load_plugins(enable_plugins=False)
        assert runtime.list_plugins() == ["plug"]
        assert not hasattr(plugin, "enabled")
        assert runtime._loaded_plugins.get("plug") is None


class TestInitializeDynamic:
    def test_with_explicit_dirs(self, runtime: BondRuntime, tmp_path: Path):
        config_dir = tmp_path / "config"
        data_dir = tmp_path / "data"
        env = runtime.initialize_dynamic(
            config_dir=config_dir, data_dir=data_dir, enable_plugins=False
        )
        assert isinstance(env, DynamicRuntimeEnvironment)
        assert env._config_dir == config_dir
        assert env._data_base_dir == data_dir
        assert runtime.list_toolsets()  # builtins registered

    def test_default_dirs_come_from_home(
        self, runtime: BondRuntime, tmp_path: Path, monkeypatch
    ):
        # redirect ~ into tmp_path so no real home directory is touched
        monkeypatch.setattr(
            Path, "expanduser", lambda self: tmp_path / str(self).replace("~", "home", 1)
        )
        env = runtime.initialize_dynamic(enable_plugins=False)
        assert env._config_dir == tmp_path / "home" / ".config" / "bond"
        assert env._data_base_dir == tmp_path / "home" / ".local" / "share" / "bond"


# ---------------------------------------------------------------------------
# BondRuntime delegation, registries, getters/caching
# ---------------------------------------------------------------------------


class TestBondRuntimeAccessors:
    def test_registry_properties(self, runtime: BondRuntime):
        runtime.initialize_static(
            config=BondConfig(), providers={}, personas={}, plugins={}, prompts={}
        )
        assert isinstance(runtime.provider_type_registry, NamedEntryRegistry)
        assert isinstance(runtime.subsystem_type_registry(), NamedEntryRegistry)
        assert isinstance(runtime.persona_type_registry, NamedEntryRegistry)
        assert runtime.toolset_registry.get("file") is not None
        assert isinstance(runtime.plugin_registry, NamedEntryRegistry)

    def test_env_delegation(self, runtime: BondRuntime, tmp_path: Path):
        config = BondConfig()
        env = StaticRuntimeEnvironment(
            bond_config=config,
            providers={"p": _FakeProvider()},
            personas={"pers": PersonaConfig(name="pers", generation={})},
            plugins={},
            prompts={"pr": "text"},
            data_dir=tmp_path / "data",
            conversations_path=tmp_path / "convos",
            cache_path=tmp_path / "cache",
            skills={"sk": MagicMock()},
        )
        runtime._environment = env
        assert runtime.get_bond_config() is config
        assert runtime.list_providers() == ["p"]
        assert runtime.list_personas() == ["pers"]
        assert runtime.list_prompts() == ["pr"]
        assert runtime.list_skills() == ["sk"]  # no local .bond dir in cwd of test? may add locals
        assert runtime.get_conversations_path() == tmp_path / "convos"
        assert runtime.get_cache_path() == tmp_path / "cache"
        assert runtime.get_vector_stores_path() == tmp_path / "data" / "vector_stores"
        assert runtime.get_data_dir() == tmp_path / "data"

    def test_get_data_dir_dynamic_and_default(self, runtime: BondRuntime, tmp_path: Path, monkeypatch):
        env = runtime.initialize_dynamic(
            config_dir=tmp_path / "cfg", data_dir=tmp_path / "dyn", enable_plugins=False
        )
        assert isinstance(env, DynamicRuntimeEnvironment)
        assert runtime.get_data_dir() == tmp_path / "dyn"

        # ABC default (~/.local/share/bond) when a subclass doesn't override
        monkeypatch.setattr(
            Path, "expanduser", lambda self: tmp_path / str(self).replace("~", "home", 1)
        )
        assert RuntimeEnvironment.get_data_dir(object()) == (
            tmp_path / "home" / ".local" / "share" / "bond"
        )

    def test_get_toolset_unknown_raises(self, runtime: BondRuntime):
        runtime.initialize_static(
            config=BondConfig(), providers={}, personas={}, plugins={}, prompts={}
        )
        with pytest.raises(ValueError, match="Unknown toolset name: nope"):
            runtime.get_toolset("nope")

    def test_build_toolbox(self, runtime: BondRuntime):
        runtime.initialize_static(
            config=BondConfig(), providers={}, personas={}, plugins={}, prompts={}
        )
        toolbox = runtime.build_toolbox(["file", "web"])
        assert isinstance(toolbox, Toolbox)

    def test_get_persona_caches_success(self, runtime: BondRuntime):
        persona = PersonaConfig(name="p", generation={})
        env = _make_static_env(personas={"p": persona})
        env.load_persona = MagicMock(wraps=env.load_persona)  # type: ignore[method-assign]
        runtime._environment = env
        first = runtime.get_persona("p")
        second = runtime.get_persona("p")
        assert isinstance(first, Success) and first.unwrap() is persona
        assert second.unwrap() is persona
        env.load_persona.assert_called_once()

    def test_get_persona_failure_not_cached(self, runtime: BondRuntime, tmp_path: Path):
        config_dir = tmp_path / "config"
        (config_dir / "personas").mkdir(parents=True)
        runtime._environment = DynamicRuntimeEnvironment(config_dir, tmp_path / "data")
        r1 = runtime.get_persona("missing")
        r2 = runtime.get_persona("missing")
        assert isinstance(r1, Failure) and isinstance(r2, Failure)
        assert runtime._loaded_personas.get("missing") is None

    def test_get_provider_caches(self, runtime: BondRuntime):
        provider = _FakeProvider()
        env = _make_static_env(providers={"p": provider})
        env.load_provider = MagicMock(wraps=env.load_provider)  # type: ignore[method-assign]
        runtime._environment = env
        assert runtime.get_provider("p") is provider
        assert runtime.get_provider("p") is provider
        env.load_provider.assert_called_once()

    def test_get_prompt_caches(self, runtime: BondRuntime):
        env = _make_static_env(prompts={"pr": "text"})
        env.load_prompt = MagicMock(wraps=env.load_prompt)  # type: ignore[method-assign]
        runtime._environment = env
        assert runtime.get_prompt("pr") == "text"
        assert runtime.get_prompt("pr") == "text"
        env.load_prompt.assert_called_once()

    def test_get_skill_from_env_caches_and_handles_failure(self, runtime: BondRuntime):
        skill = MagicMock()
        env = _make_static_env(skills={"sk": skill})
        env.load_skill = MagicMock(wraps=env.load_skill)  # type: ignore[method-assign]
        runtime._environment = env
        assert runtime.get_skill("sk").unwrap() is skill
        assert runtime.get_skill("sk").unwrap() is skill
        env.load_skill.assert_called_once_with("sk", runtime)
        # failure is returned but not cached
        fail = runtime.get_skill("missing")
        assert isinstance(fail, Failure)
        assert runtime._loaded_skills.get("missing") is None

    def test_clear_caches_forces_config_to_be_loaded_again(self, runtime: BondRuntime):
        env = _make_static_env(
            providers={"p": _FakeProvider()},
            personas={"p": PersonaConfig(name="p", generation={})},
            prompts={"pr": "text"},
            skills={"sk": MagicMock()},
        )
        env.load_provider = MagicMock(wraps=env.load_provider)  # type: ignore[method-assign]
        env.load_persona = MagicMock(wraps=env.load_persona)  # type: ignore[method-assign]
        env.load_prompt = MagicMock(wraps=env.load_prompt)  # type: ignore[method-assign]
        env.load_skill = MagicMock(wraps=env.load_skill)  # type: ignore[method-assign]
        runtime._environment = env

        runtime.get_provider("p")
        runtime.get_persona("p")
        runtime.get_prompt("pr")
        runtime.get_skill("sk")
        runtime._local_skill_cache[Path("/tmp/local-skill")] = MagicMock()

        runtime.clear_caches()

        assert runtime._loaded_providers.get_names() == []
        assert runtime._loaded_personas.get_names() == []
        assert runtime._loaded_prompts.get_names() == []
        assert runtime._loaded_skills.get_names() == []
        assert runtime._local_skill_cache == {}

        runtime.get_provider("p")
        runtime.get_persona("p")
        runtime.get_prompt("pr")
        runtime.get_skill("sk")

        assert env.load_provider.call_count == 2
        assert env.load_persona.call_count == 2
        assert env.load_prompt.call_count == 2
        assert env.load_skill.call_count == 2

    def test_load_vector_store_unknown_type(self, runtime: BondRuntime):
        runtime._environment = _make_static_env()
        with pytest.raises(ValueError, match="Unknown vector store type"):
            runtime.load_vector_store("vs", "chroma")

    def test_load_vector_store_faiss(self, runtime: BondRuntime, tmp_path: Path, monkeypatch):
        runtime._environment = _make_static_env(data_dir=tmp_path / "data")
        sentinel = object()
        calls = []

        class FakeFAISS:
            @classmethod
            def load_or_create(cls, path):
                calls.append(path)
                return sentinel

        fake_module = types.ModuleType("bond.vector_store.faiss_store")
        fake_module.FAISSVectorStore = FakeFAISS  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "bond.vector_store.faiss_store", fake_module)

        result = runtime.load_vector_store("my-vs", "faiss")
        assert result is sentinel
        assert calls == [tmp_path / "data" / "vector_stores" / "my-vs"]


class TestBuildSubsystems:
    def test_builds_registered_type(self, runtime: BondRuntime):
        runtime._subsystem_type_registry.register("fake", _FakeSubsystem)
        subsystems = runtime.build_subsystems([{"type": "fake", "extra": 1}])
        assert len(subsystems) == 1
        assert isinstance(subsystems[0], _FakeSubsystem)

    def test_missing_type_key_raises(self, runtime: BondRuntime):
        with pytest.raises(ValueError, match="Missing subsystem type"):
            runtime.build_subsystems([{"foo": 1}])

    def test_unknown_type_raises(self, runtime: BondRuntime):
        with pytest.raises(ValueError, match="Unknown subsystem type: nope"):
            runtime.build_subsystems([{"type": "nope"}])


# ---------------------------------------------------------------------------
# BondRuntime local .bond integration (from test_local.py)
# ---------------------------------------------------------------------------


class TestRuntimeLocalBondDir:
    def test_no_bond_dir(self, runtime_env, tmp_path: Path, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        # Run from a directory with no .bond in any ancestor (the repo itself
        # now has one, since .bond/scripts/run-tests.sh exists).
        monkeypatch.chdir(tmp_path)
        assert runtime.get_local_bond_dir() is None
        assert runtime.get_local_skills_path() is None
        assert runtime.get_local_scripts_path() is None
        assert runtime.get_local_conversations_path() is None

    def test_paths_point_into_bond_dir(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        monkeypatch.chdir(config_dir)
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_dir.mkdir()
        assert runtime.get_local_bond_dir() == bond_dir
        assert runtime.get_local_skills_path() == bond_dir / "skills"
        assert runtime.get_local_scripts_path() == bond_dir / "scripts"
        assert runtime.get_local_conversations_path() == bond_dir / "conversations"

    def test_disable_local_config_hides_bond_dir(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        monkeypatch.chdir(config_dir)
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_dir.mkdir()
        assert runtime.get_local_bond_dir() == bond_dir

        _reinit(runtime, config_dir, data_dir, disable_local_config=True)
        assert runtime.get_local_bond_dir() is None
        assert runtime.get_local_skills_path() is None


class TestLocalSkillPrecedence:
    def test_local_skill_shadows_global(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_dir.mkdir()
        _write_skill(config_dir / "skills", "ghost", "global instructions")
        _write_skill(bond_dir / "skills", "ghost", "local instructions")

        monkeypatch.chdir(config_dir)
        assert "ghost" in runtime.list_skills()
        skill = runtime.get_skill("ghost").unwrap()
        assert "local instructions" in skill.instructions

    def test_disable_local_config_returns_global(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_dir.mkdir()
        _write_skill(config_dir / "skills", "ghost", "global instructions")
        _write_skill(bond_dir / "skills", "ghost", "local instructions")

        monkeypatch.chdir(config_dir)
        _reinit(runtime, config_dir, data_dir, disable_local_config=True)
        skill = runtime.get_skill("ghost").unwrap()
        assert "global instructions" in skill.instructions

    def test_local_only_skill_not_listed_when_disabled(
        self, runtime_env, monkeypatch
    ):
        runtime, config_dir, data_dir = runtime_env
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_dir.mkdir()
        _write_skill(bond_dir / "skills", "local-only", "local only")

        monkeypatch.chdir(config_dir)
        assert "local-only" in runtime.list_skills()

        _reinit(runtime, config_dir, data_dir, disable_local_config=True)
        assert "local-only" not in runtime.list_skills()

    def test_local_skill_load_failure_returned(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_skills = bond_dir / "skills"
        bond_skills.mkdir(parents=True)
        # a dir that looks like a skill but has a broken SKILL.md is not
        # discoverable; instead force the failure via a SKILL.md that parses
        # but a missing dir entry: simulate by monkeypatching Skill.load_from
        monkeypatch.chdir(config_dir)
        (bond_skills / "broken").mkdir()
        (bond_skills / "broken" / "SKILL.md").write_text("x", encoding="utf-8")

        from bond import skill as skill_module

        monkeypatch.setattr(
            skill_module.Skill,
            "load_from",
            classmethod(lambda cls, path, fallback_name=None: Failure("bad skill")),
        )
        result = runtime.get_skill("broken")
        assert isinstance(result, Failure)
        assert "bad skill" in result.failure()


class TestListLocalSkills:
    def test_lists_local_skill_dirs_with_skill_md(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        bond_dir = config_dir / LOCAL_DIR_NAME
        _write_skill(bond_dir / "skills", "beta", "b")
        _write_skill(bond_dir / "skills", "alpha", "a")
        (bond_dir / "skills" / "no-md").mkdir(parents=True)  # no SKILL.md -> skip
        _write_skill(config_dir / "skills", "global-one", "g")  # not local

        monkeypatch.chdir(config_dir)
        assert runtime.list_local_skills() == ["alpha", "beta"]

    def test_empty_when_no_bond_dir(self, runtime_env, tmp_path, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        monkeypatch.chdir(tmp_path)
        assert runtime.list_local_skills() == []

    def test_empty_when_disabled(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        bond_dir = config_dir / LOCAL_DIR_NAME
        _write_skill(bond_dir / "skills", "local-only", "x")

        monkeypatch.chdir(config_dir)
        assert runtime.list_local_skills() == ["local-only"]

        _reinit(runtime, config_dir, data_dir, disable_local_config=True)
        assert runtime.list_local_skills() == []

    def test_empty_when_skills_path_not_a_dir(self, runtime_env, monkeypatch, tmp_path):
        runtime, config_dir, data_dir = runtime_env
        monkeypatch.chdir(config_dir)
        bond_dir = config_dir / LOCAL_DIR_NAME
        bond_dir.mkdir()
        (bond_dir / "skills").write_text("a file, not a dir", encoding="utf-8")
        assert runtime.list_local_skills() == []
        assert runtime.list_skills() == []  # list_skills handles non-dir too

    def test_list_skills_skips_non_skill_entries(self, runtime_env, monkeypatch):
        runtime, config_dir, data_dir = runtime_env
        bond_skills = config_dir / LOCAL_DIR_NAME / "skills"
        _write_skill(bond_skills, "real", "r")
        (bond_skills / "stray.txt").write_text("not a dir", encoding="utf-8")
        (bond_skills / "no-md").mkdir()  # dir without SKILL.md

        monkeypatch.chdir(config_dir)
        assert runtime.list_skills() == ["real"]


class TestPathKeyedSkillCache:
    def test_same_name_different_projects(self, runtime_env, tmp_path: Path, monkeypatch):
        runtime, _, _ = runtime_env
        old_cache = runtime._local_skill_cache
        old_loaded_skills = runtime._loaded_skills
        runtime._local_skill_cache = {}
        runtime._loaded_skills = NamedEntryRegistry()
        try:
            projects = []
            for name in ("proj_a", "proj_b"):
                project = tmp_path / name
                project.mkdir()
                bond_skills = project / LOCAL_DIR_NAME / "skills"
                bond_skills.mkdir(parents=True)
                _write_skill(bond_skills, "shared", f"instructions of {name}")
                projects.append(project)

            monkeypatch.chdir(projects[0])
            assert "proj_a" in runtime.get_skill("shared").unwrap().instructions

            monkeypatch.chdir(projects[1])
            assert "proj_b" in runtime.get_skill("shared").unwrap().instructions

            # going back must return the cached proj_a instance
            monkeypatch.chdir(projects[0])
            assert "proj_a" in runtime.get_skill("shared").unwrap().instructions
        finally:
            runtime._local_skill_cache = old_cache
            runtime._loaded_skills = old_loaded_skills


class TestRuntimeEnvironmentIsAbstract:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            RuntimeEnvironment()  # type: ignore[abstract]
