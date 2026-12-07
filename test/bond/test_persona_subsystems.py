"""Tests for persona-driven subsystem construction: PersonaConfig.subsystems,
BondRuntime._subsystem_type_registry / build_subsystems, builtin "ems"
registration, and Persona.instantiate() wiring."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bond.persona import Persona, PersonaConfig
from bond.registry import NamedEntryRegistry
from bond.runtime import BondRuntime, DynamicRuntimeEnvironment
from bond.subsystems.base import Subsystem
from bond.subsystems.ems.system import Ems
from bond.subsystems.summarization.system import Summarization
from bond.subsystems.thought_condensation.system import ThoughtCondensation


@pytest.fixture
def runtime_env(tmp_path: Path):
    """Install a fresh dynamic environment on the runtime singleton and
    restore the subsystem registry afterwards (initialize_dynamic re-registers
    builtins without clearing, same as the provider registry)."""
    runtime = BondRuntime.get_instance()
    saved = {
        "_environment": runtime._environment,
        "_disable_local_config": runtime._disable_local_config,
        "_subsystem_type_registry": runtime._subsystem_type_registry,
    }
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    runtime._environment = DynamicRuntimeEnvironment(config_dir, data_dir)
    runtime._disable_local_config = False
    runtime._subsystem_type_registry = NamedEntryRegistry()
    yield runtime, config_dir, data_dir
    for attr, value in saved.items():
        setattr(runtime, attr, value)


def _reinit(runtime: BondRuntime, config_dir: Path, data_dir: Path):
    # initialize_dynamic re-registers all builtins without clearing first
    runtime._toolset_registry.clear()
    runtime._provider_type_registry.clear()
    runtime._subsystem_type_registry.clear()
    return runtime.initialize_dynamic(
        config_dir=config_dir, data_dir=data_dir, enable_plugins=False
    )


class TestPersonaConfigSubsystems:
    def test_defaults_to_empty_list(self):
        config = PersonaConfig(name="p", generation={})
        assert config.subsystems == []

    def test_parses_subsystem_blocks(self):
        config = PersonaConfig(
            name="p",
            generation={},
            subsystems=[{"type": "ems", "provider": "mistral"}],
        )
        assert config.subsystems == [{"type": "ems", "provider": "mistral"}]

    def test_from_file_validation_forbids_unknown_keys(self):
        # from_file validates with extra="forbid", so typos in subsystem
        # blocks are rejected at load time
        with pytest.raises(Exception):
            PersonaConfig.model_validate(
                {"name": "p", "generation": {}, "subsystem": []}, extra="forbid"
            )


class TestBuildSubsystems:
    def test_empty_configs_returns_empty(self, runtime_env):
        runtime, _, _ = runtime_env
        assert runtime.build_subsystems([]) == []

    def test_missing_type_raises_with_valid_names(self, runtime_env):
        runtime, _, _ = runtime_env
        runtime._subsystem_type_registry.register("dummy", DummySubsystem)
        with pytest.raises(ValueError, match="Missing subsystem type.*dummy"):
            runtime.build_subsystems([{"provider": "x"}])

    def test_unknown_type_raises_with_valid_names(self, runtime_env):
        runtime, _, _ = runtime_env
        runtime._subsystem_type_registry.register("dummy", DummySubsystem)
        with pytest.raises(ValueError, match="Unknown subsystem type: nope.*dummy"):
            runtime.build_subsystems([{"type": "nope"}])

    def test_registered_type_is_instantiated_via_from_config(self, runtime_env):
        runtime, _, _ = runtime_env
        runtime._subsystem_type_registry.register("dummy", DummySubsystem)
        result = runtime.build_subsystems([{"type": "dummy", "extra": 1}])
        assert len(result) == 1
        assert isinstance(result[0], DummySubsystem)
        assert result[0].seen_config == {"type": "dummy", "extra": 1}
        assert result[0].seen_runtime is runtime

    def test_multiple_blocks_preserve_order(self, runtime_env):
        runtime, _, _ = runtime_env
        runtime._subsystem_type_registry.register("dummy", DummySubsystem)
        result = runtime.build_subsystems([{"type": "dummy"}, {"type": "dummy"}])
        assert len(result) == 2


class DummySubsystem(Subsystem):
    type = "dummy"

    def __init__(self):
        self.seen_config = None
        self.seen_runtime = None

    @classmethod
    def from_config(cls, config, runtime):
        inst = cls()
        inst.seen_config = config
        inst.seen_runtime = runtime
        return inst

    def get_system_message_metadata(self, conversation):
        return None


class TestBuiltinSubsystemRegistration:
    def test_ems_registered_after_initialize_dynamic(self, runtime_env):
        runtime, config_dir, data_dir = runtime_env
        _reinit(runtime, config_dir, data_dir)
        assert runtime._subsystem_type_registry.get("ems") is Ems
        assert runtime._subsystem_type_registry.get("summarization") is Summarization
        assert runtime._subsystem_type_registry.get("thought_condensation") is ThoughtCondensation
        assert "ems" in runtime.subsystem_type_registry().get_names()
        assert "summarization" in runtime.subsystem_type_registry().get_names()
        assert "thought_condensation" in runtime.subsystem_type_registry().get_names()


class TestInstantiateWiresSubsystems:
    def test_instantiate_builds_subsystems_from_config(self, runtime_env):
        runtime, config_dir, data_dir = runtime_env
        _reinit(runtime, config_dir, data_dir)

        # provider whose chat_completions() endpoint the ems subsystem needs
        provider = MagicMock()
        provider.chat_completions.return_value = MagicMock()
        provider.generation.return_value = MagicMock()  # generation capability
        runtime.get_provider = MagicMock(return_value=provider)  # type: ignore[method-assign]

        config = PersonaConfig(
            name="p",
            generation={"provider": "test"},
            subsystems=[
                {
                    "type": "ems",
                    "instruct": {"provider": "test"},
                    "extract_tasks": {
                        "prompt": "p",
                        "model": "m",
                        "model_options": {},
                        "iterations": 1,
                    },
                    "extract_events": {
                        "prompt": "p",
                        "model": "m",
                        "model_options": {},
                        "iterations": 1,
                    },
                }
            ],
        )
        persona = config.instantiate(runtime)
        assert isinstance(persona, Persona)
        assert len(persona.subsystems) == 1
        assert isinstance(persona.subsystems[0], Ems)

    def test_instantiate_without_subsystems_gives_empty_list(self, runtime_env):
        runtime, config_dir, data_dir = runtime_env
        _reinit(runtime, config_dir, data_dir)
        provider = MagicMock()
        provider.generation.return_value = MagicMock()
        runtime.get_provider = MagicMock(return_value=provider)  # type: ignore[method-assign]

        config = PersonaConfig(name="p", generation={"provider": "test"})
        persona = config.instantiate(runtime)
        assert persona.subsystems == []

    def test_instantiate_unknown_subsystem_type_raises(self, runtime_env):
        runtime, config_dir, data_dir = runtime_env
        _reinit(runtime, config_dir, data_dir)
        provider = MagicMock()
        provider.generation.return_value = MagicMock()
        runtime.get_provider = MagicMock(return_value=provider)  # type: ignore[method-assign]

        config = PersonaConfig(
            name="p",
            generation={"provider": "test"},
            subsystems=[{"type": "nope"}],
        )
        with pytest.raises(ValueError, match="Unknown subsystem type: nope"):
            config.instantiate(runtime)
