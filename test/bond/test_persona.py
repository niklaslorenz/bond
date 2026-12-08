"""Tests for bond.persona: PersonaConfig.get_type/from_file/from_file_safe/
model_dump_json/instantiate, Persona.release, and _get_provider."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from returns.result import Failure, Success

from bond.persona import (
    MANAGED_DIR_URI_PREFIX,
    ManagedDirectory,
    Persona,
    PersonaConfig,
    _get_provider,
    _managed_root_of,
)
from bond.runtime import BondRuntime


def _config(**kwargs) -> PersonaConfig:
    kwargs.setdefault("name", "p")
    kwargs.setdefault("generation", {})
    return PersonaConfig(**kwargs)


def _persona(**kwargs) -> Persona:
    defaults = dict(
        name="p",
        config=_config(),
        generation=None,  # type: ignore[arg-type]
        tts=None,
        memory=None,
        toolsets=[],
        runtime=MagicMock(),
    )
    return Persona(**{**defaults, **kwargs})


class TestManagedDirectoryModel:
    def test_defaults_read_write(self):
        md = ManagedDirectory(name="sandbox", path="/tmp/x")
        assert md.read_only is False

    def test_invalid_names_rejected(self):
        for bad in ("", "a/b", ".", ".."):
            with pytest.raises(ValidationError, match="Invalid managed directory name"):
                ManagedDirectory(name=bad, path="/tmp/x")

    def test_empty_path_rejected(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            ManagedDirectory(name="s", path="")

    def test_managed_root_is_normalized_absolute(self, tmp_path: Path):
        md = ManagedDirectory(name="s", path=str(tmp_path / "sub" / ".." / "x"))
        root = _managed_root_of(md)
        assert root.is_absolute()
        assert root == tmp_path / "x"  # normpath collapses sub/.. lexically


class TestPersonaConfigValidators:
    def test_duplicate_managed_directory_names_rejected(self):
        with pytest.raises(ValidationError, match="Duplicate managed directory names"):
            _config(
                managed_directories=[
                    {"name": "s", "path": "/tmp/a"},
                    {"name": "s", "path": "/tmp/b"},
                ]
            )

    def test_active_skills_must_be_subset_of_available(self):
        with pytest.raises(ValidationError, match="subset of available_skills"):
            _config(available_skills=["a"], active_skills=["b"])

    def test_active_skills_subset_ok(self):
        config = _config(available_skills=["a", "b"], active_skills=["a"])
        assert config.active_skills == ["a"]


class TestBuildToolbox:
    def test_delegates_to_runtime(self):
        persona = _persona(toolsets=["fs", "web"])
        toolbox = persona.build_toolbox()
        persona.runtime.build_toolbox.assert_called_once_with(["fs", "web"])
        assert toolbox is persona.runtime.build_toolbox.return_value


class TestResolvePath:
    def test_plain_path_returned_as_is(self):
        persona = _persona()
        assert persona.resolve_path("some/relative.txt") == Path("some/relative.txt")
        assert persona.resolve_path("/abs/path") == Path("/abs/path")

    def test_unknown_managed_directory_raises(self):
        persona = _persona(
            managed_directories=[ManagedDirectory(name="sandbox", path="/tmp/sb")]
        )
        with pytest.raises(ValueError, match="Unknown managed directory 'nope'"):
            persona.resolve_path(f"{MANAGED_DIR_URI_PREFIX}nope/file.txt")

    def test_bond_uri_resolves_into_managed_root(self, tmp_path: Path):
        root = tmp_path / "sandbox"
        persona = _persona(
            managed_directories=[ManagedDirectory(name="sandbox", path=str(root))]
        )
        resolved = persona.resolve_path(f"{MANAGED_DIR_URI_PREFIX}sandbox/sub/f.txt")
        assert resolved == root / "sub" / "f.txt"

    def test_bond_uri_root_itself(self, tmp_path: Path):
        root = tmp_path / "sandbox"
        persona = _persona(
            managed_directories=[ManagedDirectory(name="sandbox", path=str(root))]
        )
        assert persona.resolve_path(f"{MANAGED_DIR_URI_PREFIX}sandbox") == root

    def test_escape_via_dotdot_rejected(self, tmp_path: Path):
        root = tmp_path / "sandbox"
        persona = _persona(
            managed_directories=[ManagedDirectory(name="sandbox", path=str(root))]
        )
        with pytest.raises(ValueError, match="escapes managed directory"):
            persona.resolve_path(f"{MANAGED_DIR_URI_PREFIX}sandbox/../../etc/passwd")


class TestManagedDirectoryFor:
    def test_relative_path_returns_none(self):
        assert _persona().managed_directory_for(Path("rel/path")) is None

    def test_absolute_inside_root_matches(self, tmp_path: Path):
        root = tmp_path / "sandbox"
        md = ManagedDirectory(name="sandbox", path=str(root))
        persona = _persona(managed_directories=[md])
        assert persona.managed_directory_for(root / "a" / "b.txt") is md

    def test_absolute_outside_all_roots_returns_none(self, tmp_path: Path):
        md = ManagedDirectory(name="sandbox", path=str(tmp_path / "sandbox"))
        persona = _persona(managed_directories=[md])
        assert persona.managed_directory_for(tmp_path / "elsewhere") is None


class TestGetType:
    def test_default_type(self):
        assert PersonaConfig.get_type() == "default"

    def test_subclass_type(self):
        class CustomPersona(PersonaConfig):
            type = "custom"

        assert CustomPersona.get_type() == "custom"


class TestModelDumpJson:
    def test_default_type_omits_discriminator(self):
        data = json.loads(_config().model_dump_json())
        assert "type" not in data
        assert data["name"] == "p"

    def test_subclass_type_included(self):
        class CustomPersona(PersonaConfig):
            type = "custom"

        data = json.loads(CustomPersona(name="p", generation={}).model_dump_json())
        assert data["type"] == "custom"

    def test_roundtrip_through_from_file(self, tmp_path: Path):
        config = _config(available_skills=["a"], active_skills=["a"])
        f = tmp_path / "p.json"
        f.write_text(config.model_dump_json(), encoding="utf-8")
        loaded = PersonaConfig.from_file(f, runtime=MagicMock())
        assert loaded.available_skills == ["a"]
        assert loaded.active_skills == ["a"]


class TestFromFile:
    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="Does not exist"):
            PersonaConfig.from_file(tmp_path / "nope.json", runtime=MagicMock())

    def test_no_type_key_loads_as_base_config(self, tmp_path: Path):
        f = tmp_path / "p.json"
        f.write_text(json.dumps({"name": "p", "generation": {}}), encoding="utf-8")
        config = PersonaConfig.from_file(f, runtime=MagicMock())
        assert type(config) is PersonaConfig
        assert config.name == "p"

    def test_unknown_type_raises(self, tmp_path: Path):
        runtime = MagicMock()
        runtime._persona_type_registry.get.return_value = None
        runtime._persona_type_registry.get_names.return_value = ["default"]
        f = tmp_path / "p.json"
        f.write_text(
            json.dumps({"type": "nope", "name": "p", "generation": {}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unknown persona type"):
            PersonaConfig.from_file(f, runtime=runtime)

    @pytest.mark.filterwarnings("ignore:Field name .* shadows an attribute:UserWarning")
    def test_registered_type_is_used(self, tmp_path: Path):
        # "type" must be a real field here: from_file validates with extra="forbid"
        class CustomPersona(PersonaConfig):
            type: str = "custom"

        runtime = MagicMock()
        runtime._persona_type_registry.get.return_value = CustomPersona
        f = tmp_path / "p.json"
        f.write_text(
            json.dumps({"type": "custom", "name": "p", "generation": {}}),
            encoding="utf-8",
        )
        config = PersonaConfig.from_file(f, runtime=runtime)
        assert type(config) is CustomPersona
        runtime._persona_type_registry.get.assert_called_once_with("custom")

    def test_extra_keys_forbidden(self, tmp_path: Path):
        f = tmp_path / "p.json"
        f.write_text(
            json.dumps({"name": "p", "generation": {}, "bogus": 1}),
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            PersonaConfig.from_file(f, runtime=MagicMock())

    def test_runtime_none_uses_singleton(self, tmp_path: Path, monkeypatch):
        stub = MagicMock()
        monkeypatch.setattr(
            BondRuntime, "get_instance", classmethod(lambda cls: stub)
        )
        f = tmp_path / "p.json"
        f.write_text(json.dumps({"name": "p", "generation": {}}), encoding="utf-8")
        config = PersonaConfig.from_file(f, None)  # None -> BondRuntime.get_instance()
        assert config.name == "p"


class TestFromFileSafe:
    def test_success(self, tmp_path: Path):
        f = tmp_path / "p.json"
        f.write_text(json.dumps({"name": "p", "generation": {}}), encoding="utf-8")
        result = PersonaConfig.from_file_safe(f, runtime=MagicMock())
        assert isinstance(result, Success)
        assert result.unwrap().name == "p"

    def test_invalid_json(self, tmp_path: Path):
        f = tmp_path / "p.json"
        f.write_text("{not json", encoding="utf-8")
        result = PersonaConfig.from_file_safe(f, runtime=MagicMock())
        assert isinstance(result, Failure)
        assert "Invalid JSON" in result.failure()

    def test_validation_error_is_formatted(self, tmp_path: Path):
        f = tmp_path / "p.json"
        f.write_text(json.dumps({"generation": {}}), encoding="utf-8")  # no name
        result = PersonaConfig.from_file_safe(f, runtime=MagicMock())
        assert isinstance(result, Failure)
        msg = result.failure()
        assert "Invalid persona configuration" in msg
        assert "name" in msg

    def test_missing_file(self, tmp_path: Path):
        result = PersonaConfig.from_file_safe(
            tmp_path / "nope.json", runtime=MagicMock()
        )
        assert isinstance(result, Failure)
        assert "File not found" in result.failure()

    def test_unknown_persona_type_passthrough(self, tmp_path: Path):
        runtime = MagicMock()
        runtime._persona_type_registry.get.return_value = None
        runtime._persona_type_registry.get_names.return_value = []
        f = tmp_path / "p.json"
        f.write_text(
            json.dumps({"type": "nope", "name": "p", "generation": {}}),
            encoding="utf-8",
        )
        result = PersonaConfig.from_file_safe(f, runtime=runtime)
        assert isinstance(result, Failure)
        assert "Unknown persona type" in result.failure()

    def test_other_value_error(self, tmp_path: Path, monkeypatch):
        def boom(cls, file, runtime):
            raise ValueError("some other problem")

        monkeypatch.setattr(PersonaConfig, "from_file", classmethod(boom))
        result = PersonaConfig.from_file_safe(tmp_path / "p.json")
        assert isinstance(result, Failure)
        assert "Configuration error" in result.failure()

    def test_unexpected_exception(self, tmp_path: Path, monkeypatch):
        def boom(cls, file, runtime):
            raise RuntimeError("kaboom")

        monkeypatch.setattr(PersonaConfig, "from_file", classmethod(boom))
        result = PersonaConfig.from_file_safe(tmp_path / "p.json")
        assert isinstance(result, Failure)
        assert "Unexpected error" in result.failure()
        assert "kaboom" in result.failure()


class TestGetProvider:
    def test_none_config_returns_failure(self):
        result = _get_provider(None, MagicMock())
        assert isinstance(result, Failure)

    def test_provider_key_returns_success(self):
        runtime = MagicMock()
        result = _get_provider({"provider": "mistral"}, runtime)
        assert isinstance(result, Success)
        runtime.get_provider.assert_called_once_with("mistral")

    def test_missing_provider_key_returns_failure(self):
        result = _get_provider({}, MagicMock())
        assert isinstance(result, Failure)


class TestInstantiate:
    def test_missing_generation_provider_raises(self):
        # generation={} has no "provider" key -> _get_provider Failure -> None
        config = _config()
        with pytest.raises(RuntimeError, match="does not support generation"):
            config.instantiate(MagicMock())

    def test_runtime_none_uses_singleton(self, monkeypatch):
        stub = MagicMock()
        monkeypatch.setattr(
            BondRuntime, "get_instance", classmethod(lambda cls: stub)
        )
        config = _config(generation={"provider": "p"})
        provider = MagicMock()
        provider.generation.return_value = MagicMock(name="generation")
        stub.get_provider.return_value = provider
        stub.build_subsystems.return_value = ["sub"]
        persona = config.instantiate(None)
        assert persona.runtime is stub
        stub.get_provider.assert_called_with("p")

    def test_full_instantiation(self, monkeypatch):
        runtime = MagicMock()
        provider = MagicMock()
        generation = MagicMock(name="generation")
        tts = MagicMock(name="tts")
        memory = MagicMock(name="memory")
        provider.generation.return_value = generation
        provider.tts.return_value = tts
        provider.memory.return_value = memory
        runtime.get_provider.return_value = provider
        runtime.build_subsystems.return_value = ["sub1"]
        monkeypatch.setattr(
            "bond.persona._get_provider",
            lambda config, rt: Success(provider) if config else Failure(None),
        )
        config = _config(
            generation={"provider": "p"},
            tts={"provider": "p"},
            memory={"provider": "p"},
            toolsets=["fs"],
            subsystems=[{"type": "ems"}],
            managed_directories=[{"name": "s", "path": "/tmp/s"}],
        )
        persona = config.instantiate(runtime)
        assert persona.name == "p"
        assert persona.generation is generation
        assert persona.tts is tts
        assert persona.memory is memory
        assert persona.toolsets == ["fs"]
        assert persona.runtime is runtime
        assert persona.subsystems == ["sub1"]
        assert [md.name for md in persona.managed_directories] == ["s"]
        provider.generation.assert_called_once_with("p", config.generation, runtime)
        runtime.build_subsystems.assert_called_once_with([{"type": "ems"}])

    def test_tts_and_memory_optional(self, monkeypatch):
        runtime = MagicMock()
        provider = MagicMock()
        provider.generation.return_value = MagicMock(name="generation")
        monkeypatch.setattr(
            "bond.persona._get_provider",
            lambda config, rt: Success(provider) if config else Failure(None),
        )
        runtime.build_subsystems.return_value = []
        persona = _config(generation={"provider": "p"}).instantiate(runtime)
        assert persona.tts is None
        assert persona.memory is None


class TestRelease:
    def _persona(self, memory) -> Persona:
        return Persona(
            name="p",
            config=_config(),
            generation=None,  # type: ignore[arg-type]
            tts=None,
            memory=memory,
            toolsets=[],
            runtime=MagicMock(),
        )

    def test_release_without_memory_is_noop(self):
        self._persona(None).release()  # must not raise

    def test_release_releases_memory(self):
        memory = MagicMock()
        self._persona(memory).release()
        memory.release.assert_called_once_with()
