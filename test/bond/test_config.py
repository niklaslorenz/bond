"""Tests for bond.config (BondConfig, FrontendConfig, MCP server configs)."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from bond.config import (
    BondConfig,
    FrontendConfig,
    McpHttpServerConfig,
    McpStdioServerConfig,
    get_default_persona,
)


class TestGetDefaultPersona:
    def test_returns_configured_persona(self):
        config = FrontendConfig(default_persona="c4")
        assert get_default_persona(config) == "c4"

    def test_raises_when_not_configured(self):
        with pytest.raises(RuntimeError, match="No personas were configured"):
            get_default_persona(FrontendConfig())


class TestFrontendConfig:
    def test_defaults(self):
        config = FrontendConfig()
        assert config.default_persona is None
        assert config.tools == []


class TestMcpServerConfigs:
    def test_stdio_config(self):
        config = McpStdioServerConfig(
            name="fs", command="uvx", args=["mcp-server-fs"]
        )
        assert config.type == "stdio"
        assert config.command == "uvx"
        assert config.args == ["mcp-server-fs"]

    def test_http_config(self):
        config = McpHttpServerConfig(name="web", uri="http://localhost:8000/mcp")
        assert config.type == "http"
        assert config.uri == "http://localhost:8000/mcp"

    def test_stdio_requires_command_and_args(self):
        with pytest.raises(ValidationError):
            McpStdioServerConfig(name="fs")  # type: ignore[call-arg]

    def test_http_requires_uri(self):
        with pytest.raises(ValidationError):
            McpHttpServerConfig(name="web")  # type: ignore[call-arg]


class TestBondConfig:
    def test_defaults(self):
        config = BondConfig()
        assert config.ask == FrontendConfig()
        assert config.chat == FrontendConfig()
        assert config.mcp == []

    def test_mcp_union_discriminated_by_type(self):
        config = BondConfig.model_validate(
            {
                "mcp": [
                    {
                        "type": "stdio",
                        "name": "fs",
                        "command": "uvx",
                        "args": ["mcp-server-fs"],
                    },
                    {"type": "http", "name": "web", "uri": "http://x/mcp"},
                ]
            }
        )
        assert isinstance(config.mcp[0], McpStdioServerConfig)
        assert isinstance(config.mcp[1], McpHttpServerConfig)


class TestBondConfigLoadFrom:
    def test_missing_file_returns_default_and_creates_parent_dirs(
        self, tmp_path: Path
    ):
        config_path = tmp_path / "deep" / "nested" / "bond.json"
        config = BondConfig.load_from(config_path)
        assert config == BondConfig()
        assert config_path.parent.is_dir()

    def test_existing_file_is_parsed(self, tmp_path: Path):
        config_path = tmp_path / "bond.json"
        config_path.write_text(
            json.dumps(
                {
                    "ask": {"default_persona": "c4", "tools": ["a", "b"]},
                    "chat": {"default_persona": "other"},
                    "mcp": [
                        {
                            "type": "stdio",
                            "name": "fs",
                            "command": "uvx",
                            "args": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        config = BondConfig.load_from(config_path)
        assert config.ask.default_persona == "c4"
        assert config.ask.tools == ["a", "b"]
        assert config.chat.default_persona == "other"
        assert config.chat.tools == []
        assert len(config.mcp) == 1
        assert isinstance(config.mcp[0], McpStdioServerConfig)

    def test_unknown_keys_are_rejected(self, tmp_path: Path):
        config_path = tmp_path / "bond.json"
        config_path.write_text('{"bogus": 1}', encoding="utf-8")
        with pytest.raises(ValidationError):
            BondConfig.load_from(config_path)

    def test_invalid_json_raises(self, tmp_path: Path):
        config_path = tmp_path / "bond.json"
        config_path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValidationError):
            BondConfig.load_from(config_path)
