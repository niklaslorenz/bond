"""Tests for bond.conversation.metadata: the conversation-feature payload
blocks and extract_conversation_metadata assembly (the logic that used to
live inside DefaultSystemMessageBuilder)."""

from unittest.mock import MagicMock

from returns.result import Failure, Success

from bond.capabilities.types import SystemMessageMetadata, TextMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.metadata import (
    ActiveSkillsMetadata,
    AvailableSkillsMetadata,
    ManagedDirectoriesMetadata,
    extract_conversation_metadata,
)
from bond.persona import ManagedDirectory, Persona, PersonaConfig
from bond.skill import Skill


def make_persona(
    available_skills: list[str] | None = None,
    active_skills: list[str] | None = None,
    managed_directories: list[ManagedDirectory] | None = None,
) -> Persona:
    config = PersonaConfig(
        name="p",
        generation={},
        available_skills=available_skills or [],
        active_skills=active_skills or [],
        managed_directories=managed_directories or [],
    )
    return Persona(
        name="p",
        config=config,
        generation=MagicMock(),
        tts=None,
        memory=None,
        toolsets=[],
        runtime=MagicMock(),
    )


def make_runtime_with_skills(skills: dict[str, Skill]) -> MagicMock:
    runtime = MagicMock()

    def get_skill(name: str):
        if name in skills:
            return Success(skills[name])
        return Failure(f"unknown skill: {name}")

    runtime.get_skill.side_effect = get_skill
    return runtime


def make_skill(name: str, description: str = "", instructions: str = "") -> Skill:
    return Skill(name=name, description=description, instructions=instructions)


class DummySubsystemBlock(SystemMessageMetadata):
    payload: str = "x"


class TestExtractConversationMetadataEmpty:
    def test_fresh_conversation_and_bare_persona_yield_no_blocks(self):
        persona = make_persona()
        blocks = extract_conversation_metadata(Conversation(), persona, persona.runtime)
        assert blocks == []

    def test_subsystem_blocks_come_first_and_are_kept(self):
        persona = make_persona()
        md = DummySubsystemBlock(title="sub", source="s", trust_level="t")
        blocks = extract_conversation_metadata(
            Conversation(), persona, persona.runtime, subsystem_metadata=[md]
        )
        assert blocks == [md]

    def test_none_subsystem_metadata_is_treated_as_empty(self):
        persona = make_persona()
        blocks = extract_conversation_metadata(
            Conversation(), persona, persona.runtime, subsystem_metadata=None
        )
        assert blocks == []


class TestPrefixSummary:
    def test_prefix_summary_becomes_previous_context_text_block(self):
        persona = make_persona()
        conv = Conversation()
        conv.last_episode.prefix_summary = "we talked about X"
        blocks = extract_conversation_metadata(conv, persona, persona.runtime)
        assert len(blocks) == 1
        block = blocks[0]
        assert isinstance(block, TextMetadata)
        assert block.title == "previous-context"
        assert block.source == "model generated"
        assert block.trust_level == "imperfect"
        assert block.text == "we talked about X"


class TestSkills:
    def test_available_skills_block_lists_summaries(self):
        persona = make_persona(available_skills=["alpha", "beta"])
        persona.runtime = make_runtime_with_skills(
            {
                "alpha": make_skill("alpha", description="does A"),
                "beta": make_skill("beta", description="does B"),
            }
        )
        blocks = extract_conversation_metadata(Conversation(), persona, persona.runtime)
        skills_blocks = [b for b in blocks if isinstance(b, AvailableSkillsMetadata)]
        assert len(skills_blocks) == 1
        block = skills_blocks[0]
        assert block.title == "available-skills"
        assert [(s.name, s.description) for s in block.skills] == [
            ("alpha", "does A"),
            ("beta", "does B"),
        ]
        assert block.note  # default load_skill hint

    def test_unloadable_available_skill_is_skipped(self):
        persona = make_persona(available_skills=["ghost"])
        persona.runtime = make_runtime_with_skills({})
        blocks = extract_conversation_metadata(Conversation(), persona, persona.runtime)
        assert not any(isinstance(b, AvailableSkillsMetadata) for b in blocks)

    def test_active_skills_block_carries_instructions(self):
        persona = make_persona(available_skills=["alpha"], active_skills=["alpha"])
        persona.runtime = make_runtime_with_skills(
            {"alpha": make_skill("alpha", description="d", instructions="do it")}
        )
        blocks = extract_conversation_metadata(Conversation(), persona, persona.runtime)
        active = [b for b in blocks if isinstance(b, ActiveSkillsMetadata)]
        assert len(active) == 1
        assert active[0].title == "active-skills"
        assert active[0].skills[0].instructions == "do it"

    def test_active_skill_not_in_available_is_skipped(self):
        # conversation override: active without available
        persona = make_persona()
        persona.runtime = make_runtime_with_skills({"alpha": make_skill("alpha")})
        conv = Conversation()
        conv.available_skills = []  # nothing available
        conv.active_skills = ["alpha"]
        blocks = extract_conversation_metadata(conv, persona, persona.runtime)
        assert not any(isinstance(b, ActiveSkillsMetadata) for b in blocks)

    def test_conversation_available_skills_override_persona(self):
        persona = make_persona(available_skills=["persona-skill"])
        persona.runtime = make_runtime_with_skills(
            {
                "persona-skill": make_skill("persona-skill"),
                "conv-skill": make_skill("conv-skill", description="from conv"),
            }
        )
        conv = Conversation()
        conv.available_skills = ["conv-skill"]
        blocks = extract_conversation_metadata(conv, persona, persona.runtime)
        block = next(b for b in blocks if isinstance(b, AvailableSkillsMetadata))
        assert [s.name for s in block.skills] == ["conv-skill"]


class TestManagedDirectories:
    def test_managed_directories_block(self):
        dirs = [
            ManagedDirectory(name="sandbox", path="/tmp/sandbox", read_only=False),
            ManagedDirectory(name="ffm", path="/tmp/ffm", read_only=True),
        ]
        persona = make_persona(managed_directories=dirs)
        blocks = extract_conversation_metadata(Conversation(), persona, persona.runtime)
        assert len(blocks) == 1
        block = blocks[0]
        assert isinstance(block, ManagedDirectoriesMetadata)
        assert block.title == "managed-directories"
        assert block.directories == dirs


class TestOrdering:
    def test_full_order(self):
        dirs = [ManagedDirectory(name="d", path="/tmp/d")]
        persona = make_persona(
            available_skills=["alpha"],
            active_skills=["alpha"],
            managed_directories=dirs,
        )
        persona.runtime = make_runtime_with_skills(
            {"alpha": make_skill("alpha", instructions="i")}
        )
        conv = Conversation()
        conv.last_episode.prefix_summary = "summary"
        md = DummySubsystemBlock(title="sub", source="s", trust_level="t")
        blocks = extract_conversation_metadata(
            conv, persona, persona.runtime, subsystem_metadata=[md]
        )
        assert [type(b) for b in blocks] == [
            DummySubsystemBlock,
            AvailableSkillsMetadata,
            ActiveSkillsMetadata,
            ManagedDirectoriesMetadata,
            TextMetadata,
        ]
        assert [b.title for b in blocks] == [
            "sub",
            "available-skills",
            "active-skills",
            "managed-directories",
            "previous-context",
        ]
