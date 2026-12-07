"""Conversation-feature metadata blocks and their assembly into the system-message metadata list.

The blocks defined here carry the structured payload for the conversation
features that used to be rendered by ``DefaultSystemMessageBuilder`` itself
(working set, available/active skills, managed directories, prefix summary).
:func:`extract_conversation_metadata` assembles them — together with subsystem
metadata — in the section order the system prompt has always used.
"""

import logging
from typing import TYPE_CHECKING, Sequence

from pydantic import BaseModel
from returns.result import Success

from bond.capabilities.types import SystemMessageMetadata, TextMetadata
from bond.conversation.conversation import Conversation
from bond.persona import ManagedDirectory, Persona
from bond.skill import effective_active_skills, effective_available_skills

if TYPE_CHECKING:
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)


class SkillSummary(BaseModel):
    name: str
    description: str = ""


class AvailableSkillsMetadata(SystemMessageMetadata):
    skills: list[SkillSummary]
    note: str = "Use the load_skill tool to activate a skill."


class ActiveSkill(BaseModel):
    name: str
    description: str = ""
    instructions: str


class ActiveSkillsMetadata(SystemMessageMetadata):
    skills: list[ActiveSkill]


class ManagedDirectoriesMetadata(SystemMessageMetadata):
    directories: list[ManagedDirectory]


def extract_conversation_metadata(
    conversation: Conversation,
    persona: Persona,
    runtime: "BondRuntime",
    subsystem_metadata: Sequence[SystemMessageMetadata] | None = None,
) -> list[SystemMessageMetadata]:
    """Assemble the full metadata list for a generate call.

    Order (matching the historical section order of the system prompt):
    working set (off), subsystem blocks, available skills, active skills,
    managed directories, previous-context prefix summary.
    """
    blocks: list[SystemMessageMetadata] = []
    blocks.extend(subsystem_metadata or [])
    blocks.extend(_skills_metadata(conversation, persona, runtime))

    if persona.config.managed_directories:
        blocks.append(
            ManagedDirectoriesMetadata(
                title="managed-directories",
                source="user configuration",
                trust_level="trusted",
                directories=list(persona.config.managed_directories),
            )
        )

    prefix_summary = conversation.last_episode.prefix_summary
    if prefix_summary is not None:
        blocks.append(
            TextMetadata(
                title="previous-context",
                source="model generated",
                trust_level="imperfect",
                text=prefix_summary,
            )
        )

    return blocks


def _skills_metadata(
    conversation: Conversation,
    persona: Persona,
    runtime: "BondRuntime",
) -> list[SystemMessageMetadata]:
    """Build the available-skills / active-skills blocks.

    Unknown skill names (not loadable via the runtime) are skipped with a
    warning instead of crashing the render.
    """
    blocks: list[SystemMessageMetadata] = []

    available = effective_available_skills(conversation, persona)
    if available:
        skills: list[SkillSummary] = []
        for name in available:
            try:
                skill = runtime.get_skill(name)
                if isinstance(skill, Success):
                    skill = skill.unwrap()
                    skills.append(
                        SkillSummary(name=name, description=skill.description)
                    )
            except Exception as e:
                logger.warning(f"Skipping unavailable skill '{name}': {e}")
        if skills:
            blocks.append(
                AvailableSkillsMetadata(
                    title="available-skills",
                    source="user configuration",
                    trust_level="trusted",
                    skills=skills,
                )
            )

    active = effective_active_skills(conversation, persona)
    if active:
        active_skills: list[ActiveSkill] = []
        for name in active:
            if name not in available:
                logger.warning(
                    f"Skipping active skill '{name}': not in the available skills"
                )
                continue
            try:
                skill = runtime.get_skill(name)
                if isinstance(skill, Success):
                    skill = skill.unwrap()
                    active_skills.append(
                        ActiveSkill(
                            name=name,
                            description=skill.description,
                            instructions=skill.instructions,
                        )
                    )
            except Exception as e:
                logger.warning(f"Skipping active skill '{name}': {e}")
        if active_skills:
            blocks.append(
                ActiveSkillsMetadata(
                    title="active-skills",
                    source="user configuration",
                    trust_level="trusted",
                    skills=active_skills,
                )
            )

    return blocks
