import logging
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from returns.result import Success

from bond.capabilities.types import SystemMessageBuilder, SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import SystemMessage, TextChunk
from bond.providers.general.util.xml_serializer import dict_to_xml, sanitize_tag_name
from bond.skill import (
    effective_active_skills,
    effective_available_skills,
    render_skill_md,
)

if TYPE_CHECKING:
    from bond.persona import PersonaConfig
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)


class DefaultSystemMessageBuilder(SystemMessageBuilder):
    """
    System Message Builder that composes a prompt with context elements from the conversation, such as:
    - Episode Prefix Summary
    - Working Set
    - Subsystem metadata sections (e.g. the EMS task list)
    - Available / Active Skills
    - Managed Directories
    """

    def __init__(
        self,
        *,
        include_prefix_summary: bool = False,
        include_working_set: bool = False,
        include_skills: bool = False,
        include_managed_directories: bool = False,
        runtime: "BondRuntime | None" = None,
    ):
        self._include_prefix_summary = include_prefix_summary
        self._include_working_set = include_working_set
        self._include_skills = include_skills
        self._include_managed_directories = include_managed_directories
        self._runtime = runtime

    def render_system_message(
        self,
        conversation: Conversation,
        prompt: str | None,
        subsystem_metadata: list[SystemMessageMetadata] | None = None,
    ) -> SystemMessage | None:
        episode = conversation.last_episode
        context_sections: list[str] = []
        if (
            self._include_working_set
            and conversation.working_set is not None
            and conversation.working_set.items
        ):
            context_sections.append(
                "<working-set>\n"
                "<reliability>potentially outdated</reliability>\n"
                "<source>updated during summarization</source>\n"
                "<content>\n"
                f"{conversation.working_set.render()}\n"
                "</content>\n"
                "</working-set>"
            )

        for metadata in subsystem_metadata or []:
            context_sections.append(self._render_subsystem_metadata_section(metadata))

        if self._include_skills or self._include_managed_directories:
            runtime = self._get_runtime()
            persona_config = self._get_persona_config(conversation, runtime)
            if self._include_skills:
                context_sections.extend(
                    self._render_skills_sections(conversation, persona_config, runtime)
                )
            if self._include_managed_directories:
                context_sections.extend(
                    self._render_managed_directories_section(persona_config)
                )

        if self._include_prefix_summary and episode.prefix_summary is not None:
            context_sections.append(
                "<previous-context>\n"
                "<reliability>imperfect</reliability>\n"
                "<source>model generated</source>\n"
                "<content>\n"
                f"{episode.prefix_summary}\n"
                "</content>\n"
                "</previous-context>"
            )

        context_extension = "\n".join(context_sections) if context_sections else None
        if context_extension is not None and prompt is not None:
            system_prompt = prompt + "\n\n" + context_extension
        else:
            system_prompt = context_extension or prompt

        system_prompt = (
            SystemMessage(content=[TextChunk(text=system_prompt)])
            if system_prompt is not None
            else None
        )
        return system_prompt

    def _render_subsystem_metadata_section(self, metadata: SystemMessageMetadata) -> str:
        """Render one subsystem metadata entry as an XML section.

        The ``title`` becomes the wrapper tag (sanitized to a valid XML name),
        ``trust_level``/``source`` become the header tags, and the remaining
        payload fields are serialized generically via ``model_dump`` →
        :func:`dict_to_xml` inside ``<content>``.
        """
        tag = sanitize_tag_name(metadata.title)
        payload = metadata.model_dump(
            mode="json", exclude={"title", "source", "trust_level"}
        )
        return (
            f"<{tag}>\n"
            f"<reliability>{escape(metadata.trust_level)}</reliability>\n"
            f"<source>{escape(metadata.source)}</source>\n"
            "<content>\n"
            f"{dict_to_xml(payload)}\n"
            "</content>\n"
            f"</{tag}>"
        )

    def _get_runtime(self) -> "BondRuntime":
        """Return the configured runtime, falling back to the singleton."""
        if self._runtime is not None:
            return self._runtime
        # Function-local import: bond.runtime imports provider modules
        # (incl. this one) for the builtin builders, so a module-level
        # import would be circular.
        from bond.runtime import BondRuntime

        return BondRuntime.get_instance()

    def _get_persona_config(
        self, conversation: Conversation, runtime: "BondRuntime"
    ) -> "PersonaConfig | None":
        """Resolve the conversation's persona config via the runtime, if any."""
        if conversation.persona is None:
            return None
        result = runtime.get_persona(conversation.persona)
        if isinstance(result, Success):
            return result.unwrap()
        logger.warning(
            f"Could not resolve persona '{conversation.persona}': {result.failure()}"
        )
        return None

    def _render_skills_sections(
        self,
        conversation: Conversation,
        persona_config: "PersonaConfig | None",
        runtime: "BondRuntime",
    ) -> list[str]:
        """Render the <available-skills> and <active-skills> sections.

        Unknown skill names (not loadable via the runtime) are skipped with a
        warning instead of crashing the render.
        """
        sections: list[str] = []

        available = effective_available_skills(conversation, persona_config)
        if available:
            lines = []
            for name in available:
                try:
                    skill = runtime.get_skill(name)
                    if isinstance(skill, Success):
                        skill = skill.unwrap()
                        description = (
                            f": {skill.description}" if skill.description else ""
                        )
                        lines.append(f"- {name}{description}")
                except Exception as e:
                    logger.warning(f"Skipping unavailable skill '{name}': {e}")
            if lines:
                sections.append(
                    "<available-skills>\n"
                    "<reliability>trusted</reliability>\n"
                    "<source>user configuration</source>\n"
                    "<content>\n"
                    + "\n".join(lines)
                    + "\nUse the load_skill tool to activate a skill."
                    + "\n</content>\n"
                    "</available-skills>"
                )

        active = effective_active_skills(conversation, persona_config)
        if active:
            blocks = []
            for name in active:
                if name not in available:
                    logger.warning(
                        f"Skipping active skill '{name}': not in the available skills"
                    )
                    continue
                try:
                    skill = runtime.get_skill(name)
                    if isinstance(skill, Success):
                        blocks.append(render_skill_md(skill.unwrap()))
                except Exception as e:
                    logger.warning(f"Skipping active skill '{name}': {e}")
            if blocks:
                sections.append(
                    "<active-skills>\n"
                    "<reliability>trusted</reliability>\n"
                    "<source>user configuration</source>\n"
                    "<content>\n" + "\n\n".join(blocks) + "\n</content>\n"
                    "</active-skills>"
                )

        return sections

    def _render_managed_directories_section(
        self, persona_config: "PersonaConfig | None"
    ) -> list[str]:
        """Render the <managed-directories> section, if any exist.

        Lists name, real path and read-only flag of each managed directory.
        Returns an empty list when the persona defines none (or no persona is
        resolvable), so the section is omitted entirely in that case.
        """
        if persona_config is None or not persona_config.managed_directories:
            return []
        lines = [
            f"- {md.name} -> {md.path}"
            + (" (read-only)" if md.read_only else " (read-write)")
            for md in persona_config.managed_directories
        ]
        return [
            "<managed-directories>\n"
            "<reliability>trusted</reliability>\n"
            "<source>user configuration</source>\n"
            "<content>\n" + "\n".join(lines) + "\n</content>\n"
            "</managed-directories>"
        ]
