import logging
from typing import Sequence

from bond.capabilities.types import SystemMessageBuilder, SystemMessageMetadata
from bond.conversation.types import SystemMessage, TextChunk
from bond.providers.general.util.xml_serializer import dict_to_xml, sanitize_tag_name

logger = logging.getLogger(__name__)


class DefaultSystemMessageBuilder(SystemMessageBuilder):
    """Stateless renderer: ``prompt`` plus one XML section per metadata block.

    Each block renders as
    ``<{title}>{dict_to_xml(block.model_dump(mode="json", exclude={"title"}))}</{title}>``:
    the (sanitized) title is the parent tag and every other field —
    ``reliability``, ``source``, and the subclass payload fields — is injected
    directly as a child. All text values are escaped by :func:`dict_to_xml`, so
    no block can smuggle raw XML into the prompt.
    """

    def render_system_message(
        self,
        prompt: str | None,
        metadata: Sequence[SystemMessageMetadata] | None = None,
    ) -> SystemMessage | None:
        sections = [self._render_section(block) for block in metadata or []]
        context_extension = "\n".join(sections) if sections else None
        if context_extension is not None and prompt is not None:
            system_prompt = prompt + "\n\n" + context_extension
        else:
            system_prompt = context_extension or prompt

        return (
            SystemMessage(content=[TextChunk(text=system_prompt)])
            if system_prompt is not None
            else None
        )

    def _render_section(self, block: SystemMessageMetadata) -> str:
        """Render one metadata block as an XML section.

        The ``title`` becomes the wrapper tag (sanitized to a valid XML name);
        all remaining fields become its direct children via
        ``model_dump(mode="json")`` → :func:`dict_to_xml`.
        """
        tag = sanitize_tag_name(block.title)
        inner = dict_to_xml(block.model_dump(mode="json", exclude={"title"}))
        return f"<{tag}>\n{inner}\n</{tag}>"
