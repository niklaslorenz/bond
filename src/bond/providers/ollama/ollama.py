from typing import TYPE_CHECKING, Any, Type

from bond.conversation.types import (
    Message,
    ReferenceChunk,
    TextChunk,
    ThinkChunk,
    ToolReferenceChunk,
)
from bond.providers.general.generation import (
    DefaultGenerationCapability,
    DefaultGenerationOptions,
)
from bond.providers.general.instruct import (
    DefaultInstructCapability,
    DefaultInstructOptions,
)
from bond.providers.general.util import DefaultMessageListBuilder
from bond.providers.general.util.default_system_message_builder import (
    DefaultSystemMessageBuilder,
)
from bond.providers.general.util.markdown_renderer import MarkdownRenderer
from bond.providers.ollama.chat_completions import OllamaChatCompletions
from bond.providers.ollama.config import OllamaConfig
from bond.providers.ollama.models import OllamaModels
from bond.tools.toolbox import Toolbox

if TYPE_CHECKING:
    from bond.runtime import BondRuntime


def _parse_text_like_chunks(
    chunk: TextChunk | ReferenceChunk | ToolReferenceChunk | ThinkChunk,
) -> TextChunk:
    if isinstance(chunk, TextChunk):
        return chunk
    if isinstance(chunk, ReferenceChunk):
        return TextChunk(
            text="<references: "
            + ", ".join([str(ref) for ref in chunk.reference_ids])
            + ">"
        )
    if isinstance(chunk, ToolReferenceChunk):
        return TextChunk(
            text=f"<tool_call_reference: {chunk.title}, {chunk.tool}, {chunk.description}>"
        )
    if isinstance(chunk, ThinkChunk):
        chunks = [_parse_text_like_chunks(c).text for c in chunk.thinking]
        return TextChunk(text="<think>" + "\n".join(chunks) + "</think>")


def _parse_message(message: Message) -> Message:
    content = (
        [_parse_text_like_chunks(c) for c in message.content]
        if message.content is not None
        else None
    )
    message_fields = message.model_dump()
    message_fields["content"] = content
    return type(message).model_validate(message_fields)


class Ollama:
    def __init__(self, config: OllamaConfig):
        self.config = config
        self._models = OllamaModels(config)
        self._chat_completions = OllamaChatCompletions(config)

    def chat_completions(self) -> OllamaChatCompletions:
        return self._chat_completions

    def embeddings(self):
        # Not implemented
        return None

    def models(self) -> OllamaModels:
        return self._models

    def tts_endpoint(self):
        # Not implemented
        return None

    def voices(self):
        # Not implemented
        return None

    def generation(
        self,
        name: str,
        config: dict[str, Any],
        runtime: "BondRuntime | None" = None,
    ) -> DefaultGenerationCapability:
        options = DefaultGenerationOptions.model_validate(config)
        options.resolve(runtime)
        return DefaultGenerationCapability(
            name,
            options,
            self.chat_completions(),
            10,
            DefaultSystemMessageBuilder(),
            DefaultMessageListBuilder(),
        )

    def tts(self, config: dict[str, Any], runtime: "BondRuntime | None" = None):
        # Not implemented
        return None

    def instruct(
        self,
        config: dict[str, Any],
        runtime: "BondRuntime | None" = None,
    ) -> DefaultInstructCapability:
        options = DefaultInstructOptions.model_validate(config)
        return DefaultInstructCapability(
            self.chat_completions(),
            options,
            system_message_builder=DefaultSystemMessageBuilder(),
            turn_renderer=MarkdownRenderer(condensed=True, include_turn_ids=True),
        )

    def memory(self, config: dict[str, Any], runtime: "BondRuntime | None" = None):
        # Not implemented
        return None

    @classmethod
    def get_config_type(cls) -> Type[OllamaConfig]:
        return OllamaConfig

    @classmethod
    def from_config(cls, config: OllamaConfig):
        return Ollama(config)
