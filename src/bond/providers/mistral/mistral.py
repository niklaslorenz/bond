import os
from functools import partial
from typing import TYPE_CHECKING, Any, Type

from bond.providers.general.generation import (
    DefaultGenerationOptions,
)
from bond.providers.general.memory import DefaultMemoryCapability, DefaultMemoryOptions
from bond.providers.general.tts import DefaultTTSCapability, DefaultTTSOptions
from bond.providers.general.util.default_system_message_builder import (
    DefaultSystemMessageBuilder,
)
from bond.providers.general.instruct import system_instruction_markdown_composer
from bond.providers.mistral.chat_completions import MistralChatCompletions
from bond.providers.mistral.config import MistralConfig
from bond.providers.mistral.embeddings import MistralEmbeddings
from bond.providers.mistral.generation import MistralGeneration
from bond.providers.mistral.instruct import (
    MistralInstructCapability,
    MistralInstructOptions,
)
from bond.providers.mistral.models import MistralModels
from bond.providers.mistral.tts import MistralTTS
from bond.providers.mistral.util.message_list_builder import MistralMessageListBuilder
from bond.providers.mistral.voices import MistralVoices

if TYPE_CHECKING:
    from bond.runtime import BondRuntime


class Mistral:
    def __init__(self, config: MistralConfig):
        self.config = config
        self._chat_completions = MistralChatCompletions(self.config)
        self._embeddings = MistralEmbeddings(self.config)
        self._models = MistralModels(self.config)
        self._tts = MistralTTS(self.config)
        self._voices = MistralVoices(self.config)

    def chat_completions(self) -> MistralChatCompletions:
        return self._chat_completions

    def embeddings(self) -> MistralEmbeddings:
        return self._embeddings

    def models(self) -> MistralModels:
        return self._models

    def voices(self) -> MistralVoices:
        return self._voices

    def tts_endpoint(self) -> MistralTTS:
        return self._tts

    def instruct(
        self,
        config: dict[str, Any],
        runtime: "BondRuntime | None" = None,
    ) -> MistralInstructCapability:
        # System-instruction markdown composer; injects a uuid4 prompt_cache_key
        # into model_options when the caller didn't provide one. The composer is
        # fixed per capability instance — callers configure it via the config
        # dict (e.g. ``include_turn_ids`` for EMS extraction).
        options = MistralInstructOptions.model_validate(config)
        composer = partial(
            system_instruction_markdown_composer,
            include_turn_ids=options.include_turn_ids,
        )
        return MistralInstructCapability(self.chat_completions(), composer=composer)

    def generation(
        self,
        name: str,
        config: dict[str, Any],
        runtime: "BondRuntime | None" = None,
    ) -> MistralGeneration:
        options = DefaultGenerationOptions.model_validate(config)
        options.resolve(runtime)
        return MistralGeneration(
            name,
            options,
            self.chat_completions(),
            10,
            DefaultSystemMessageBuilder(
                include_prefix_summary=True,
                include_skills=True,
                include_managed_directories=True,
                runtime=runtime,
            ),
            MistralMessageListBuilder(
                include_framework_messages=self.config.enable_framework_messages,
                mock_starting_assistant_message=True,
            ),
        )

    def tts(
        self, config: dict[str, Any], runtime: "BondRuntime | None" = None
    ) -> DefaultTTSCapability | None:
        options = DefaultTTSOptions.model_validate(config)
        if options is None:
            return None
        return DefaultTTSCapability(options, self.tts_endpoint(), 10)

    def memory(
        self, config: dict[str, Any], runtime: "BondRuntime | None" = None
    ) -> DefaultMemoryCapability | None:
        options = DefaultMemoryOptions.model_validate(config)
        return DefaultMemoryCapability(options, self.embeddings(), runtime, 10)

    @classmethod
    def default(cls) -> "Mistral":
        return Mistral(config=MistralConfig(api_key=os.getenv("MISTRAL_API_KEY") or ""))

    @classmethod
    def get_config_type(cls) -> Type[MistralConfig]:
        return MistralConfig

    @classmethod
    def from_config(cls, config: MistralConfig) -> "Mistral":
        return Mistral(config)
