from typing import TYPE_CHECKING, Any, Protocol, Self, Type

from pydantic import BaseModel

from bond.capabilities.generation import GenerationCapability
from bond.capabilities.instruct import InstructCapability
from bond.capabilities.memory import MemoryCapability
from bond.capabilities.thought_condensation import ThoughtCondensationCapability
from bond.capabilities.tts import TTSCapability
from bond.endpoints.chat_completions import (
    ChatCompletionsEndpoint,
)
from bond.endpoints.embeddings import EmbeddingsEndpoint
from bond.endpoints.models import ModelsEndpoint
from bond.endpoints.tts import TTSEndpoint
from bond.endpoints.voices import VoicesEndpoint

if TYPE_CHECKING:
    from bond.runtime import BondRuntime


class Provider[ConfigType: BaseModel](Protocol):
    @classmethod
    def get_config_type(cls) -> Type[ConfigType]: ...
    @classmethod
    def from_config(cls, config: ConfigType) -> Self: ...

    def chat_completions(self) -> ChatCompletionsEndpoint | None: ...
    def embeddings(self) -> EmbeddingsEndpoint | None: ...
    def models(self) -> ModelsEndpoint | None: ...
    def tts_endpoint(self) -> TTSEndpoint | None: ...
    def voices(self) -> VoicesEndpoint | None: ...

    def generation(
        self,
        name: str,
        config: dict[str, Any],
        runtime: "BondRuntime | None" = None,
    ) -> GenerationCapability | None: ...
    def instruct(
        self,
        config: dict[str, Any],
        runtime: "BondRuntime | None" = None,
    ) -> "InstructCapability | None": ...
    def thought_condensation(
        self, config: dict[str, Any], runtime: "BondRuntime | None" = None
    ) -> ThoughtCondensationCapability | None: ...
    def tts(
        self, config: dict[str, Any], runtime: "BondRuntime | None" = None
    ) -> TTSCapability | None: ...
    def memory(
        self, config: dict[str, Any], runtime: "BondRuntime | None" = None
    ) -> MemoryCapability | None: ...
