"""Thought condensation subsystem: compacts the last turn's thought trace.

Owns the condensation *policy* (when to condense, usage adjustment); the actual
text generation is delegated to the provider's
:class:`bond.capabilities.instruct.InstructCapability` — the thoughts are passed
as the instruct ``context`` and the prompt as the instruction (one-shot, no
tools). The condensate is stored on the assistant message
(``condensed_thoughts``), which condensed renderers/builders use in place of
the raw think block.
"""

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel
from returns.result import Failure, Result, Success

from bond.capabilities.instruct import InstructCapability
from bond.capabilities.types import SystemMessageMetadata
from bond.conversation.conversation import Conversation
from bond.conversation.types import TextChunk, ThinkChunk, Turn
from bond.subsystems.base import Subsystem
from bond.util import resolve_prompts

if TYPE_CHECKING:
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)


class ThoughtCondensationOptions(BaseModel):
    token_threshold: int
    """Condense when the thought trace's estimated tokens (chars // 4) exceed this."""
    model: str
    """Model used for the condensation instruction."""
    model_options: dict[str, Any] | None = None
    prompt: str
    """The condensation prompt; may contain ``{PROMPT:name}`` references,
    resolved via :func:`bond.util.resolve_prompts` in ``from_config``."""


class ThoughtCondensation(Subsystem):
    """Condenses the last turn's thought trace via ``InstructCapability``."""

    type: ClassVar[str] = "thought_condensation"

    def __init__(self, options: ThoughtCondensationOptions, instruct: InstructCapability):
        self._options = options
        self._instruct = instruct

    @classmethod
    def from_config(cls, config: dict[str, Any], runtime: "BondRuntime") -> "ThoughtCondensation":
        """Build from a persona config block, e.g.
        ``{"type": "thought_condensation", "provider": "mistral", "token_threshold": ..., ...}``.

        ``provider`` names the provider whose ``instruct`` capability runs the
        condensation. The remaining keys (minus ``type``/``provider``) are
        validated as :class:`ThoughtCondensationOptions`; the prompt is
        resolved via ``resolve_prompts``.
        """
        options = ThoughtCondensationOptions.model_validate(
            {k: v for k, v in config.items() if k != "type" and k != "provider"}
        )
        options.prompt = resolve_prompts(options.prompt, runtime) or ""
        provider_name = config.get("provider")
        if provider_name is None:
            raise ValueError(
                "ThoughtCondensation subsystem config requires a 'provider' key naming "
                "the provider used for condensation"
            )
        provider = runtime.get_provider(provider_name)
        instruct = provider.instruct(config, runtime)
        if instruct is None:
            raise ValueError(
                f"Provider '{provider_name}' does not provide an instruct "
                "capability; required by the thought_condensation subsystem"
            )
        return cls(options, instruct)

    def get_system_message_metadata(
        self, conversation: Conversation
    ) -> SystemMessageMetadata | None:
        # Condensates live on the assistant message, not in the system message.
        return None

    def on_turn_completed(self, conversation: Conversation, turn: Turn) -> None:
        result = self.condense_thoughts(conversation, turn, force=False)
        if isinstance(result, Failure):
            logger.warning(f"Thought condensation failed: {result.failure()}")

    def condense_thoughts(
        self, conversation: Conversation, turn: Turn, force: bool
    ) -> Result[str | None, str]:
        """Condense the thought trace of ``turn`` and store it on the assistant
        message, adjusting the turn's token usage by the compression ratio.

        Returns ``Success(condensate)``, ``Success(None)`` when there is nothing
        to condense (no turn/content, below threshold), or ``Failure``.
        """
        message = turn.assistant_response
        if message.message.content is None:
            return Success(None)
        thoughts = "".join(
            tc.text
            for chunk in message.message.content
            if isinstance(chunk, ThinkChunk)
            for tc in chunk.thinking
            if isinstance(tc, TextChunk)
        )
        if not thoughts:
            return Success(None)
        thought_token_estimate = len(thoughts) // 4
        if thought_token_estimate < self._options.token_threshold and not force:
            return Success(None)

        result = self._instruct.run(
            [],
            self._options.prompt,
            model=self._options.model,
            model_options=self._options.model_options,
            context=thoughts,
        )
        if isinstance(result, Failure):
            return result
        condensate = result.unwrap().text
        if condensate == "":
            return Failure("Condensation returned empty text")

        message.condensed_thoughts = condensate
        compression_ratio = len(condensate) / len(thoughts)
        new_completion_tokens = int(turn.usage.completion_tokens * compression_ratio)
        turn.usage.total_tokens = (
            turn.usage.total_tokens - turn.usage.completion_tokens + new_completion_tokens
        )
        turn.usage.completion_tokens = new_completion_tokens
        return Success(condensate)
