"""Summarization subsystem: rolls old turns into a rolling episode summary.

Owns the summarization *policy* (when to summarize, how many turns to archive)
and the episode bookkeeping (``Conversation.archive_turns``). The actual text
generation is delegated to the provider's
:class:`bond.capabilities.instruct.InstructCapability` — the subsystem only
decides *what* to instruct, not *how* the provider renders it.
"""

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel
from returns.result import Failure, Result, Success

from bond.capabilities.instruct import InstructCapability
from bond.capabilities.types import SystemMessageMetadata, TextMetadata
from bond.conversation.conversation import Conversation
from bond.events import EventBus, TurnCompletedEvent
from bond.subsystems.base import Subsystem
from bond.util import resolve_prompts

if TYPE_CHECKING:
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)

SUMMARY_CREATION_FAILED_TEXT = (
    "Summary creation failed; earlier conversation turns were archived without a "
    "generated summary."
)
"""Fallback prefix summary used when summary generation fails."""


class SummarizationOptions(BaseModel):
    token_threshold: int
    """Summarize when the last turn's ``usage.total_tokens`` exceeds this."""
    keep_turns: int
    """Always keep this many of the newest turns unsummarized."""
    min_summarized_turns: int
    """Don't summarize unless at least this many turns would be archived."""
    prompt: str
    """The summarization prompt; may contain ``{PROMPT:name}`` references,
    resolved via :func:`bond.util.resolve_prompts` in ``from_config``."""

    def resolve(self, runtime: "BondRuntime"):
        self.prompt = resolve_prompts(self.prompt, runtime)


class Summarization(Subsystem):
    """Summarizes archived-prone turns of the active episode via ``InstructCapability``.

    The produced summary becomes the ``prefix_summary`` of the new active
    episode (rolling summaries); the archived episode gets an empty
    ``episode_summary`` (its content lives in the prefix of the successor).
    """

    type: ClassVar[str] = "summarization"

    def __init__(self, options: SummarizationOptions, instruct: InstructCapability):
        self._options = options
        self._instruct = instruct

    @classmethod
    def from_config(
        cls, config: dict[str, Any], runtime: "BondRuntime"
    ) -> "Summarization":
        """Build from a persona config block, e.g.
        ``{"type": "summarization", "provider": "mistral", "token_threshold": ..., ...}``.

        ``provider`` names the provider whose ``instruct`` capability runs the
        summarization (the full config, including ``model``/``model_options``,
        is passed to ``provider.instruct(...)``). The remaining keys (minus
        ``type``) are validated as :class:`SummarizationOptions`; the summary
        prompt is resolved via ``resolve_prompts``.
        """
        options = SummarizationOptions.model_validate(
            {k: v for k, v in config.items() if k != "type" and k != "provider"}
        )
        options.resolve(runtime)
        provider_name = config.get("provider")
        if provider_name is None:
            raise ValueError(
                "Summarization subsystem config requires a 'provider' key naming "
                "the provider used for summarization"
            )
        provider = runtime.get_provider(provider_name)
        instruct = provider.instruct(config, runtime)
        if instruct is None:
            raise ValueError(
                f"Provider '{provider_name}' does not provide an instruct "
                "capability; required by the summarization subsystem"
            )
        return cls(options, instruct)

    def get_system_message_metadata(
        self, conversation: Conversation
    ) -> SystemMessageMetadata | None:
        # Summaries travel via episode prefix summaries, not the system message.
        return None

    def on_register(self, event_bus: EventBus) -> None:
        event_bus.subscribe(TurnCompletedEvent, self._on_turn_completed)

    def _on_turn_completed(self, event: TurnCompletedEvent) -> None:
        result = self.summarize_episode(event.conversation, force=False)
        if isinstance(result, Failure):
            logger.warning(f"Summarization failed: {result.failure()}")

    def summarize_episode(
        self, conversation: Conversation, force: bool
    ) -> Result[int, str]:
        """Summarize and archive old turns of the active episode.

        Returns ``Success(n)`` with the number of archived turns (0 when the
        thresholds were not met), or ``Failure`` with an explanation. If summary
        generation fails or returns empty text, the turns are still archived with
        a fallback summary before the ``Failure`` is returned.
        """
        last_turn = conversation.last_episode.last_turn
        if last_turn is None or (
            last_turn.usage.total_tokens < self._options.token_threshold and not force
        ):
            return Success(0)

        n_summarized_turns = (
            len(conversation.last_episode.turns) - self._options.keep_turns
        )
        if (
            n_summarized_turns < 0
            or n_summarized_turns < self._options.min_summarized_turns
        ):
            return Success(0)

        turns = conversation.last_episode.turns[:n_summarized_turns]
        prefix_summary = conversation.last_episode.prefix_summary
        result = self._instruct.run(
            turns,
            self._options.prompt,
            context=(
                [
                    TextMetadata(
                        title="previous-context",
                        source="model generated",
                        trust_level="imperfect",
                        text=prefix_summary,
                    )
                ]
                if prefix_summary is not None
                else None
            ),
        )
        if isinstance(result, Failure):
            summary = SUMMARY_CREATION_FAILED_TEXT
        else:
            summary = result.unwrap().text
            if summary == "":
                result = Failure("Summarization returned empty text")
                summary = SUMMARY_CREATION_FAILED_TEXT

        conversation.archive_turns(n_summarized_turns, "", summary)
        if isinstance(result, Failure):
            return result
        return Success(n_summarized_turns)
