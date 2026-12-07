"""Mistral-specific :class:`InstructCapability`.

Mistral supports prompt caching via ``model_options["prompt_cache_key"]``.
When the caller does not provide one, a freshly sampled uuid4 is used (sampled
once per capability instance, i.e. per subsystem), so repeated instruct calls
within one subsystem share a cache key without colliding across subsystems.
The key is injected into a *copy* of the options' model options at construction
time.
"""

from typing import Any
from uuid import uuid4

from bond.capabilities.types import ConversationRenderer, SystemMessageBuilder
from bond.providers.general.instruct import (
    DefaultInstructCapability,
    DefaultInstructOptions,
)
from bond.providers.mistral.chat_completions import MistralChatCompletions


class MistralInstructOptions(DefaultInstructOptions):
    """Options for :meth:`Mistral.instruct`, taken from the caller's config dict.

    Extra keys in the config (e.g. subsystem options like ``extract_tasks``)
    are ignored.
    """

    include_turn_ids: bool = False
    """Render each turn with a ``## Turn: <id>`` heading, so the model can
    reference turn ids (e.g. in extracted events)."""


class MistralInstruct(DefaultInstructCapability):
    """Mistral instruct capability with prompt-cache-key injection.

    Args:
        chat_completions: The Mistral endpoint used for the completion(s).
        options: Model, model options and rendering flags, bound to this
            instance. ``prompt_cache_key`` is injected into a copy of
            ``options.model_options`` unless the caller provided one.
        system_message_builder: System message builder (defaults to
            :class:`DefaultSystemMessageBuilder`).
        turn_renderer: Turn renderer (defaults to condensed markdown).
    """

    def __init__(
        self,
        chat_completions: MistralChatCompletions,
        options: MistralInstructOptions,
        system_message_builder: SystemMessageBuilder | None = None,
        turn_renderer: ConversationRenderer[str] | None = None,
    ):
        model_options: dict[str, Any] = dict(options.model_options)
        model_options.setdefault("prompt_cache_key", str(uuid4()))
        options = options.model_copy(update={"model_options": model_options})
        super().__init__(
            chat_completions, options, system_message_builder, turn_renderer
        )
