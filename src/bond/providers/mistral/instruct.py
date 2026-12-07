"""Mistral-specific :class:`InstructCapability`.

Mistral supports prompt caching via ``model_options["prompt_cache_key"]``.
When the caller does not provide one, a freshly sampled uuid4 is used (sampled
once per capability instance, i.e. per subsystem), so repeated instruct calls
within one subsystem share a cache key without colliding across subsystems.
"""

from typing import Any, Sequence
from uuid import uuid4

from pydantic import BaseModel
from returns.result import Result

from bond.capabilities.instruct import InstructCapability, InstructResult
from bond.conversation.types import Turn
from bond.providers.general.instruct import (
    DefaultInstructCapability,
    InstructComposer,
)
from bond.providers.mistral.chat_completions import MistralChatCompletions
from bond.tools.toolbox import Toolbox


class MistralInstructOptions(BaseModel):
    """Options for :meth:`Mistral.instruct`, taken from the caller's config dict.

    Extra keys in the config (e.g. subsystem options like ``extract_tasks``)
    are ignored.
    """

    include_turn_ids: bool = False
    """Render each turn with a ``## Turn: <id>`` heading in the composer, so the
    model can reference turn ids (e.g. in extracted events)."""


class MistralInstructCapability(DefaultInstructCapability):
    def __init__(
        self,
        chat_completions: MistralChatCompletions,
        composer: InstructComposer | None = None,
        cache_key: str | None = None,
    ):
        super().__init__(chat_completions, composer)
        self._cache_key = cache_key or str(uuid4())

    def run[T](
        self,
        turns: Sequence[Turn],
        instruction: str,
        *,
        model: str,
        model_options: dict[str, Any] | None = None,
        context: str | None = None,
        tools: Toolbox[T] | None = None,
        tool_context: T | None = None,
        max_iterations: int = 1,
        max_retries: int = 3,
    ) -> Result[InstructResult, str]:
        options = dict(model_options or {})
        options.setdefault("prompt_cache_key", self._cache_key)
        return super().run(
            turns,
            instruction,
            model=model,
            model_options=options,
            context=context,
            tools=tools,
            tool_context=tool_context,
            max_iterations=max_iterations,
            max_retries=max_retries,
        )
