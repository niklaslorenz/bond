"""The ``InstructCapability`` protocol: run an instruction over a list of turns.

Providers implement this capability to decide how turns are turned into the
endpoint's internal representation (e.g. a rendered markdown transcript) and
how the instruction is issued. Framework subsystems (summarization, EMS task
extraction, ...) consume it to do conversation-related work other than
generating the agent's actual response.

A single generic ``run`` unifies both result shapes:

- **one-shot**: ``tools=None`` — the model cannot emit tool calls, so a single
  completion is made and its text is the result (e.g. summarization);
- **tool loop**: ``tools`` given — a budgeted tool-calling loop runs
  (``max_iterations`` is a forced budget, never unlimited); the result then
  consists of the produced messages/tool calls plus whatever the tools wrote
  into ``tool_context`` (e.g. EMS task extraction).
"""

from typing import Any, Protocol, Sequence

from pydantic import BaseModel
from returns.result import Result

from bond.conversation.types import Message, ToolCall, ToolMessage, Turn
from bond.tools.toolbox import Toolbox


class InstructResult(BaseModel):
    """Result of an :class:`InstructCapability.run` call.

    Attributes:
        text: Final assistant text ("" if the model returned none).
        messages: Messages produced during the run (assistant messages and tool
            responses in a tool loop), in order.
        tool_calls: The (tool call, tool response) pairs executed, in order.
    """

    text: str
    messages: list[Message]
    tool_calls: list[tuple[ToolCall, ToolMessage]]


class InstructCapability(Protocol):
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
        """Run *instruction* over *turns*.

        Args:
            turns: The turns to process. The implementation decides how to
                render them for its endpoint.
            instruction: What to do with the turns (e.g. "Summarize these
                turns ...").
            model: Model name for the endpoint call(s).
            model_options: Provider-specific options passed through.
            context: Additional context for the instruction, e.g. the previous
                episode summary so summaries can roll forward.
            tools: Toolbox the model may call in a loop. ``None`` means
                one-shot (no tools are offered to the model).
            tool_context: Mutable context object passed to every tool call.
                **Required when ``tools`` is given** (implementations raise
                ``ValueError`` otherwise) — the tool loop passes it as the
                first argument to each tool, so ``None`` is not allowed.
            max_iterations: Max number of completion iterations in a tool loop
                (forced budget; ignored when ``tools`` is None).
            max_retries: Max retries per endpoint call on transient errors.

        Returns:
            Success with the :class:`InstructResult`, or Failure with an
            explanation.
        """
        ...
