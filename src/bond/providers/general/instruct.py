"""Default :class:`bond.capabilities.instruct.InstructCapability` implementation.

The *composer* translates the entire input (turns + instruction + optional
context) into the starting message list for the completion/tool loop. This is
provider-specific, so it is dependency-injected (a condensed markdown transcript
by default) — a provider that wants a different input format provides its own
composer instead.

The remaining behaviour is generic boilerplate:

- **one-shot** (``tools=None``): a single completion over the composed message
  list; its text is the result.
- **tool loop** (``tools`` given): a budgeted :class:`ToolCallLoop` starting
  from the composed message list; the result carries the produced
  messages/tool calls and the tools' side effects on ``tool_context``.
"""

import logging
from typing import Any, Callable, Sequence

from returns.result import Failure, Result, Success

from bond.capabilities.instruct import InstructResult
from bond.conversation.types import (
    AssistantMessage,
    Message,
    SystemMessage,
    TextChunk,
    Turn,
    UserMessage,
)
from bond.endpoints.chat_completions import ChatCompletionsEndpoint
from bond.providers.general.util.markdown_renderer import MarkdownRenderer
from bond.providers.general.util.tool_call_loop import ToolCallLoop
from bond.tools.toolbox import Toolbox

logger = logging.getLogger(__name__)

#: Translates the instruct input into the starting message list for the
#: completion/tool loop. Signature: ``(turns, instruction, context)``.
InstructComposer = Callable[[Sequence[Turn], str, str | None], list[Message]]


def markdown_composer(
    turns: Sequence[Turn], instruction: str, context: str | None
) -> list[Message]:
    """Default composer: condensed markdown transcript of the turns.

    Builds ``[context?, rendered turns, instruction]`` as user messages.
    """
    renderer = MarkdownRenderer(condensed=True)
    message_list: list[Message] = []
    if context:
        message_list.append(UserMessage(content=[TextChunk(text=context)]))
    rendered = "\n".join(renderer.render_turn(turn) for turn in turns)
    message_list.append(UserMessage(content=[TextChunk(text=rendered)]))
    message_list.append(UserMessage(content=[TextChunk(text=instruction)]))
    return message_list


def system_instruction_markdown_composer(
    turns: Sequence[Turn],
    instruction: str,
    context: str | None,
    *,
    include_turn_ids: bool = False,
) -> list[Message]:
    renderer = MarkdownRenderer(condensed=True, include_turn_ids=include_turn_ids)
    message_list: list[Message] = []
    if context is not None:
        instruction += f"\n\n# Additional Context:\n{context}"
    message_list.append(SystemMessage.with_content(instruction))
    rendered = "\n".join(renderer.render_turn(turn) for turn in turns)
    message_list.append(UserMessage.with_content(rendered))
    return message_list


def _extract_text(message: AssistantMessage) -> str:
    if message.content is None:
        return ""
    return "".join(
        chunk.text for chunk in message.content if isinstance(chunk, TextChunk)
    )


class DefaultInstructCapability:
    """Default for :class:`InstructCapability`.

    Args:
        chat_completions: The endpoint used for the completion(s).
        composer: Translates ``(turns, instruction, context)`` into the starting
            message list. Defaults to :func:`system_instruction_markdown_composer`
            (instruction as a system message). The returned
            list is mutated by the tool loop (KV-cache friendly append pattern),
            so composers must return a fresh list.
    """

    def __init__(
        self,
        chat_completions: ChatCompletionsEndpoint,
        composer: InstructComposer | None = None,
    ):
        self._chat_completions = chat_completions
        self._composer = composer or system_instruction_markdown_composer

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
        message_list = self._composer(turns, instruction, context)
        if tools is not None:
            if tool_context is None:
                raise ValueError(
                    "tool_context is required when tools are given: "
                    "ToolCallLoop passes it as the first argument to every tool call"
                )
            return self._run_tool_loop(
                message_list,
                model,
                model_options,
                tools,
                tool_context,
                max_iterations,
                max_retries,
            )
        result = self._complete(message_list, model, model_options, max_retries)
        return result.map(
            lambda pair: InstructResult(text=pair[0], messages=[pair[1]], tool_calls=[])
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _complete(
        self,
        message_list: list[Message],
        model: str,
        model_options: dict[str, Any] | None,
        max_retries: int,
    ) -> Result[tuple[str, AssistantMessage], str]:
        """One completion; fails on empty text. Returns (text, assistant message)."""
        try:
            response = self._chat_completions.chat_completion(
                model,
                message_list,
                [],
                None,
                model_options,
                max_retries=max_retries,
            )
        except Exception as e:
            logger.error(f"Instruct endpoint error: {type(e).__name__}: {e}")
            return Failure(f"Endpoint error during instruction run: {e}")
        message = response.choices[0].message
        text = _extract_text(message)
        if text == "":
            return Failure("Model returned no content")
        return Success((text, message))

    # ------------------------------------------------------------------
    # tool loop
    # ------------------------------------------------------------------

    def _run_tool_loop[T](
        self,
        message_list: list[Message],
        model: str,
        model_options: dict[str, Any] | None,
        tools: Toolbox[T],
        tool_context: T,
        max_iterations: int,
        max_retries: int,
    ) -> Result[InstructResult, str]:
        loop = ToolCallLoop(tools, self._chat_completions)
        base_len = len(message_list)
        result = loop.run(
            model,
            model_options or {},
            message_list,
            None,
            tool_context,
            max_iterations,
            max_retries,
        )
        if isinstance(result, Failure):
            return result
        tool_calls = result.unwrap()
        produced = message_list[base_len:]
        text = ""
        for message in reversed(produced):
            if isinstance(message, AssistantMessage):
                text = _extract_text(message)
                break
        return Success(
            InstructResult(text=text, messages=list(produced), tool_calls=tool_calls)
        )
