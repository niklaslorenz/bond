"""Default :class:`bond.capabilities.instruct.InstructCapability` implementation.

The system message is built by the injected :class:`SystemMessageBuilder` from
the instruction plus the optional ``context`` metadata blocks; the turns are
rendered into a single user message by the injected turn renderer (a condensed
markdown transcript by default). The system message is passed to the endpoint
separately via its ``system_message`` parameter (endpoints prepend it to the
message list), which keeps the wire format identical to embedding it.

The remaining behaviour is generic boilerplate:

- **one-shot** (``tools=None``): a single completion over the message list;
  its text is the result.
- **tool loop** (``tools`` given): a budgeted :class:`ToolCallLoop` starting
  from the message list, with the system message passed separately; the result
  carries the produced messages/tool calls and the tools' side effects on
  ``tool_context``.

The model and model options are bound at construction time via
:class:`DefaultInstructOptions`, not per ``run`` call.
"""

import logging
from typing import Any, Sequence

from pydantic import BaseModel, Field
from returns.result import Failure, Result, Success

from bond.capabilities.instruct import InstructResult
from bond.capabilities.types import (
    ConversationRenderer,
    SystemMessageBuilder,
    SystemMessageMetadata,
)
from bond.conversation.types import (
    AssistantMessage,
    Message,
    SystemMessage,
    TextChunk,
    Turn,
    UserMessage,
)
from bond.endpoints.chat_completions import ChatCompletionsEndpoint
from bond.providers.general.util.default_system_message_builder import (
    DefaultSystemMessageBuilder,
)
from bond.providers.general.util.markdown_renderer import MarkdownRenderer
from bond.providers.general.util.tool_call_loop import ToolCallLoop
from bond.tools.toolbox import Toolbox

logger = logging.getLogger(__name__)


class DefaultInstructOptions(BaseModel):
    """Options for :class:`DefaultInstructCapability`.

    Attributes:
        model: Model name used for every endpoint call of this capability.
        model_options: Provider-specific options passed through to the endpoint.
    """

    model: str
    model_options: dict[str, Any] = Field(default_factory=dict)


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
        options: Model and model options, bound to this instance.
        system_message_builder: Renders ``instruction`` + ``context`` blocks
            into the system message. Defaults to
            :class:`DefaultSystemMessageBuilder`.
        turn_renderer: Renders the turns into the single user message.
            Defaults to ``MarkdownRenderer(condensed=True)``.
    """

    def __init__(
        self,
        chat_completions: ChatCompletionsEndpoint,
        options: DefaultInstructOptions,
        system_message_builder: SystemMessageBuilder | None = None,
        turn_renderer: ConversationRenderer[str] | None = None,
    ):
        self._chat_completions = chat_completions
        self._options = options
        self._system_message_builder = system_message_builder or DefaultSystemMessageBuilder()
        self._turn_renderer = turn_renderer or MarkdownRenderer(condensed=True)

    def run[T](
        self,
        turns: Sequence[Turn],
        instruction: str,
        *,
        context: Sequence[SystemMessageMetadata] | None = None,
        tools: Toolbox[T] | None = None,
        tool_context: T | None = None,
        max_iterations: int = 1,
        max_retries: int = 3,
    ) -> Result[InstructResult, str]:
        system_message = self._system_message_builder.render_system_message(
            instruction, context
        )
        rendered = "\n".join(self._turn_renderer.render_turn(turn) for turn in turns)
        message_list: list[Message] = [UserMessage.with_content(rendered)]
        if tools is not None:
            if tool_context is None:
                raise ValueError(
                    "tool_context is required when tools are given: "
                    "ToolCallLoop passes it as the first argument to every tool call"
                )
            return self._run_tool_loop(
                message_list,
                system_message,
                tools,
                tool_context,
                max_iterations,
                max_retries,
            )
        result = self._complete(message_list, system_message, max_retries)
        return result.map(
            lambda pair: InstructResult(text=pair[0], messages=[pair[1]], tool_calls=[])
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _complete(
        self,
        message_list: list[Message],
        system_message: SystemMessage | None,
        max_retries: int,
    ) -> Result[tuple[str, AssistantMessage], str]:
        """One completion; fails on empty text. Returns (text, assistant message)."""
        try:
            response = self._chat_completions.chat_completion(
                self._options.model,
                message_list,
                [],
                system_message,
                self._options.model_options,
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
        system_message: SystemMessage | None,
        tools: Toolbox[T],
        tool_context: T,
        max_iterations: int,
        max_retries: int,
    ) -> Result[InstructResult, str]:
        loop = ToolCallLoop(tools, self._chat_completions)
        base_len = len(message_list)
        result = loop.run(
            self._options.model,
            self._options.model_options,
            message_list,
            system_message,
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
