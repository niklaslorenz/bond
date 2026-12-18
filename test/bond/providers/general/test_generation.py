"""Tests for DefaultGenerationCapability — in particular the dangling tool
call safety net applied to the rendered message list."""

from typing import Any

from returns.result import Success

from bond.capabilities.generation import GenerationTriggers
from bond.conversation.conversation import Conversation
from bond.conversation.types import (
    LOST_TOOL_RESULT_TEXT,
    AssistantConversationMessage,
    AssistantMessage,
    FunctionCall,
    Message,
    SystemMessage,
    TextChunk,
    ToolCall,
    ToolMessage,
    ToolConversationMessage,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.endpoints.chat_completions import (
    CompletionChoice,
    CompletionResponse,
)
from bond.providers.general.generation import (
    DefaultGenerationCapability,
    DefaultGenerationOptions,
)
from bond.providers.general.util.default_message_list_builder import (
    DefaultMessageListBuilder,
)
from bond.providers.general.util.default_system_message_builder import (
    DefaultSystemMessageBuilder,
)


def make_usage() -> UsageInfo:
    return UsageInfo(completion_tokens=1, prompt_tokens=1, total_tokens=2)


def make_tool_call(name: str = "read_file", call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name=name, arguments={}))


def make_dangling_conversation() -> Conversation:
    """A conversation whose last assistant message has an unanswered tool call
    (the agent loop crashed/restarted before the tool result was persisted)."""
    conversation = Conversation()
    conversation.add_turn(
        Turn(
            user_message=UserConversationMessage(
                message=UserMessage.create("hi"), name="User"
            ),
            assistant_response=AssistantConversationMessage(
                message=AssistantMessage(
                    content=[TextChunk(text="checking")],
                    tool_calls=[make_tool_call()],
                ),
                name="default",
            ),
            usage=make_usage(),
        )
    )
    return conversation


class MockEndpoint:
    def __init__(self):
        self.calls: list[list[Message]] = []

    def chat_completion(
        self,
        model: str,
        messages: list[Message],
        tools: list,
        system_message: SystemMessage | None = None,
        options: dict[str, Any] | None = None,
        max_retries: int = 10,
    ) -> CompletionResponse:
        self.calls.append(messages)
        return CompletionResponse(
            choices=[
                CompletionChoice(
                    finish_reason="stop",  # type: ignore[arg-type]
                    message=AssistantMessage(content=[TextChunk(text="ok")]),
                )
            ],
            created=1,
            id="x",
            model=model,
            usage=make_usage(),
        )

    def stream_chat_completion(self, *args, **kwargs):
        raise NotImplementedError

    def supports_streaming(self) -> bool:
        return False


def make_capability(endpoint: MockEndpoint) -> DefaultGenerationCapability:
    return DefaultGenerationCapability(
        "test",
        DefaultGenerationOptions(model="m", system_prompt=None),
        endpoint,  # type: ignore[arg-type]
        1,
        DefaultSystemMessageBuilder(),
        DefaultMessageListBuilder(),
    )


class TestDanglingToolCallSafetyNet:
    def test_mock_tool_message_appended_for_dangling_tail(self):
        endpoint = MockEndpoint()
        cap = make_capability(endpoint)
        conversation = make_dangling_conversation()
        result = cap.generate(
            conversation,
            GenerationTriggers(
                user_message=UserConversationMessage(
                    message=UserMessage.create("again"), name="User"
                )
            ),
            None,
            None,
        )
        assert isinstance(result, Success)
        messages = endpoint.calls[0]
        # [user, assistant(tool_calls), mock tool, user]
        assert len(messages) == 4
        mock = messages[2]
        assert isinstance(mock, ToolMessage)
        assert mock.tool_call_id == "call-1"
        assert mock.name == "read_file"
        assert mock.content is not None
        assert isinstance(mock.content[0], TextChunk)
        assert mock.content[0].text == LOST_TOOL_RESULT_TEXT
        assert isinstance(messages[3], UserMessage)

    def test_no_mock_when_triggers_answer_the_calls(self):
        """Normal tool-result turn: the dangling tail is answered by the
        trigger's tool messages, so no mocks may be inserted (avoids
        duplicate tool_call_ids)."""
        endpoint = MockEndpoint()
        cap = make_capability(endpoint)
        conversation = make_dangling_conversation()
        real = ToolConversationMessage(
            message=ToolMessage(
                name="read_file",
                tool_call_id="call-1",
                content=[TextChunk(text="real output")],
            )
        )
        result = cap.generate(
            conversation, GenerationTriggers(tool_messages=[real]), None, None
        )
        assert isinstance(result, Success)
        messages = endpoint.calls[0]
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].content is not None
        assert isinstance(tool_msgs[0].content[0], TextChunk)
        assert tool_msgs[0].content[0].text == "real output"

    def test_healthy_conversation_untouched(self):
        endpoint = MockEndpoint()
        cap = make_capability(endpoint)
        conversation = Conversation()
        conversation.add_turn(
            Turn(
                user_message=UserConversationMessage(
                    message=UserMessage.create("hi"), name="User"
                ),
                assistant_response=AssistantConversationMessage(
                    message=AssistantMessage(content=[TextChunk(text="hello")]),
                    name="default",
                ),
                usage=make_usage(),
            )
        )
        result = cap.generate(
            conversation,
            GenerationTriggers(
                user_message=UserConversationMessage(
                    message=UserMessage.create("again"), name="User"
                )
            ),
            None,
            None,
        )
        assert isinstance(result, Success)
        messages = endpoint.calls[0]
        assert len(messages) == 3  # user, assistant, user — no tool messages
