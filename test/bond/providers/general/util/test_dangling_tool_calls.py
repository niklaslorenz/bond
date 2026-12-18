"""Tests for bond.providers.general.util.dangling_tool_calls."""

from bond.conversation.types import (
    LOST_TOOL_RESULT_TEXT,
    AssistantMessage,
    FunctionCall,
    Message,
    TextChunk,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from bond.providers.general.util.dangling_tool_calls import (
    ensure_tool_calls_answered,
)


def make_tool_call(name: str = "read_file", call_id: str | None = "call-1"):
    return ToolCall(
        id=call_id, function=FunctionCall(name=name, arguments={"path": "x"})
    )


def make_assistant(*tool_calls: ToolCall) -> AssistantMessage:
    return AssistantMessage(
        content=[TextChunk(text="let me check")], tool_calls=list(tool_calls) or None
    )


def make_tool_message(call_id: str | None = "call-1", text: str = "real result"):
    return ToolMessage(
        name="read_file",
        tool_call_id=call_id,
        content=[TextChunk(text=text)],
    )


class TestNoToolCalls:
    def test_plain_messages_unchanged(self):
        messages: list[Message] = [
            UserMessage.create("hi"),
            AssistantMessage(content=[TextChunk(text="hello")]),
        ]
        result = ensure_tool_calls_answered(messages)
        assert result == messages

    def test_empty_list(self):
        assert ensure_tool_calls_answered([]) == []


class TestDanglingTail:
    def test_mock_inserted_after_assistant_message(self):
        messages: list[Message] = [
            UserMessage.create("hi"),
            make_assistant(make_tool_call()),
        ]
        result = ensure_tool_calls_answered(messages)
        assert len(result) == 3
        assert result[:2] == messages
        mock = result[2]
        assert isinstance(mock, ToolMessage)
        assert mock.tool_call_id == "call-1"
        assert mock.name == "read_file"
        assert mock.content is not None
        assert isinstance(mock.content[0], TextChunk)
        assert mock.content[0].text == LOST_TOOL_RESULT_TEXT

    def test_input_list_not_mutated(self):
        messages: list[Message] = [make_assistant(make_tool_call())]
        ensure_tool_calls_answered(messages)
        assert len(messages) == 1

    def test_answered_tail_unchanged(self):
        messages: list[Message] = [
            UserMessage.create("hi"),
            make_assistant(make_tool_call()),
            make_tool_message("call-1"),
        ]
        result = ensure_tool_calls_answered(messages)
        assert result == messages

    def test_partially_answered_gets_mock_for_missing_only(self):
        c1, c2 = make_tool_call("a", "call-1"), make_tool_call("b", "call-2")
        messages: list[Message] = [
            make_assistant(c1, c2),
            make_tool_message("call-1"),
        ]
        result = ensure_tool_calls_answered(messages)
        assert len(result) == 3
        # the mock is inserted directly after the assistant message, before
        # the existing (real) tool message
        mock = result[1]
        assert isinstance(mock, ToolMessage)
        assert mock.tool_call_id == "call-2"
        assert mock.name == "b"
        assert result[2] == messages[1]  # real tool message untouched


class TestMiddleDangling:
    def test_mock_inserted_right_after_offending_assistant(self):
        # corrupted history: turn 1 answered, turn 2 dangling, turn 3 normal
        messages: list[Message] = [
            make_assistant(make_tool_call("a", "call-1")),
            make_tool_message("call-1"),
            make_assistant(make_tool_call("b", "call-2")),
            UserMessage.create("next prompt"),
            make_assistant(),  # plain text answer
        ]
        result = ensure_tool_calls_answered(messages)
        assert len(result) == 6
        # mock sits directly after the second assistant message, before the user msg
        assert isinstance(result[3], ToolMessage)
        assert result[3].tool_call_id == "call-2"
        assert result[4] == messages[3]
        assert result[5] == messages[4]


class TestNoneIds:
    def test_idless_call_answered_by_idless_tool_message(self):
        messages: list[Message] = [
            make_assistant(make_tool_call(call_id=None)),
            make_tool_message(None),
        ]
        assert ensure_tool_calls_answered(messages) == messages

    def test_idless_call_without_tool_message_gets_mock(self):
        messages: list[Message] = [make_assistant(make_tool_call(call_id=None))]
        result = ensure_tool_calls_answered(messages)
        assert len(result) == 2
        mock = result[1]
        assert isinstance(mock, ToolMessage)
        assert mock.tool_call_id is None
        assert mock.content is not None
        assert isinstance(mock.content[0], TextChunk)
        assert mock.content[0].text == LOST_TOOL_RESULT_TEXT

    def test_one_idless_tool_message_answers_only_one_idless_call(self):
        messages: list[Message] = [
            make_assistant(make_tool_call(call_id=None), make_tool_call(call_id=None)),
            make_tool_message(None),
        ]
        result = ensure_tool_calls_answered(messages)
        assert len(result) == 3
        assert isinstance(result[2], ToolMessage)
        assert result[2].tool_call_id is None
