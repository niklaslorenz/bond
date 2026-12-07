"""Tests for bond.providers.general.instruct (DefaultInstructCapability)."""

from typing import Any

from returns.result import Failure, Success

from bond.conversation.types import (
    AssistantConversationMessage,
    AssistantMessage,
    FunctionCall,
    Message,
    SystemMessage,
    TextChunk,
    ToolCall,
    Turn,
    UsageInfo,
    UserConversationMessage,
    UserMessage,
)
from bond.endpoints.chat_completions import CompletionChoice, CompletionResponse
from bond.providers.general.instruct import (
    DefaultInstructCapability,
    markdown_composer,
    system_instruction_markdown_composer,
)
from bond.tools.tool import FunctionParameter, tool
from bond.tools.toolbox import PythonToolset, Toolbox


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_usage() -> UsageInfo:
    return UsageInfo(completion_tokens=10, prompt_tokens=20, total_tokens=30)


def make_turn(user_text: str = "Hello", assistant_text: str = "Hi") -> Turn:
    return Turn(
        user_message=UserConversationMessage(
            message=UserMessage.create(user_text), name="user"
        ),
        assistant_response=AssistantConversationMessage(
            message=AssistantMessage(content=[TextChunk(text=assistant_text)]),
            name="assistant",
        ),
        usage=make_usage(),
    )


def make_completion_response(
    text: str | None = "Response", tool_calls: list[ToolCall] | None = None
) -> CompletionResponse:
    return CompletionResponse(
        choices=[
            CompletionChoice(
                finish_reason="tool_calls" if tool_calls else "stop",  # type: ignore[arg-type]
                message=AssistantMessage(
                    content=[TextChunk(text=text)] if text is not None else None,
                    tool_calls=tool_calls,
                ),
            )
        ],
        created=1234567890,
        id="chatcmpl-test",
        model="test-model",
        usage=make_usage(),
    )


def make_tool_call(name: str = "record", arguments: dict | None = None) -> ToolCall:
    return ToolCall(
        id="call_1", function=FunctionCall(name=name, arguments=arguments or {})
    )


class MockChatCompletionsEndpoint:
    """Returns the queued responses in order; defaults to a plain text response."""

    def __init__(self, responses: list[CompletionResponse] | None = None):
        self._responses = responses or []
        self._call_count = 0
        self.calls: list[dict] = []

    def chat_completion(
        self,
        model: str,
        messages: list[Message],
        tools: list,
        system_message: SystemMessage | None = None,
        options: dict[str, Any] | None = None,
        max_retries: int = 10,
    ) -> CompletionResponse:
        self.calls.append(
            {
                "model": model,
                "messages": list(messages),
                "tools": tools,
                "system_message": system_message,
                "options": options,
                "max_retries": max_retries,
            }
        )
        if self._call_count < len(self._responses):
            response = self._responses[self._call_count]
        else:
            response = make_completion_response(text="Done")
        self._call_count += 1
        return response

    def stream_chat_completion(self, *args, **kwargs):
        raise NotImplementedError

    def supports_streaming(self) -> bool:
        return False


class FailingEndpoint:
    def chat_completion(self, *args, **kwargs):
        raise RuntimeError("boom")

    def stream_chat_completion(self, *args, **kwargs):
        raise NotImplementedError

    def supports_streaming(self) -> bool:
        return False


def make_record_toolbox() -> Toolbox[list]:
    @tool(
        name="record",
        description="Record a note into the context list",
        parameters={
            "note": FunctionParameter(type="string", description="The note"),
        },
        required=["note"],
    )
    def record(context: list, note: str) -> str:
        context.append(note)
        return f"recorded {note}"

    return Toolbox([PythonToolset("test-toolset", [record])])


def user_texts(call: dict) -> list[str]:
    return [
        "".join(c.text for c in m.content or [] if isinstance(c, TextChunk))
        for m in call["messages"]
        if isinstance(m, UserMessage)
    ]


def system_texts(call: dict) -> list[str]:
    return [
        "".join(c.text for c in m.content or [] if isinstance(c, TextChunk))
        for m in call["messages"]
        if isinstance(m, SystemMessage)
    ]


# ---------------------------------------------------------------------------
# Composer
# ---------------------------------------------------------------------------


class TestComposer:
    def test_markdown_composer_builds_context_turns_instruction(self):
        messages = markdown_composer([make_turn("hello world")], "do it", "prev ctx")
        assert len(messages) == 3
        texts = user_texts({"messages": messages})
        assert texts[0] == "prev ctx"
        assert "hello world" in texts[1]
        assert texts[2] == "do it"

    def test_markdown_composer_omits_empty_context(self):
        messages = markdown_composer([make_turn()], "do it", None)
        assert len(messages) == 2

    def test_system_instruction_composer_puts_instruction_in_system_message(self):
        messages = system_instruction_markdown_composer(
            [make_turn("hello world")], "do it", "prev ctx"
        )
        assert len(messages) == 2
        assert isinstance(messages[0], SystemMessage)
        assert "do it" in system_texts({"messages": messages})[0]
        # context is folded into the system instruction, not a separate message
        assert "prev ctx" in system_texts({"messages": messages})[0]
        texts = user_texts({"messages": messages})
        assert len(texts) == 1
        assert "hello world" in texts[0]

    def test_system_instruction_composer_omits_empty_context(self):
        messages = system_instruction_markdown_composer([make_turn()], "do it", None)
        assert system_texts({"messages": messages}) == ["do it"]

    def test_default_composer_is_system_instruction(self):
        cap = DefaultInstructCapability(MockChatCompletionsEndpoint())
        messages = cap._composer([make_turn("hello world")], "do it", "prev ctx")
        assert isinstance(messages[0], SystemMessage)
        assert "do it" in system_texts({"messages": messages})[0]

    def test_custom_composer_is_used_one_shot(self):
        endpoint = MockChatCompletionsEndpoint()
        seen: list = []

        def custom_composer(turns, instruction, context):
            seen.append((len(turns), instruction, context))
            return [UserMessage.create("CUSTOM INPUT")]

        cap = DefaultInstructCapability(endpoint, composer=custom_composer)
        result = cap.run([make_turn()], "do it", model="m", context="ctx")
        assert isinstance(result, Success)
        assert seen == [(1, "do it", "ctx")]
        assert user_texts(endpoint.calls[0]) == ["CUSTOM INPUT"]

    def test_custom_composer_is_used_tool_loop(self):
        endpoint = MockChatCompletionsEndpoint()

        def custom_composer(turns, instruction, context):
            return [UserMessage.create("CUSTOM INPUT")]

        cap = DefaultInstructCapability(endpoint, composer=custom_composer)
        context: list = []
        result = cap.run(
            [make_turn()],
            "do it",
            model="m",
            tools=make_record_toolbox(),
            tool_context=context,
        )
        assert isinstance(result, Success)
        # the tool loop started from the composed list and appended to it
        assert endpoint.calls[0]["messages"][0] == UserMessage.create("CUSTOM INPUT")

    def test_system_instruction_composer_include_turn_ids(self):
        turn = make_turn("hello world")
        messages = system_instruction_markdown_composer(
            [turn], "do it", None, include_turn_ids=True
        )
        rendered = user_texts({"messages": messages})[0]
        assert rendered.startswith(f"## Turn: {turn.turn_id}\n")

    def test_system_instruction_composer_turn_ids_off_by_default(self):
        messages = system_instruction_markdown_composer([make_turn()], "do it", None)
        assert "## Turn:" not in user_texts({"messages": messages})[0]


# ---------------------------------------------------------------------------
# One-shot
# ---------------------------------------------------------------------------


class TestOneShot:
    def test_returns_text_and_final_message(self):
        endpoint = MockChatCompletionsEndpoint(
            [make_completion_response(text="the summary")]
        )
        cap = DefaultInstructCapability(endpoint)
        result = cap.run([make_turn()], "Summarize", model="m")
        assert isinstance(result, Success)
        res = result.unwrap()
        assert res.text == "the summary"
        assert len(res.messages) == 1
        assert isinstance(res.messages[0], AssistantMessage)
        assert res.tool_calls == []

    def test_messages_contain_rendered_turns_and_system_instruction(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = DefaultInstructCapability(endpoint)
        cap.run([make_turn("hello world")], "Summarize this", model="m")
        call = endpoint.calls[0]
        assert call["tools"] == []
        texts = user_texts(call)
        assert any("hello world" in t for t in texts)
        # default composer: instruction goes in as a system message
        assert system_texts(call) == ["Summarize this"]

    def test_context_is_appended_to_system_instruction_when_given(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = DefaultInstructCapability(endpoint)
        cap.run([make_turn()], "Summarize", model="m", context="previous summary")
        systems = system_texts(endpoint.calls[0])
        assert len(systems) == 1
        assert "Summarize" in systems[0]
        assert "previous summary" in systems[0]

    def test_model_options_and_retries_forwarded(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = DefaultInstructCapability(endpoint)
        cap.run(
            [make_turn()],
            "x",
            model="m",
            model_options={"temperature": 0.1},
            max_retries=7,
        )
        assert endpoint.calls[0]["options"] == {"temperature": 0.1}
        assert endpoint.calls[0]["max_retries"] == 7

    def test_empty_text_is_failure(self):
        endpoint = MockChatCompletionsEndpoint([make_completion_response(text="")])
        cap = DefaultInstructCapability(endpoint)
        result = cap.run([make_turn()], "x", model="m")
        assert isinstance(result, Failure)

    def test_endpoint_error_is_failure(self):
        cap = DefaultInstructCapability(FailingEndpoint())
        result = cap.run([make_turn()], "x", model="m")
        assert isinstance(result, Failure)
        assert "boom" in result.failure()


# ---------------------------------------------------------------------------
# Tool loop
# ---------------------------------------------------------------------------


class TestToolLoop:
    def test_tool_call_then_stop(self):
        endpoint = MockChatCompletionsEndpoint(
            [
                make_completion_response(
                    text=None, tool_calls=[make_tool_call("record", {"note": "n1"})]
                ),
                make_completion_response(text="all done"),
            ]
        )
        cap = DefaultInstructCapability(endpoint)
        context: list = []
        toolbox = make_record_toolbox()
        result = cap.run(
            [make_turn()],
            "Extract tasks",
            model="m",
            tools=toolbox,
            tool_context=context,
            max_iterations=5,
        )
        assert isinstance(result, Success)
        res = result.unwrap()
        assert context == ["n1"]  # tool side effect on tool_context
        assert len(res.tool_calls) == 1
        assert res.text == "all done"
        # produced messages: assistant(tool call) + tool response + assistant(final)
        assert len(res.messages) == 3
        # tools were offered to the model
        assert endpoint.calls[0]["tools"] != []

    def test_budget_is_respected(self):
        # model always wants to call a tool; loop must stop after max_iterations
        endpoint = MockChatCompletionsEndpoint(
            [
                make_completion_response(
                    text=None, tool_calls=[make_tool_call("record", {"note": "x"})]
                )
                for _ in range(10)
            ]
        )
        cap = DefaultInstructCapability(endpoint)
        context: list = []
        result = cap.run(
            [make_turn()],
            "loop",
            model="m",
            tools=make_record_toolbox(),
            tool_context=context,
            max_iterations=3,
        )
        assert isinstance(result, Success)
        assert len(endpoint.calls) == 3
        assert len(context) == 3
        assert len(result.unwrap().tool_calls) == 3

    def test_endpoint_error_in_loop_is_failure(self):
        cap = DefaultInstructCapability(FailingEndpoint())
        result = cap.run(
            [make_turn()],
            "loop",
            model="m",
            tools=make_record_toolbox(),
            tool_context=[],
        )
        assert isinstance(result, Failure)

    def test_tools_without_tool_context_raises(self):
        cap = DefaultInstructCapability(MockChatCompletionsEndpoint())
        try:
            cap.run(
                [make_turn()],
                "loop",
                model="m",
                tools=make_record_toolbox(),
                tool_context=None,
            )
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert "tool_context" in str(e)
