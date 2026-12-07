"""Tests for bond.providers.general.instruct (DefaultInstructCapability)."""

from typing import Any, Sequence

from returns.result import Failure, Success

from bond.capabilities.types import (
    SystemMessageBuilder,
    SystemMessageMetadata,
    TextMetadata,
)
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
    DefaultInstructOptions,
)
from bond.providers.general.util.markdown_renderer import MarkdownRenderer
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


def make_capability(
    endpoint: Any | None = None, **option_kwargs: Any
) -> DefaultInstructCapability:
    options = DefaultInstructOptions(model="test-model", **option_kwargs)
    return DefaultInstructCapability(endpoint or MockChatCompletionsEndpoint(), options)


def user_texts(call: dict) -> list[str]:
    return [
        "".join(c.text for c in m.content or [] if isinstance(c, TextChunk))
        for m in call["messages"]
        if isinstance(m, UserMessage)
    ]


def system_text(call: dict) -> str | None:
    msg = call["system_message"]
    if msg is None:
        return None
    return "".join(c.text for c in msg.content or [] if isinstance(c, TextChunk))


# ---------------------------------------------------------------------------
# System message + turn rendering
# ---------------------------------------------------------------------------


class TestRendering:
    def test_instruction_goes_into_separate_system_message(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = make_capability(endpoint)
        cap.run([make_turn("hello world")], "Summarize this")
        call = endpoint.calls[0]
        # turns render into a single user message; the instruction is NOT in it
        assert len(call["messages"]) == 1
        texts = user_texts(call)
        assert len(texts) == 1
        assert "hello world" in texts[0]
        assert "Summarize this" not in texts[0]
        # ... but in the separately passed system message
        assert system_text(call) == "Summarize this"

    def test_context_blocks_render_as_xml_sections_in_system_message(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = make_capability(endpoint)
        context = [
            TextMetadata(
                title="previous-context",
                source="model generated",
                trust_level="imperfect",
                text="previous summary",
            )
        ]
        cap.run([make_turn()], "Summarize", context=context)
        system = system_text(endpoint.calls[0])
        assert system is not None
        assert "Summarize" in system
        assert "<previous-context>" in system
        assert "previous summary" in system

    def test_no_context_system_is_plain_instruction(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = make_capability(endpoint)
        cap.run([make_turn()], "Summarize this")
        assert system_text(endpoint.calls[0]) == "Summarize this"

    def test_custom_system_message_builder_is_used(self):
        seen: list = []

        class StubBuilder(SystemMessageBuilder):
            def render_system_message(
                self,
                prompt: str | None,
                metadata: Sequence[SystemMessageMetadata] | None = None,
            ) -> SystemMessage | None:
                seen.append((prompt, metadata))
                return SystemMessage(
                    content=[TextChunk(text=f"STUB::{prompt}")]
                )

        endpoint = MockChatCompletionsEndpoint()
        cap = DefaultInstructCapability(
            endpoint,
            DefaultInstructOptions(model="m"),
            system_message_builder=StubBuilder(),
        )
        ctx = [TextMetadata(title="t", source="s", trust_level="x", text="payload")]
        cap.run([make_turn()], "do it", context=ctx)
        assert seen == [("do it", ctx)]
        assert system_text(endpoint.calls[0]) == "STUB::do it"

    def test_custom_turn_renderer_include_turn_ids(self):
        endpoint = MockChatCompletionsEndpoint()
        turn = make_turn("hello world")
        cap = DefaultInstructCapability(
            endpoint,
            DefaultInstructOptions(model="m"),
            turn_renderer=MarkdownRenderer(condensed=True, include_turn_ids=True),
        )
        cap.run([turn], "do it")
        rendered = user_texts(endpoint.calls[0])[0]
        assert rendered.startswith(f"## Turn: {turn.turn_id}\n")

    def test_default_turn_renderer_has_no_turn_ids(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = make_capability(endpoint)
        cap.run([make_turn()], "do it")
        assert "## Turn:" not in user_texts(endpoint.calls[0])[0]


# ---------------------------------------------------------------------------
# One-shot
# ---------------------------------------------------------------------------


class TestOneShot:
    def test_returns_text_and_final_message(self):
        endpoint = MockChatCompletionsEndpoint(
            [make_completion_response(text="the summary")]
        )
        cap = make_capability(endpoint)
        result = cap.run([make_turn()], "Summarize")
        assert isinstance(result, Success)
        res = result.unwrap()
        assert res.text == "the summary"
        assert len(res.messages) == 1
        assert isinstance(res.messages[0], AssistantMessage)
        assert res.tool_calls == []

    def test_model_and_model_options_come_from_constructor_options(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = make_capability(endpoint, model_options={"temperature": 0.1})
        cap.run([make_turn()], "x")
        call = endpoint.calls[0]
        assert call["model"] == "test-model"
        assert call["options"] == {"temperature": 0.1}

    def test_max_retries_forwarded(self):
        endpoint = MockChatCompletionsEndpoint()
        cap = make_capability(endpoint)
        cap.run([make_turn()], "x", max_retries=7)
        assert endpoint.calls[0]["max_retries"] == 7

    def test_empty_text_is_failure(self):
        endpoint = MockChatCompletionsEndpoint([make_completion_response(text="")])
        cap = make_capability(endpoint)
        result = cap.run([make_turn()], "x")
        assert isinstance(result, Failure)

    def test_endpoint_error_is_failure(self):
        cap = make_capability(FailingEndpoint())
        result = cap.run([make_turn()], "x")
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
        cap = make_capability(endpoint)
        context: list = []
        toolbox = make_record_toolbox()
        result = cap.run(
            [make_turn()],
            "Extract tasks",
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
        cap = make_capability(endpoint)
        context: list = []
        result = cap.run(
            [make_turn()],
            "loop",
            tools=make_record_toolbox(),
            tool_context=context,
            max_iterations=3,
        )
        assert isinstance(result, Success)
        assert len(endpoint.calls) == 3
        assert len(context) == 3
        assert len(result.unwrap().tool_calls) == 3

    def test_endpoint_error_in_loop_is_failure(self):
        cap = make_capability(FailingEndpoint())
        result = cap.run(
            [make_turn()],
            "loop",
            tools=make_record_toolbox(),
            tool_context=[],
        )
        assert isinstance(result, Failure)

    def test_tools_without_tool_context_raises(self):
        cap = make_capability()
        try:
            cap.run(
                [make_turn()],
                "loop",
                tools=make_record_toolbox(),
                tool_context=None,
            )
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert "tool_context" in str(e)
