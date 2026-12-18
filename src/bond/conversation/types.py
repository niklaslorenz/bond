import json
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_serializer, field_validator

from bond.subsystems.ems.conversation_metadata import EMSMetadata
from bond.util import UtcDateTime


class TextChunk(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ReferenceChunk(BaseModel):
    type: Literal["reference"] = "reference"
    reference_ids: list[int]


class ToolReferenceChunk(BaseModel):
    type: Literal["tool_reference"] = "tool_reference"
    description: str | None = None
    favicon: str | None = None
    title: str
    tool: str
    url: str | None = None


class ThinkChunk(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: list[TextChunk | ToolReferenceChunk | ReferenceChunk]


AssistantMessageChunk = TextChunk | ReferenceChunk | ThinkChunk
UserMessageChunk = TextChunk | ReferenceChunk | ThinkChunk
SystemMessageChunk = ThinkChunk | TextChunk
ToolMessageChunk = TextChunk | ReferenceChunk | ThinkChunk


class FunctionCall(BaseModel):
    name: str
    arguments: dict[str, Any]

    # The mistral api defines arguments to be a json string
    # so the validator and serializer convert it to/from the dictionary
    @field_validator("arguments", mode="before")
    def arguments_string_to_dict(cls, val):
        if isinstance(val, str):
            return json.loads(val)
        return val

    @field_serializer("arguments", mode="plain", when_used="always")
    def arguments_to_string(self, arguments: dict[str, Any]) -> str:
        return json.dumps(arguments)


class ToolCall(BaseModel):
    type: Literal["function"] = "function"
    id: str | None = None
    function: FunctionCall


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    tool_calls: list[ToolCall] | None = None
    content: list[AssistantMessageChunk] | None = None

    @field_validator("content", mode="before")
    def content_string_to_list(cls, val):
        if isinstance(val, str):
            return [TextChunk(text=val)]
        return val


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: list[UserMessageChunk] | None = None

    @classmethod
    def create(cls, msg: str) -> "UserMessage":
        return UserMessage(content=[TextChunk(text=msg)])

    @classmethod
    def with_content(cls, text: str, thinking: str | None = None):
        content = []
        if thinking is not None:
            content.append(ThinkChunk(thinking=[TextChunk(text=thinking)]))
        content.append(TextChunk(text=text))
        return cls(content=content)


class SystemMessage(BaseModel):
    role: Literal["system"] = "system"
    content: list[SystemMessageChunk]

    @classmethod
    def with_content(cls, text: str, thinking: str | None = None):
        content = []
        if thinking is not None:
            content.append(ThinkChunk(thinking=[TextChunk(text=thinking)]))
        content.append(TextChunk(text=text))
        return cls(content=content)

    @field_validator("content", mode="before")
    def content_string_to_list(cls, val):
        if isinstance(val, str):
            return [TextChunk(text=val)]
        return val

    @classmethod
    def create(cls, msg: str) -> "SystemMessage":
        return SystemMessage(content=[TextChunk(text=msg)])


class ToolMessage(BaseModel):
    role: Literal["tool"] = "tool"
    name: str | None = None
    tool_call_id: str | None = None
    content: list[ToolMessageChunk] | None = None


Message = AssistantMessage | UserMessage | SystemMessage | ToolMessage


class UsageInfo(BaseModel):
    completion_tokens: int
    num_cached_tokens: int | None = None
    prompt_audio_seconds: int | None = None
    prompt_tokens: int
    total_tokens: int


class ConversationMetadata(BaseModel):
    mistral_cache_key: str | None = None
    ems: EMSMetadata | None = None


class BaseConversationMessage(BaseModel):
    message_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: UtcDateTime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UserConversationMessage(BaseConversationMessage):
    message: UserMessage
    name: str


class AssistantConversationMessage(BaseConversationMessage):
    message: AssistantMessage
    name: str
    condensed_thoughts: str | None = None


# Mock tool return content for tool calls whose real result was lost, e.g.
# because the agent loop crashed/restarted between the assistant turn and
# the tool-result turn.
LOST_TOOL_RESULT_TEXT = (
    "Failure: The result of this tool call was lost because the agent loop "
    "crashed or was restarted before the result could be delivered."
)


class ToolConversationMessage(BaseConversationMessage):
    message: ToolMessage
    tool_call_parameters: dict[str, Any] | None = None
    tool_call_summary: str | None = None

    @property
    def name(self):
        return self.message.name

    @classmethod
    def lost_result(cls, tool_call: ToolCall) -> "ToolConversationMessage":
        """Mock tool return for a tool call whose real result was lost.

        Shaped like a normal tool return so providers that require one tool
        message per tool call (e.g. Mistral) accept the message list.
        """
        return cls(
            message=ToolMessage(
                name=tool_call.function.name,
                tool_call_id=tool_call.id,
                content=[TextChunk(text=LOST_TOOL_RESULT_TEXT)],
            ),
            tool_call_parameters=tool_call.function.arguments,
        )


class FrameworkConversationMessage(BaseConversationMessage):
    content: str
    summary: str | None = None
    name: str = "Framework"


ConversationMessage = (
    UserConversationMessage
    | AssistantConversationMessage
    | ToolConversationMessage
    | FrameworkConversationMessage
)


class Turn(BaseModel):
    """
    A single agentic turn: triggers like user input or tool responses
    followed up by an assistant message.
    """

    turn_id: str = Field(default_factory=lambda: str(uuid4()))
    tool_messages: list[ToolConversationMessage] | None = None
    user_message: UserConversationMessage | None = None
    assistant_response: AssistantConversationMessage
    usage: UsageInfo

    def model_post_init(self, context: Any, /) -> None:
        if self.user_message is None and self.tool_messages is None:
            raise ValueError("A turn must have a user message or tool responses")

    @property
    def completed_at(self) -> datetime:
        return self.assistant_response.timestamp

    @property
    def is_user_triggered(self) -> bool:
        """
        Determine whether the turn was triggered by the user.
        """
        return self.user_message is not None

    def flatten(self) -> list[ConversationMessage]:
        messages: list[ConversationMessage] = []
        if self.tool_messages is not None:
            messages = list(self.tool_messages)
        if self.user_message is not None:
            messages.append(self.user_message)
        messages.append(self.assistant_response)
        return messages


class Episode(BaseModel):
    """A group of turns that share common context.

    ``prefix_summary`` is a summary of all episodes *before* this one —
    i.e. the context that was available when this episode's turns were active.
    ``episode_summary`` is a summary of this episode's turns.

    An episode is *finished* when ``episode_summary`` is set. The last episode
    in a conversation is always unfinished.
    """

    episode_id: str = Field(default_factory=lambda: str(uuid4()))
    prefix_summary: str | None = None
    episode_summary: str | None = None
    turns: list[Turn] = []
    summarized_at: UtcDateTime | None = None

    @property
    def is_finished(self) -> bool:
        return self.episode_summary is not None

    @property
    def last_turn(self) -> Turn | None:
        if self.turns:
            return self.turns[-1]
        return None

    def flatten(self, turns: int | slice | None = None) -> list[ConversationMessage]:
        return [
            msg
            for turn in self.turns[
                turns if isinstance(turns, slice) else slice(None, turns)
            ]
            for msg in turn.flatten()
        ]
