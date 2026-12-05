from abc import ABC, abstractmethod
from typing import Callable, Iterable

from pydantic import BaseModel

from bond.conversation.conversation import Conversation
from bond.conversation.types import (
    AssistantConversationMessage,
    ConversationMessage,
    FrameworkConversationMessage,
    Message,
    SystemMessage,
    ToolConversationMessage,
    Turn,
    UserConversationMessage,
)


class ConversationRenderer[T](ABC):

    def __init__(self, composer: Callable[[Iterable[T]], T]):
        self._compose = composer

    @abstractmethod
    def render_user_message(self, user_message: UserConversationMessage) -> T: ...

    @abstractmethod
    def render_assistant_message(
        self, assistant_message: AssistantConversationMessage
    ) -> T: ...

    @abstractmethod
    def render_tool_message(self, tool_message: ToolConversationMessage) -> T: ...

    @abstractmethod
    def render_framework_message(
        self, framework_message: FrameworkConversationMessage
    ) -> T: ...

    def render_message(self, message: ConversationMessage) -> T:
        if isinstance(message, UserConversationMessage):
            return self.render_user_message(message)
        if isinstance(message, AssistantConversationMessage):
            return self.render_assistant_message(message)
        if isinstance(message, ToolConversationMessage):
            return self.render_tool_message(message)
        if isinstance(message, FrameworkConversationMessage):
            return self.render_framework_message(message)

    def render_turn(self, turn: Turn) -> T:
        return self._compose([self.render_message(msg) for msg in turn.flatten()])

    def render_conversation(
        self, conversation: Conversation, turns: int | slice | None = None
    ) -> T:
        return self._compose(
            [
                self.render_message(msg)
                for msg in conversation.last_episode.flatten(turns)
            ]
        )


class SystemMessageMetadata(BaseModel):
    """Metadata a subsystem wants to inject into the system message.

    A subsystem produces this for a conversation (via
    ``Subsystem.get_system_message_metadata``); the agent loop collects the
    entries and passes them to ``SystemMessageBuilder.render_system_message``,
    which renders each one as an XML section in the system prompt.

    Attributes:
        title: Section title; used as the XML wrapper tag by the default
            renderer (e.g. ``"task-list"`` renders as ``<task-list>``).
        source: Where this data comes from (rendered as ``<source>``).
        trust_level: Free-form reliability description (rendered as
            ``<reliability>``), e.g. ``"imperfect"``, ``"trusted"`` — each
            subsystem describes it as detailed as it sees fit.

    Subclasses add the actual payload fields; the renderer serializes them
    generically via ``model_dump(mode="json")``.
    """

    title: str
    source: str
    trust_level: str


class SystemMessageBuilder(ABC):
    @abstractmethod
    def render_system_message(
        self,
        conversation: Conversation,
        prompt: str | None,
        subsystem_metadata: list[SystemMessageMetadata] | None = None,
    ) -> SystemMessage | None: ...


MessageListBuilder = ConversationRenderer[list[Message]]
