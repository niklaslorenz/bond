"""Repair pass that keeps rendered message lists valid for strict providers.

Some providers (e.g. Mistral) reject a request when an assistant message's
tool calls are not answered by one tool message per ``tool_call_id``. When
the agent loop crashes or is restarted between committing an assistant turn
and persisting its tool results, the conversation ends in exactly that
dangling state. :func:`ensure_tool_calls_answered` finds unanswered tool
calls and inserts a mock error return directly after the offending assistant
message, so the request stays valid and the model sees that the call
failed.
"""

import logging

from bond.conversation.types import (
    LOST_TOOL_RESULT_TEXT,
    AssistantMessage,
    Message,
    TextChunk,
    ToolCall,
    ToolMessage,
)

logger = logging.getLogger(__name__)


def ensure_tool_calls_answered(messages: list[Message]) -> list[Message]:
    """Return a copy of *messages* in which every assistant message's tool
    calls are answered by a later tool message.

    A tool call with an id counts as answered when a ``ToolMessage`` with the
    same ``tool_call_id`` appears anywhere later in the list; tool calls with
    ``id=None`` are matched against later id-less tool messages by count.
    Unanswered calls get a mock error return (``LOST_TOOL_RESULT_TEXT``)
    inserted directly after their assistant message. The input list is not
    mutated.
    """
    n = len(messages)
    # suffix_ids[i]: non-None tool_call_ids of tool messages at positions >= i
    # suffix_none[i]: number of id-less tool messages at positions >= i
    suffix_ids: list[set[str]] = [set() for _ in range(n + 1)]
    suffix_none: list[int] = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_ids[i] = set(suffix_ids[i + 1])
        suffix_none[i] = suffix_none[i + 1]
        msg = messages[i]
        if isinstance(msg, ToolMessage):
            if msg.tool_call_id is None:
                suffix_none[i] += 1
            else:
                suffix_ids[i].add(msg.tool_call_id)

    out: list[Message] = []
    healed: list[ToolCall] = []
    none_calls_seen = 0
    for i, msg in enumerate(messages):
        out.append(msg)
        if not isinstance(msg, AssistantMessage) or not msg.tool_calls:
            continue
        for tool_call in msg.tool_calls:
            if tool_call.id is None:
                none_calls_seen += 1
                answered = none_calls_seen <= suffix_none[i + 1]
            else:
                answered = tool_call.id in suffix_ids[i + 1]
            if answered:
                continue
            out.append(
                ToolMessage(
                    name=tool_call.function.name,
                    tool_call_id=tool_call.id,
                    content=[TextChunk(text=LOST_TOOL_RESULT_TEXT)],
                )
            )
            healed.append(tool_call)
    if healed:
        names = ", ".join(tc.function.name for tc in healed)
        logger.warning(
            f"Inserted {len(healed)} mock tool return(s) for unanswered tool "
            f"call(s) [{names}] — the conversation had lost tool results "
            f"(crashed/restarted agent loop)"
        )
    return out
