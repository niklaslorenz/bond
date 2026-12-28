from unittest.mock import MagicMock

import pytest

from bond.conversation.conversation import Conversation
from bond.runtime import _default_toolsets
from bond.tools.self_tools import self_reload
from bond.tools.tool import ToolCallContext


def make_context(
    *, with_persona: bool = True, with_conversation: bool = True
) -> ToolCallContext:
    persona = MagicMock() if with_persona else None
    if persona is not None:
        persona.name = "c4"
    return ToolCallContext(
        persona=persona,
        stdout=None,
        stdin=None,
        is_interactive=False,
        cwd=None,
        logger=None,
        conversation=Conversation() if with_conversation else None,
    )


def test_self_toolset_is_builtin_and_contains_self_reload():
    toolset = next(t for t in _default_toolsets if t.name == "self")

    names = [tool.function.name for tool in toolset.tool_descriptions]

    assert names == ["self_reload"]


def test_self_reload_schema_has_no_parameters():
    parameters = self_reload.description.function.parameters

    assert parameters.properties == {}
    assert parameters.required == []


def test_self_reload_requests_deferred_reload_without_clearing_caches():
    context = make_context()

    result = self_reload(context)

    assert context.request_reload is True
    assert "Reload requested for persona." in result
    assert "before the next generation" in result
    assert "conversation will be preserved" in result
    context.persona.runtime.clear_caches.assert_not_called()


@pytest.mark.parametrize(
    ("with_persona", "with_conversation"),
    [(False, True), (True, False), (False, False)],
)
def test_self_reload_requires_active_persona_and_conversation(
    with_persona: bool, with_conversation: bool
):
    context = make_context(
        with_persona=with_persona, with_conversation=with_conversation
    )

    result = self_reload(context)

    assert context.request_reload is False
    assert result.startswith("Error:")
    assert "active persona and conversation" in result
