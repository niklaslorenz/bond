from bond.tools import tool
from bond.tools.tool import ToolCallContext


@tool.tool(
    name="self_reload",
    description=(
        "Request a reload of the current persona from its configuration on disk. "
        "The current tool-call batch finishes first; the persona, providers, "
        "prompts, and active skills are then reloaded before the next generation. "
        "The conversation is preserved. Python code changes in the framework still require an "
        "application restart."
    ),
    parameters={},
    required=[],
)
def self_reload(context: ToolCallContext) -> str:
    """Defer a persona reload to the agent loop's next turn boundary."""
    if context.persona is None or context.conversation is None:
        return "Error: Persona reload requires an active persona and conversation."

    context.request_reload = True
    return (
        "Reload requested for persona. The current "
        "tool-call batch will finish first; the persona, providers, prompts, and "
        "active skills will be reloaded before the next generation. The "
        "conversation will be preserved. Python code changes still require an "
        "application restart."
    )
