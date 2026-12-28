import asyncio
import os
import sys
from logging import Logger
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Concatenate,
    Generic,
    Literal,
    ParamSpec,
    TextIO,
    TypeVar,
)

from pydantic import BaseModel
from returns.result import Result

from bond.fs_access import AccessMode, AuthorizedPath
from bond.util import resolve_path as _resolve_against_cwd

from . import logger

if TYPE_CHECKING:
    from bond.behaviours.async_turn_event import (
        AsyncTurnEvent,
    )
    from bond.conversation.conversation import Conversation
    from bond.persona import Persona

ToolReturnType = str | list[str] | dict[str, Any] | list[dict[str, Any]] | None
ToolParameterType = Literal["string", "number", "integer", "boolean", "array", "object"]
ToolFn = Callable[..., ToolReturnType]


class ToolCallContext:
    """Per-conversation context passed to every tool call.

    ``persona`` and ``cwd`` are properties: assigning a *different* value
    fires :meth:`_on_fs_access_policy_change`, the extension point where a
    future session-long fs-access grant cache gets invalidated (currently a
    no-op — access is re-evaluated on every :meth:`request_fs_access` call).

    ``request_cancel`` is the cooperative cancellation signal: it is set when
    the user cancels the currently running tool call batch (e.g. via the
    ``!cancel`` TUI command), and *replaced with a fresh event* when the next
    batch starts. Tools running in executor threads should capture the event
    once at the start of the call (``cancel = context.request_cancel``) and
    then poll ``cancel.is_set()`` — that way a tool whose thread is still
    running in the background after cancellation keeps seeing its own (set)
    event, while the next batch gets a clean one. Tools decide themselves how
    to stop in a consistent state: e.g. kill a disposable subprocess, or
    finish a critical write operation and then return an error.
    ``is_set()`` is thread-safe, so polling from a worker thread is fine.
    """

    def __init__(
        self,
        persona: "Persona | None",
        stdout: TextIO | None,
        stdin: TextIO | None,
        is_interactive: bool,
        cwd: Path | None,
        logger: Logger | None,
        confirmation_prompt: Callable[[str], bool] | None = None,
        conversation: "Conversation | None" = None,
    ):
        self._persona = persona
        self.stdout = stdout
        self.stdin = stdin
        self.is_interactive = is_interactive
        self._cwd = cwd
        self.logger = logger
        self.confirmation_prompt = confirmation_prompt
        self.conversation = conversation
        self.request_cancel = asyncio.Event()
        self.request_reload = False

    @property
    def persona(self) -> "Persona | None":
        return self._persona

    @persona.setter
    def persona(self, value: "Persona | None") -> None:
        if value is not self._persona:
            self._persona = value
            self._on_fs_access_policy_change()

    @property
    def cwd(self) -> Path | None:
        return self._cwd

    @cwd.setter
    def cwd(self, value: Path | None) -> None:
        if value != self._cwd:
            self._cwd = value
            self._on_fs_access_policy_change()

    def _on_fs_access_policy_change(self) -> None:
        """Called when the persona or cwd actually changed.

        No-op for now; a session-long grant cache can be invalidated here later.
        """

    def request_fs_access(
        self,
        raw_path: str | Path,
        mode: AccessMode = AccessMode.READ,
        *,
        recursive: bool = False,
        purpose: str | None = None,
    ) -> Result[AuthorizedPath, str]:
        """Resolve ``raw_path`` and authorize tool access to it under ``mode``.

        Returns ``Success(AuthorizedPath)`` when access is granted and
        ``Failure(reason)`` otherwise. All file tools must go through this
        (and the returned wrapper's methods) instead of checking permissions
        themselves. See :mod:`bond.fs_access` for the policy.
        """
        from bond.fs_access import request_fs_access as _request_fs_access

        return _request_fs_access(
            self, raw_path, mode, recursive=recursive, purpose=purpose
        )

    @classmethod
    def default(
        cls,
        persona: "Persona | None",
        is_interactive: bool,
        conversation: "Conversation | None",
    ) -> "ToolCallContext":
        context = ToolCallContext(
            persona,
            sys.stdout,
            sys.stdin,
            is_interactive,
            Path(os.getcwd()),
            logger,
            None,
            conversation,
        )
        context.confirmation_prompt = context._terminal_confirmation
        return context

    @classmethod
    def async_default(
        cls,
        persona: "Persona | None",
        is_interactive: bool,
        conversation: "Conversation | None",
        event_loop: asyncio.AbstractEventLoop,
        event_queue: "asyncio.Queue[AsyncTurnEvent]",
    ) -> "ToolCallContext":
        context = ToolCallContext(
            persona,
            None,
            None,
            is_interactive,
            Path(os.getcwd()),
            logger,
            None,
            conversation,
        )
        context.confirmation_prompt = lambda request: context._async_confirmation(
            event_loop, event_queue, request
        )
        return context

    def debug(self, msg: str):
        if self.logger:
            self.logger.debug(msg)

    def info(self, msg: str):
        if self.logger:
            self.logger.info(msg)

    def warning(self, msg: str):
        if self.logger:
            self.logger.warning(msg)

    def error(self, msg: str):
        if self.logger:
            self.logger.error(msg)

    def critical(self, msg: str):
        if self.logger:
            self.logger.critical(msg)

    def ask_confirmation(self, prompt: str) -> bool:
        if self.confirmation_prompt is None:
            return False
        return self.confirmation_prompt(prompt)

    def resolve_path(self, raw_path: str | Path) -> Path | None:
        """Resolve a tool path argument against the persona and the cwd.

        ``bond://<name>/<path>`` URIs are resolved via the persona's managed
        directories (raises ``ValueError`` for unknown names or escapes) and
        work even when ``cwd is None``. Absolute paths are returned as-is.
        Relative paths are resolved against ``cwd``; when the cwd is ``None``
        (filesystem access disabled), ``None`` is returned.
        """
        if self.persona is not None:
            resolved = self.persona.resolve_path(raw_path)
            if resolved.is_absolute():
                return resolved
            raw_path = resolved
        if self.cwd is None:
            return None
        return _resolve_against_cwd(self.cwd, Path(raw_path))

    def _terminal_confirmation(self, prompt: str) -> bool:
        if not self.is_interactive:
            return False
        print(prompt)
        try:
            while True:
                access = input("[yes|no] > ")
                if access == "yes" or access == "y":
                    return True
                if access == "no" or access == "n":
                    return False
                print("Invalid input.")
        except Exception as e:
            logger.error(e)
            return False

    def _async_confirmation(
        self,
        event_loop: asyncio.AbstractEventLoop,
        event_queue: "asyncio.Queue[AsyncTurnEvent]",
        prompt: str,
    ) -> bool:
        async def request() -> bool:
            result = event_loop.create_future()
            from bond.behaviours.async_turn_event import (
                AsyncTurnRequestConfirmationEvent,
            )

            await event_queue.put(AsyncTurnRequestConfirmationEvent(prompt, result))
            return await result

        if not self.is_interactive:
            return False
        result = asyncio.run_coroutine_threadsafe(request(), event_loop)
        return result.result()


class FunctionParameter(BaseModel):
    type: ToolParameterType
    description: str


class FunctionParameters(BaseModel):
    type: Literal["object"] = "object"
    properties: dict[str, FunctionParameter]
    required: list[str] = []


class Function(BaseModel):
    name: str
    description: str = ""
    parameters: FunctionParameters
    strict: bool = False


class Tool(BaseModel):
    type: Literal["function"] = "function"
    function: Function


P = ParamSpec("P")
T = TypeVar("T")


class BondTool(Generic[T, P]):

    def __init__(
        self,
        base_fn: Callable[Concatenate[T, P], ToolReturnType],
        tool: Tool,
    ):
        self.base_fn = base_fn
        self.description = tool

    def __call__(self, context: T, *args: P.args, **kwargs: P.kwargs) -> ToolReturnType:
        return self.base_fn(context, *args, **kwargs)


def _build_tool(
    base_fn: Callable[Concatenate[T, P], ToolReturnType],
    name: str,
    description: str,
    parameters: dict[str, FunctionParameter],
    required: list[str] | None,
    strict: bool,
) -> BondTool[T, P]:
    tool = BondTool(
        base_fn,
        Tool(
            function=Function(
                name=name,
                description=description,
                parameters=FunctionParameters(
                    properties=parameters, required=required or []
                ),
                strict=strict,
            )
        ),
    )
    tool.__doc__ = description
    return tool


def tool(
    *,
    name: str,
    description: str,
    parameters: dict[str, FunctionParameter],
    required: list[str] | None = None,
    strict: bool = False,
):
    def build(
        base_fn: Callable[Concatenate[T, P], ToolReturnType],
    ) -> BondTool[T, P]:
        return _build_tool(
            base_fn,
            name=name,
            description=description,
            parameters=parameters,
            required=required,
            strict=strict,
        )

    return build
