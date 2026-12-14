# Feature plan: cancel hung tool calls from the TUI (`!cancel`)

## Overview

Tool calls run in the default executor (`AsyncAgentLoop._handle_tool_calls`,
`src/bond/behaviours/async_loop.py`) as blocking threads. A hung tool (e.g. a
stuck subprocess or an unanswered confirmation) makes `_handle_tool_calls`
await forever, and the only escape today is killing the whole app — the
existing `!stop` only sets the interrupt flag and cannot help while a tool
call is in flight.

Goal: a new TUI command `!cancel` that stops waiting on the currently running
tool calls, feeds an error tool return for **every** tool call of the current
batch (so the conversation stays valid — one tool message per tool call) and
lets the loop continue with a normal generation turn on those error returns.

## Current state (inspected)

- `AsyncAgentLoop._run()` (async_loop.py:193) → after a turn with tool calls,
  `_handle_tool_calls(tool_calls)` runs them **sequentially**, each via
  `self._event_loop.run_in_executor(None, _do_tool_call, ...)`, then
  `self._signal_buffer.signal_tool_outputs(tool_messages)` feeds the results
  into the next turn.
- `!stop` (`tui/app.py:223`) calls `agent_loop.interrupt()`, which only sets
  `_interrupt` in the signal buffer — it drops pending tool outputs but does
  nothing about a tool call currently awaiting the executor. It also falls
  through to the prompt branch (missing `return`), so after interrupting it
  additionally prompts the agent with the literal text "!stop".
- `AsyncAgentLoop.cancel()` cancels the whole loop task — used on app exit
  (`tui/app.py:90`, `cli/_interactive.py:511`, `cli/ask.py:111`). Must keep
  working: a real `CancelledError` (not user cancellation) has to propagate.
- TUI and loop share one asyncio event loop (`tui/main.py`: `event_loop =
  asyncio.get_event_loop()`, passed to both), so `!cancel` can safely
  `await loop.cancel_tool_calls()` directly from the input handler.
- Tool results are `Result[str, str]`; failures are stringified into the tool
  message via `f"Failure: {result.failure()}"` (`_handle_tool_calls`).
- Tests: `test/bond/behaviours/test_async_loop.py` (loop construction with
  mocked runtime/persona), `test_cwd_refresh.py` (runs the real loop with a
  mocked `_agent_turn.run`) — good patterns to reuse.

## Design decisions

1. **Track running tool calls in the loop.** Add
   `self._running_tool_calls: dict[asyncio.Task, ToolCall]` and
   `self._tool_calls_cancelled: bool` to `AsyncAgentLoop`. Each tool call in
   `_handle_tool_calls` is wrapped in a tracked `asyncio.Task`
   (`self._event_loop.create_task(self._run_tool_call(tool_call))`); the dict
   entry is removed in a `finally`.

2. **Per-batch cancellation flag.** `cancel_tool_calls()` sets
   `_tool_calls_cancelled = True`, cancels every tracked task, then
   `await asyncio.gather(*tasks, return_exceptions=True)`. The flag is cleared
   in a `finally` inside `_handle_tool_calls` (same thread — the event loop —
   so no races; cancellation can only be requested between awaits of the loop
   task).

3. **Cancelled tool call ⇒ error tool return.** In `_run_tool_call`, catch
   `asyncio.CancelledError`: if `_tool_calls_cancelled` is set, return the
   string `"Failure: Tool call cancelled by user"` (same shape as other
   failure returns, so `_build_tool_message` + `AsyncTurnToolReturnEvent` work
   unchanged and the TUI renders it like any tool return). If the flag is not
   set, re-raise — preserving the app-exit `cancel()` path.

4. **Pending (not yet started) calls in the same batch are also errored.**
   `_handle_tool_calls` checks the flag before starting each call; if set,
   it appends the cancellation error message without running the tool. This
   guarantees one tool return per tool call for the whole batch.

5. **The loop then continues normally.** `signal_tool_outputs(messages)` is
   called as usual, so the model sees the cancellation errors and can react
   (apologize, retry differently). No change to the signal buffer.

6. **TUI command.** In `BondTui.on_input_bar_submitted` (app.py:217) add
   `!cancel` (alias handling: exact match like the others): accept the event,
   `n = await self.agent_loop.cancel_tool_calls()`, and `self.notify(...)`
   with the number of cancelled calls (0 → "No tool calls running"). Also
   add the missing `return` after the `!stop` branch so `!stop` no longer
   falls through and prompts the agent with "!stop".

7. **Executor threads are not killed** (impossible in Python); they keep
   running in the background and their result is discarded. This is
   documented in the method docstring. If a confirmation popup for a
   cancelled call is still open, its future result is simply never awaited
   by the loop (the thread stays blocked in `result.result()` — acceptable;
   the chat itself is unblocked, which is the point of the feature).

8. **Naming/placement.** Public method `AsyncAgentLoop.cancel_tool_calls()
   -> int` next to `cancel()`/`interrupt()`. TUI command `!cancel`. No CLI
   changes (the non-TUI CLI has no `!` commands).

## Alternatives considered

- Cancelling via `loop._task.cancel()` and restarting the loop: loses all
  in-flight state, needs conversation surgery to stay valid — rejected.
- Dropping the pending tool calls and interrupting (what `!stop` does):
  leaves the last assistant message with tool calls but no matching tool
  returns → invalid conversation for the next API call — rejected (that is
  exactly what the user asked to avoid).
- Killing the executor thread (ctypes hacks): unsafe — rejected.

## Task list

- [x] `AsyncAgentLoop`: add `_running_tool_calls` / `_handling_tool_calls` /
  `_tool_calls_cancelled` state, extract `_run_tool_call()`, rework
  `_handle_tool_calls()` with tracking + cancellation handling, add
  `cancel_tool_calls()`; reset tracking state in `start()`.
- [x] `tui/app.py`: add `!cancel` command in `on_input_bar_submitted` with a
  notification; add missing `return` in the `!stop` branch.
- [x] Tests in `test/bond/behaviours/test_async_loop.py` (`TestCancelToolCalls`):
  running tool call gets cancelled → error tool message emitted (conversation
  *and* event queue get one tool return per tool call), pending calls in the
  batch skipped with the same error, loop stays alive and processes the
  outputs; no running tool calls → returns 0 and flag does not leak into the
  next batch; `cancel()` (app exit) still propagates `CancelledError`.
- [x] Full test suite passes (1153 passed).

## Follow-up: cooperative cancellation via `ToolCallContext.request_cancel`

Cancelling the asyncio task only stops *waiting* — the executor thread keeps
running. To let tools actually stop (or kill their subprocess), the context now
carries a cooperative signal:

- `ToolCallContext.request_cancel: asyncio.Event` — set by
  `AsyncAgentLoop.cancel_tool_calls()` while a batch is in progress.
- **The loop swaps in a fresh `Event` per batch** (`_handle_tool_calls`,
  `start()`) instead of clearing a shared one: a tool thread abandoned by a
  cancellation keeps polling its own (set) event and can still kill its
  subprocess, while the next batch starts clean. Tools must capture the
  reference once (`cancel = context.request_cancel`) — documented on the
  context. `is_set()` is thread-safe.
- `grep` tool (`tools/file_system/grep.py`):
  - new `timeout` parameter (default 60s, `0` = unlimited) — on a slow fs
    (e.g. NAS mount) the call now dies on its own instead of hanging forever;
  - subprocess runs via `_run_grep_process()`: `Popen` in its own process
    group (`start_new_session` on POSIX), polled every 250ms; on
    `cancel.is_set()` or timeout the whole group gets SIGKILL (`os.killpg`),
    and the tool returns a clear error message. Partial output written before
    the kill is NOT lost: `communicate()` accumulates it across
    `TimeoutExpired` retries, so `_kill_and_drain()` drains it afterwards
    (capped at 5s so a D-state process on a dead NAS can't block forever)
    and the last 50 lines are appended to the error message;
  - `_collect_files()` (BSD-grep path) also polls the event so walking a huge
    tree stops early on cancel.
- Tests: `test/bond/tools/test_grep.py` (runner unit tests incl. SIGKILL
  checks, tool-level timeout/cancel/listing-cancel) and a loop test asserting
  the event is set during a cancelled batch and fresh for the next one.
- [x] Full suite passes (1164 passed).

Not done (deliberately): `shell_tools.py` still has no timeout/kill-on-cancel;
MCP sessions are only stoppable by closing the session. Both can adopt the
same `request_cancel` pattern later.
