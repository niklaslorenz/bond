import email.utils
import logging
import os
import re
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Annotated, Callable, overload

import requests
from pydantic import (
    AfterValidator,
    PlainSerializer,
)

if TYPE_CHECKING:
    from bond.runtime import BondRuntime

logger = logging.getLogger(__name__)

_retry_codes: list[int] = [408, 429, 500, 502, 503, 504]

#: Connect timeout (seconds) for all provider HTTP calls, passed to
#: ``requests``. Without any timeout a stalled connection (server accepts
#: TCP but never responds — typical during provider-side incidents) hangs
#: the calling thread forever, which freezes the agent loop when it happens
#: inside a post-processing subsystem hook.
HTTP_CONNECT_TIMEOUT: float = 10.0

#: Read timeout (seconds) for non-streamed provider HTTP calls. Note this is
#: an *inactivity* timeout, not a total cap: ``requests`` hands it to the
#: socket as ``settimeout()``, so it applies to each individual read. A
#: response whose body keeps arriving never trips it, no matter how long the
#: overall response takes.
HTTP_READ_TIMEOUT: float = 300.0

#: Default timeout for all provider HTTP calls, as a ``(connect, read)`` pair.
DEFAULT_HTTP_TIMEOUT: tuple[float, float] = (HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT)

#: Timeout pair for *streamed* responses (``stream=True``). Same connect
#: timeout, but a tighter read timeout: for a stream consumed via
#: ``iter_lines()`` the read timeout bounds the gap between chunks, so this
#: is exactly "no new data for N seconds → raise". Long thought trains that
#: keep streaming never trip it; only a stalled stream does.
STREAM_READ_TIMEOUT: float = 120.0
STREAM_HTTP_TIMEOUT: tuple[float, float] = (HTTP_CONNECT_TIMEOUT, STREAM_READ_TIMEOUT)

#: Upper bound for a single backoff sleep in :func:`http_retry_loop`, so a
#: huge ``Retry-After`` header (e.g. 3600) can't stall the caller for ages.
MAX_RETRY_AFTER_SECONDS: float = 60.0

http_logger = logging.getLogger(__name__ + ".http")


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


UtcDateTime = Annotated[
    datetime,
    AfterValidator(_to_utc),
    PlainSerializer(
        lambda dt: dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        return_type=str,
    ),
]


def http_retry_loop(
    callback: Callable[[], requests.Response], max_retries: int
) -> requests.Response:
    """Call ``callback`` until it returns a 200 response, retrying retryable
    status codes and connection-level failures.

    ``callback`` should pass :data:`DEFAULT_HTTP_TIMEOUT` as the ``timeout``
    of its ``requests`` call — without a timeout a stalled connection hangs
    forever. ``requests.ConnectionError`` and
    ``requests.Timeout`` are treated like retryable status codes; any other
    exception propagates immediately.

    Backoff comes from the ``Retry-After`` header (seconds or HTTP-date) or
    ``2**i``, floored at 1s and capped at :data:`MAX_RETRY_AFTER_SECONDS`.
    """
    response: requests.Response | None = None
    for i in range(max_retries + 1):
        try:
            response = callback()
        except (requests.ConnectionError, requests.Timeout) as e:
            if i < max_retries:
                retry_after = min(2**i, MAX_RETRY_AFTER_SECONDS)
                http_logger.warning(
                    f"http connection error ({type(e).__name__}: {e}), retrying after {retry_after} seconds ({i+1}/{max_retries})"
                )
                sleep(retry_after)
                continue
            http_logger.error(
                f"http connection error ({type(e).__name__}: {e}) (max retries exceeded)"
            )
            raise
        if response.status_code == 200:
            return response
        if response.status_code in _retry_codes:
            if i < max_retries:
                retry_after = response.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        retry_after = int(retry_after)
                    except ValueError:
                        dt = email.utils.parsedate_to_datetime(retry_after)
                        now = datetime.now(dt.tzinfo or timezone.utc)
                        retry_after = (dt - now).total_seconds()
                else:
                    retry_after = 2**i
                retry_after = min(max(1, retry_after), MAX_RETRY_AFTER_SECONDS)
                http_logger.warning(
                    f"http error {response.status_code}, retrying after {retry_after} seconds ({i+1}/{max_retries})"
                )
                http_logger.debug(f"http error message: {response.text}")
                sleep(retry_after)
        else:
            http_logger.error(f"http error {response.status_code}:\n{response.text}")
            response.raise_for_status()
            raise RuntimeError("Unreachable")  # pragma: no cover
    assert response is not None
    http_logger.error(
        f"http error {response.status_code} (max retries exceeded):\n{response.text}"
    )
    response.raise_for_status()
    raise RuntimeError("Unreachable")  # pragma: no cover


def resolve_api_key(api_key_raw: str) -> str:
    if api_key_raw.startswith("ENV:"):
        api_key = os.getenv(api_key_raw[4:])
        if api_key is None:
            raise RuntimeError(
                f"Could not read api key from environment variable {api_key_raw[4:]}"
            )
        return api_key
    return api_key_raw


@overload
def resolve_prompts(instruction_raw: str, runtime: "BondRuntime | None") -> str: ...
@overload
def resolve_prompts(instruction_raw: None, runtime: "BondRuntime | None") -> None: ...


def resolve_prompts(
    instruction_raw: str | None, runtime: "BondRuntime | None"
) -> str | None:
    if instruction_raw is None:
        return None
    if runtime is None:
        from bond.runtime import BondRuntime

        runtime = BondRuntime.get_instance()
    prompt_pattern = r"\{PROMPT:([^\{\}\s]*?)\}"

    instruction = re.sub(
        prompt_pattern,
        lambda match: runtime.get_prompt(match.group(1)),
        instruction_raw,
    )

    unresolved_patterns = re.finditer(r"\{[A-Z]+:[^\{\}\s]*?[\{\}\s]", instruction)
    for match in unresolved_patterns:
        logger.warning(f"Found unresolved macro pattern: {match.group(0)}")
    return instruction


def parse_sse_stream(stream):
    """
    Parses an SSE stream (iterator of bytes or lines) into events.
    Yields each event's data as a string.
    """
    event_buffer = []
    for line in stream:
        if not line.strip():
            # Empty line: end of event
            if event_buffer:
                event_data = b"\n".join(event_buffer).decode("utf-8")
                # Remove 'data:' prefix and strip
                if event_data.startswith("data:"):
                    yield event_data[5:].strip()
                event_buffer = []
        else:
            event_buffer.append(line)
    # Handle any remaining data after stream ends
    if event_buffer:
        event_data = b"\n".join(event_buffer).decode("utf-8")
        if event_data.startswith("data:"):
            yield event_data[5:].strip()


def setup_logger(debug: bool, log_file_name: str):
    logger = logging.getLogger("bond")
    log_dir = Path("~/.local/share/bond/logs/").expanduser().absolute()
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.handlers.clear()
    handler = TimedRotatingFileHandler(
        filename=(log_dir / log_file_name).as_posix(),
        when="midnight",
        interval=1,
        backupCount=10,
        encoding="utf-8",
    )
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)


def resolve_path(base: Path, path: Path) -> Path:
    base = base.expanduser().absolute()
    path = path.expanduser()
    return path if path.is_absolute() else base / path
