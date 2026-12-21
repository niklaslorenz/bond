"""Tests for bond.util: UtcDateTime, http_retry_loop, resolve_api_key,
resolve_prompts, parse_sse_stream, setup_logger, resolve_path."""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from pydantic import BaseModel

from bond.util import (
    MAX_RETRY_AFTER_SECONDS,
    UtcDateTime,
    http_retry_loop,
    parse_sse_stream,
    resolve_api_key,
    resolve_path,
    resolve_prompts,
    setup_logger,
)


class TestUtcDateTime:
    class Model(BaseModel):
        ts: UtcDateTime

    def test_naive_datetime_is_assumed_utc(self):
        m = self.Model(ts=datetime(2024, 1, 2, 3, 4, 5))
        assert m.ts == datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

    def test_aware_datetime_is_converted_to_utc(self):
        tz = timezone(timedelta(hours=2))
        m = self.Model(ts=datetime(2024, 1, 2, 5, 4, 5, tzinfo=tz))
        assert m.ts == datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

    def test_serializes_to_z_suffix_iso_string(self):
        m = self.Model(ts=datetime(2024, 1, 2, 3, 4, 5))
        assert m.model_dump()["ts"] == "2024-01-02T03:04:05Z"
        assert m.model_dump_json().startswith('{"ts":"2024-01-02T03:04:05Z"}')


def make_response(status: int, headers: dict | None = None, text: str = "") -> MagicMock:
    """A mock requests.Response; raise_for_status raises for status >= 400."""
    r = MagicMock(spec=requests.Response)
    r.status_code = status
    r.headers = headers or {}
    r.text = text
    if status >= 400:
        r.raise_for_status.side_effect = requests.HTTPError(f"{status} error")
    else:
        r.raise_for_status.return_value = None
    return r


class TestHttpRetryLoop:
    def test_success_on_first_try_returns_immediately(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(return_value=make_response(200))
            response = http_retry_loop(callback, max_retries=3)
        assert response.status_code == 200
        callback.assert_called_once_with()
        mock_sleep.assert_not_called()

    @pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 504])
    def test_all_retry_codes_are_retried(self, code):
        with patch("bond.util.sleep"):
            callback = MagicMock(
                side_effect=[make_response(code), make_response(200)]
            )
            response = http_retry_loop(callback, max_retries=3)
        assert response.status_code == 200
        assert callback.call_count == 2

    def test_exponential_backoff_without_retry_after_header(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    make_response(503),
                    make_response(503),
                    make_response(200),
                ]
            )
            http_retry_loop(callback, max_retries=5)
        # no Retry-After header -> 2**i backoff
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1, 2]

    def test_retry_after_seconds_header_is_respected(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    make_response(429, headers={"Retry-After": "5"}),
                    make_response(200),
                ]
            )
            http_retry_loop(callback, max_retries=3)
        mock_sleep.assert_called_once_with(5)

    def test_retry_after_is_clamped_to_at_least_one_second(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    make_response(429, headers={"Retry-After": "0"}),
                    make_response(200),
                ]
            )
            http_retry_loop(callback, max_retries=3)
        mock_sleep.assert_called_once_with(1)

    def test_retry_after_http_date_header(self):
        from email.utils import formatdate
        from time import time

        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    make_response(
                        503,
                        headers={"Retry-After": formatdate(time() + 30, usegmt=True)},
                    ),
                    make_response(200),
                ]
            )
            http_retry_loop(callback, max_retries=3)
        assert mock_sleep.call_count == 1
        slept = mock_sleep.call_args.args[0]
        assert 1 <= slept <= 31

    def test_non_retry_status_raises_immediately(self):
        with patch("bond.util.sleep") as mock_sleep:
            bad = make_response(400, text="bad request")
            callback = MagicMock(return_value=bad)
            with pytest.raises(requests.HTTPError):
                http_retry_loop(callback, max_retries=3)
        callback.assert_called_once_with()
        mock_sleep.assert_not_called()
        bad.raise_for_status.assert_called_once_with()

    def test_max_retries_exceeded_raises(self):
        with patch("bond.util.sleep") as mock_sleep:
            last = make_response(503, text="still down")
            callback = MagicMock(return_value=last)
            with pytest.raises(requests.HTTPError):
                http_retry_loop(callback, max_retries=2)
        # max_retries + 1 attempts total
        assert callback.call_count == 3
        assert mock_sleep.call_count == 2
        last.raise_for_status.assert_called_once_with()

    def test_retry_after_is_capped_at_max(self):
        """A huge Retry-After header (e.g. 3600) must not stall the caller."""
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    make_response(429, headers={"Retry-After": "3600"}),
                    make_response(200),
                ]
            )
            http_retry_loop(callback, max_retries=3)
        mock_sleep.assert_called_once_with(MAX_RETRY_AFTER_SECONDS)

    def test_far_future_http_date_retry_after_is_capped(self):
        from email.utils import formatdate
        from time import time

        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    make_response(
                        503,
                        headers={"Retry-After": formatdate(time() + 3600, usegmt=True)},
                    ),
                    make_response(200),
                ]
            )
            http_retry_loop(callback, max_retries=3)
        slept = mock_sleep.call_args.args[0]
        assert slept <= MAX_RETRY_AFTER_SECONDS

    def test_connection_error_is_retried(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[requests.ConnectionError("stalled"), make_response(200)]
            )
            response = http_retry_loop(callback, max_retries=3)
        assert response.status_code == 200
        assert callback.call_count == 2
        assert mock_sleep.call_count == 1

    def test_timeout_is_retried(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(
                side_effect=[
                    requests.Timeout("read timed out"),
                    make_response(200),
                ]
            )
            response = http_retry_loop(callback, max_retries=3)
        assert response.status_code == 200
        assert callback.call_count == 2
        assert mock_sleep.call_count == 1

    def test_connection_error_max_retries_exceeded_raises(self):
        with patch("bond.util.sleep"):
            callback = MagicMock(side_effect=requests.ConnectionError("stalled"))
            with pytest.raises(requests.ConnectionError):
                http_retry_loop(callback, max_retries=2)
        assert callback.call_count == 3

    def test_non_connection_exception_propagates_immediately(self):
        with patch("bond.util.sleep") as mock_sleep:
            callback = MagicMock(side_effect=ValueError("bug"))
            with pytest.raises(ValueError):
                http_retry_loop(callback, max_retries=3)
        callback.assert_called_once_with()
        mock_sleep.assert_not_called()


class TestResolveApiKey:
    def test_plain_key_passes_through(self):
        assert resolve_api_key("sk-123") == "sk-123"

    def test_env_prefix_reads_environment(self, monkeypatch):
        monkeypatch.setenv("BOND_TEST_KEY", "secret-value")
        assert resolve_api_key("ENV:BOND_TEST_KEY") == "secret-value"

    def test_env_prefix_missing_variable_raises(self, monkeypatch):
        monkeypatch.delenv("BOND_MISSING_KEY", raising=False)
        with pytest.raises(RuntimeError, match="BOND_MISSING_KEY"):
            resolve_api_key("ENV:BOND_MISSING_KEY")


class TestResolvePrompts:
    def make_runtime(self, prompts: dict[str, str] | None = None) -> MagicMock:
        runtime = MagicMock()
        runtime.get_prompt.side_effect = lambda name: (prompts or {}).get(
            name, f"<{name}>"
        )
        return runtime

    def test_none_returns_none(self):
        assert resolve_prompts(None, self.make_runtime()) is None

    def test_no_macros_returns_input_unchanged(self):
        runtime = self.make_runtime()
        assert resolve_prompts("plain instruction", runtime) == "plain instruction"
        runtime.get_prompt.assert_not_called()

    def test_prompt_macro_is_substituted(self):
        runtime = self.make_runtime({"extract_tasks": "EXTRACT TASKS PROMPT"})
        out = resolve_prompts("prefix {PROMPT:extract_tasks} suffix", runtime)
        assert out == "prefix EXTRACT TASKS PROMPT suffix"
        runtime.get_prompt.assert_called_once_with("extract_tasks")

    def test_multiple_macros_in_one_string(self):
        runtime = self.make_runtime({"a": "A", "b": "B"})
        out = resolve_prompts("{PROMPT:a} and {PROMPT:b}", runtime)
        assert out == "A and B"

    def test_runtime_none_falls_back_to_singleton(self):
        with patch("bond.runtime.BondRuntime.get_instance") as get_instance:
            runtime = self.make_runtime({"x": "RESOLVED"})
            get_instance.return_value = runtime
            assert resolve_prompts("{PROMPT:x}", None) == "RESOLVED"
        get_instance.assert_called_once_with()

    def test_unresolved_macro_pattern_warns_but_is_kept(self, caplog):
        runtime = self.make_runtime({"a": "A"})
        with caplog.at_level(logging.WARNING, logger="bond.util"):
            out = resolve_prompts("keep {FOO:bar} and {PROMPT:a} end", runtime)
        assert out == "keep {FOO:bar} and A end"
        assert any(
            "unresolved macro" in r.message.lower() for r in caplog.records
        )


class TestParseSseStream:
    def test_basic_events(self):
        stream = [b"data: hello", b"", b"data: world", b""]
        assert list(parse_sse_stream(stream)) == ["hello", "world"]

    def test_data_prefix_is_stripped_and_trimmed(self):
        assert list(parse_sse_stream([b"data:   spaced  ", b""])) == ["spaced"]

    def test_multi_line_event_is_joined_with_newline(self):
        # only the first line's "data:" prefix is removed (current behavior)
        stream = [b"data: line1", b"data: line2", b""]
        assert list(parse_sse_stream(stream)) == ["line1\ndata: line2"]

    def test_non_data_lines_are_dropped(self):
        stream = [b"event: message", b"id: 42", b"", b"data: real", b""]
        assert list(parse_sse_stream(stream)) == ["real"]

    def test_trailing_buffer_without_blank_line_is_flushed(self):
        assert list(parse_sse_stream([b"data: tail"])) == ["tail"]

    def test_empty_stream_yields_nothing(self):
        assert list(parse_sse_stream([])) == []
        assert list(parse_sse_stream([b"", b"", b""])) == []

    def test_whitespace_only_line_ends_event(self):
        stream = [b"data: a", b"   ", b"data: b", b""]
        assert list(parse_sse_stream(stream)) == ["a", "b"]

    def test_trailing_non_data_line_is_dropped(self):
        # stream ends without a blank line and the last buffered line is not data
        assert list(parse_sse_stream([b"event: ping"])) == []


@pytest.fixture(autouse=True)
def _cleanup_bond_logger():
    yield
    lg = logging.getLogger("bond")
    for h in lg.handlers[:]:
        h.close()
        lg.removeHandler(h)


class TestSetupLogger:
    def test_creates_single_handler_and_sets_debug_level(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        setup_logger(debug=True, log_file_name="test.log")
        logger = logging.getLogger("bond")
        assert len(logger.handlers) == 1
        assert logger.level == logging.DEBUG

    def test_reconfigure_clears_old_handlers(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        setup_logger(debug=True, log_file_name="a.log")
        setup_logger(debug=False, log_file_name="b.log")
        logger = logging.getLogger("bond")
        assert len(logger.handlers) == 1
        assert logger.level == logging.INFO

    def test_actually_writes_to_log_file(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        setup_logger(debug=False, log_file_name="write.log")
        logger = logging.getLogger("bond")
        logger.info("hello-log")
        for h in logger.handlers:
            h.flush()
        log_file = tmp_path / ".local" / "share" / "bond" / "logs" / "write.log"
        assert log_file.exists()
        assert "hello-log" in log_file.read_text()


class TestResolvePath:
    def test_absolute_path_returned_as_is(self, tmp_path):
        target = tmp_path / "abs.txt"
        assert resolve_path(Path("/nonexistent-base"), target) == target

    def test_relative_path_joined_to_base(self, tmp_path):
        assert resolve_path(tmp_path, Path("sub/f.txt")) == tmp_path / "sub" / "f.txt"

    def test_tilde_is_expanded(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        assert resolve_path(tmp_path, Path("~/x.txt")) == tmp_path / "x.txt"
