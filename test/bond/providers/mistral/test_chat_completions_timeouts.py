"""Tests for bond.providers.mistral.chat_completions timeout wiring:

- non-streamed calls use DEFAULT_HTTP_TIMEOUT (connect, read);
- streamed calls use STREAM_HTTP_TIMEOUT — the read part is an *idle* timeout
  bounding the gap between SSE chunks, not a cap on total stream duration
  (long thought trains that keep streaming must never trip it);
- a ReadTimeout raised mid-stream (stalled stream) propagates so the turn
  fails fast instead of hanging.
"""

from unittest.mock import MagicMock, patch

import pytest
import requests

from bond.providers.mistral.chat_completions import MistralChatCompletions
from bond.providers.mistral.config import MistralConfig
from bond.util import DEFAULT_HTTP_TIMEOUT, STREAM_HTTP_TIMEOUT


def make_endpoint() -> MistralChatCompletions:
    return MistralChatCompletions(MistralConfig(api_key="test-key"))


def ok_response() -> MagicMock:
    r = MagicMock(spec=requests.Response)
    r.status_code = 200
    r.headers = {}
    r.json.return_value = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
        "created": 1,
        "id": "x",
        "model": "m",
        "object": "chat.completion",
        "usage": {"completion_tokens": 1, "prompt_tokens": 1, "total_tokens": 2},
    }
    return r


class TestTimeoutKwargs:
    def test_non_stream_uses_default_http_timeout(self):
        ep = make_endpoint()
        with patch("requests.post", return_value=ok_response()) as post:
            ep.chat_completion("m", [], [])
        assert post.call_args.kwargs["timeout"] == DEFAULT_HTTP_TIMEOUT
        assert post.call_args.kwargs["stream"] is False

    def test_stream_uses_stream_idle_timeout(self):
        ep = make_endpoint()
        response = ok_response()
        chunk = (
            b'data: {"choices": [{"delta": {"role": "assistant", "content": "hi"},'
            b' "finish_reason": null, "index": 0}], "created": 1, "id": "x",'
            b' "model": "m", "object": "chat.completion.chunk",'
            b' "usage": {"completion_tokens": 1, "prompt_tokens": 1,'
            b' "total_tokens": 2}}'
        )
        finish = (
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],'
            b' "created": 1, "id": "x", "model": "m",'
            b' "object": "chat.completion.chunk"}'
        )
        response.iter_lines.return_value = iter(
            [chunk, b"", finish, b"", b"data: [DONE]", b""]
        )
        with patch("requests.post", return_value=response) as post:
            ep.stream_chat_completion("m", [], [], lambda chunk: None)
        assert post.call_args.kwargs["timeout"] == STREAM_HTTP_TIMEOUT
        assert post.call_args.kwargs["stream"] is True

    def test_stream_read_timeout_is_tighter_than_default(self):
        """The stream read timeout is an inactivity (no-new-data) timeout and
        must be well below the non-stream one so a stalled stream fails fast
        while a flowing stream can run arbitrarily long."""
        assert STREAM_HTTP_TIMEOUT[0] == DEFAULT_HTTP_TIMEOUT[0]
        assert 0 < STREAM_HTTP_TIMEOUT[1] < DEFAULT_HTTP_TIMEOUT[1]


class TestStalledStream:
    def test_read_timeout_mid_stream_propagates(self):
        """If the stream stalls (no bytes for STREAM_HTTP_TIMEOUT[1]), the
        ReadTimeout from iter_lines must surface — the turn fails fast with a
        Failure instead of hanging forever."""
        ep = make_endpoint()
        response = ok_response()

        def stalled_lines():
            yield b'data: {"choices": [], "created": 1, "id": "x", "model": "m", "object": "chat.completion.chunk"}'
            raise requests.ReadTimeout("no new data for 120s")

        response.iter_lines.side_effect = stalled_lines
        with patch("requests.post", return_value=response):
            with pytest.raises(requests.ReadTimeout):
                ep.stream_chat_completion("m", [], [], lambda chunk: None)
