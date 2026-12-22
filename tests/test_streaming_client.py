"""Streaming responses must match the non-streaming shape and never pass off a cut stream as complete."""

from __future__ import annotations

import pytest
import requests

from src.packing import _read_stream


class Resp:
    def __init__(self, lines):
        self.lines = lines

    def iter_lines(self):
        return iter(self.lines)


def test_stream_is_joined() -> None:
    data = _read_stream(Resp([
        b'data: {"model":"m","choices":[{"delta":{"reasoning_content":"r"}}]}', b"",
        b'data: {"choices":[{"delta":{"content":"he"}}]}',
        b'data: {"choices":[{"delta":{"content":"y"},"finish_reason":"stop"}],"usage":{"total_tokens":3}}',
        b"data: [DONE]",
    ]))
    assert data["choices"][0]["message"] == {"content": "hey", "reasoning_content": "r"}
    assert data["choices"][0]["finish_reason"] == "stop" and data["usage"] == {"total_tokens": 3}


def test_cut_stream_raises() -> None:
    with pytest.raises(requests.ConnectionError):
        _read_stream(Resp([b'data: {"choices":[{"delta":{"content":"half"}}]}']))
