"""chat_completion's circuit breaker for DeepSeek's insufficient-balance error.

A 402 with code "insufficient_balance_error" is a permanent state (until the
account is topped up), unlike a rate limit or a transient 5xx -- callers that
loop over many calls (demo corpus ingestion) need a way to notice this and
stop early instead of repeating a call that cannot succeed.
"""

from __future__ import annotations

import verirag.llm.client as llm_client


class _FakeStatusError(Exception):
    def __init__(self, status_code, body):
        super().__init__(f"status {status_code}")
        self.status_code = status_code
        self.body = body


def test_insufficient_balance_sets_the_flag_and_still_returns_none(monkeypatch):
    llm_client.reset_insufficient_balance_flag()

    def boom(*a, **kw):
        raise _FakeStatusError(402, {"error": {"code": "insufficient_balance_error"}})

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    result = llm_client.chat_completion([{"role": "user", "content": "hi"}])

    assert result is None
    assert llm_client.insufficient_balance_detected() is True


def test_an_unrelated_error_does_not_set_the_flag(monkeypatch):
    llm_client.reset_insufficient_balance_flag()

    def boom(*a, **kw):
        raise _FakeStatusError(500, {"error": {"code": "server_error"}})

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    result = llm_client.chat_completion([{"role": "user", "content": "hi"}])

    assert result is None
    assert llm_client.insufficient_balance_detected() is False


def test_a_402_with_a_different_error_code_does_not_set_the_flag(monkeypatch):
    # Guards against treating every 402 as the specific "no funds" condition.
    llm_client.reset_insufficient_balance_flag()

    def boom(*a, **kw):
        raise _FakeStatusError(402, {"error": {"code": "payment_method_invalid"}})

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    llm_client.chat_completion([{"role": "user", "content": "hi"}])

    assert llm_client.insufficient_balance_detected() is False


def test_reset_clears_the_flag(monkeypatch):
    def boom(*a, **kw):
        raise _FakeStatusError(402, {"error": {"code": "insufficient_balance_error"}})

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    llm_client.chat_completion([{"role": "user", "content": "hi"}])
    assert llm_client.insufficient_balance_detected() is True

    llm_client.reset_insufficient_balance_flag()
    assert llm_client.insufficient_balance_detected() is False
