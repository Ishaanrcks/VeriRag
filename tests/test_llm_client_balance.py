"""chat_completion's circuit breaker for DeepSeek's insufficient-balance error.

A 402 with code "insufficient_balance_error" is a permanent state (until the
account is topped up), unlike a rate limit or a transient 5xx -- callers that
loop over many calls (demo corpus ingestion) need a way to notice this and
stop early instead of repeating a call that cannot succeed.

Exceptions here are built through the real openai client's own error
construction path, not a hand-rolled guess at the shape: the client unwraps
the response body's outer "error" key before building the exception (see
OpenAI._make_status_error), so ``exc.body`` is already the inner dict and
``exc.code`` is the reliable field -- not ``exc.body["error"]["code"]``. An
earlier version of this module assumed the wrapped shape, which meant the
circuit breaker never actually tripped in production despite the unit test
(built on the same wrong assumption) passing.
"""

from __future__ import annotations

import json

import httpx2
import openai

import verirag.llm.client as llm_client


def _deepseek_error(status_code: int, body: dict) -> openai.APIStatusError:
    request = httpx2.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    response = httpx2.Response(
        status_code, request=request, content=json.dumps({"error": body}).encode()
    )
    client = openai.OpenAI(api_key="test-key-not-real", base_url="https://api.deepseek.com")
    return client._make_status_error_from_response(response)


_INSUFFICIENT_BALANCE_BODY = {
    "message": "Insufficient Balance",
    "type": "insufficient_balance_error",
    "param": None,
    "code": "insufficient_balance_error",
}


def test_insufficient_balance_sets_the_flag_and_still_returns_none(monkeypatch):
    llm_client.reset_insufficient_balance_flag()
    exc = _deepseek_error(402, _INSUFFICIENT_BALANCE_BODY)

    def boom(*a, **kw):
        raise exc

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    result = llm_client.chat_completion([{"role": "user", "content": "hi"}])

    assert result is None
    assert llm_client.insufficient_balance_detected() is True


def test_an_unrelated_error_does_not_set_the_flag(monkeypatch):
    llm_client.reset_insufficient_balance_flag()
    exc = _deepseek_error(500, {"message": "oops", "type": "server_error", "param": None, "code": None})

    def boom(*a, **kw):
        raise exc

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    result = llm_client.chat_completion([{"role": "user", "content": "hi"}])

    assert result is None
    assert llm_client.insufficient_balance_detected() is False


def test_a_402_with_a_different_error_code_does_not_set_the_flag(monkeypatch):
    # Guards against treating every 402 as the specific "no funds" condition.
    llm_client.reset_insufficient_balance_flag()
    exc = _deepseek_error(
        402, {"message": "bad card", "type": "invalid_request_error", "param": None, "code": "payment_method_invalid"}
    )

    def boom(*a, **kw):
        raise exc

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    llm_client.chat_completion([{"role": "user", "content": "hi"}])

    assert llm_client.insufficient_balance_detected() is False


def test_reset_clears_the_flag(monkeypatch):
    exc = _deepseek_error(402, _INSUFFICIENT_BALANCE_BODY)

    def boom(*a, **kw):
        raise exc

    monkeypatch.setattr(llm_client, "_create_completion", boom)
    llm_client.chat_completion([{"role": "user", "content": "hi"}])
    assert llm_client.insufficient_balance_detected() is True

    llm_client.reset_insufficient_balance_flag()
    assert llm_client.insufficient_balance_detected() is False
