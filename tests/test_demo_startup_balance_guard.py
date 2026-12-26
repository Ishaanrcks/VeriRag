"""startup() stops preloading the demo corpus once DeepSeek has no balance left.

Without this guard, a demo corpus with N files burns through every chunk of
every remaining file making doomed API calls (each one fails, degrades to
unprefixed text) before the Space ever starts serving traffic. Once the
account is known to be out of funds, further files are skipped and a
visitor-facing warning is returned instead.
"""

from __future__ import annotations

import pytest

import verirag.llm.client as llm_client

pytestmark = pytest.mark.usefixtures("fresh_state")


def test_stops_after_the_file_that_reveals_the_exhausted_balance(H, monkeypatch, tmp_path):
    demo_dir = tmp_path / "demo_corpus"
    demo_dir.mkdir()
    for name in ("a.txt", "b.txt", "c.txt"):
        (demo_dir / name).write_text("hello world")
    monkeypatch.setattr(H, "_DEMO_CORPUS", demo_dir)

    ingested: list[str] = []
    monkeypatch.setattr("verirag.ingest.ingest_file", lambda path, session_id: ingested.append(path.name))

    # Ingesting "a.txt" is what reveals the account has no balance; "b.txt" and
    # "c.txt" should then be skipped without ever calling ingest_file.
    detected_calls = {"n": 0}

    def fake_detected():
        detected_calls["n"] += 1
        return detected_calls["n"] > 1

    monkeypatch.setattr(llm_client, "insufficient_balance_detected", fake_detected)
    monkeypatch.setattr(llm_client, "reset_insufficient_balance_flag", lambda: None)

    names, warning = H.startup()

    assert names == ["a.txt"]
    assert ingested == ["a.txt"]
    assert warning is not None
    assert "b.txt" in warning and "c.txt" in warning
    assert "a.txt" not in warning.split("Not ingested:")[1]


def test_no_warning_and_every_file_ingested_when_balance_is_fine(H, monkeypatch, tmp_path):
    demo_dir = tmp_path / "demo_corpus"
    demo_dir.mkdir()
    for name in ("a.txt", "b.txt"):
        (demo_dir / name).write_text("hello world")
    monkeypatch.setattr(H, "_DEMO_CORPUS", demo_dir)

    ingested: list[str] = []
    monkeypatch.setattr("verirag.ingest.ingest_file", lambda path, session_id: ingested.append(path.name))
    monkeypatch.setattr(llm_client, "insufficient_balance_detected", lambda: False)
    monkeypatch.setattr(llm_client, "reset_insufficient_balance_flag", lambda: None)

    names, warning = H.startup()

    assert names == ["a.txt", "b.txt"]
    assert warning is None
