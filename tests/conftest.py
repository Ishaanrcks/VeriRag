"""Shared pytest setup.

A dummy key is set BEFORE verirag.config is imported: Settings requires one, and an
environment variable outranks .env, so the suite never reads or spends a real key.

The ``H`` / ``space_app`` / ``demo`` fixtures give the demo's helper module and Gradio
app (space/demo_helpers.py, space/app.py) to the tests that cover them. They are
fixtures, not top-level imports, because importing demo_helpers points the global
store at a temp dir and that must not happen while pytest is merely collecting.
"""

from __future__ import annotations

import os

os.environ["DEEPSEEK_API_KEY"] = "test-key-not-real"

import pytest  # noqa: E402

_STORE_KEYS = ("chroma_persist_dir", "bm25_corpus_path", "metrics_db_path")


@pytest.fixture(scope="session")
def H():
    """space/demo_helpers.py, with its import-time store redirect undone."""
    from verirag.config import settings

    saved = {key: getattr(settings, key) for key in _STORE_KEYS}
    import demo_helpers

    for key, value in saved.items():
        setattr(settings, key, value)
    return demo_helpers


@pytest.fixture(scope="session")
def space_app(H):
    import app

    return app


@pytest.fixture(scope="session")
def demo(space_app):
    return space_app.build_demo()


@pytest.fixture
def fresh_state(H, space_app, monkeypatch, tmp_path):
    """Per-test isolation: its own store paths, no collected facts, a full daily budget."""
    from verirag.config import settings

    for key, name in (("chroma_persist_dir", "chroma"), ("bm25_corpus_path", "bm25.jsonl"),
                      ("metrics_db_path", "metrics.db")):
        monkeypatch.setattr(settings, key, str(tmp_path / name))
    H._FACT_STORE.clear()
    for sid in list(H._REPORT_DIRS):
        H._drop_report_file(sid)
    monkeypatch.setitem(space_app._budget, "count", 0)
    yield
    H._FACT_STORE.clear()
    for sid in list(H._REPORT_DIRS):
        H._drop_report_file(sid)
