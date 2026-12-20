"""eval_modal/record_context.py: benchmark records must carry the text the pipeline actually saw."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import verirag.eval.mmlongbench_runner as runner
from eval_modal import record_context as rc
from verirag.pipeline_log import LogEvent

ROW = dict(id=7, doc_id="a.pdf", doc_type="Research report", group="table", evidence_sources=["table"],
           evidence_pages=[3], cross_page=False, answer_format="Float", v2_status="unchanged",
           expected_verdict="answer", question="What share chose both?", ground_truth="29%")


def hit(n: int, text: str):
    return SimpleNamespace(chunk_id=f"a-{n}", raw_text=text, rerank_score=0.9 - n / 10,
                           metadata=dict(source_path="/store/docs/a.pdf", page=n, content_type="text"))


def extractor(question, text):
    return "Extracted answer: 29%\nAnswer format: Float"


def result(with_context: bool = True):
    log = [LogEvent(stage="retrieval", summary="r", detail={"chunks": []})]
    if with_context:
        log.append(LogEvent(stage="context", summary="c", detail={"full_context": "PASSAGE ONE ... PASSAGE TWO"}))
    return SimpleNamespace(abstained=False, answer="29% [1]", outcome="verified", abstention_reason=None,
                           regeneration_count=0, citations=[], gate1_verdict=None, gate2_verdict=None,
                           pipeline_log=log, verified_facts=[])


@pytest.fixture
def hooked(monkeypatch):
    """A fake graph.nodes module plus the real runner, both restored after the test."""
    nodes = SimpleNamespace(hybrid_retrieve=lambda query, **kw: [hit(1, "first chunk text"), hit(2, "second chunk text")])
    monkeypatch.setattr(runner, "process_question", runner.process_question)
    monkeypatch.setattr(runner, "_record_context_installed", False, raising=False)
    rc.install(runner_module=runner, nodes_module=nodes)
    return nodes


def run(nodes, pipeline_result=None, retrieve=True):
    def query_fn(text):
        if retrieve:
            nodes.hybrid_retrieve(text, corpus_only=True)
        return pipeline_result or result()
    return runner.process_question(ROW, query_fn=query_fn, extractor=extractor, scope="pooled")


def test_build_context_reads_the_generator_context_and_the_full_chunk_text():
    long_text = "x" * 5000
    ctx = rc.build_context(result(), [hit(1, long_text), hit(2, "short")])
    assert ctx["sent_to_llm"] == "PASSAGE ONE ... PASSAGE TWO"
    assert [c["rank"] for c in ctx["chunks"]] == [1, 2]
    assert ctx["chunks"][0]["text"] == long_text                      # full text, not a snippet
    assert (ctx["chunks"][0]["doc_name"], ctx["chunks"][0]["page"], ctx["chunks"][0]["chunk_id"]) == ("a.pdf", 1, "a-1")


def test_nothing_generated_means_no_llm_context_but_the_chunks_are_still_kept():
    ctx = rc.build_context(result(with_context=False), [hit(1, "evidence")])
    assert ctx["sent_to_llm"] is None and ctx["chunks"][0]["text"] == "evidence"
    assert rc.build_context(None, None) == dict(sent_to_llm=None, chunks=[])


def test_every_record_gains_a_context_field_and_keeps_everything_else(hooked):
    record = run(hooked)
    assert record["context"]["sent_to_llm"] == "PASSAGE ONE ... PASSAGE TWO"
    assert [c["text"] for c in record["context"]["chunks"]] == ["first chunk text", "second chunk text"]
    for key in ("id", "outcome", "score", "pred", "retrieved", "gate1", "gate2_labels", "answer"):
        assert key in record                                        # the existing record is untouched


def test_context_is_per_question_not_carried_over(hooked):
    run(hooked)
    record = run(hooked, retrieve=False)                              # e.g. a path that never retrieves
    assert record["context"]["chunks"] == []


def test_installing_twice_does_not_wrap_twice(monkeypatch):
    calls = []
    nodes = SimpleNamespace(hybrid_retrieve=lambda q, **kw: calls.append(q) or [hit(1, "t")])
    monkeypatch.setattr(runner, "process_question", runner.process_question)
    monkeypatch.setattr(runner, "_record_context_installed", False, raising=False)
    rc.install(runner_module=runner, nodes_module=nodes)
    rc.install(runner_module=runner, nodes_module=nodes)
    record = run(nodes)
    assert calls == ["What share chose both?"] and len(record["context"]["chunks"]) == 1
