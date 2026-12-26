"""eval_modal/record_context.py: benchmark records must carry the text the pipeline actually saw."""

from __future__ import annotations

from pathlib import Path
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


# =============================================================================== Gate 2 claims
import ast
import copy

from verirag.critic.gate2_groundedness import ClaimVerdict, Gate2Verdict
from verirag.pipeline_log import gate2_event


def graded_result():
    """A result with a real Gate 2 verdict and the per-attempt gate2 events the graph logs."""
    claims = [
        ClaimVerdict(claim_text="MAJOR is incremented.", claim_type="factual", verdict="supported_single",
                     evidence_chunk_ids=["a-1"], entailment_prob=0.93),
        ClaimVerdict(claim_text="The table lists 5%.", claim_type="factual", verdict="not_supported",
                     evidence_chunk_ids=["a-1", "a-2"], entailment_prob=0.41, lexical_overlap=0.8,
                     numbers_in_evidence=False),
        ClaimVerdict(claim_text='Section "Methods" exists.', claim_type="structural", verdict="supported_presence",
                     evidence_chunk_ids=["a-2"], entailment_prob=1.0),
    ]
    verdict = Gate2Verdict(overall_grounded=False, claims=claims, unsupported_claims=[claims[1]])
    first_try = gate2_event(claims[:2], {"a-1": "text", "a-2": "text"})
    last_try = gate2_event(claims, {"a-1": "text", "a-2": "text"})
    res = result()
    res.gate2_verdict = verdict
    res.pipeline_log = [*res.pipeline_log, first_try, last_try]
    return res


def test_gate2_field_keeps_every_claims_verdict_and_nli_score():
    gate2 = rc.build_gate2(graded_result())
    assert gate2["overall_grounded"] is False
    final = {c["text"]: c for c in gate2["final"]}
    assert final["MAJOR is incremented."]["nli_score"] == pytest.approx(0.93)
    assert final["The table lists 5%."]["verdict"] == "not_supported"
    assert final["The table lists 5%."]["nli_score"] == pytest.approx(0.41)
    assert final["The table lists 5%."]["evidence_chunk_ids"] == ["a-1", "a-2"]
    assert final["The table lists 5%."]["numbers_in_evidence"] is False
    assert final['Section "Methods" exists.']["claim_type"] == "structural"
    assert [len(a) for a in gate2["attempts"]] == [2, 3]               # one entry per attempt, in order
    assert gate2["attempts"][0][1]["nli_score"] == pytest.approx(0.41)


def test_gate2_field_is_empty_not_missing_when_nothing_was_generated():
    assert rc.build_gate2(result(with_context=False)) == dict(overall_grounded=None, final=[], attempts=[])
    assert rc.build_gate2(None) == dict(overall_grounded=None, final=[], attempts=[])


def test_records_gain_both_fields_through_the_real_process_question(hooked):
    record = run(hooked, pipeline_result=graded_result())
    assert [c["verdict"] for c in record["gate2"]["final"]] == ["supported_single", "not_supported", "supported_presence"]
    assert "context" in record and "context_error" not in record


# =============================================================================== observes, never acts
@pytest.fixture
def original(monkeypatch):
    """The un-hooked process_question, captured before install() replaces it."""
    monkeypatch.setattr(runner, "_record_context_installed", False, raising=False)
    return runner.process_question


def test_the_record_is_identical_with_and_without_the_hook_apart_from_the_two_new_keys(original, monkeypatch):
    calls = []
    nodes = SimpleNamespace(hybrid_retrieve=lambda q, **kw: calls.append(q) or [hit(1, "chunk")])

    def pipeline(text):
        nodes.hybrid_retrieve(text, corpus_only=True)
        return graded_result()

    plain = original(ROW, query_fn=pipeline, extractor=extractor, scope="pooled")
    rc.install(runner_module=runner, nodes_module=nodes)
    hooked_record = runner.process_question(ROW, query_fn=pipeline, extractor=extractor, scope="pooled")
    extra = set(hooked_record) - set(plain)
    assert extra == {"context", "gate2"}
    for key in plain:
        if key != "elapsed_s":                                       # wall-clock time is the one field that differs
            assert hooked_record[key] == plain[key], key


def test_retrieval_is_not_altered_repeated_or_replaced(monkeypatch):
    returned = [hit(1, "a"), hit(2, "b")]
    calls = []
    nodes = SimpleNamespace(hybrid_retrieve=lambda *a, **k: calls.append((a, k)) or returned)
    monkeypatch.setattr(runner, "process_question", runner.process_question)
    monkeypatch.setattr(runner, "_record_context_installed", False, raising=False)
    rc.install(runner_module=runner, nodes_module=nodes)
    before = [(h.chunk_id, h.raw_text, h.rerank_score) for h in returned]
    got = nodes.hybrid_retrieve("q", corpus_only=True, doc_id_filter=None)
    assert got is returned                                           # the very same list, not a copy
    assert calls == [(("q",), dict(corpus_only=True, doc_id_filter=None))]   # one call, arguments untouched
    assert [(h.chunk_id, h.raw_text, h.rerank_score) for h in returned] == before


def test_the_pipeline_result_is_not_mutated(hooked):
    pipeline_result = graded_result()
    snapshot = copy.deepcopy(pipeline_result)
    run(hooked, pipeline_result=pipeline_result)
    assert pipeline_result == snapshot


def test_a_failure_to_observe_never_breaks_the_run_or_the_scored_fields(hooked, original):
    class Exploding:
        stage = "context"

        @property
        def detail(self):
            raise RuntimeError("boom")

    broken = result()
    broken.pipeline_log = [Exploding()]
    record = run(hooked, pipeline_result=broken)
    assert record["context_error"].startswith("RuntimeError")
    assert record["id"] == 7 and record["pred"] == "29%" and record["score"] > 0     # scoring is untouched


def test_the_hook_source_imports_and_assigns_only_what_it_should():
    """Static proof: no config, LLM, retrieval, critic or generation module is imported, and the only
    attributes written are the three patch points on the runner / nodes modules."""
    tree = ast.parse(Path(rc.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported <= {"__future__", "verirag.eval.mmlongbench_runner", "verirag.graph.nodes"}, imported
    written = {f"{ast.unparse(t.value)}.{t.attr}" for node in ast.walk(tree) if isinstance(node, ast.Assign)
               for t in node.targets if isinstance(t, ast.Attribute)}
    assert written == {"nodes_module.hybrid_retrieve", "runner_module.process_question",
                       "runner_module._record_context_installed"}, written
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"settings", "chat_completion", "apply_flags", "get_deepseek_client", "check_entailment_windowed"}
