"""Persist what the pipeline actually saw, per question, in the benchmark records.

The saved records keep ``retrieved`` (doc/page/type/score) and citation chunk ids but not any
text, so "what did the NLI check against?" and "was the evidence in the context?" could not be
answered from the records. ``install()`` adds one field, ``context``, to every record:

    context = {
      "sent_to_llm": the exact context string given to the generator, or None when nothing was
                     generated (Gate 1 declined),
      "chunks":      every retrieved chunk in rank order with its FULL raw text: the text Gate 2's
                     NLI is run against (it checks raw chunk text, not the generator's context),
    }

A second field, ``gate2``, keeps every Gate 2 claim's verdict AND its NLI score, which until now
existed only in the runtime pipeline_log and never reached a record:

    gate2 = {
      "overall_grounded": bool,
      "final":    the last attempt's claims: text, claim_type, verdict, nli_score, the chunk ids the
                  claim was checked against, lexical_overlap, numbers_in_evidence,
      "attempts": every attempt's claims from the pipeline_log (text, nli_score, label, bucket),
    }

``nli_score`` is the entailment probability for NLI-scored claims; for structural / presence checks
the pipeline reuses the same field for a token-overlap fraction, so read it with ``claim_type``.

This is evaluation tooling only. It OBSERVES: it reads attributes of the result and the retrieved
hits and appends two keys to the finished record. It changes no prompt, threshold, retrieval, gate
decision or model call, adds none, and never raises into the run (a failure to observe is stored as
``context_error`` on the record). It wraps the runner's record-builder from outside, so nothing under
src/ changes.
"""

from __future__ import annotations


def build_context(result, hits) -> dict:
    """The ``context`` field for one question, from the pipeline result and the retrieved hits."""
    sent = None
    for event in getattr(result, "pipeline_log", None) or []:
        if getattr(event, "stage", None) == "context":
            sent = (getattr(event, "detail", None) or {}).get("full_context")
    chunks = []
    for rank, hit in enumerate(hits or [], start=1):
        meta = getattr(hit, "metadata", None) or {}
        chunks.append(dict(
            rank=rank, chunk_id=getattr(hit, "chunk_id", None),
            doc_name=str(meta.get("source_path") or "").rsplit("/", 1)[-1] or None,
            page=meta.get("page"), type=meta.get("content_type"),
            rerank_score=getattr(hit, "rerank_score", None), text=getattr(hit, "raw_text", "") or "",
        ))
    return dict(sent_to_llm=sent, chunks=chunks)


def _num(value):
    return None if value is None else float(value)


def build_gate2(result) -> dict:
    """The ``gate2`` field for one question: every claim's verdict and NLI score."""
    verdict = getattr(result, "gate2_verdict", None)
    final = [
        dict(text=claim.claim_text, claim_type=claim.claim_type, verdict=claim.verdict,
             nli_score=_num(claim.entailment_prob), evidence_chunk_ids=list(claim.evidence_chunk_ids or []),
             lexical_overlap=_num(getattr(claim, "lexical_overlap", None)),
             numbers_in_evidence=getattr(claim, "numbers_in_evidence", None))
        for claim in (getattr(verdict, "claims", None) or [])
    ]
    attempts = []
    for event in getattr(result, "pipeline_log", None) or []:
        if getattr(event, "stage", None) == "gate2":
            attempts.append([
                dict(text=c.get("text"), nli_score=_num(c.get("nli_score")), label=c.get("label"),
                     bucket=c.get("verdict"))
                for c in ((getattr(event, "detail", None) or {}).get("claims") or [])
            ])
    return dict(overall_grounded=getattr(verdict, "overall_grounded", None), final=final, attempts=attempts)


def install(runner_module=None, nodes_module=None) -> None:
    """Make every record produced by ``run_benchmark`` carry ``context``. Idempotent."""
    if runner_module is None:
        import verirag.eval.mmlongbench_runner as runner_module
    if nodes_module is None:
        import verirag.graph.nodes as nodes_module
    if getattr(runner_module, "_record_context_installed", False):
        return

    last_hits: list = []
    real_retrieve = nodes_module.hybrid_retrieve
    real_process = runner_module.process_question

    def retrieve(*args, **kwargs):
        hits = real_retrieve(*args, **kwargs)
        last_hits[:] = list(hits)
        return hits

    def process(row, *, query_fn, **kwargs):
        last_hits.clear()
        captured = {}

        def capturing_query_fn(question):
            captured["result"] = query_fn(question)
            return captured["result"]

        record = real_process(row, query_fn=capturing_query_fn, **kwargs)
        try:
            record["context"] = build_context(captured.get("result"), list(last_hits))
            record["gate2"] = build_gate2(captured.get("result"))
        except Exception as exc:  # noqa: BLE001 - observing must never cost a benchmark run its result
            record["context_error"] = f"{type(exc).__name__}: {exc}"
        return record

    nodes_module.hybrid_retrieve = retrieve
    runner_module.process_question = process
    runner_module._record_context_installed = True
