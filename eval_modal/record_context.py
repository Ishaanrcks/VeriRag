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

This is evaluation tooling only. It wraps the runner's record-builder from outside, so nothing
under src/ changes and nothing about retrieval, gating or scoring is affected.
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
        record["context"] = build_context(captured.get("result"), list(last_hits))
        return record

    nodes_module.hybrid_retrieve = retrieve
    runner_module.process_question = process
    runner_module._record_context_installed = True
