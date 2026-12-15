# fetch_external audit

Analysis only. No code changed; `final-c2` and its tag untouched. Read on branch
`feature/research-workflow`; every claim below is from the named file, or from the
tier-1/tier-2 result records (the tier-2 JSONs were pulled from the Modal volume).

## Summary

- `fetch_external` is a **Tavily web search**. It sends the (filename-stripped) question text to a
  third party and gets back up to 3 result snippets.
- It runs only when Gate 1 says "insufficient" **and** `corpus_only` is false. **The demo defaults to
  `corpus_only=False`, so web search is ON by default in the demo.** There is no separate config flag.
- Fetched pages are **persisted** to Chroma and the BM25 index (shared session id), but retrieval
  always excludes them, so they only ever reach the one query that fetched them.
- **The benchmark never used it.** Every benchmark run hard-codes `corpus_only=True`, so the 14/14
  unanswerable result is a corpus-only number.
- External chunks go through both gates, with a stricter Gate 2 rule (external-only support needs 2
  distinct URLs).
- The abstention "Why" list and the new "Not verified" list draw from the **same data**; suggested
  dedup in section 6.

## 1. Where it lives, what it uses, what it sends and gets

- Node: `fetch_external_node`, `src/verirag/graph/nodes.py:457`. Service wrapper:
  `src/verirag/external/fetcher.py` (116 lines) using the `tavily` client.

```python
# nodes.py:457-467
search_query = state.get("search_query") or state["query"]     # filename-stripped question
documents = fetch_external(search_query)
```
```python
# fetcher.py: the entire outbound call
response = _client(api_key).search(
    query=query,
    search_depth=settings.tavily_search_depth,      # "basic"
    max_results=settings.external_max_results,      # 3
)
```

- **Sends:** the question text (not the documents), plus the Tavily API key. In the demo this means a
  visitor's question about their own private upload leaves the machine for Tavily whenever Gate 1
  fails and corpus-only is unchecked.
- **Gets back:** `response["results"]`, a list of `{url, title, content, score}`. The code keeps only
  `url` and `content`; `title` and `score` are discarded. `content` is Tavily's short result snippet
  (`basic` depth), not the full page. Tags are stripped by `_strip_html`.
- Each result becomes a `Document` with `doc_id = "external-" + sha256(url)[:12]`,
  `format="external_web"`, `source_type="external"`, `page=None`.
- Failure handling: no key (or a placeholder), a Tavily exception, or empty results all return `[]`.
  **Quirk:** `external_fetch_attempted=True` is set regardless, so with no key configured Gate 1 still
  abstains with "An external search was attempted and added no new material", which is not true.
- Config (`config.py:71-76`): `external_max_results=3`, `tavily_search_depth="basic"`,
  `external_source_score_penalty=0.9`, `tavily_api_key` (env `TAVILY_API_KEY`). A key is present in
  your local `.env`.

## 2. What gates it, and the default

There is **no `fetch_external` enable flag**. The only switch is the per-call `corpus_only` argument,
checked in the router (`graph/build.py:120`):

```python
def _route_after_gate1(state):
    if verdict is not None and verdict.verdict == "sufficient":
        return "generate"
    if (state.get("corpus_only")
        or state.get("external_fetch_attempted")
        or state.get("llm_call_count", 0) >= settings.max_llm_calls_per_query):   # 10
        return "abstain_insufficient_coverage"
    return "fetch_external"
```

So a fetch happens only when Gate 1 is insufficient, `corpus_only` is false, no fetch was already
attempted for this query (at most one per query), and the LLM-call budget (10) is not spent.

Defaults by entry point:

| Entry point | `corpus_only` default | Web search |
|---|---|---|
| Gradio demo (`space/app.py:600`, "Corpus-only mode") | `False` | **ON** |
| Streamlit UI (`src/verirag/ui/app.py:942`) | `False` | ON |
| `run_query(...)` function default | `False` | ON |
| MMLongBench runner (`mmlongbench_runner.py:546`) | `True` (hard-coded) | **OFF** |
| `modal_backend.py:345` (payload default) | `True` | OFF |

## 3. Ephemeral or permanent?

Both, in different senses.

- **Persisted:** `fetch_external_node` calls `ingest_documents(documents)` with no `session_id`, which
  defaults to `SHARED_SESSION_ID`. That writes chunks to Chroma (`vector_store.add_chunks`) and to the
  BM25 JSONL (`sparse.add_chunks`) via `_ingest_group` (`ingest.py`), tagged shared. They are not
  removed by `cleanup_stale_sessions` (which skips the shared id). `scripts/purge_external_cache.py`
  exists precisely because these accumulated and had to be deleted by hand.
- **Never retrieved later:** `hybrid_retrieve` always drops `source_type == "external"` chunks from
  the ranking (`hybrid.py:43`, `_exclude_external`). The stored copy serves only as a URL-keyed dedup
  cache (`exists_doc_id`): the same URL is not re-ingested, but its chunks are pulled back by
  `get_chunks_by_doc_id` and scored in memory (`score_external_hits`, with the 0.9 penalty) for the
  current query only.
- Net: the corpus is not "polluted" for ranking, but the store grows, the pages appear in the corpus
  list marked "(external)", and in the demo they sit under the shared id (visible to every visitor
  until the process restarts, and reused by later visitors whose queries return the same URL).

## 4. Was it on during final-c2 / tier-2? No.

Stated plainly: **web search was not available during the benchmark, so the 14/14 unanswerable
result is a corpus-only result.**

Evidence:

1. Code: both benchmark query functions hard-code it. `mmlongbench_runner.py:546`
   `run_query(q, AnswerFormat.CONCISE, corpus_only=True)` (the gated path), and the ungated ablation
   path calls `hybrid_retrieve(..., corpus_only=True)` (line 532). `eval_modal/run_matrix.py`
   (C1/C2/M0/...), `ablate.py` and `run_benchmark.py` all go through `run_benchmark`, and none of them
   has a `corpus_only` option or any flag that turns it off. `eval/flags.py` has no such flag.
2. Records: of the Gate 1 abstentions in the tier-2 runs on the volume, **25 of 25** (tier2) and
   **26 of 26** (tier2-v2) end with "External sources were not consulted (corpus-only mode)"; **0**
   say "an external search was attempted"; **0** questions retrieved an external chunk. Same in tier-1
   (12 of 12).
3. The Tavily key's presence in the Modal secret would not have mattered: the router returns before
   `fetch_external` when `corpus_only` is true.

Caveat on the evidence: the C1 per-question records (the exact 14/14 run) are lost (see
`docs/benchmark_audit.md`), so point 2 comes from the earlier tier-2 runs. C1 used the same
`run_benchmark` path as those runs, so point 1 covers it.

Consequence: the demo default (web search on) has **never been measured** against the unanswerable
set. A question the corpus cannot answer may now be answered from web snippets if they pass Gate 2's
external rule (section 5). That could raise answerable recall and could break the "refuse the
unanswerable" property; nobody knows which.

## 5. Interaction with the two gates

Externally fetched chunks go through both gates, with these differences.

**Gate 1.** The flow is `gate1 -> fetch_external -> retrieve -> gate1` (`build.py:201`). In
`retrieve_node` (`nodes.py:388`) the fresh external hits are merged into the local hits, sorted by
rerank score (already multiplied by 0.9) and cut to `retrieval_final_top_k`. The second Gate 1 pass
applies the same thresholds and the same judge to that combined set, so the max score may now come
from an external chunk. If it is still insufficient, the router sees `external_fetch_attempted` and
abstains (reason text then mentions the external search).

**Gate 2** (`gate2_groundedness.py`, "EXTERNAL CORROBORATION POLICY"). External chunks are scored with
the same NLI model, with one asymmetry, keyed on `source_type == "external"`:

- Any supporting **local** chunk grounds the claim on its own (`supported_single`).
- Support from external chunks **only** needs at least 2 distinct source URLs (two chunks of one page
  count as one) to be `supported_combination`; otherwise the verdict is `external_unsupported`, which
  is a blocking verdict (same effect as `not_supported`: regeneration, then abstention).
- Fresh external chunks are snippets of at most a few sentences, so NLI sees less context than for a
  full local chunk.

## 6. Are the abstention "Why" list and the "Not verified" list the same data? Yes.

- "Why" is `result.abstention_reason`, built in `abstain_ungrounded_node` (`nodes.py:708`) from
  `verdict.unsupported_claims`: the claim texts of the last Gate 2 verdict, prefixed with
  "Could not produce a fully grounded answer ... These claims could not be verified:" and one
  `- claim` line each.
- "Not verified" is `MissingFacts.unverified_claims`, built from the same verdict's `claims` whose
  bucket is `ungrounded` (`not_supported`, `external_unsupported`, `caption_only_uncertified`,
  `false_hedge`). That is exactly the set `unsupported_claims` is made of.
- Confirmed in the live run: the Alice question showed the same two claims in both places. The two
  lists differ only by the app's own de-duplication (`_dedupe` is case-insensitive).
- They only coincide for `abstained_ungrounded`. For a partial answer there is no "Why", so
  "Not verified" appears alone; for `abstained_insufficient`, "Why" is the Gate 1 judge's prose and
  "Not verified" is empty.

**Suggested dedup (not implemented).** Keep the structured list, since Part 3 reads it, and strip the
repeated bullets from the prose. In `ask()` in `space/app.py`, after `missing` is computed and when
`result.outcome == "abstained_ungrounded"`, cut the `why` text at its first `"\n- "` so only the
intro sentence remains, and change that sentence's tail from "These claims could not be verified
against the sources:" to a pointer such as "See *Not verified* below." Doing it in `_render_result`
would need `missing` passed in, so the simplest place is to build the `Why` block after
`extract_missing_facts`. An alternative that touches nothing else: for `abstained_ungrounded`, skip
the "Not verified" section and keep "Why". The first is better because "Why" then explains and
"Not verified" enumerates, and the two never repeat. Both leave `src/` and the pipeline unchanged.

## Things worth deciding before building on this

1. The demo's default sends question text to Tavily. The demo notice warns against confidential
   *uploads*, but not against confidential *questions*.
2. Web search in the demo is unmeasured against the unanswerable set (section 4).
3. External pages persist under the shared id and are visible across visitors in the demo.
4. The "search was attempted" abstention text is shown even when no Tavily key is configured.
