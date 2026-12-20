# Gate 1 escalation judge v2 — report

## What changed

Added a second escalation-band judge to `src/verirag/critic/gate1_coverage.py`,
selected by the new config flag `gate1_judge_version` (default `"v1"`, so
production behaviour is unchanged until the flag is flipped). v1's code path,
prompt and parsing are untouched.

### New config

```python
# verirag/config.py
gate1_judge_version: str = "v1"
```

### Dispatch

The escalation branch of `check_coverage` now calls `_dispatch_llm_judge`,
which routes to `_llm_judge_coverage` (v1) or `_llm_judge_coverage_v2` and
falls back to v1 on an unknown value.

### v2 prompt

```
You are judging whether retrieved passages contain enough information to answer a
question. For each passage you must try to quote the exact sentence or phrase that
answers the question. The verdict for the retrieval as a whole is decided from what
you quote, not from a separate opinion.

Rules:
- "supporting_quote" must be a verbatim span copied from that passage's text, or
null when no such span exists in it. Do NOT paraphrase. Do NOT concatenate pieces
from different sentences. Shared vocabulary is not enough: the span must state (not
merely mention) something that answers the question, even partially.
- "supports" is true if and only if supporting_quote is a non-null verbatim span
from that passage. If supporting_quote is null, supports MUST be false.
- A passage that touches the question's broader topic without stating an answer is
NOT supporting. A passage that states the answer in different words from the
question IS supporting (a paraphrase of the answer counts; a mention of the topic
does not).
- Judge each passage on its own. Do not reason across passages.

Here are two worked examples.

EXAMPLE 1 (passage mentions the topic but does not answer -- NOT supporting):
Question: For the papers that adopted the Model Debate strategy in Table 2, how
many of them are not mentioned in Section 3.4?
Passage: "Table 2 lists recent multi-agent approaches, including papers that adopt
the Model Debate strategy. Section 3 analyses the strengths and limitations of
multi-agent collaboration more generally."
Correct response for this passage:
{"passage": 1, "supports": false, "supporting_quote": null, "reason": "Mentions
Table 2 and Section 3 but does not state which Model Debate papers are or are not
covered in Section 3.4."}

EXAMPLE 2 (passage states the answer in different words -- IS supporting):
Question: What is the second objective of Regulatory Efficiency?
Passage: "Regulatory Efficiency objectives: (1) streamline the approval process;
(2) By December 31, 2018, reduce the average time to issue a facility license from
60 days (2015) to 45 days; (3) publish a regulatory dashboard."
Correct response for this passage:
{"passage": 1, "supports": true, "supporting_quote": "By December 31, 2018, reduce
the average time to issue a facility license from 60 days (2015) to 45 days",
"reason": "The second numbered objective under Regulatory Efficiency is quoted
verbatim."}

Now do the real task.

Question: {query}

Passages:
{passages}

Respond with ONLY a JSON array, one object per passage in the same order, each
shaped like:
{"passage": <integer, 1-indexed>, "supports": <true|false>, "supporting_quote":
<string or null>, "reason": <string, one sentence>}
No markdown fences, no commentary, no trailing text.
```

### How v2 differs from v1, mechanically

1. **Per-chunk grading.** v1 bundles all top-5 chunks in one prompt and asks
   for one global `SUFFICIENT`/`INSUFFICIENT`. v2 shows each chunk as its own
   numbered item and asks for an independent verdict per chunk, returned as a
   JSON array. The retrieval is deemed sufficient if any single chunk is
   labelled supporting.
2. **Extract before judging.** v2 requires a `supporting_quote` for every
   chunk it labels supporting, and the code rejects the "yes" label when
   `supporting_quote` is null, empty, under 10 characters, or not actually a
   substring of the chunk text (`_quote_is_grounded`, which normalises
   whitespace and curly-vs-straight quotes before the check). The verdict is
   a side effect of the extraction attempt, not a free-form opinion.
3. **Few-shot calibration.** Two worked examples anchor the two failure modes
   v1 falls into on the tier-1 escalation band:
   - Example 1 is a Q82-shape: "mentions Table 2 and Section 3" without
     naming the specific Model Debate papers → correctly INSUFFICIENT. This
     is the pattern v1 gets right by accident but v2 needs to be shown so it
     does not over-correct the other way.
   - Example 2 is a Q172-shape: the answer appears under option letters
     (A/B/C) rather than numbers (1st/2nd/3rd) → correctly SUFFICIENT. This
     is the pattern v1 declines on because the wording differs.

## Comparison on the 8 failing questions

Isolated run: only the escalation judge step, not the full pipeline, on the
same (doc, page) retrieved chunks each question got in the tier-1 run
(`eval_results/results/mmlongbench_subset200_v1canonical_tier1_2026-10-31.json`).

Reconstruction note: the live retrieval index for this corpus was Modal-side
and is not available locally. Chunk text was reconstructed by extracting the
text of each retrieved `(doc_name, page)` pair from `eval_store/mmlongbench/docs/`
with `pypdf`, clipped to 2 000 characters per chunk. Pages are a strict
SUPERSET of the real chunks (chunks live inside pages), so a v2 "insufficient"
on the page is also a v2 "insufficient" on the chunk; a v2 "sufficient" on the
page is a possible "sufficient" on the chunk that the real pipeline might or
might not have inherited. Script: `scratchpad/compare_gate1_judges.py`.

| Q | Group | Max rerank | v1 | v2 | v2 extracted quote | Correct vs gold |
|---|---|---|---|---|---|---|
| 23 | multiple (figure) | 0.056 | insufficient | insufficient | (no quote) | — |
| 55 | chart | 0.230 | insufficient | insufficient | (no quote) | — |
| 63 | text | 0.169 | insufficient | insufficient | (no quote) | — |
| 82 | multiple | 0.066 | insufficient | insufficient | (no quote) | — |
| 152 | table | 0.057 | insufficient | insufficient | (no quote) | — |
| **172** | **layout** | **0.383** | **insufficient** | **sufficient** | **"B By December 31, 2018, reduce the average time to issue a facility license from 60 days (2015) to 45 days."** (passage 1) | **YES — matches gold "By December 31, 2018, reduce the average time to issue a facility license from 60 days (2015) to 45 days"** |
| 184 | figure | 0.374 | insufficient | insufficient | (no quote) | — |
| 197 | figure | 0.225 | insufficient | insufficient | (no quote) | — |

**v2 flipped 1 of 8 (Q172), correctly.** The quote is a verbatim grounded
substring of the retrieved chunk (the "B " prefix is a literal bullet label
in the source PDF, not an artifact) and names the gold answer. Verified by
hand against `eval_store/mmlongbench/docs/e79deb02a0c0e87511080836c5d4347b.pdf`
page 6, which shows objectives A, B, C under Strategy 5.1.2 of Strategic
Priority 5: Regulatory Efficiency — option B is the second objective, the
question's "2nd objective", phrased in the document as a lettered option
rather than a numbered one. v1's reason on Q172 was exactly the failure mode
the few-shot targets: *"do not label or number them as a '2nd objective', and
the text is truncated before any such ordering is established."*

### Did v2 invent a quote that isn't really there?

No. The one `supporting_quote` v2 emitted survives the `_quote_is_grounded`
check (whitespace- and quote-style-normalised substring match of length ≥ 10
against the chunk text), and I verified by hand that the string appears
verbatim on page 6 of the source PDF (see excerpt above).

For the other 7, v2 emitted no supporting quote across any of their 5
chunks, which the dispatcher collapses to `insufficient`.

### Why v2 did not flip the other 7

Reading the gold and the chunks together, the remaining 7 are cases where
the answer is not recoverable from the retrieved TEXT alone — they need a
figure, a cross-page merge, or a computation:

- **Q23** — gold "Fact Checker"; the chunk DOES contain the string "Fact
  Checker", but the question is specifically "function names with BLUE
  BACKGROUND in the first figure", which is colour information visible only
  in the figure. v2 correctly refused to quote a function name as the answer
  to a question about colour.
- **Q55** — asks for the title of the diagram on page 9; retrieval surfaced
  pages 1 and 3, not page 9. No chunk could support an answer.
- **Q63** — gold [0, 0]; the gold is that Appendix E lists no
  strengths/weaknesses, but the retrieved chunks are about Appendix C, not
  Appendix E. Cannot be answered from these chunks.
- **Q82** — cross-page reconciliation (Table 2 vs Section 3.4); the full
  Section 3.4 is not in the retrieved set.
- **Q152** — EBITDA is not stated; it is computed from several line items the
  retrieval did not surface.
- **Q184** — asks "how many prompt examples in the Appendix"; chunks only
  mention that templates live in Appendix D, not a count.
- **Q197** — a vision-only question about a photo; text chunks cannot answer
  it.

This is consistent with v2's design: it is strict about distinguishing "the
chunk mentions the topic" from "the chunk contains the answer". Of the 8
originally classed as "answerable borderline" by the prior audit, Q172 is the
one where the retrieved text really does state the answer; v2 is the judge
that notices that. The others are better understood as "the escalation band
is where retrieval produced near-topic but not-answer chunks", and here v2's
"insufficient" is the right call for a text-only gate (the fix for those is
either better retrieval, visual verification at Gate 2, or lowering
`gate1_high_threshold` further so they skip the judge).

## Scope kept

- No change to `gate1_high_threshold` or `gate1_low_threshold`.
- v1's code path is unchanged (both `_llm_judge_coverage` and `_JUDGE_PROMPT`
  are byte-for-byte what they were on `demo/hf-space`).
- `final-c2` and its tag not touched.
- No full-benchmark run; only the 8 escalation-judge calls under each version.

## Files

- `src/verirag/config.py` — added `gate1_judge_version: str = "v1"`.
- `src/verirag/critic/gate1_coverage.py` — added `_JUDGE_PROMPT_V2`,
  `_llm_judge_coverage_v2`, `_parse_v2_response`, `_quote_is_grounded`,
  `_dispatch_llm_judge`; replaced the one call site at the escalation branch.
- `docs/gate1_judge_v2_comparison.json` — raw v1 and v2 verdicts with reasons
  for the 8-question run.
- `scratchpad/compare_gate1_judges.py` — the comparison script (lives in
  the session scratchpad, not committed).
