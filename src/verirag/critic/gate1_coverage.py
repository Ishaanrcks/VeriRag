"""Gate 1: coverage check, run BEFORE generation.

Gate 1 asks a single question: do the retrieved passages contain enough
information to answer the query at all? Phase 4 established that the
cross-encoder's ``rerank_score`` -- not the rank-based ``fused_score`` -- is
the usable *absolute* relevance signal, so that is what this gate reads.

Three decision paths, cheapest first:
  * ``threshold_high``  -- clearly relevant evidence; no LLM call.
  * ``threshold_low``   -- clearly nothing relevant; no LLM call.
  * ``llm_escalation``  -- borderline band only; one LLM judge call.

This gate only *emits* a verdict. Acting on it (fetching external sources,
abstaining) is Phase 8's branching logic, deliberately not done here.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Literal

from langsmith import traceable

from verirag.config import settings
from verirag.llm.client import chat_completion
from verirag.retrieval.types import SearchHit

logger = logging.getLogger(__name__)

Verdict = Literal["sufficient", "insufficient"]
DecisionPath = Literal["threshold_high", "threshold_low", "llm_escalation"]


@dataclass
class Gate1Verdict:
    """Outcome of the coverage check, plus why it was reached."""

    verdict: Verdict
    decision_path: DecisionPath
    max_rerank_score: float
    # max - min rerank_score across the hits. Recorded for Phase 12
    # calibration only; it does NOT influence the decision in this MVP.
    score_spread: float
    # Set only when decision_path == "llm_escalation".
    llm_reason: str | None = None


_JUDGE_PROMPT = """\
You are judging whether retrieved passages contain enough information to \
answer a question.

Question: {query}

Retrieved passages:
{passages}

Decide whether these passages, taken together, contain enough information to \
answer the question. Apply these tests:

1. ON-TOPIC: the passages must be about the question's actual subject, not \
merely about something in the same general category. Two things can both be \
called a "taxonomy" (or a "model", a "dataset", a "framework") and still be \
completely different things -- a passage about Bloom's educational taxonomy \
does NOT help answer a question about a taxonomy of graph neural networks. \
Shared vocabulary is not shared subject matter.
2. PRESUPPOSITION: if the question assumes something the passages do not \
establish, that is INSUFFICIENT -- say which assumption fails.
3. PARTIAL ANSWERS COUNT: answer SUFFICIENT if the passages support ANY \
correct answer, even an incomplete one. If the passages state the thing being \
asked about -- a definition, a count, a name, a method -- that is SUFFICIENT \
even if they do not elaborate on it further.

Answer INSUFFICIENT only when the passages are about a DIFFERENT subject than \
the question, or contain nothing from which any correct partial answer could \
be constructed. Do NOT answer INSUFFICIENT merely because the passages omit \
some detail a fuller answer might include, or because you personally know \
more about the topic than they state -- an incomplete but correct answer is \
still an answer, and this gate only decides whether answering is possible at \
all.

Respond in EXACTLY this format and nothing else:
Line 1: the single word SUFFICIENT or INSUFFICIENT
Line 2: a one-sentence reason

Do not add any other text, markdown, headings, or formatting."""


def _score_of(hit: SearchHit) -> float:
    """rerank_score, treating an unreranked hit as zero relevance."""
    return hit.rerank_score if hit.rerank_score is not None else 0.0


def _llm_judge_coverage(query: str, hits: list[SearchHit]) -> tuple[Verdict, str]:
    """Ask the chat model to judge coverage; parse strictly, fail to abstain.

    Any ambiguity -- an unreachable model, or a response whose first line is
    not exactly SUFFICIENT/INSUFFICIENT -- resolves to "insufficient". Failing
    toward abstention is the safe direction; a false "sufficient" would let an
    ungrounded answer through.
    """
    passages = "\n\n".join(
        f"[{i}] (rerank_score={_score_of(hit):.4f})\n{hit.raw_text}"
        for i, hit in enumerate(hits, start=1)
    )

    response = chat_completion(
        messages=[
            {
                "role": "user",
                "content": _JUDGE_PROMPT.format(query=query, passages=passages),
            }
        ],
        temperature=0.0,
        max_tokens=150,
    )

    if response is None:
        logger.warning(
            "Gate 1 escalation: no response from judge model; "
            "defaulting to insufficient."
        )
        return (
            "insufficient",
            "Judge model call failed; defaulted to insufficient (fail-safe).",
        )

    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    # Normalize away punctuation/markdown so "**SUFFICIENT**" still parses.
    # Exact equality matters here: "INSUFFICIENT" *contains* "SUFFICIENT", so a
    # substring test would silently invert the verdict.
    first = re.sub(r"[^A-Za-z]", "", lines[0]).upper() if lines else ""
    reason = lines[1] if len(lines) > 1 else "(no reason provided)"

    if first == "SUFFICIENT":
        return "sufficient", reason
    if first == "INSUFFICIENT":
        return "insufficient", reason

    logger.warning(
        "Gate 1 escalation: unparseable judge verdict %r; "
        "defaulting to insufficient.",
        response[:200],
    )
    snippet = lines[0][:120] if lines else "(empty response)"
    return (
        "insufficient",
        f"Unparseable judge response, defaulted to insufficient "
        f"(fail-safe). First line was: {snippet!r}",
    )


# --- v2 judge --------------------------------------------------------------
#
# v1 (above) grades the whole retrieved set in one shot and asks for a global
# verdict. Measured on tier-1: wrong on 8/8 answerable borderline questions,
# because any one marginal chunk in the bundle lets the model talk itself into
# "the passages do not establish X". v2 flips the call inside out:
#
#   (1) GRADE CHUNKS SEPARATELY. Each top chunk is shown as its own item and
#       labelled independently. One supporting chunk is enough.
#   (2) EXTRACT BEFORE JUDGING. For each chunk, the model must first try to
#       QUOTE the sentence or phrase that would answer the question. The
#       verdict is a side effect of the extraction attempt, not a free-form
#       opinion -- a model reluctant to assert "sufficient" still has to
#       either produce a quote or explain its absence.
#   (3) FEW-SHOT CALIBRATION. Two worked examples anchor the hard cases:
#       (a) a chunk that mentions the question's topic only in passing
#           (correctly insufficient), and
#       (b) a chunk that contains the answer phrased differently from the
#           question (correctly sufficient, even on paraphrase).
#
# The few-shot examples are based on real failures from the tier-1 escalation
# band. Example (a) mirrors Q82-shaped queries (a related concept listed but
# not the specific target asked for). Example (b) mirrors Q172-shaped queries
# (the answer appears but uses different wording from the question, which v1
# treated as "presupposition fails").
#
# JSON is used for the per-chunk response rather than natural-language lines.
# The parser is strict on shape and lenient on surrounding noise: fenced
# blocks and leading prose are tolerated. An unparseable response fails to
# "insufficient" the same way v1 does.

_JUDGE_PROMPT_V2 = """\
You are judging whether retrieved passages contain enough information to \
answer a question. For each passage you must try to quote the exact sentence \
or phrase that answers the question. The verdict for the retrieval as a whole \
is decided from what you quote, not from a separate opinion.

Rules:
- "supporting_quote" must be a verbatim span copied from that passage's text, \
or null when no such span exists in it. Do NOT paraphrase. Do NOT concatenate \
pieces from different sentences. Shared vocabulary is not enough: the span \
must state (not merely mention) something that answers the question, even \
partially.
- "supports" is true if and only if supporting_quote is a non-null verbatim \
span from that passage. If supporting_quote is null, supports MUST be false.
- A passage that touches the question's broader topic without stating an \
answer is NOT supporting. A passage that states the answer in different \
words from the question IS supporting (a paraphrase of the answer counts; a \
mention of the topic does not).
- Judge each passage on its own. Do not reason across passages.

Here are two worked examples.

EXAMPLE 1 (passage mentions the topic but does not answer -- NOT supporting):
Question: For the papers that adopted the Model Debate strategy in Table 2, \
how many of them are not mentioned in Section 3.4?
Passage: "Table 2 lists recent multi-agent approaches, including papers that \
adopt the Model Debate strategy. Section 3 analyses the strengths and \
limitations of multi-agent collaboration more generally."
Correct response for this passage:
{{"passage": 1, "supports": false, "supporting_quote": null, "reason": \
"Mentions Table 2 and Section 3 but does not state which Model Debate papers \
are or are not covered in Section 3.4."}}

EXAMPLE 2 (passage states the answer in different words -- IS supporting):
Question: What is the second objective of Regulatory Efficiency?
Passage: "Regulatory Efficiency objectives: (1) streamline the approval \
process; (2) By December 31, 2018, reduce the average time to issue a \
facility license from 60 days (2015) to 45 days; (3) publish a regulatory \
dashboard."
Correct response for this passage:
{{"passage": 1, "supports": true, "supporting_quote": "By December 31, 2018, \
reduce the average time to issue a facility license from 60 days (2015) to \
45 days", "reason": "The second numbered objective under Regulatory \
Efficiency is quoted verbatim."}}

Now do the real task.

Question: {query}

Passages:
{passages}

Respond with ONLY a JSON array, one object per passage in the same order, \
each shaped like:
{{"passage": <integer, 1-indexed>, "supports": <true|false>, \
"supporting_quote": <string or null>, "reason": <string, one sentence>}}
No markdown fences, no commentary, no trailing text."""


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _parse_v2_response(response: str) -> list[dict] | None:
    """Pull the JSON array out of the v2 response; return None on failure."""
    text = response.strip()
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    return parsed


# Only the top-k chunks are judged. k=5 matches the typical retrieval depth
# surfaced to the judge in v1 (same bundle, different framing).
_V2_MAX_CHUNKS = 5


def _llm_judge_coverage_v2(query: str, hits: list[SearchHit]) -> tuple[Verdict, str]:
    """Per-chunk extract-then-judge coverage call.

    Strict on the response shape: supports must be true only when
    supporting_quote is a verbatim substring of the passage it labels.
    Everything else collapses to insufficient, the same fail-safe v1 uses.
    """
    judged = hits[:_V2_MAX_CHUNKS]
    passages = "\n\n".join(
        f"[{i}] (rerank_score={_score_of(hit):.4f})\n{hit.raw_text}"
        for i, hit in enumerate(judged, start=1)
    )

    response = chat_completion(
        messages=[
            {
                "role": "user",
                "content": _JUDGE_PROMPT_V2.format(query=query, passages=passages),
            }
        ],
        temperature=0.0,
        # The per-chunk JSON is longer than v1's two-line verdict; 600 tokens
        # comfortably fits 5 objects at ~100 tokens each.
        max_tokens=600,
    )

    if response is None:
        logger.warning(
            "Gate 1 escalation v2: no response from judge model; "
            "defaulting to insufficient."
        )
        return (
            "insufficient",
            "Judge v2 model call failed; defaulted to insufficient (fail-safe).",
        )

    parsed = _parse_v2_response(response)
    if parsed is None:
        logger.warning(
            "Gate 1 escalation v2: unparseable judge response; "
            "defaulting to insufficient. First 200 chars: %r",
            response[:200],
        )
        return (
            "insufficient",
            "Unparseable judge v2 response, defaulted to insufficient "
            "(fail-safe).",
        )

    supports_entries: list[tuple[int, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        supports = item.get("supports")
        quote = item.get("supporting_quote")
        if not isinstance(supports, bool) or not supports:
            continue
        if not isinstance(quote, str) or not quote.strip():
            # Required coupling: supports=true demands a quote. An entry that
            # says "yes" but offers nothing to quote is treated as no.
            continue
        passage_idx = item.get("passage")
        if not isinstance(passage_idx, int) or not 1 <= passage_idx <= len(judged):
            continue
        # The quote must actually occur in the chunk it labels. A fabricated
        # quote -- the exact failure mode few-shot calibration is meant to
        # guard against -- fails the ground check and is discarded.
        chunk_text = judged[passage_idx - 1].raw_text
        if not _quote_is_grounded(quote, chunk_text):
            logger.info(
                "Gate 1 v2: dropping ungrounded quote on passage %d: %r",
                passage_idx, quote[:120],
            )
            continue
        supports_entries.append((passage_idx, quote.strip()))

    if supports_entries:
        passage_idx, quote = supports_entries[0]
        quote_snippet = quote if len(quote) <= 160 else quote[:157] + "..."
        return (
            "sufficient",
            f"Passage {passage_idx} supports: {quote_snippet}",
        )

    # No chunk yielded a grounded quote -- the extraction attempt failed
    # across all chunks, which is what v2 interprets as insufficient.
    first_reason = ""
    for item in parsed:
        if isinstance(item, dict):
            r = item.get("reason")
            if isinstance(r, str) and r.strip():
                first_reason = r.strip()
                break
    return (
        "insufficient",
        f"No passage yielded a supporting quote. {first_reason}".strip(),
    )


# Whitespace is normalised before the substring check because the model often
# drops line breaks that exist in the source. Punctuation differences (curly
# vs straight quotes, non-breaking spaces) are the other common slip, so those
# are normalised too.
_QUOTE_WS_RE = re.compile(r"\s+")
_QUOTE_PUNCT = str.maketrans({
    "“": '"', "”": '"', "‘": "'", "’": "'",
    " ": " ",  # nbsp
})


def _normalise_for_quote_match(text: str) -> str:
    """Collapse whitespace and canonicalise punctuation for substring matching."""
    return _QUOTE_WS_RE.sub(" ", text.translate(_QUOTE_PUNCT)).strip().lower()


# Short quotes are more likely to be coincidental matches; demand a minimum
# length so a single word that happens to appear does not count as "grounded".
_MIN_QUOTE_LEN = 10


def _quote_is_grounded(quote: str, chunk_text: str) -> bool:
    """True if ``quote`` is a verbatim substring of ``chunk_text``.

    Whitespace and curly-vs-straight quote variants are normalised before the
    check; otherwise matching is strict. A quote shorter than
    :data:`_MIN_QUOTE_LEN` characters (after normalisation) is rejected, which
    prevents a stray token lift from counting as support.
    """
    normalised_quote = _normalise_for_quote_match(quote)
    if len(normalised_quote) < _MIN_QUOTE_LEN:
        return False
    normalised_chunk = _normalise_for_quote_match(chunk_text)
    return normalised_quote in normalised_chunk


def _dispatch_llm_judge(query: str, hits: list[SearchHit]) -> tuple[Verdict, str]:
    """Pick the configured escalation judge; default to v1 on an unknown value."""
    version = (settings.gate1_judge_version or "v1").lower()
    if version == "v2":
        return _llm_judge_coverage_v2(query, hits)
    if version != "v1":
        logger.warning(
            "Unknown gate1_judge_version %r; falling back to v1.",
            settings.gate1_judge_version,
        )
    return _llm_judge_coverage(query, hits)


@traceable(name="check_coverage")
def check_coverage(query: str, hits: list[SearchHit]) -> Gate1Verdict:
    """Judge whether ``hits`` cover ``query`` well enough to answer it."""
    if not hits:
        logger.info("Gate 1: no hits retrieved -> insufficient (no LLM call).")
        return Gate1Verdict(
            verdict="insufficient",
            decision_path="threshold_low",
            max_rerank_score=0.0,
            score_spread=0.0,
            llm_reason=None,
        )

    scores = [_score_of(hit) for hit in hits]
    max_score = max(scores)
    score_spread = max_score - min(scores)

    # BENCHMARK FLAG gate1_advisory: Gate 1 stops being able to decline on the
    # strength of the LLM judge. Measured on tier-2, the judge declined 9 questions
    # in the escalation band and was wrong on 8 -- the annotated evidence page had
    # been retrieved for 7 of those 8. Advisory mode keeps the hard floor (nothing
    # relevant retrieved at all) and records the score as always, but lets anything
    # above the floor through to generation, where Gate 2 still has to verify it.
    if settings.gate1_advisory and max_score > settings.gate1_low_threshold:
        logger.info("Gate 1 (advisory): max_rerank_score=%.4f > %.4f -> sufficient, "
                    "no LLM judge.", max_score, settings.gate1_low_threshold)
        return Gate1Verdict(
            verdict="sufficient",
            decision_path="threshold_high",
            max_rerank_score=max_score,
            score_spread=score_spread,
            llm_reason=None,
        )

    if max_score >= settings.gate1_high_threshold:
        logger.info(
            "Gate 1: max_rerank_score=%.4f >= %.4f -> sufficient (no LLM call).",
            max_score, settings.gate1_high_threshold,
        )
        return Gate1Verdict(
            verdict="sufficient",
            decision_path="threshold_high",
            max_rerank_score=max_score,
            score_spread=score_spread,
            llm_reason=None,
        )

    if max_score <= settings.gate1_low_threshold:
        logger.info(
            "Gate 1: max_rerank_score=%.4f <= %.4f -> insufficient "
            "(no LLM call).",
            max_score, settings.gate1_low_threshold,
        )
        return Gate1Verdict(
            verdict="insufficient",
            decision_path="threshold_low",
            max_rerank_score=max_score,
            score_spread=score_spread,
            llm_reason=None,
        )

    logger.info(
        "Gate 1: max_rerank_score=%.4f in borderline band (%.4f, %.4f) "
        "-> escalating to LLM judge.",
        max_score, settings.gate1_low_threshold, settings.gate1_high_threshold,
    )
    verdict, reason = _dispatch_llm_judge(query, hits)
    return Gate1Verdict(
        verdict=verdict,
        decision_path="llm_escalation",
        max_rerank_score=max_score,
        score_spread=score_spread,
        llm_reason=reason,
    )
