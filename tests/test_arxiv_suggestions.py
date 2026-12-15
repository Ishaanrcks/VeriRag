"""Part 3: ArXiv paper suggestions for a genuine coverage gap, and the abstention fix.

No network and no model calls: the DeepSeek helper and the ArXiv HTTP layer are stubbed,
and the accordion handlers are pulled out of the built Gradio Blocks and called directly.
"""

from __future__ import annotations

import json
import types

import pytest

from tests._space_builders import cv, g1, g2, handler
from verirag.graph.build import VeriRAGResult

pytestmark = pytest.mark.usefixtures("fresh_state")

ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2310.11511v1</id><published>2023-10-17T00:00:00Z</published>
<title>Self-RAG:  Learning to Retrieve,
 Generate, and Critique</title><summary>We introduce Self-Reflective Retrieval-Augmented Generation. It uses reflection tokens to decide when to retrieve and to critique outputs. More text follows here to make the abstract long enough to be truncated at a word boundary for display purposes in the interface.</summary>
<author><name>A One</name></author><author><name>B Two</name></author><author><name>C Three</name></author><author><name>D Four</name></author></entry>
<entry><id>http://arxiv.org/abs/hep-th/9901001v2</id><published>1999-01-01T00:00:00Z</published><title>Old style</title><summary>Short.</summary><author><name>Z</name></author></entry>
<entry><title>no id</title></entry></feed>"""


def gap_facts(H):
    return H.MissingFacts([], ["reflection tokens", "adaptive retrieval"], False, coverage_gap=True,
                          question="How does Self-RAG decide when to retrieve?")


def candidates(n=8):
    return [dict(title=f"P{i}", authors="A", year="2024", abstract=f"abstract {i} " * 30,
                 arxiv_url=f"https://arxiv.org/abs/{i}", pdf_url=f"https://arxiv.org/pdf/{i}")
            for i in range(1, n + 1)]


# --------------------------------------------------------------------------- the gap rule
@pytest.mark.parametrize("outcome, abstained, path, expected", [
    ("abstained_insufficient", True, "threshold_low", True),       # nothing relevant retrieved
    ("abstained_insufficient", True, "llm_escalation", False),     # the borderline judge: not trusted
    ("abstained_ungrounded", True, "threshold_high", False),       # Gate 2 failed on retrieved content
])
def test_only_a_gate1_nothing_relevant_decline_is_a_coverage_gap(H, monkeypatch, outcome, abstained, path, expected):
    monkeypatch.setattr(H, "_llm_missing_phrases", lambda *a, **k: ["Self-RAG reflection tokens"])
    result = VeriRAGResult(answer=None, abstained=abstained, outcome=outcome, gate1_verdict=g1(path),
                           gate2_verdict=g2(cv("c", "not_supported")) if outcome == "abstained_ungrounded" else None)
    assert H.extract_missing_facts(result, "Q?", allow_llm=True).coverage_gap is expected


def test_partial_and_verified_results_are_never_a_coverage_gap(H, monkeypatch):
    monkeypatch.setattr(H, "_llm_missing_phrases", lambda *a, **k: ["x"])
    partial = VeriRAGResult(answer="a", outcome="partial", gate2_verdict=g2(cv("c", "not_supported")))
    assert not H.extract_missing_facts(partial, "Q?", allow_llm=True).coverage_gap
    verified = H.extract_missing_facts(VeriRAGResult(answer="a", outcome="verified"), "Q?", allow_llm=True)
    assert verified.is_complete and not verified.coverage_gap and verified.question == "Q?"


@pytest.mark.parametrize("label, missing", [
    ("complete", lambda H: H.MissingFacts([], [], True, coverage_gap=True, question="q")),
    ("not a coverage gap", lambda H: H.MissingFacts(["c"], ["x"], False, coverage_gap=False, question="q")),
    ("gap but empty missing_info", lambda H: H.MissingFacts([], [], False, coverage_gap=True, question="q")),
    ("none", lambda H: None),
])
def test_guards_return_nothing_without_any_model_or_network_call(H, monkeypatch, label, missing):
    calls: list[str] = []
    monkeypatch.setattr(H, "_deepseek_text", lambda *a, **k: calls.append("llm"))
    monkeypatch.setattr(H, "_arxiv_request", lambda *a, **k: calls.append("arxiv") or [])
    assert H.suggest_papers(missing(H), "q") == [] and not calls


# --------------------------------------------------------------------------- search string
def test_search_string_cleaning(H):
    clean = H._clean_search_string
    assert clean("self reflective retrieval augmented generation") == "self reflective retrieval augmented generation"
    assert clean('Query: "adaptive retrieval for large language models with reflection tokens extra"') == \
        "adaptive retrieval for large language models with reflection"
    assert clean("RAG") is None and clean("") is None and clean(None) is None


# --------------------------------------------------------------------------- ArXiv Atom API
def test_atom_feed_is_parsed_and_the_request_is_polite(H, monkeypatch):
    real_request = H._arxiv_request
    seen: list[dict] = []

    def fake_get(url, headers=None, timeout=None, params=None):
        seen.append(dict(url=url, headers=headers, timeout=timeout, params=params))
        return types.SimpleNamespace(status_code=200, content=ATOM)

    monkeypatch.setattr(H.requests, "get", fake_get)
    monkeypatch.setattr(H, "_ARXIV_MIN_INTERVAL_S", 0)
    rows = real_request("all:self AND all:rag", 10)
    assert len(rows) == 2                                  # the entry with no id is skipped
    first = rows[0]
    assert first["title"] == "Self-RAG: Learning to Retrieve, Generate, and Critique"
    assert first["year"] == "2023" and first["authors"] == "A One, B Two, C Three et al."
    assert first["arxiv_url"] == "https://arxiv.org/abs/2310.11511v1"
    assert first["pdf_url"] == "https://arxiv.org/pdf/2310.11511v1"        # the version is kept
    assert rows[1]["pdf_url"] == "https://arxiv.org/pdf/hep-th/9901001v2"  # old-style ids
    assert seen[0]["params"]["sortBy"] == "relevance" and seen[0]["timeout"] == 15
    assert "@" not in str(seen[0]["headers"])                              # no personal identifier
    snippet = H._snippet(first["abstract"])
    assert len(snippet) <= 220 and not snippet.endswith(".")


def test_a_non_200_response_raises_so_suggest_papers_can_swallow_it(H, monkeypatch):
    monkeypatch.setattr(H.requests, "get", lambda *a, **k: types.SimpleNamespace(status_code=503, content=b""))
    monkeypatch.setattr(H, "_ARXIV_MIN_INTERVAL_S", 0)
    with pytest.raises(RuntimeError):
        H._arxiv_request("all:x", 5)


def test_and_query_is_topped_up_with_an_or_query(H, monkeypatch):
    queries: list[str] = []

    def fake(query, n):
        queries.append(query)
        if " AND " in query:
            return [dict(arxiv_url="u1", title="t1")]
        return [dict(arxiv_url="u1", title="t1"), dict(arxiv_url="u2", title="t2"), dict(arxiv_url="u3", title="t3")]

    monkeypatch.setattr(H, "_arxiv_request", fake)
    got = H._arxiv_search("a b c", 10)
    assert [g["arxiv_url"] for g in got] == ["u1", "u2", "u3"]          # AND first, OR appended, deduped
    assert queries == ["all:a AND all:b AND all:c", "all:a OR all:b OR all:c"]


def test_no_second_request_when_the_and_query_is_already_full(H, monkeypatch):
    queries: list[str] = []
    monkeypatch.setattr(H, "_arxiv_request",
                        lambda q, n: queries.append(q) or [dict(arxiv_url=f"u{i}", title="t") for i in range(n)])
    assert len(H._arxiv_search("a b c", 4)) == 4 and len(queries) == 1
    queries.clear()
    assert len(H._arxiv_search("a b", 4)) == 4 and len(queries) == 1     # two terms: AND only


# --------------------------------------------------------------------------- reasons
def test_reason_parsing_drops_bad_numbers_duplicates_and_blanks(H):
    raw = ('```json\n[{"paper":2,"reason":"R2"},{"paper":9,"reason":"x"},{"paper":2,"reason":"dup"},'
           '{"paper":1,"reason":" "},{"paper":"3","reason":"s"}]\n```')
    assert H._parse_reasons(raw, 3) == {2: "R2"}
    assert H._parse_reasons("none", 3) == {} and H._parse_reasons('{"a":1}', 3) == {} and H._parse_reasons(None, 3) == {}


# --------------------------------------------------------------------------- suggest_papers
def test_suggest_papers_end_to_end_with_stubs(H, monkeypatch):
    replies = iter(["self reflective retrieval", json.dumps([
        {"paper": 3, "reason": "Covers reflection tokens."}, {"paper": 1, "reason": "Covers adaptive retrieval."},
        {"paper": 7, "reason": "r7"}])])
    asked: list[tuple] = []
    monkeypatch.setattr(H, "_deepseek_text", lambda *a, **k: next(replies))
    monkeypatch.setattr(H, "_arxiv_request", lambda q, n: asked.append((q, n)) or candidates())
    out = H.suggest_papers(gap_facts(H), max_results=2)
    assert asked[0] == ("all:self AND all:reflective AND all:retrieval", 4)       # 2x max_results asked for
    assert [p.title for p in out] == ["P1", "P3"]          # relevance order kept, unreasoned dropped, capped
    assert out[0].reason == "Covers adaptive retrieval."
    assert out[0].pdf_url.endswith("/1") and out[0].year == "2024" and out[0].authors == "A"
    assert out[0].abstract_snippet


def boom(*a, **k):
    raise RuntimeError("down")


@pytest.mark.parametrize("label, llm, arxiv", [
    ("ArXiv failure", lambda *a, **k: "self reflective retrieval", boom),
    ("model or quota failure", boom, lambda q, n: candidates()),
    ("model returns nothing", lambda *a, **k: None, lambda q, n: candidates()),
    ("no ArXiv results", lambda *a, **k: "x y z", lambda q, n: []),
])
def test_any_failure_returns_an_empty_list_and_never_raises(H, monkeypatch, label, llm, arxiv):
    monkeypatch.setattr(H, "_deepseek_text", llm)
    monkeypatch.setattr(H, "_arxiv_request", arxiv)
    assert H.suggest_papers(gap_facts(H)) == []


# --------------------------------------------------------------------------- abstention text
WHY = ("Could not produce a fully grounded answer after 2 regeneration attempt(s). "
       "These claims could not be verified against the sources:\n- Claim A.\n- Claim B.")


def test_why_text_stops_repeating_the_not_verified_bullets(space_app):
    answer = f"[blocked] **Could not verify.**\n\n<details open><summary><b>Why</b></summary>\n\n{WHY}\n\n</details>"
    new = space_app._dedupe_why(answer, WHY)
    assert "- Claim A." not in new and "listed under **Not verified** below." in new
    assert new.startswith("[blocked]") and new.endswith("</details>")
    assert space_app._dedupe_why("x y", "no bullets here") == "x y"


def test_real_abstention_text_from_the_pipeline_node_is_deduplicated_end_to_end(H, space_app, monkeypatch):
    from verirag.graph.nodes import abstain_ungrounded_node
    claims = [cv("Alice follows the White Rabbit.", "not_supported"), cv('The book is titled "Alice".', "caption_only_uncertified"),
              cv("ok claim", "supported_single")]
    verdict = g2(*claims)
    node = abstain_ungrounded_node({"gate2_verdict": verdict, "regeneration_count": 2})
    result = VeriRAGResult(answer=None, abstained=True, abstention_reason=node["abstention_reason"],
                           outcome="abstained_ungrounded", regeneration_count=2,
                           gate1_verdict=g1("threshold_high", "sufficient"), gate2_verdict=verdict)
    monkeypatch.setattr(H, "stream_query", lambda *a, **k: iter([("__result__", result)]))
    monkeypatch.setattr(H, "_llm_missing_phrases", lambda *a, **k: ["book title"])
    final = list(space_app.ask("Who follows the white rabbit?", "Concise", True, 0, "", "demo-test-session"))[-1]
    answer = final[1]
    why = answer[answer.find("<summary><b>Why</b></summary>"):answer.find("</details>")]
    assert len(final) == 7 and why.count("\n- ") == 0
    assert answer.count("Alice follows the White Rabbit.") == 1       # listed once, under Not verified
    assert final[6].unverified_claims == ["Alice follows the White Rabbit.", 'The book is titled "Alice".']


# --------------------------------------------------------------------------- accordion handlers
def test_a_verified_answer_hides_the_accordion_and_never_searches(H, demo, monkeypatch):
    searched: list[int] = []
    monkeypatch.setattr(H, "suggest_papers", lambda *a, **k: searched.append(1) or [])
    suggest = handler(demo, "_suggest")
    for missing in (H.MissingFacts([], [], True, question="q"),
                    H.MissingFacts(["c"], ["m"], False, coverage_gap=False, question="q"), None):
        out = list(suggest(missing, ""))
        assert len(out) == 1 and out[0][0].get("visible") is False
        assert all(u.get("visible") is False for u in out[0][2:12])    # all five pairs hidden
    assert not searched


@pytest.fixture
def two_papers(H, monkeypatch):
    paper = H.PaperSuggestion("T <b>", "Au", "2024", "snip", "https://arxiv.org/abs/1",
                              "https://arxiv.org/pdf/1", "Fills gap X.")
    monkeypatch.setattr(H, "suggest_papers", lambda *a, **k: [paper, paper])


def test_a_coverage_gap_searches_then_shows_exactly_the_papers_found(H, demo, two_papers):
    out = list(handler(demo, "_suggest")(gap_facts(H), "sk-own"))
    assert len(out) == 2 and "Searching ArXiv" in out[0][1] and out[0][0]["visible"] is True
    shown = [u.get("visible") for u in out[1][2:7]]
    buttons = [u.get("visible") for u in out[1][7:12]]
    assert shown == buttons == [True, True, False, False, False]
    assert len(out[1][12]) == 2 and "(2)" in out[1][0]["label"]
    block = out[1][2]["value"]
    for expected in ("**T &lt;b&gt;** (2024) - Au", "Fills gap X.", "*snip...*", "[View on ArXiv](https://arxiv.org/abs/1)"):
        assert expected in block


def test_budget_is_consumed_once_on_the_backend_path_and_respected_when_spent(H, demo, space_app, monkeypatch, two_papers):
    suggest = handler(demo, "_suggest")
    list(suggest(gap_facts(H), ""))
    assert space_app._budget["count"] == 1                              # exactly one unit
    space_app._budget["count"] = space_app.DAILY_BUDGET_QUERIES
    searched: list[int] = []
    monkeypatch.setattr(H, "suggest_papers", lambda *a, **k: searched.append(1) or [])
    out = list(suggest(gap_facts(H), ""))
    assert not searched and "paused" in out[0][1] and space_app._budget["count"] == space_app.DAILY_BUDGET_QUERIES
    list(suggest(gap_facts(H), "sk-own"))                               # the visitor's own key still works
    assert searched == [1]


def test_a_failing_search_hides_the_accordion_instead_of_crashing(H, demo, monkeypatch):
    monkeypatch.setattr(H, "suggest_papers", boom)
    out = list(handler(demo, "_suggest")(gap_facts(H), "sk-own"))
    assert out[-1][0].get("visible") is False


def test_add_to_corpus_reuses_ingest_from_url(H, demo, monkeypatch):
    add = handler(demo, "_add")
    paper = H.PaperSuggestion("My Paper", "Au", "2024", "s", "u", "https://arxiv.org/pdf/1", "r")
    monkeypatch.setattr(H, "ingest_from_url", lambda *a: "x.pdf")
    message, button = add([paper], "demo-sess-1")
    assert message == "[ok] Added My Paper. Re-ask your question to use it."
    assert button["interactive"] is False and button["value"] == "Added"

    def too_big(*a):
        raise H.DemoError("That file is larger than 10 MB.")

    monkeypatch.setattr(H, "ingest_from_url", too_big)
    message, button = add([paper], "demo-sess-1")
    assert message == "[!] That file is larger than 10 MB." and "interactive" not in button
    assert add([], "demo-sess-1")[0].startswith("[!]")                  # a stale index is handled
