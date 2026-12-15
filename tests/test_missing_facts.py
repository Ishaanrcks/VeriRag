"""Part 2: what a result could not verify, and what the documents lack.

extract_missing_facts reads the Gate 2 verdicts the pipeline already produced; the
rendering helper turns them into the "Not verified" / "Missing from the documents"
sections. Real Gate2Verdict / ClaimVerdict / VeriRAGResult objects, no network; the one
model call is stubbed so calls can be counted.
"""

from __future__ import annotations

import pytest

from tests._space_builders import cv, g2
from verirag.generation.partial import VerifiedFact
from verirag.graph.build import VeriRAGResult

pytestmark = pytest.mark.usefixtures("fresh_state")


@pytest.fixture
def llm_calls(H, monkeypatch):
    """Stub the single missing-info model call and record what it was given."""
    calls: list[tuple] = []

    def fake(question, found, failed, user_key):
        calls.append((question, list(found), list(failed)))
        return ["Deferred tax totals", "Fiscal 2021 balance sheet"]

    monkeypatch.setattr(H, "_llm_missing_phrases", fake)
    return calls


def test_fully_verified_answer_is_complete_and_never_calls_the_model(H, space_app, llm_calls):
    result = VeriRAGResult(answer="A [1]", outcome="verified", gate2_verdict=g2(
        cv("x", "supported_single"), cv("y", "supported_presence"),
        cv("The passages do not state how many weeks it takes.", "absence_unverified"),
        cv("Passage 2 is unrelated.", "meta_excluded")))
    facts = H.extract_missing_facts(result, "q", allow_llm=True)
    assert facts.is_complete and facts.unverified_claims == [] and facts.missing_info == []
    assert not llm_calls
    assert space_app._missing_md(facts) == ""        # neither section is rendered


def test_partial_lists_only_ungrounded_claims_once(H, space_app, llm_calls):
    result = VeriRAGResult(answer="A", outcome="partial", verified_facts=[VerifiedFact(text="Fact one.")],
                           gate2_verdict=g2(cv("good", "supported_single"), cv("bad value 1", "not_supported"),
                                            cv("only caption", "caption_only_uncertified"),
                                            cv("Passage 3 is about X", "meta_excluded"),
                                            cv("bad value 1", "not_supported")))
    facts = H.extract_missing_facts(result, "What is X?", allow_llm=False)
    assert facts.unverified_claims == ["bad value 1", "only caption"] and not facts.is_complete
    assert facts.missing_info == []
    rendered = space_app._missing_md(facts)
    assert "### Not verified" in rendered and "Missing from the documents" not in rendered


def test_one_model_call_is_cached_across_rerenders(H, llm_calls):
    result = VeriRAGResult(answer="A", outcome="partial", verified_facts=[VerifiedFact(text="Fact one.")],
                           gate2_verdict=g2(cv("bad", "not_supported")))
    facts = H.extract_missing_facts(result, "What is X?", allow_llm=True)
    assert len(llm_calls) == 1
    assert facts.missing_info == ["Deferred tax totals", "Fiscal 2021 balance sheet"]
    assert llm_calls[0][1] == ["Fact one."] and llm_calls[0][2] == ["bad"]
    H.extract_missing_facts(result, "What is X?", allow_llm=True)
    assert len(llm_calls) == 1


def test_ungrounded_abstention_shows_both_sections(H, space_app, llm_calls):
    result = VeriRAGResult(answer=None, abstained=True, outcome="abstained_ungrounded",
                           abstention_reason="Could not produce...\n- c1",
                           gate2_verdict=g2(cv("c1", "not_supported"), cv("c2", "false_hedge"),
                                            cv("c3", "external_unsupported"), cv("m", "meta_excluded"),
                                            cv("ok", "supported_single")))
    facts = H.extract_missing_facts(result, "Q", allow_llm=True)
    assert facts.unverified_claims == ["c1", "c2", "c3"]
    rendered = space_app._missing_md(facts)
    assert "### Not verified" in rendered and "### Missing from the documents" in rendered


def test_insufficient_coverage_abstention_derives_missing_info_from_the_reason(H, space_app, llm_calls):
    reason = ("Insufficient coverage to answer this question. The passages mention Appendix E only as a "
              "list and never state how many strengths there are. External sources were not consulted "
              "(corpus-only mode).")
    result = VeriRAGResult(answer=None, abstained=True, outcome="abstained_insufficient",
                           gate2_verdict=None, abstention_reason=reason)
    facts = H.extract_missing_facts(result, "Q", allow_llm=False)
    assert facts.unverified_claims == [] and len(facts.missing_info) == 1
    assert facts.missing_info[0].startswith("The passages mention Appendix E")
    assert "External sources" not in facts.missing_info[0]
    rendered = space_app._missing_md(facts)
    assert "### Missing from the documents" in rendered and "Not verified" not in rendered


def test_stock_coverage_template_gives_a_generic_phrase(H):
    reason = ("Insufficient coverage to answer this question: the available documents do not contain "
              "information relevant to this question. External sources were not consulted (corpus-only mode).")
    result = VeriRAGResult(answer=None, abstained=True, outcome="abstained_insufficient", abstention_reason=reason)
    assert H.extract_missing_facts(result, "Q", allow_llm=False).missing_info == [
        "Information relevant to this question"]


def test_insufficient_coverage_uses_the_model_when_allowed(H, llm_calls):
    result = VeriRAGResult(answer=None, abstained=True, outcome="abstained_insufficient",
                           abstention_reason="Insufficient coverage to answer this question. X never states Y.")
    facts = H.extract_missing_facts(result, "Q", allow_llm=True)
    assert len(llm_calls) == 1 and facts.missing_info[0] == "Deferred tax totals"


def test_the_answers_own_hedges_give_phrases_without_a_model_call(H, llm_calls):
    result = VeriRAGResult(answer="A", outcome="partial", gate2_verdict=g2(
        cv("bad", "not_supported"),
        cv("The passages do not state how many weeks students need to reach the Work Experience Milestone.",
           "absence_unverified"),
        cv("There is no mention of the grading rubric.", "absence_unverified")))
    facts = H.extract_missing_facts(result, "Q", allow_llm=True)
    assert not llm_calls
    assert facts.missing_info == ["how many weeks students need to reach the Work Experience Milestone",
                                  "the grading rubric"]


def test_model_failure_falls_back_and_claim_html_is_escaped(H, space_app, monkeypatch):
    monkeypatch.setattr(H, "_llm_missing_phrases", lambda *a, **k: None)
    result = VeriRAGResult(answer=None, abstained=True, outcome="abstained_ungrounded", abstention_reason="x",
                           gate2_verdict=g2(cv("a <b>bold</b> & claim", "not_supported")))
    facts = H.extract_missing_facts(result, "Q", allow_llm=True)
    rendered = space_app._missing_md(facts)
    assert facts.missing_info == ["Support for the claims listed above"]
    assert "&lt;b&gt;" in rendered and "<b>" not in rendered


@pytest.mark.parametrize("raw, expected", [
    ('["A phrase", "B phrase", "A phrase"]', ["A phrase", "B phrase"]),
    ('```json\n["Only one"]\n```', ["Only one"]),
    ("no json", None),
    ('{"a":1}', None),
    ('["x"]', None),
])
def test_missing_info_reply_parsing(H, monkeypatch, raw, expected):
    import verirag.llm.client as client
    monkeypatch.setattr(client, "chat_completion", lambda **k: raw)
    assert H._llm_missing_phrases("q", [], [], None) == expected


def test_not_verified_list_is_capped_for_display_only(H, space_app):
    claims = [f"Claim number {i}." for i in range(1, 17)]
    facts = H.MissingFacts(claims, [], False)
    rendered = space_app._missing_md(facts)
    assert rendered.count("\n- ") == 6
    assert "Claim number 6." in rendered and "Claim number 7." not in rendered
    assert "...and 10 more not shown." in rendered
    assert len(facts.unverified_claims) == 16          # the data is untouched
    exactly_six = space_app._missing_md(H.MissingFacts(claims[:6], [], False))
    assert "more not shown" not in exactly_six and exactly_six.count("\n- ") == 6
