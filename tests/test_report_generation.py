"""Part 4: verified-fact collection and cited-report generation with a final check.

The verification pass is exercised with the REAL local NLI model (the same cached
instance Gate 2 uses), because "does it flag an unsupported sentence" is the property
that matters and a stub cannot answer it. Only the report-writing model call and the
chunk lookup are stubbed.
"""

from __future__ import annotations

import os

import pytest

from tests._space_builders import cv, g2, handler
from verirag.graph.build import VeriRAGResult

pytestmark = pytest.mark.usefixtures("fresh_state")

SEMVER = ("Given a version number MAJOR.MINOR.PATCH, increment the MAJOR version when you make "
          "incompatible API changes, the MINOR version when you add functionality in a backward "
          "compatible manner, and the PATCH version when you make backward compatible bug fixes.")
CHUNKS = {
    "c-text": (SEMVER, {"source_path": "/data/semantic_versioning_spec.md", "page": None, "content_type": "text"}),
    "c-table": ("| Version | Meaning |\n| 1.0.0 | first stable release |",
                {"source_path": "/x/specs/table_doc.pdf", "page": 4, "content_type": "table"}),
    "c-fig": ("Figure 2 shows the pipeline.", {"source_path": "/x/fig_doc.pdf", "page": 7, "content_type": "figure_caption"}),
    "c-ext": ("An external page says things.", {"source_path": "https://example.org/page", "page": None,
                                                 "content_type": "text", "source_type": "external"}),
    "c-other": ("Other evidence text for presence.", {"source_path": "/x/other.pdf", "page": 2, "content_type": "text"}),
}


@pytest.fixture
def chunks(H, monkeypatch):
    monkeypatch.setattr(H, "_chunks_by_id", lambda ids: {i: CHUNKS[i] for i in ids if i in CHUNKS})


def fact(H, claim, evidence=SEMVER, doc="semantic_versioning_spec.md", page=None, kind="text", question="q", score=1.0):
    return H.VerifiedFact(claim, evidence, doc, page, kind, question, score)


MIXED = [
    cv("MAJOR is incremented for incompatible API changes.", "supported_single", ["c-text"], 0.97),
    cv("A table lists 1.0.0 as the first stable release.", "supported_presence", ["c-table"], 1.0),
    cv("Figure 2 shows the pipeline.", "visually_verified", ["c-fig"], 0.8),
    cv("An external page says things.", "supported_combination", ["c-ext", "c-text"], 0.7),
    cv("Presence-checked structural claim.", "supported_numeric", ["c-other"], 0.9),
    cv("A figure count read off the image.", "visual_counted", [], None),            # grounded, but no evidence chunk
    cv("Grounded but its chunk is missing from the store.", "supported_single", ["c-gone"], 0.9),
    cv("Not supported claim.", "not_supported", ["c-text"]), cv("Caption only.", "caption_only_uncertified", ["c-fig"]),
    cv("External unsupported.", "external_unsupported", ["c-ext"]), cv("False hedge.", "false_hedge", ["c-text"]),
    cv("Passage 2 is unrelated.", "meta_excluded"), cv("The documents do not state X.", "absence_unverified"),
]


# =================================================================== recording
def test_only_grounded_claims_with_evidence_are_recorded(H, chunks):
    result = VeriRAGResult(answer="a", outcome="partial", gate2_verdict=g2(*MIXED))
    added = H.record_verified_facts(result, "What increments MAJOR?", "demo-A")
    stored = H.get_verified_facts("demo-A")
    assert added == 5 and len(stored) == 5
    assert {f.claim for f in stored} == {
        "MAJOR is incremented for incompatible API changes.", "A table lists 1.0.0 as the first stable release.",
        "Figure 2 shows the pipeline.", "An external page says things.", "Presence-checked structural claim."}
    assert all(f.evidence_text.strip() for f in stored)               # evidence is required, always present


def test_recorded_fields_come_from_the_chunk_metadata(H, chunks):
    H.record_verified_facts(VeriRAGResult(answer="a", outcome="partial", gate2_verdict=g2(*MIXED)),
                            "What increments MAJOR?", "demo-A")
    by_claim = {f.claim.split(" ")[0] + f.claim.split(" ")[1]: f for f in H.get_verified_facts("demo-A")}
    first = next(f for f in H.get_verified_facts("demo-A") if f.claim.startswith("MAJOR"))
    assert first.evidence_text == SEMVER and first.source_doc == "semantic_versioning_spec.md"
    assert first.page is None and first.chunk_type == "text"
    assert first.question == "What increments MAJOR?" and first.score == pytest.approx(0.97)
    table = next(f for f in H.get_verified_facts("demo-A") if f.claim.startswith("A table"))
    figure = next(f for f in H.get_verified_facts("demo-A") if f.claim.startswith("Figure"))
    external = next(f for f in H.get_verified_facts("demo-A") if f.claim.startswith("An external"))
    assert (table.chunk_type, table.page, table.source_doc) == ("table", 4, "table_doc.pdf")
    assert (figure.chunk_type, figure.page) == ("figure", 7)
    assert external.chunk_type == "external" and external.source_doc == "https://example.org/page"
    assert "An external page says things." in external.evidence_text and SEMVER in external.evidence_text
    assert by_claim                                                    # sanity: something was keyed


def test_duplicates_are_skipped_by_normalised_text(H, chunks):
    result = VeriRAGResult(answer="a", outcome="partial", gate2_verdict=g2(*MIXED))
    H.record_verified_facts(result, "q", "demo-A")
    assert H.record_verified_facts(result, "the same question again", "demo-A") == 0
    variant = VeriRAGResult(answer="a", outcome="verified", gate2_verdict=g2(
        cv("  major IS incremented, for incompatible API changes!! ", "supported_single", ["c-text"]),
        cv("A brand new verified fact.", "supported_single", ["c-other"])))
    assert H.record_verified_facts(variant, "q2", "demo-A") == 1       # only the genuinely new one
    assert len(H.get_verified_facts("demo-A")) == 6


def test_results_without_a_gate2_verdict_record_nothing(H, chunks):
    result = VeriRAGResult(answer=None, abstained=True, outcome="abstained_insufficient")
    assert H.record_verified_facts(result, "q", "demo-A") == 0


def test_facts_are_strictly_per_session(H, chunks):
    result = VeriRAGResult(answer="a", outcome="verified", gate2_verdict=g2(
        cv("MAJOR is incremented for incompatible API changes.", "supported_single", ["c-text"]),
        cv("A brand new verified fact.", "supported_single", ["c-other"])))
    assert H.get_verified_facts("demo-B") == []
    assert H.record_verified_facts(result, "q", "demo-A") == 2 and H.record_verified_facts(result, "q", "demo-B") == 2
    H.clear_verified_facts("demo-B")
    assert H.get_verified_facts("demo-B") == [] and len(H.get_verified_facts("demo-A")) == 2
    snapshot = H.get_verified_facts("demo-A")
    snapshot.clear()
    assert len(H.get_verified_facts("demo-A")) == 2                    # callers get a copy


def test_an_uninitialised_session_records_and_reads_nothing(H, chunks):
    result = VeriRAGResult(answer="a", outcome="verified", gate2_verdict=g2(
        cv("A brand new verified fact.", "supported_single", ["c-other"])))
    assert H.record_verified_facts(result, "q", None) == 0 and H.record_verified_facts(result, "q", H.new_session_id) == 0
    assert H.get_verified_facts(None) == [] and H.get_verified_facts("x") == []
    assert all(isinstance(key, str) for key in H._FACT_STORE)
    assert H.valid_session(H.new_session_id()) and not H.valid_session(None) and not H.valid_session(H.new_session_id)


def test_ingest_and_ask_refuse_a_session_that_is_not_ready(H, space_app):
    with pytest.raises(H.DemoError, match="not ready"):
        H.ingest_upload("/nonexistent.pdf", None)
    out = list(space_app.ask("q?", "Concise", True, 0, "", None))
    assert len(out) == 1 and len(out[0]) == 7 and "not ready" in out[0][0]


def test_cleanup_session_drops_facts_and_the_report_file_only_for_that_session(H, chunks, monkeypatch):
    import verirag.retrieval.vector_store as vector_store
    monkeypatch.setattr(vector_store, "delete_by_session", lambda sid: None)
    result = VeriRAGResult(answer="a", outcome="verified", gate2_verdict=g2(
        cv("A brand new verified fact.", "supported_single", ["c-other"])))
    H.record_verified_facts(result, "q", "demo-A")
    H.record_verified_facts(result, "q", "demo-B")
    first = H.write_report_file("demo-A", "# R\ntext")
    assert os.path.isfile(first) and open(first).read().startswith("# R")
    second = H.write_report_file("demo-A", "second")
    assert not os.path.exists(first) and os.path.isfile(second)         # a new report replaces the old
    H.cleanup_session("demo-A")
    assert H.get_verified_facts("demo-A") == [] and not os.path.exists(os.path.dirname(second))
    assert len(H.get_verified_facts("demo-B")) == 1


# =================================================================== the verification pass (real NLI)
def test_supported_sentences_pass_and_a_fabricated_one_is_flagged(H):
    facts = [fact(H, "MAJOR is incremented for incompatible API changes.")]
    report = ("# Findings\n\n"
              "The MAJOR version is incremented when incompatible API changes are made (semantic_versioning_spec, n.d.). "
              "The MINOR version is incremented when functionality is added in a backward compatible manner [1]. "
              "Semantic versioning was invented by Microsoft in 1999 and is required by international law (semantic_versioning_spec, n.d.). "
              "[INSUFFICIENT EVIDENCE]\n\n**Background**\n\n"
              "- Patch versions are used for backward compatible bug fixes [1]\n"
              "- Version numbers are permanently stored in blockchain ledgers [1]\n"
              "- Short bullet without period about blockchain ledgers storing numbers\n")
    out = H.verify_report(report, facts)
    assert "[UNVERIFIED: The MAJOR version" not in out and "[UNVERIFIED: The MINOR" not in out
    assert "[UNVERIFIED: Semantic versioning was invented by Microsoft in 1999" in out          # the deliberate hallucination
    assert "[UNVERIFIED: Patch versions" not in out
    assert "[UNVERIFIED: Version numbers are permanently stored in blockchain ledgers [1]]" in out
    assert "[UNVERIFIED: Short bullet without period" in out           # a short bullet is checked, not skipped as a heading
    assert "# Findings" in out and "**Background**" in out and "[INSUFFICIENT EVIDENCE]" in out


def test_verification_reuses_the_single_cached_nli_model(H):
    from verirag.critic import nli
    before = nli.get_nli_model()
    H.verify_report("The MAJOR version is incremented for incompatible API changes [1].", [fact(H, "c")])
    assert nli.get_nli_model() is before and nli.get_nli_model.cache_info().currsize == 1


def test_with_no_facts_nothing_can_be_supported(H):
    assert "[UNVERIFIED:" in H.verify_report("The MAJOR version is incremented for incompatible changes [1].", [])


def test_a_copied_cite_label_is_stripped_before_checking(H):
    facts = [fact(H, "A normal version number must take the form X.Y.Z.",
                  SEMVER + " A normal version number MUST take the form X.Y.Z where X, Y, and Z are non-negative integers.")]
    out = H.verify_report("A normal version number must take the form X.Y.Z [cite: [1]].", facts)
    assert "[UNVERIFIED" not in out


def test_marker_sentences(H):
    facts = [fact(H, "MAJOR is incremented for incompatible API changes.")]
    lines = H.verify_report(
        "[INSUFFICIENT EVIDENCE] is available in the provided facts regarding the major and minor version increments, "
        "pre-release identifier syntax beyond leading zeroes, or build metadata.\n"
        "[INSUFFICIENT EVIDENCE] Semantic versioning was invented by Microsoft in 1999 and enforced by law.\n"
        "The MAJOR version is incremented for incompatible API changes [1]. [INSUFFICIENT EVIDENCE] for build metadata, as no facts cover it.\n"
        "[INSUFFICIENT EVIDENCE] for other themes in the related-work literature.", facts).splitlines()
    assert "[UNVERIFIED" not in lines[0]                               # a gap statement is left alone
    assert "[UNVERIFIED: [INSUFFICIENT EVIDENCE] Semantic versioning was invented by Microsoft" in lines[1]  # a hidden claim is not
    assert "[UNVERIFIED: The MAJOR" not in lines[2]
    assert "[UNVERIFIED" not in lines[3]                               # a preposition-led gap note


def test_compound_sentences_are_checked_clause_by_clause(H):
    bugfix = "A bug fix is defined as an internal change that fixes incorrect behavior."
    api = "Bug fixes that do not affect the API increment the patch version."
    facts = [fact(H, bugfix, "Definitions. " + bugfix), fact(H, api, "Rules. " + api)]
    out = H.verify_report(
        "A bug fix is defined as an internal change that fixes incorrect behavior [1], and bug fixes that do not affect the API increment the patch version [1].\n"
        "A bug fix is defined as an internal change that fixes incorrect behavior [1], and the patch version is stored on the Moon by default [1].", facts)
    first, second = out.splitlines()
    assert "[UNVERIFIED" not in first                                  # two grounded halves: passes
    assert second.startswith("[UNVERIFIED: A bug fix is defined") and "Moon" in second   # one invented half: flagged


def test_every_factual_sentence_must_carry_a_citation(H):
    facts = [fact(H, "MAJOR is incremented for incompatible API changes.")]
    lines = H.verify_report(
        "This document sets out the rules for version numbers and how they change.\n"
        "The MAJOR version is incremented when incompatible API changes are made. [1] The MINOR version is incremented when functionality is added in a backward compatible manner. [1]\n"
        "The MAJOR version is incremented when incompatible API changes are made (semantic_versioning_spec, n.d.).",
        facts).splitlines()
    assert lines[0].startswith("[UNVERIFIED: This document sets out")  # supported by the source, but untraceable
    assert "[UNVERIFIED" not in lines[1]                               # a citation after the full stop counts
    assert "[UNVERIFIED" not in lines[2]


# =================================================================== generate_report (model stubbed, NLI real)
@pytest.fixture
def two_facts(H):
    return [fact(H, "MAJOR is incremented for incompatible API changes."),
            fact(H, "A table lists 1.0.0 as the first stable release.",
                 "| Version | Meaning |\n| 1.0.0 | first stable release |", "2310.11511v1_ab12cd34.pdf", 4, "table")]


@pytest.fixture
def writer(H, monkeypatch):
    """Stub the report-writing call; the test sets .draft and reads .messages / .key."""
    state = types_namespace()

    def fake(messages, max_tokens, user_key, temperature=0.1):
        state.messages, state.key = messages, user_key
        return state.draft

    monkeypatch.setattr(H, "_chat_messages", fake)
    return state


def types_namespace():
    import types
    return types.SimpleNamespace(messages=None, key=None, draft="")


def test_the_prompt_carries_the_constraint_wording_the_facts_and_the_exact_citation_tokens(H, writer, two_facts):
    writer.draft = ("```markdown\nThe MAJOR version is incremented for incompatible API changes (semantic_versioning_spec, n.d.). "
                    "The first stable release is 1.0.0 (arXiv:2310.11511v1, n.d.). "
                    "The project won an award in 2020 (semantic_versioning_spec, n.d.).\n```")
    report, bibliography = H.generate_report(two_facts, "Abstract", "APA", "Background -> Gap", "sk-own")
    system, user = writer.messages[0]["content"], writer.messages[1]["content"]
    assert ("Use ONLY the facts provided. Do not add any information, inference, or background knowledge not "
            "present in these facts. Every factual sentence must carry a citation. If the facts are insufficient "
            "for a requested section, write [INSUFFICIENT EVIDENCE] rather than filling the gap.") in system
    for expected in ("MAJOR is incremented", "A table lists", "|| cite as: (semantic_versioning_spec, n.d.)",
                     "|| cite as: (arXiv:2310.11511v1, n.d.)", "<structure>", "Background -> Gap"):
        assert expected in user
    assert "[cite:" not in user and writer.key == "sk-own"
    assert "```" not in report                                         # the code fence is stripped
    assert "[UNVERIFIED: The project won an award in 2020" in report   # the invented sentence is caught
    assert "[UNVERIFIED: The MAJOR" not in report and "[UNVERIFIED: The first stable release" not in report
    first, second = bibliography.splitlines()[0], bibliography
    assert first.startswith("arXiv:2310.11511v1. (n.d.).") and "semantic_versioning_spec. (n.d.)." in second


@pytest.mark.parametrize("style, draft, expected_entry", [
    ("IEEE", "MAJOR is incremented for incompatible API changes [1].", "[1] semantic_versioning_spec, n.d. [User-provided document]."),
    ("MLA", 'MAJOR is incremented for incompatible API changes ("semantic_versioning_spec").', '"semantic_versioning_spec."'),
    ("Harvard", "MAJOR is incremented for incompatible API changes (semantic_versioning_spec n.d.).", "semantic_versioning_spec (n.d.)"),
    ("Numbered [1]", "MAJOR is incremented for incompatible API changes [1].", "[1] semantic_versioning_spec"),
])
def test_each_citation_style_builds_its_bibliography_from_the_document_name(H, writer, two_facts, style, draft, expected_entry):
    writer.draft = draft
    _, bibliography = H.generate_report(two_facts[:1], "Findings", style)
    assert expected_entry in bibliography


def test_an_insufficient_evidence_answer_passes_through_untouched(H, writer, two_facts):
    writer.draft = "[INSUFFICIENT EVIDENCE]"
    assert H.generate_report(two_facts, "Conclusion", "APA")[0].strip() == "[INSUFFICIENT EVIDENCE]"


def test_report_generation_fails_cleanly(H, monkeypatch, two_facts):
    with pytest.raises(H.DemoError, match="No verified facts yet"):
        H.generate_report([], "Abstract", "APA")
    monkeypatch.setattr(H, "_chat_messages", lambda *a, **k: None)
    with pytest.raises(H.DemoError):
        H.generate_report(two_facts, "Abstract", "APA")

    def boom(*a, **k):
        raise RuntimeError("quota")

    monkeypatch.setattr(H, "_chat_messages", boom)
    with pytest.raises(H.DemoError):
        H.generate_report(two_facts, "Abstract", "APA")


# =================================================================== the Report tab (app layer)
def test_the_facts_panel_groups_by_document_with_counts_and_pages(H, space_app, two_facts):
    H._FACT_STORE["demo-X"] = list(two_facts)
    panel = space_app._facts_md("demo-X")
    assert panel.startswith("**2 verified facts from 2 documents**")
    assert "**semantic_versioning_spec.md**" in panel and "(p. 4)" in panel
    assert space_app._facts_md("demo-nobody") == "No verified facts yet - ask a few questions first."


def test_generate_handler_paths(H, demo, space_app, monkeypatch, two_facts):
    generate = handler(demo, "_generate")
    calls: list[int] = []
    monkeypatch.setattr(H, "generate_report", lambda *a, **k: calls.append(1) or ("Report text.", "[1] doc"))

    out = list(generate("Abstract", "APA", "", "sk-own", "demo-nobody"))               # empty store
    assert len(out) == 1 and out[0][0] == space_app.NO_FACTS_MSG and not calls

    H._FACT_STORE["demo-X"] = list(two_facts)
    space_app._budget["count"] = space_app.DAILY_BUDGET_QUERIES                        # budget spent, no key
    out = list(generate("Abstract", "APA", "", "", "demo-X"))
    assert len(out) == 1 and "paused" in out[0][0] and not calls

    space_app._budget["count"] = 0                                                      # backend path
    out = list(generate("Abstract", "APA", "", "", "demo-X"))
    assert calls == [1] and space_app._budget["count"] == 1
    status, text, path = out[-1]
    assert "[ok] Abstract (APA)" in status and "### References" in text
    assert os.path.isfile(path) and open(path).read() == text

    monkeypatch.setattr(H, "generate_report", lambda *a, **k: ("A sentence. [UNVERIFIED: Bad one.] And [UNVERIFIED: Another.]", ""))
    assert "2 sentences could not be verified" in list(generate("Abstract", "APA", "", "sk-own", "demo-X"))[-1][0]
    assert "are marked" in list(generate("Abstract", "APA", "", "sk-own", "demo-X"))[-1][0]
    monkeypatch.setattr(H, "generate_report", lambda *a, **k: ("A sentence. [UNVERIFIED: Bad one.]", ""))
    single = list(generate("Abstract", "APA", "", "sk-own", "demo-X"))[-1][0]
    assert "1 sentence could not be verified" in single and "is marked" in single


def test_clear_button_and_session_cleanup(H, demo, space_app, monkeypatch, two_facts):
    import verirag.retrieval.vector_store as vector_store
    monkeypatch.setattr(vector_store, "delete_by_session", lambda sid: None)
    H._FACT_STORE["demo-X"] = list(two_facts)
    path = H.write_report_file("demo-X", "text")
    cleared = handler(demo, "_clear_facts")("demo-X")
    assert cleared[0] == space_app.NO_FACTS_MSG and H.get_verified_facts("demo-X") == []
    H.cleanup_session("demo-X")
    assert not os.path.exists(path)


def test_session_id_is_a_per_session_callable_with_a_cleanup_callback(H, demo):
    states = [b for b in demo.blocks.values() if type(b).__name__ == "State" and getattr(b, "delete_callback", None)]
    assert any(callable(b.value) and b.delete_callback is H.cleanup_session for b in states)


# =================================================================== self-contained sentences (anaphora)
@pytest.fixture(scope="module")
def prerelease_chunk():
    """The real chunk of the demo's semantic-versioning spec that states the pre-release rules,
    produced by the pipeline's own chunker (what Gate 2 grounded these facts on)."""
    import re
    from pathlib import Path

    from langchain_core.documents import Document

    from verirag.chunking.chunker import chunk_documents

    text = Path(__file__).resolve().parent.parent.joinpath("demo_corpus", "semantic_versioning_spec.md").read_text()
    chunks = chunk_documents([Document(page_content=text, metadata={
        "doc_id": "x", "source_path": "semantic_versioning_spec.md", "format": "md", "content_type": "text", "page": None})])
    return next(c.page_content for c in chunks if re.search(r"must not be empty", c.page_content, re.I))


@pytest.fixture
def prerelease_facts(H, prerelease_chunk):
    return [fact(H, "Pre-release identifiers must not be empty.", prerelease_chunk),
            fact(H, "Numeric pre-release identifiers must not include leading zeroes.", prerelease_chunk)]


CITE = "(semantic_versioning_spec, n.d.)"


def test_the_report_prompt_requires_self_contained_sentences(H, writer, two_facts):
    writer.draft = f"MAJOR is incremented for incompatible API changes {CITE}."
    H.generate_report(two_facts, "Abstract", "APA")
    system = writer.messages[0]["content"]
    assert "SELF-CONTAINED" in system and "verified in isolation" in system
    for back_reference in ('"such"', '"these"', '"those"', '"they"', '"it"', '"the former"', '"the latter"'):
        assert back_reference in system
    assert "Use ONLY the facts provided." in system                    # the original constraints are all still there


def test_an_anaphoric_back_reference_cannot_be_verified_in_isolation(H, prerelease_facts):
    """The reported false positive. The facts ARE grounded; the sentence is flagged only because
    "Such identifiers" has no antecedent once the sentence is checked on its own."""
    sentence = (f"Such identifiers must not be empty {CITE}, and numeric pre-release identifiers "
                f"must not include leading zeroes {CITE}.")
    assert "[UNVERIFIED" in H.verify_report(sentence, prerelease_facts)
    assert "[UNVERIFIED" in H.verify_report(f"Such identifiers must not be empty {CITE}.", prerelease_facts)


def test_the_self_contained_rewrite_of_that_sentence_passes(H, prerelease_facts):
    sentence = (f"Pre-release identifiers must not be empty {CITE}, and numeric pre-release identifiers "
                f"must not include leading zeroes {CITE}.")
    assert "[UNVERIFIED" not in H.verify_report(sentence, prerelease_facts)


@pytest.mark.parametrize("label, sentence", [
    ("framing sentence, uncited", "This document sets out the specification's rules for denoting pre-release versions."),
    ("framing sentence, with a citation", f"This document sets out the specification's rules for denoting pre-release versions {CITE}."),
    ("invented claim", f"Pre-release versions were introduced in version 2.0.0 of the specification {CITE}."),
    ("invented detail", f"Pre-release identifiers may contain underscores and must be at least eight characters long {CITE}."),
    ("compound with one invented clause",
     f"Pre-release identifiers must not be empty {CITE}, and pre-release identifiers must be stored on the Moon {CITE}."),
])
def test_invented_content_is_still_flagged(H, prerelease_facts, label, sentence):
    """Fixing the false positive must not weaken the check: this is what the pass exists for."""
    assert "[UNVERIFIED" in H.verify_report(sentence, prerelease_facts), label


def test_terminal_punctuation_never_decides_a_verdict(H, prerelease_facts):
    """The NLI checkpoint scores 0.97 with a final full stop and 0.01 without. Citation stripping and
    clause splitting remove it, so hypotheses are normalised to clean sentences first."""
    assert H._as_hypothesis("pre-release identifiers must not be empty ,") == "Pre-release identifiers must not be empty."
    assert H._as_hypothesis("  numeric identifiers  must not include leading zeroes . ") == \
        "Numeric identifiers must not include leading zeroes."
    assert H._as_hypothesis("") == ""
    no_final_stop = f"Pre-release identifiers must not be empty {CITE}"
    assert "[UNVERIFIED" not in H.verify_report(no_final_stop, prerelease_facts)

