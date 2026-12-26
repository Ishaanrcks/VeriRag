"""scripts/audit/gate2_claims.py: claim-level Gate 2 analysis (table premises, captions, NLI scores)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "audit" / "gate2_claims.py"
_spec = importlib.util.spec_from_file_location("gate2_claims", SCRIPT)
g2c = importlib.util.module_from_spec(_spec)
sys.modules["gate2_claims"] = g2c
_spec.loader.exec_module(g2c)


def claim(text, verdict="not_supported", nli=0.3, ids=("c1",), ctype="factual"):
    return dict(text=text, claim_type=ctype, verdict=verdict, nli_score=nli, evidence_chunk_ids=list(ids),
                lexical_overlap=None, numbers_in_evidence=None)


def record(claims, *, rid=1, sources=("table",), chunk_text="Revenue | 1,117 | 2,031\nTotal assets | 4,512", labels=None,
           abstained=False, reason=None, score=0.0):
    return dict(id=rid, doc_id="doc.pdf", expected_verdict="answer", score=score, evidence_pages=[1],
                evidence_sources=list(sources), group="table", retrieved=[dict(doc_name="doc.pdf", page=1)],
                abstained=abstained, abstention_reason=reason, answer="", verified_facts=[], partial=False, pred="x",
                ground_truth="0", gate2_labels=labels or {}, visual_checks=[],
                context=dict(sent_to_llm="ctx", chunks=[dict(chunk_id="c1", text=chunk_text, rank=1)]),
                gate2=dict(overall_grounded=False, final=claims, attempts=[]))


# ------------------------------------------------------------------ numbers
def test_numbers_ignore_separators_years_and_single_digits():
    assert g2c.numbers("Revenue was $1,117 million in fiscal 2023, up 5 points to 20.7%") == {"1117", "20.7"}
    assert g2c.numbers("(1,014) and 47") == {"1014", "47"}


# ------------------------------------------------------------------ (a) table premises
def test_a_number_that_is_in_the_premise_is_not_corruption():
    result = g2c.premise_check(record([]), claim("Revenue was 1,117 million."), source=None)
    assert result["kind"] == "numbers_in_premise"


def test_a_missing_number_is_only_unchecked_without_the_source_page():
    result = g2c.premise_check(record([]), claim("Revenue was 9,999 million."), source=None)
    assert result == dict(kind="missing_source_unchecked", missing=["9999"])


def test_a_number_on_the_source_page_but_not_in_the_premise_was_lost_in_the_chunk():
    source = "Revenue 9,999 million for the year"
    assert g2c.premise_check(record([]), claim("Revenue was 9,999 million."), source)["kind"] == "missing_but_on_source_page"
    assert g2c.premise_check(record([]), claim("Revenue was 8,888 million."), source)["kind"] == "missing_and_not_on_source_page"


def test_claims_without_numbers_or_premises_are_classified_not_dropped():
    assert g2c.premise_check(record([]), claim("The company reports revenue."), None)["kind"] == "no_numbers"
    assert g2c.premise_check(record([]), claim("Revenue was 1,117.", ids=("gone",)), None)["kind"] == "no_premise_text"


def test_table_report_counts_only_rejected_factual_claims_on_table_questions(tmp_path):
    table = record([claim("Revenue was 1,117 million."), claim("Revenue was 7,777 million."),
                    claim("Section covers it", ctype="structural"), claim("fine", verdict="supported_single", nli=0.9)])
    other = record([claim("Revenue was 1,117 million.")], rid=2, sources=("text",))
    report = g2c.table_premise_report([table, other])
    assert report["questions"] == 1 and report["claims"] == 2
    assert report["counts"] == {"numbers_in_premise": 1, "missing_source_unchecked": 1}


def test_source_page_lookup_reads_the_pdf(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Revenue 7,777 million")
    doc.save(tmp_path / "doc.pdf")
    rec = record([claim("Revenue was 7,777 million.")])
    assert "7,777" in g2c.page_text(tmp_path, rec)
    assert g2c.page_text(tmp_path, dict(rec, doc_id="absent.pdf")) is None
    report = g2c.table_premise_report([rec], tmp_path)
    assert report["counts"] == {"missing_but_on_source_page": 1}
    assert "7777" in report["examples"][0]["missing"]


# ------------------------------------------------------------------ (b) captions
def test_caption_share_counts_gate2_abstentions_that_carry_caption_only_claims():
    gate2_decline = dict(abstained=True, reason="Could not produce a fully grounded answer ...")
    records = [record([], rid=1, labels={"caption_only_uncertified": 2}, **gate2_decline),
               record([], rid=2, labels={"not_supported": 1}, **gate2_decline),
               record([], rid=3, labels={"caption_only_uncertified": 1}, abstained=True,
                      reason="Insufficient coverage to answer this question."),       # a Gate 1 decline: not counted
               record([], rid=4, labels={"visually_verified": 1}, score=1.0)]
    share = g2c.caption_share(records)
    assert (share["gate2_abstentions"], share["with_caption_only"]) == (2, 1)
    assert share["claim_labels"]["caption_only_uncertified"] == 3


# ------------------------------------------------------------------ (c) NLI scores
def test_nli_distribution_separates_supported_rejected_and_provenance_blocked():
    claims = [claim("a", "supported_single", 0.97), claim("b", "supported_single", 0.52),
              claim("c", "not_supported", 0.45), claim("d", "not_supported", 0.41), claim("e", "not_supported", 0.02),
              claim("f", "caption_only_uncertified", 0.8), claim("g", "supported_presence", 1.0, ctype="structural"),
              claim("h", "not_supported", None)]
    d = g2c.nli_distribution([record(claims)])
    assert d["hist"]["supported"][9] == 1 and d["hist"]["supported"][5] == 1
    assert d["hist"]["not_supported"][4] == 2 and d["hist"]["not_supported"][0] == 1
    assert d["hist"]["caption_only"][8] == 1
    assert (d["rejected_total"], d["rejected_just_below"], d["supported_just_above"]) == (3, 2, 1)
    assert len(d["skipped"]) == 2                                   # the structural claim and the unscored one


def test_a_score_of_exactly_one_lands_in_the_top_bin():
    assert g2c.nli_distribution([record([claim("a", "supported_single", 1.0)])])["hist"]["supported"][9] == 1


# ------------------------------------------------------------------ command line
def test_cli_runs_on_records_and_tolerates_old_records_without_the_new_fields(tmp_path):
    import json
    old = {k: v for k, v in record([]).items() if k not in ("gate2", "context")}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(dict(name="demo", questions=[record([claim("Revenue was 1,117 million.")]), old])))
    out = subprocess.run([sys.executable, "scripts/audit/gate2_claims.py", str(path)], cwd=REPO,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "1 records lack gate2/context" in out.stdout and "(a) TABLE PREMISES" in out.stdout
    assert "(b) CAPTIONS" in out.stdout and "(c) NLI SCORES" in out.stdout
