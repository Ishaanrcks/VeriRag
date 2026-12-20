"""scripts/audit/classify_failures.py: the failure classifier rebuilt from docs/benchmark_audit.md.

Three kinds of protection: (1) it must reproduce the audit's published pre-fix tier-1 numbers on
the committed tier-1 records, (2) every bucket is exercised by a synthetic record so a rule
change shows up here, (3) the committed results files must never be empty again (six were).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "audit" / "classify_failures.py"
RESULTS = REPO / "eval_results" / "results"
TIER1 = RESULTS / "mmlongbench_subset200_v1canonical_tier1_2026-10-31.json"

_spec = importlib.util.spec_from_file_location("classify_failures", SCRIPT)
clf = importlib.util.module_from_spec(_spec)
sys.modules["classify_failures"] = clf
_spec.loader.exec_module(clf)


def rec(**over) -> dict:
    """A minimal answerable, failed, non-abstained record with the gold page in context."""
    base = dict(id=1, doc_id="doc.pdf", expected_verdict="answer", score=0.0, evidence_pages=[3],
                retrieved=[dict(doc_name="doc.pdf", page=3)], abstained=False, abstention_reason=None,
                answer="The value is 12.", verified_facts=[], partial=False, pred="12",
                ground_truth="40", evidence_sources=["text"], group="text", cross_page=False,
                answer_format="Int")
    base.update(over)
    return base


# ------------------------------------------------------------------ every bucket
@pytest.mark.parametrize("label, record, bucket, gate", [
    ("answerable that scored", rec(score=1.0), "correct", None),
    ("unanswerable correctly declined", rec(expected_verdict="decline", score=1.0, evidence_pages=[]), "correct", None),
    ("unanswerable answered", rec(expected_verdict="decline", score=0.0, evidence_pages=[]), "unanswerable_wrong", None),
    ("no gold page in context", rec(retrieved=[dict(doc_name="doc.pdf", page=9)]), "a", None),
    ("gold page of ANOTHER document does not count", rec(retrieved=[dict(doc_name="other.pdf", page=3)]), "a", None),
    ("a retrieval miss outranks an abstention",
     rec(retrieved=[], abstained=True, abstention_reason="Insufficient coverage to answer this question."), "a", None),
    ("Gate 1 declined with the evidence present",
     rec(abstained=True, abstention_reason="Insufficient coverage to answer this question. ..."), "b", "gate1"),
    ("Gate 2 declined with the evidence present",
     rec(abstained=True, abstention_reason="Could not produce a fully grounded answer after 2 regeneration attempt(s)."), "b", "gate2"),
    ("partial answer: value in the raw answer, not in the verified facts",
     rec(partial=True, answer="The value is 40 [1].", verified_facts=["Something else."], pred="Not answerable"), "d", None),
    ("value in the answer prose, extracted wrongly", rec(answer="The value is 40.", pred="12"), "e", None),
    ("the gates passed and the model refused", rec(answer="The passages do not state it.", pred="Not answerable"), "c_soft", None),
    ("right evidence, wrong answer", rec(answer="The value is 12.", pred="12"), "c", None),
])
def test_bucket(label, record, bucket, gate):
    got = clf.classify(record)
    assert (got["bucket"], got["gate"]) == (bucket, gate), label


def test_value_in_verified_facts_is_a_format_problem_not_a_stripped_claim():
    record = rec(partial=True, answer="It is 40.", verified_facts=["The value is 40."], pred="12")
    assert clf.classify(record)["bucket"] == "e"


def test_visual_overlay_marks_chart_and_figure_evidence_in_any_bucket():
    assert clf.classify(rec(evidence_sources=["Chart"]))["visual"] is True
    assert clf.classify(rec(evidence_sources=["text", "figure"], score=1.0))["visual"] is True
    assert clf.classify(rec(evidence_sources=["table"]))["visual"] is False


def test_every_question_lands_in_exactly_one_bucket():
    records = [rec(id=i) for i in range(5)] + [rec(id=9, score=1.0)]
    summary = clf.summarise(records)
    assert sum(summary["buckets"].values()) == summary["n"] == 6


# ------------------------------------------------------------------ gold matching
def test_gold_matching_loose_and_strict():
    assert clf.contains_gold("4", "scores 43.04 on AR-LSAT")                 # loose: a substring
    assert not clf.contains_gold("4", "scores 43.04 on AR-LSAT", strict=True)  # strict: whole tokens only
    assert clf.contains_gold("4", "there were 4 of them", strict=True)
    assert clf.contains_gold("10314", "total of $10,314 million")             # thousands separators ignored
    assert clf.contains_gold("['Fact Checker']", "the Fact Checker module")   # a list literal is parsed
    assert not clf.contains_gold("['alpha', 'beta']", "only alpha appears")   # every list item is required
    assert clf.contains_gold("long multi word answer here ok", "a long multi word answer here, ok then")
    assert not clf.contains_gold("", "anything")


# ------------------------------------------------------------------ the audit's published numbers
def test_reproduces_the_audits_pre_fix_tier1_distribution():
    """docs/benchmark_audit.md section 0: n=36, 27 answerable failures."""
    summary = clf.summarise(json.loads(TIER1.read_text())["questions"])
    assert summary["buckets"] == {"correct": 9, "a": 5, "b": 12, "d": 0, "e": 3, "c_soft": 6, "c": 1,
                                  "unanswerable_wrong": 0}
    assert summary["gate_split"] == {"gate1": 10, "gate2": 2}
    assert (summary["failures"], summary["answerable_failures"], summary["visual_failures"]) == (27, 27, 11)


def test_reproduces_the_audits_tag_scores_and_retrieval_numbers():
    summary = clf.summarise(json.loads(TIER1.read_text())["questions"])
    groups = {t: (c, n) for t, c, n in summary["by_group"]}
    for tag, expected in dict(unanswerable=(6, 6), table=(2, 9), layout=(1, 2), multiple=(0, 8), figure=(0, 4),
                              text=(0, 4), chart=(0, 2)).items():
        assert groups[tag] == expected, tag
    hops = {t: (c, n) for t, c, n in summary["by_hops"]}
    assert hops == {"single-page": (2, 18), "cross-page": (1, 12), "unanswerable": (6, 6)}
    fmt = {t: (c, n) for t, c, n in summary["by_format"]}
    assert (fmt["Int"], fmt["Float"], fmt["Str"], fmt["List"]) == ((1, 9), (0, 8), (1, 7), (1, 6))
    recall = summary["recall"]
    assert (recall["n"], recall["gold_doc"], recall["any_page"]["@all"]) == (30, 30, 25)   # gold doc 30/30, 83%


# ------------------------------------------------------------------ the committed records
def test_no_committed_results_file_is_empty():
    """Six results files were committed as 0 bytes and the data was nearly lost."""
    empty = [p.name for p in RESULTS.glob("*.json") if p.stat().st_size == 0]
    assert not empty, f"0-byte results files: {empty}"


@pytest.mark.parametrize("run, answerable, unanswerable", [
    ("tier2_2026-11-01", 7, 12),
    ("tier2-v2_2026-11-02", 5, 14),
    ("tier1-v2_2026-10-31", 4, 6),
])
def test_recovered_runs_keep_their_headline_scores(run, answerable, unanswerable):
    """Pins the records recovered from the Modal volume so an overwrite is noticed."""
    records = json.loads((RESULTS / f"mmlongbench_subset200_v1canonical_{run}.json").read_text())["questions"]
    summary = clf.summarise(records)
    assert summary["n"] == len(records) and sum(summary["buckets"].values()) == len(records)
    answered = sum(1 for r in records if r["expected_verdict"] == "answer" and r["score"] > 0)
    declined = sum(1 for r in records if r["expected_verdict"] == "decline" and r["score"] == 1.0)
    assert (answered, declined) == (answerable, unanswerable)


# ------------------------------------------------------------------ the command line
def test_cli_runs_from_the_repo_root_and_writes_json(tmp_path):
    out = tmp_path / "summary.json"
    result = subprocess.run([sys.executable, "scripts/audit/classify_failures.py", str(TIER1), "--json", str(out)],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "(a) retrieval miss" in result.stdout and "(b) false abstention  (Gate 1: 10, Gate 2: 2)" in result.stdout
    assert json.loads(out.read_text())["buckets"]["b"] == 12


def test_cli_rejects_a_file_without_questions(tmp_path):
    bad = tmp_path / "not_results.json"
    bad.write_text("{}")
    result = subprocess.run([sys.executable, "scripts/audit/classify_failures.py", str(bad)],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0 and "no 'questions'" in result.stderr
