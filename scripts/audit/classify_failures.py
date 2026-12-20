#!/usr/bin/env python3
"""Bucket every failed question of an MMLongBench results JSON by WHY it failed.

    python scripts/audit/classify_failures.py eval_results/results/<run>.json
    python scripts/audit/classify_failures.py <run>.json --json out.json

Rebuilt from the bucketing documented in docs/benchmark_audit.md, section 0 (the original script
lived in a scratch directory and was lost). Pure standard library; run it from the repo root.

A question is CORRECT when it scored (answerable: strict score > 0; unanswerable: exactly 1.0).
Every other answerable question lands in exactly ONE bucket, tested in this order:

  (a)  retrieval miss               no gold evidence page is in the final context
  (b)  false abstention             a gold page IS in context but the pipeline declined
                                    (split into Gate 1 / Gate 2 by the abstention text)
  (d)  Gate 2 stripped a correct claim
                                    a PARTIAL answer whose raw text contains the gold value
                                    while the verified facts do not
  (e)  format/extraction mismatch   the gold value is present in the answer prose but the
                                    extracted answer is wrong
  (c') generated soft refusal       the gates passed and the model's answer was extracted as
                                    "Not answerable"
  (c)  generation error             anything left: right evidence, wrong answer

An unanswerable question that did not score is "unanswerable answered wrongly".

(f) multimodal gap is not a bucket of its own: it hides inside the others (the audit says so),
so it is reported as an overlay, `touches_visual`: the question's gold evidence is a chart or
figure. "Gold present" is deliberately loose, as in the original: a single-token gold value
counts if it is a substring of the answer, a multi-token one if >= 80% of its tokens are.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import re
import sys
from pathlib import Path

BUCKET_ORDER = ["correct", "a", "b", "d", "e", "c_soft", "c", "unanswerable_wrong"]
BUCKET_LABEL = {
    "correct": "CORRECT",
    "a": "(a) retrieval miss",
    "b": "(b) false abstention",
    "d": "(d) Gate 2 stripped a correct claim",
    "e": "(e) format/extraction mismatch",
    "c_soft": "(c') generated soft refusal",
    "c": "(c) generation error",
    "unanswerable_wrong": "unanswerable answered wrongly",
}
VISUAL_SOURCES = {"chart", "figure", "image"}
TOKEN_OVERLAP = 0.8
RECALL_KS = (1, 3, 5, 8)


# --------------------------------------------------------------------------- matching helpers
def _norm(text) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", str(text).lower())      # 10,314 -> 10314
    return re.sub(r"[^a-z0-9.]+", " ", text).strip(" .")


def gold_items(ground_truth) -> list[str]:
    """The gold answer as a list of normalised items ("['a', 'b']" -> two items)."""
    raw = ground_truth
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            parsed = ast.literal_eval(raw)
            raw = parsed if isinstance(parsed, (list, tuple)) else [raw]
        except (ValueError, SyntaxError):
            raw = [raw]
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    return [n for n in (_norm(i) for i in items) if n]


def contains_gold(ground_truth, text: str, strict: bool = False) -> bool:
    """Containment of every gold item in ``text`` (see the module docstring).

    ``strict`` makes a single-token gold value match only as a WHOLE token, so "4" no longer
    matches inside "43.04" or "Hour 4.5". The classifier's buckets use the loose form (as the
    original did); ``strict`` bounds how many matches are accidental.
    """
    items = gold_items(ground_truth)
    if not items:
        return False
    haystack = _norm(text)
    words = set(haystack.split())
    for item in items:
        tokens = item.split()
        if len(tokens) <= 1:
            present = (item in words) if strict else (item in haystack)
        else:
            present = sum(t in words for t in tokens) / len(tokens) >= TOKEN_OVERLAP
        if not present:
            return False
    return True


def gold_pages(record: dict) -> set[tuple[str, int]]:
    return {(record["doc_id"], page) for page in (record.get("evidence_pages") or [])}


def retrieved_pages(record: dict) -> list[tuple[str, int]]:
    """(doc, page) of the final context, in rank order."""
    return [(r.get("doc_name"), r.get("page")) for r in (record.get("retrieved") or [])]


def touches_visual(record: dict) -> bool:
    return bool(VISUAL_SOURCES & {str(s).lower() for s in (record.get("evidence_sources") or [])})


# --------------------------------------------------------------------------- classification
def classify(record: dict) -> dict:
    """{"bucket": key, "gate": "gate1"|"gate2"|None, "visual": bool} for one question."""
    visual = touches_visual(record)
    if record["expected_verdict"] == "decline":
        return dict(bucket="correct" if record["score"] == 1.0 else "unanswerable_wrong", gate=None, visual=visual)
    if record["score"] > 0:
        return dict(bucket="correct", gate=None, visual=visual)

    gold = gold_pages(record)
    if gold and not (gold & set(retrieved_pages(record))):
        return dict(bucket="a", gate=None, visual=visual)

    if record.get("abstained"):
        reason = (record.get("abstention_reason") or "").lstrip()
        gate = "gate1" if reason.startswith("Insufficient coverage") else "gate2"
        return dict(bucket="b", gate=gate, visual=visual)

    answer = record.get("answer") or ""
    facts = "\n".join(record.get("verified_facts") or [])
    in_answer = contains_gold(record["ground_truth"], answer)
    if record.get("partial") and in_answer and not contains_gold(record["ground_truth"], facts):
        return dict(bucket="d", gate=None, visual=visual)
    if in_answer:
        return dict(bucket="e", gate=None, visual=visual)
    if "not answerable" in str(record.get("pred", "")).lower():
        return dict(bucket="c_soft", gate=None, visual=visual)
    return dict(bucket="c", gate=None, visual=visual)


# --------------------------------------------------------------------------- summary
def _pct(n: int, d: int) -> str:
    return f"{100 * n / d:5.1f}%" if d else "    -"


def _tag_table(records, results, key) -> list[tuple[str, int, int]]:
    """(tag, correct, total) per value of ``key(record)`` (a str or list of str)."""
    counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for rec, res in zip(records, results):
        tags = key(rec)
        for tag in tags if isinstance(tags, (list, tuple, set)) else [tags]:
            counts[str(tag)][1] += 1
            counts[str(tag)][0] += res["bucket"] == "correct"
    return sorted((t, c, n) for t, (c, n) in counts.items())


def retrieval_recall(records: list[dict]) -> dict:
    """Gold-evidence recall into the final context, over answerable questions that name gold pages."""
    rows = [r for r in records if r["expected_verdict"] == "answer" and gold_pages(r)]
    out = dict(n=len(rows), gold_doc=0, any_page={}, all_pages={})
    for k in (*RECALL_KS, None):
        any_hit = all_hit = 0
        for r in rows:
            got = set(retrieved_pages(r)[:k] if k else retrieved_pages(r))
            gold = gold_pages(r)
            any_hit += bool(gold & got)
            all_hit += gold <= got
        label = f"@{k}" if k else "@all"
        out["any_page"][label] = any_hit
        out["all_pages"][label] = all_hit
    out["gold_doc"] = sum(any(d == r["doc_id"] for d, _ in retrieved_pages(r)) for r in rows)
    return out


def summarise(records: list[dict]) -> dict:
    results = [classify(r) for r in records]
    buckets = collections.Counter(r["bucket"] for r in results)
    gates = collections.Counter(r["gate"] for r in results if r["bucket"] == "b")
    failures = [(rec, res) for rec, res in zip(records, results) if res["bucket"] not in ("correct",)]
    answerable_failures = [res for _, res in failures if res["bucket"] != "unanswerable_wrong"]
    visual = collections.Counter(res["bucket"] for _, res in failures if res["visual"])
    # Gate 2 declined an answerable question: was the CORRECT value inside the claims it declined?
    declined = [rec for rec, res in zip(records, results) if res["bucket"] == "b" and res["gate"] == "gate2"]
    gate2_gold = dict(
        of=len(declined),
        loose=sum(contains_gold(r["ground_truth"], r.get("abstention_reason") or "") for r in declined),
        strict=sum(contains_gold(r["ground_truth"], r.get("abstention_reason") or "", strict=True) for r in declined),
        ids_strict=[r["id"] for r in declined if contains_gold(r["ground_truth"], r.get("abstention_reason") or "", strict=True)],
    )
    return dict(
        n=len(records),
        buckets={b: buckets.get(b, 0) for b in BUCKET_ORDER},
        gate_split={"gate1": gates.get("gate1", 0), "gate2": gates.get("gate2", 0)},
        failures=len(failures), answerable_failures=len(answerable_failures),
        visual_failures=sum(visual.values()), visual_by_bucket={b: visual.get(b, 0) for b in BUCKET_ORDER},
        by_group=_tag_table(records, results, lambda r: r.get("group", "?")),
        by_hops=_tag_table(records, results, lambda r: "unanswerable" if r["expected_verdict"] == "decline"
                           else ("cross-page" if r.get("cross_page") else "single-page")),
        by_format=_tag_table(records, results, lambda r: r.get("answer_format", "?")),
        by_evidence=_tag_table(records, results, lambda r: [s.lower() for s in (r.get("evidence_sources") or ["(none)"])]),
        recall=retrieval_recall(records), gate2_declined_gold=gate2_gold,
        per_question={r["id"]: res for r, res in zip(records, results)},
    )


def render(s: dict, title: str) -> str:
    n, fails, ans_fails = s["n"], s["failures"], s["answerable_failures"]
    out = [f"{title}  (n={n})", ""]
    out.append(f"{'bucket':44}{'n':>4}  {'% of ' + str(n):>9}  {'% of ' + str(ans_fails) + ' ans. failures':>24}")
    for key in BUCKET_ORDER:
        c = s["buckets"][key]
        label = BUCKET_LABEL[key]
        if key == "b":
            label += f"  (Gate 1: {s['gate_split']['gate1']}, Gate 2: {s['gate_split']['gate2']})"
        in_fail = "" if key in ("correct", "unanswerable_wrong") else _pct(c, ans_fails)
        out.append(f"{label:44}{c:>4}  {_pct(c, n):>9}  {in_fail:>24}")
    out.append(f"\nfailures touching chart/figure evidence (overlay (f)): {s['visual_failures']} of {fails}; "
               f"by bucket {{{', '.join(f'{k}: {v}' for k, v in s['visual_by_bucket'].items() if v)}}}")
    for title_, rows in (("by group", s["by_group"]), ("by hops", s["by_hops"]), ("by answer format", s["by_format"]),
                         ("by evidence source (a question can have several)", s["by_evidence"])):
        out.append(f"\n{title_} (correct/total):  " + " | ".join(f"{t} {c}/{m}" for t, c, m in rows))
    g = s["gate2_declined_gold"]
    out.append(f"\nGate 2 false abstentions whose DECLINED claims contain the correct value: "
               f"{g['strict']} of {g['of']} (whole-token match; {g['loose']} with the looser substring match)")
    rc = s["recall"]
    out.append(f"\ngold-evidence recall into the final context (answerable with gold pages, n={rc['n']}):")
    out.append(f"  gold document retrieved at all: {rc['gold_doc']}/{rc['n']}")
    for k in rc["any_page"]:
        out.append(f"  recall {k:5}  >=1 gold page {rc['any_page'][k]:>3}/{rc['n']} ({_pct(rc['any_page'][k], rc['n']).strip()})"
                   f"   all gold pages {rc['all_pages'][k]:>3}/{rc['n']} ({_pct(rc['all_pages'][k], rc['n']).strip()})")
    return "\n".join(out)


def load_records(path: Path) -> tuple[list[dict], str]:
    payload = json.loads(path.read_text())
    if "questions" not in payload:
        raise SystemExit(f"{path} has no 'questions' list; pass a results JSON from run_mmlongbench_benchmark")
    return payload["questions"], payload.get("name", path.stem)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="a results JSON (the 'questions' list is read)")
    parser.add_argument("--json", type=Path, help="also write the summary (with per-question buckets) here")
    args = parser.parse_args(argv)
    records, name = load_records(args.results)
    summary = summarise(records)
    print(render(summary, name))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, default=list))
    return 0


if __name__ == "__main__":
    sys.exit(main())
