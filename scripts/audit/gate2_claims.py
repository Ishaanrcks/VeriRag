#!/usr/bin/env python3
"""What Gate 2 saw and decided, claim by claim, from records that carry the ``gate2`` and ``context`` fields.

    python scripts/audit/gate2_claims.py eval_results/matrix/records_C1.json
    python scripts/audit/gate2_claims.py records_C1.json --compare tier2.json tier2-v2.json \
        --docs-dir /path/to/pdfs --examples 6

Answers three questions (records need ``gate2`` and ``context``, written by eval_modal/record_context.py):

 (a) TABLE PREMISES. For every claim Gate 2 rejected on a question whose gold evidence is a table: do the
     numbers in the claim appear in the text Gate 2's NLI was actually given (the chunks the claim was
     checked against)? A number missing from the premise is then looked up on the gold source page (needs
     ``--docs-dir`` with the PDFs): present on the page but not in the premise means the value was lost or
     garbled on the way into the chunk; absent from both means it was derived or invented.
 (b) CAPTIONS. Share of Gate 2 abstentions whose claims include ``caption_only_uncertified``.
 (c) NLI SCORES. Distribution of the entailment probability for supported vs not_supported claims, and how
     many sit just below the threshold.

``nli_score`` is an entailment probability only for ``claim_type == "factual"``; for structural checks the
pipeline reuses the field for a token-overlap fraction, so only factual claims enter the distribution.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classify_failures as clf  # noqa: E402

THRESHOLD = 0.5
NLI_SUPPORTED = {"supported_single", "supported_combination"}
NLI_REJECTED = {"not_supported", "external_unsupported"}
NLI_CLEARED_BUT_BLOCKED = {"caption_only_uncertified"}   # cleared the threshold, blocked by provenance
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?")


# --------------------------------------------------------------------------- numbers and premises
def numbers(text: str) -> set[str]:
    """Comparable numeric tokens in ``text``: separators removed, years and single digits ignored."""
    out = set()
    for raw in _NUMBER_RE.findall(text or ""):
        token = raw.replace(",", "")
        digits = token.replace(".", "")
        if len(digits) < 2 or (token.isdigit() and 1900 <= int(token) <= 2100):
            continue
        out.add(token)
    return out


def premises(record: dict, claim: dict) -> list[str]:
    """The chunk texts the claim was checked against (those that are in the stored context)."""
    by_id = {c["chunk_id"]: c["text"] for c in (record.get("context") or {}).get("chunks", [])}
    return [by_id[i] for i in claim.get("evidence_chunk_ids", []) if i in by_id]


def page_text(docs_dir: Path | None, record: dict) -> str | None:
    """Raw text of the gold evidence pages from the source PDF, or None when it cannot be read."""
    if docs_dir is None:
        return None
    pdf = docs_dir / record["doc_id"]
    if not pdf.exists():
        return None
    try:
        import pymupdf
    except ImportError:
        return None
    with pymupdf.open(pdf) as doc:
        return "\n".join(doc[p - 1].get_text() for p in (record.get("evidence_pages") or [])
                         if 1 <= p <= doc.page_count)


def premise_check(record: dict, claim: dict, source: str | None) -> dict:
    """Classify one rejected claim by what its premises contain."""
    wanted = numbers(claim["text"])
    texts = premises(record, claim)
    if not texts:
        return dict(kind="no_premise_text", missing=[])
    if not wanted:
        return dict(kind="no_numbers", missing=[])
    have = numbers(" ".join(texts))
    missing = sorted(wanted - have)
    if not missing:
        return dict(kind="numbers_in_premise", missing=[])
    if source is None:
        return dict(kind="missing_source_unchecked", missing=missing)
    on_page = {n for n in missing if n in numbers(source)}
    kind = "missing_but_on_source_page" if on_page else "missing_and_not_on_source_page"
    return dict(kind=kind, missing=missing, on_page=sorted(on_page))


def best_line(texts: list[str], claim_text: str) -> str:
    """The premise line sharing the most words with the claim (for quoting an example)."""
    words = set(re.findall(r"[a-z]{4,}", claim_text.lower()))
    lines = [ln.strip() for t in texts for ln in t.splitlines() if ln.strip()]
    return max(lines, key=lambda ln: len(words & set(re.findall(r"[a-z]{4,}", ln.lower()))), default="")[:300]


def table_premise_report(records: list[dict], docs_dir: Path | None = None) -> dict:
    counts: collections.Counter = collections.Counter()
    examples: list[dict] = []
    questions = 0
    for rec in records:
        sources = {str(s).lower() for s in (rec.get("evidence_sources") or [])}
        if rec["expected_verdict"] != "answer" or "table" not in sources:
            continue
        rejected = [c for c in (rec.get("gate2") or {}).get("final", [])
                    if c["verdict"] in NLI_REJECTED and c["claim_type"] == "factual"]
        if not rejected:
            continue
        questions += 1
        source = page_text(docs_dir, rec)
        for claim in rejected:
            result = premise_check(rec, claim, source)
            counts[result["kind"]] += 1
            if result["kind"] in ("missing_but_on_source_page", "missing_and_not_on_source_page", "numbers_in_premise"):
                examples.append(dict(id=rec["id"], kind=result["kind"], claim=claim["text"], missing=result["missing"],
                                     nli=claim["nli_score"], premise_line=best_line(premises(rec, claim), claim["text"]),
                                     source_line=next((ln.strip() for ln in (source or "").splitlines()
                                                       if any(n in ln.replace(",", "") for n in result.get("on_page", []))), "")))
    return dict(questions=questions, claims=sum(counts.values()), counts=dict(counts), examples=examples)


# --------------------------------------------------------------------------- captions
def caption_share(records: list[dict]) -> dict:
    declines = [r for r in records if r["expected_verdict"] == "answer" and r["score"] == 0
                and (c := clf.classify(r))["bucket"] == "b" and c["gate"] == "gate2"]
    with_caption = [r for r in declines if (r.get("gate2_labels") or {}).get("caption_only_uncertified", 0) > 0]
    labels: collections.Counter = collections.Counter()
    for r in records:
        labels.update(r.get("gate2_labels") or {})
    checks = collections.Counter(c.get("verdict") for r in records for c in (r.get("visual_checks") or []))
    return dict(gate2_abstentions=len(declines), with_caption_only=len(with_caption),
                visual_checks=dict(checks), claim_labels={k: labels[k] for k in
                    ("caption_only_uncertified", "visually_verified", "supported_single", "not_supported") if k in labels})


# --------------------------------------------------------------------------- NLI scores
def nli_distribution(records: list[dict], threshold: float = THRESHOLD) -> dict:
    bins = [round(i / 10, 1) for i in range(10)]
    hist = {name: [0] * 10 for name in ("supported", "not_supported", "caption_only")}
    skipped = collections.Counter()
    for rec in records:
        for claim in (rec.get("gate2") or {}).get("final", []):
            if claim["claim_type"] != "factual":
                skipped["not a factual claim (score is not an entailment probability)"] += 1
                continue
            if claim["nli_score"] is None:
                skipped["no score (no resolvable evidence)"] += 1
                continue
            group = ("supported" if claim["verdict"] in NLI_SUPPORTED else "not_supported" if claim["verdict"] in NLI_REJECTED
                     else "caption_only" if claim["verdict"] in NLI_CLEARED_BUT_BLOCKED else None)
            if group is None:
                skipped[f"verdict {claim['verdict']} is not an NLI outcome"] += 1
                continue
            hist[group][min(int(claim["nli_score"] * 10), 9)] += 1
    rejected = hist["not_supported"]
    just_below = rejected[int(threshold * 10) - 1]
    return dict(bins=bins, hist=hist, threshold=threshold, skipped=dict(skipped),
                rejected_total=sum(rejected), rejected_just_below=just_below,
                rejected_0_3_to_0_5=sum(rejected[3:5]), rejected_at_or_below_0_1=rejected[0],
                supported_just_above=hist["supported"][int(threshold * 10)])


# --------------------------------------------------------------------------- report
def render(records: list[dict], name: str, docs_dir: Path | None, compare: list[tuple[str, list[dict]]], examples: int) -> str:
    out = [f"{name}  (n={len(records)})", ""]
    missing = [r["id"] for r in records if "gate2" not in r or "context" not in r]
    if missing:
        out.append(f"NOTE: {len(missing)} records lack gate2/context (an older run); sections (a) and (c) use the rest.\n")

    out.append("(b) CAPTIONS: Gate 2 abstentions that carry caption_only_uncertified")
    for label, recs in [(name, records), *compare]:
        c = caption_share(recs)
        out.append(f"  {label:34} {c['with_caption_only']:>3} of {c['gate2_abstentions']:>3} Gate 2 abstentions   "
                   f"claim labels {c['claim_labels']}   visual checks {c['visual_checks']}")

    d = nli_distribution(records)
    out.append(f"\n(c) NLI SCORES (factual claims, final attempt), threshold {d['threshold']}")
    out.append(f"  {'bin':>9} {'supported':>10} {'not_supported':>14} {'caption_only':>13}")
    for i, b in enumerate(d["bins"]):
        out.append(f"  {b:>4.1f}-{b + 0.1:<4.1f} {d['hist']['supported'][i]:>10} {d['hist']['not_supported'][i]:>14} {d['hist']['caption_only'][i]:>13}")
    out.append(f"  not_supported total {d['rejected_total']}: just below the threshold [0.4,0.5) = {d['rejected_just_below']}, "
               f"[0.3,0.5) = {d['rejected_0_3_to_0_5']}, at or below 0.1 = {d['rejected_at_or_below_0_1']}")
    out.append(f"  skipped: {d['skipped']}")

    t = table_premise_report(records, docs_dir)
    out.append(f"\n(a) TABLE PREMISES: {t['claims']} rejected factual claims on {t['questions']} table-evidence questions"
               + ("" if docs_dir else "   [no --docs-dir: missing numbers are not looked up on the source page]"))
    for kind, n in sorted(t["counts"].items(), key=lambda kv: -kv[1]):
        out.append(f"  {kind:34} {n:>3}")
    shown = 0
    for kind in ("missing_but_on_source_page", "missing_and_not_on_source_page", "numbers_in_premise"):
        for ex in [e for e in t["examples"] if e["kind"] == kind][:max(0, examples)]:
            shown += 1
            out.append(f"\n  [{kind}] Q{ex['id']} nli={ex['nli']}\n    claim:   {ex['claim']}\n    missing: {ex['missing']}"
                       f"\n    premise: {ex['premise_line']}" + (f"\n    source:  {ex['source_line']}" if ex["source_line"] else ""))
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--compare", type=Path, nargs="*", default=[], help="other results JSONs, for the caption share only")
    parser.add_argument("--docs-dir", type=Path, help="directory of the source PDFs (named by doc_id)")
    parser.add_argument("--examples", type=int, default=3, help="examples to quote per class")
    args = parser.parse_args(argv)
    records, name = clf.load_records(args.results)
    compare = [(clf.load_records(p)[1], clf.load_records(p)[0]) for p in args.compare]
    print(render(records, name, args.docs_dir, compare, args.examples))
    return 0


if __name__ == "__main__":
    sys.exit(main())
