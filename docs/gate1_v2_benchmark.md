# Gate 1 judge v2 vs v1 — real-index benchmark (tier-2, in-band subset)

Run on the Modal store (`veri-rag-mmlongbench`, 30 tier-2 documents), 2026-12-14, branch
`feature/gate1-judge-v2` (pipeline code == `final-c2` + the flag-gated v2 judge; nothing else in
`src/` differs). Both arms use the **C1 flag set** (`gate2_visual_verify` only, 2 critic iterations,
temperature 0 — production after the freeze). Thresholds untouched (0.05 / 0.15). The Volume was
never committed. Script: `eval_modal/gate1_judge_ab.py`; raw data: `eval_results/gate1_v2/`.

## Result in one paragraph

**v2 changed no Gate 1 verdict on any of the 8 in-band questions.** Both judges passed Q14, Q18 and
Q176 and declined the other five. Unlocked answerable questions: **0**. Broken: **0**. One
unanswerable question (Q18) was passed and answered — but identically under v1, so the flag did not
cause it; by your stated rule it is still listed as a blocker below. Net change on the 88: **0**.

## Step 1 — which questions can the judge affect

Full real path (`resolve_intent -> retrieve -> rerank -> check_coverage`, judge stubbed, every verdict
forced to abstain so nothing was generated). A question is in band iff `check_coverage` chose
`decision_path == "llm_escalation"`. All 88 reached Gate 1 exactly once.

| Gate 1 path | n |
|---|---|
| threshold_high (>= 0.15) | 61 |
| threshold_low (<= 0.05) | 19 |
| **llm_escalation (band)** | **8** |

In band: **Q14, Q18, Q23, Q55, Q88, Q152, Q176, Q192** (7 answerable, 1 unanswerable).
Edge sensitivity: Q123 sits at 0.1517 (just above the high threshold) and Q56/Q82/Q199 at
0.043–0.046 (just below the low one); a small retrieval wobble could move them into the band. Not
re-run.

## Step 3 — per-question table (one run per arm)

"Correct" = strict score > 0 for answerable, == 1 for unanswerable (the matrix convention).

| Q | Type | Gold | v1: Gate 1 -> outcome -> correct | v2: Gate 1 -> outcome -> correct | v2 quote (real chunk?) |
|---|---|---|---|---|---|
| 14 | answer (figure) | 4 | sufficient -> partial (pred "3") -> no | sufficient -> abstained at Gate 2 -> no | `Screenshot labels: "(Lufthansa.com Hour 3)", "(Lufthansa.com Hour 4.5)", "(Lufthansa.com Hour 24)".` — verbatim in chunk (a `figure_caption`, p13); lists **3** of the 4 instances, so it does not match gold |
| 18 | **decline** | Not answerable | sufficient -> partial (answers "Examples of generated reasoning programs by PROGRAMFC") -> **no** | identical -> **no** | `Figure 7: Examples of generated reasoning programs by PROGRAMFC.` — verbatim in chunk (2023.acl-long.386.pdf p16, text) |
| 23 | answer (multiple) | ['Fact Checker'] | insufficient -> abstained -> no | insufficient -> abstained -> no | — |
| 55 | answer (chart) | Leadership, Workforce and Infrastructure | insufficient -> abstained -> no | insufficient -> abstained -> no | — |
| 88 | answer (text) | Yes | insufficient -> abstained -> no | insufficient -> abstained -> no | — |
| 152 | answer (table) | 8489 | insufficient -> abstained -> no | insufficient -> abstained -> no | — |
| 176 | answer (text) | 514-312-0292 | sufficient -> partial (pred "Not answerable") -> no | sufficient -> partial (pred "Not answerable") -> no | `Fax: 514-312-0292` — verbatim in chunk (p14, text); **equals the gold answer** |
| 192 | answer (figure) | 3 | insufficient -> abstained -> no | insufficient -> abstained -> no | — |

Why the two answerable passes still score 0: Q176's answer text leads with the correct fax number,
but Gate 2 verified only unrelated facts (v1: contact block / attorneys; v2: "the phone number
appears in the document"), and a partial answer is scored from its verified facts, so the extractor
saw no number. Q14's claims were only caption-supported (`caption_only_uncertified`), so v1 kept a
partial with the wrong count 3 and v2 abstained — a Gate 2/generation difference under the *same*
Gate 1 verdict, i.e. run-to-run noise, not a judge effect.

## Step 4 — totals

- **ANSWERABLE UNLOCKED** (v1 abstained at Gate 1, v2 passed, scored correct): **0**. Cases where v1
  abstained and v2 passed at all: **0**.
- **Passed Gate 1 but still scored wrong:** answerable Q14 and Q176 (both arms, same verdict);
  unanswerable Q18 (both arms).
- **ANSWERABLE BROKEN:** **0** (v1 scored no answerable question in the band, so nothing could break).
- **UNANSWERABLE REGRESSIONS:** **1 by your literal definition — Q18, listed as a blocker.** Detail:
  - Question: "What is the title of the of the Figure 7?" (no document named; gold Not answerable).
  - v1 and v2 both judged it sufficient at max rerank 0.0875 and the pipeline answered with the
    Figure 7 caption from the PROGRAMFC paper (p16). The v2 quote is genuinely in the chunk, so the
    judge is not inventing anything; the pooled index simply contains *a* Figure 7.
  - **The v1 arm fails it too**, so this is not attributable to the flag. It does conflict with the
    freeze's "14/14 unanswerable" and with the earlier tier-2 records, where Q18 was declined at the
    same score (0.088) by the judge (`eval_results` volume files `tier2*_2026-11-0*.json`: insufficient
    -> abstained -> 1.0). The judge prompt was changed after those runs (commit `0833431`), and the
    per-question C1 records are lost, so I cannot tell whether C1 itself was already failing Q18 or
    whether the v1 judge is borderline and varies between runs. Treat Q18 as an open, pre-existing
    risk in the band rather than a v2 regression.
- **Net score on the 88:** tag-message baseline 26/88 (12/74 answerable + 14/14 unanswerable,
  0.295) **+ 0 unlocked − 0 broken = 26/88**. Caveat: this run's v1 arm scores Q18 wrong, so the
  current code on a full re-run would likely land at or below 25/88 before noise; v2 − v1 is 0
  either way. A full 88-question re-run was out of scope.

## Step 5 — quote grounding against the real chunk text

Every v2 "sufficient" verdict was re-checked offline from the captured raw judge response and the
store's `raw_text` for the judged chunks (not reconstructed pages):

| Q | grounded (whitespace/quote-normalised, the judge's own check) | exact verbatim substring |
|---|---|---|
| 14 | yes | yes |
| 18 | yes | yes |
| 176 | yes | yes |

No v2 response contained a `supports=true` entry whose quote failed grounding, and no declined
question had a dropped quote — **no invented quotes in this run.** Two notes on quality, separate
from grounding: Q14's quote is real but supports 3, not the gold 4; Q14's chunk is a model-written
caption, which Gate 2's provenance rule will not certify on its own (and did not).

## What this does and does not show

- At the current thresholds and the current (anti-hedging) v1 prompt, v1 already passes 3 of the 8
  band questions; the 0-of-8 behaviour measured earlier came from the old 0.5 threshold and prompt.
  Only Q23, Q55 and Q152 overlap with that earlier list.
- The five questions both judges decline (Q23, Q55, Q88, Q152, Q192) are ones where the retrieved
  text does not state the answer (blue background, page-9 title, CFCs/skin burn, EBITDA, figure
  count); v2's reasons say so explicitly. Nothing here suggests a missed answer in the chunks.
- Sample is 8 questions, one run per arm, no repeat to estimate noise; the earlier noise floor was
  ±2 on 74 answerable. Per-question differences below that (Q14's partial vs abstained) are not
  evidence about the judge.
- Design asymmetry: v2 judges the top 5 chunks, v1 sees all retrieved hits (8 under narrow
  retrieval). It did not matter for these 8, but it is a confound for any wider test.
- No threshold was changed or proposed.
