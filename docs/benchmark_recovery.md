# Benchmark record recovery and the post-fix failure analysis

Branch `feature/eval-recovery`, 2026-12-20. Nothing was re-run; every number below is computed from
files in this repo (named inline). `src/` and the `final-c2` tag are untouched.

## 1. What exists on the Modal volume (`veri-rag-mmlongbench`)

| Path | Contents |
|---|---|
| `results/` | 12 files = 4 runs x (`.json`, `.md`, `_PARTIAL.json`), 4.5 KB to 389 KB each, none empty |
| `mmlongbench/` | the store, not run output: `metrics.db` (266 KB), `ingest_log.json`, `tiers.json`, `bm25_corpus.jsonl` (2.8 MB), `docs/`, `images/`, `chroma/` |
| `demo_store/`, `_health/` | one 1-byte and one 39-byte file |

The four runs: `tier1` (2026-10-31), `tier1-v2` (2026-10-31), `tier2` (2026-11-01), `tier2-v2` (2026-11-02).

## 2. Recovered, and what is gone

**Recovered** (into `eval_results/results/`): all 12 `results/` files. Six repo copies were 0 bytes
(tier1-v2 x3, tier2 x3) and are replaced; three tier2-v2 files were not in the repo at all; three tier1
files were already identical. Also `mmlongbench/metrics.db`, downloaded to `eval_results/volume_snapshot/` but **not committed**: `*.db` is
gitignored by project policy, and the authoritative copy stays on the volume.

**The recovered tier-2 runs are not the `final-c2` baseline.** They are the earlier, pre-freeze runs:

| Run | Answerable | Unanswerable | Strict | Flags recorded | Visual checks |
|---|---|---|---|---|---|
| tier2 (11-01) | 7/74 | 12/14 | 19/88 = 0.216 | none | none |
| tier2-v2 (11-02) | 5/74 | 14/14 | 19/88 = 0.216 | none | none |
| `final-c2` tag message (config C1) | 12/74 | 14/14 | 26/88 = 0.295 | `gate2_visual_verify` | yes |

They carry no `flags` field and no `visual_checks`, so they predate the visual-verification change that
produced the 12/74. Both used the post-fix Gate 1 threshold (0.15: they contain `threshold_high`
verdicts scoring 0.15 to 0.5, which 0.5 would not allow) and have identical retrieval and Gate 1 paths
(61 / 19 / 8), so they differ only downstream of Gate 1.

**NOT recoverable, and not reconstructed:**

* The per-question records of **C1 and C2 (the `final-c2` result)** and of every other matrix config
  (M0, M1a, M1b, W0, W1*, LOO-*, R2, P3, PC). `run_matrix.py` wrote them to `/tmp/claude-501/matrix/`,
  which was cleaned. Searched and found nothing: the Modal volume; Modal's app history (empty); the
  local session logs (no record rows; the earliest log is from 2026-11-04, after the matrix runs).
* Only their headlines survive, from the `final-c2` tag message: C1 and C2 12/74 answerable and 14/14
  unanswerable; M0 8/74 and W0 6/74 (two identical configs, the noise floor).

**`metrics.db`** has 553 per-query rows (query, outcome, regenerations, latency, cost, per-node timings)
across 10-31 (72), 11-01 (88), 11-02 (249), 11-03 (48), 12-14 (96). It has no scores or answers, and its
rows carry no run or config label, so it cannot rebuild the correctness of any matrix run. It is useful
for timing only.

## 3. The classifier

`scripts/audit/classify_failures.py` (stdlib only; `python scripts/audit/classify_failures.py <results.json>`).
Rebuilt from the audit's section 0 and validated by reproducing its published pre-fix tier-1 numbers:

| | Audit | Rebuilt |
|---|---|---|
| CORRECT / (a) / (b) / (c') / (e) / (c) / (d) | 9 / 5 / 12 / 6 / 3 / 1 / 0 | 9 / 5 / 12 / 6 / 3 / 1 / 0 |
| (b) Gate 1 / Gate 2 | 10 / 2 | 10 / 2 |
| failures touching chart/figure | 11 of 27 | 11 of 27 |
| tag scores, hops, formats, gold doc 30/30, >=1 page 83% | as published | identical |

One difference: the audit says 5 of 6 soft refusals touch chart/figure evidence; the rebuild says 6 of 6
(the total of 11 matches). The original script is gone, so that one attribution cannot be resolved.
The audit gave only a loose description of the rules, so the exact original rules are inferred: they
reproduce every published number, but a rule that agrees on 36 questions can still differ elsewhere.
`tests/test_classify_failures.py` pins the published numbers and each bucket.

Added beyond the audit: a count of Gate 2 abstentions whose *declined claims contain the correct value*.

## 4. Pre-fix tier-1 beside the post-fix tier-2 runs

Percentages are of answerable failures (27, 67, 69). Both tier-2 runs are pre-visual-verification.

| Bucket | tier-1 pre-fix (n=36) | tier-2 11-01 (n=88) | tier-2-v2 11-02 (n=88) |
|---|---|---|---|
| CORRECT | 9 (25.0% of n) | 19 (21.6%) | 19 (21.6%) |
| (a) retrieval miss | 5 (18.5%) | 19 (28.4%) | 19 (27.5%) |
| (b) false abstention | 12 (44.4%) | 32 (47.8%) | 31 (44.9%) |
| &nbsp;&nbsp;Gate 1 / Gate 2 | 10 / 2 | 12 / 20 | 13 / 18 |
| (d) Gate 2 stripped a correct claim | 0 | 0 | 3 (4.3%) |
| (e) format/extraction mismatch | 3 (11.1%) | 7 (10.4%) | 4 (5.8%) |
| (c') generated soft refusal | 6 (22.2%) | 5 (7.5%) | 8 (11.6%) |
| (c) generation error | 1 (3.7%) | 4 (6.0%) | 4 (5.8%) |
| unanswerable answered wrongly | 0 | 2 (Q75, Q195) | 0 |
| failures touching chart/figure | 11 of 27 (41%) | 39 of 69 (57%) | 39 of 69 (57%) |

By tag (correct/total):

| | tier-1 | tier-2 11-01 | tier-2-v2 11-02 |
|---|---|---|---|
| text | 0/4 | 2/12 | 0/12 |
| table | 2/9 | 2/14 | 2/14 |
| chart | 0/2 | 0/9 | 0/9 |
| figure | 0/4 | 0/18 | 0/18 |
| layout | 1/2 | 1/3 | 1/3 |
| multiple | 0/8 | 2/17 | 2/17 |
| unanswerable | 6/6 | 12/14 | 14/14 |
| single-page / cross-page | 2/18, 1/12 | 4/44, 3/30 | 2/44, 3/30 |

Gold-evidence recall into the final context (answerable questions with gold pages):

| | tier-1 (n=30, 10 docs) | tier-2 (n=74, 30 docs) |
|---|---|---|
| gold document retrieved | 30/30 | 65/74 (87.8%) |
| >= 1 gold page | 25/30 (83.3%) | 55/74 (74.3%) |
| all gold pages | 21/30 (70.0%) | 44/74 (59.5%) |
| recall@1 / @3 / @5 (>= 1 page) | 40% / 73% / 77% | 44.6% / 63.5% / 67.6% |

The same 30 tier-1 questions retrieved in the larger pool: gold doc 29/30, >= 1 page 23/30 (was 25/30),
all pages 19/30 (was 21/30). So part of the drop is the pool tripling, and the other part is that the 44
new questions are harder (doc 36/44, >= 1 page 32/44).

Gate 2 false abstentions, what they declined: **10 of 20 and 12 of 18 contained the correct value** in the
declined claims (whole-token match; 11 and 13 by substring). 19 of 20 and 17 of 18 contained a
`caption_only_uncertified` claim, and 16 and 14 had chart/figure gold evidence. Gate 1 false abstentions
(12 and 13): 9 and 9 were `threshold_low` and only 3 and 4 were the LLM judge.

**Noise.** The two tier-2 runs have identical retrieval and Gate 1 yet 14 of 88 questions land in a
different bucket (74 of 88 the same). Four questions changed correctness: the answerable Q167 and Q176
were right only on 11-01 (both `partial` there, `abstained` on 11-02), and the unanswerable Q75 and Q195
were right only on 11-02. Individual bucket counts move by 2 to 4 between identical-config runs, so differences of that
size are not findings.

## 5. What the larger post-fix sample says about the audit's conclusions

| Audit conclusion (section 0) | Verdict | Evidence |
|---|---|---|
| False abstention is the #1 bucket (44%) | **CONFIRMED**, but its composition inverted | 47.8% and 44.9%. Gate 1 was 10 of 12 pre-fix; it is now 12 of 32 and 13 of 31 and Gate 2 is the majority (20 and 18). The threshold fix moved the problem; it did not remove it |
| Retrieval misses are the smallest major bucket (19%) | **REFUTED** | 28.4% and 27.5%, the second-largest bucket and bigger than (c'), (e) and (c). Gold doc 88% (not 100%), >= 1 page 74% (not 83%), partly pool size, partly harder questions |
| 41% of failures touch chart/figure evidence | **CONFIRMED, stronger** | 57%; chart 0/9 and figure 0/18 by tag (0/12 and 1/28 by evidence source) |
| (c') generated soft refusals are a major bucket (22%) | **CHANGED** | 7.5% and 11.6%; the two runs differ by 3, so treat as "smaller", not a precise figure. The anti-hedging prompt and threshold fix sit between these runs |
| (e) format mismatch is real but minor (11%) | **UNCHANGED** | 10.4% and 5.8% |
| (d) Gate 2 stripped a correct claim: 0% | **REFUTED in spirit** | Strict (d) is 0 and 3, but 10 to 12 Gate 2 abstentions (15% to 17% of failures) declined claims that contained the correct value. The audit's 0 came from counting partial answers only, with n=2 Gate 2 abstentions |
| Unanswerable: 6/6, wrongly answered zero ("proven") | **CHANGED** | 12/14 in one run (Q75 answered, Q195 partial), 14/14 in the other, with identical retrieval and Gate 1. Not deterministic; 6 questions could not show it |
| Text questions are not the easy case (0/4) | **CONFIRMED** | 2/12 and 0/12 |
| Table corruption is digit-level (section 2) | **NOT TESTABLE** | needs chunk text, which these records lack (the new `context` field fixes this) |

What this suggests for the audit's A2-vs-B1 question (my interpretation, not a measurement of a fix):
the Gate 1 judge (A2) accounts for only 3 to 4 failures per run, while visual evidence (B1) touches 57%
of failures and Gate 2's caption provenance rule is behind nearly every Gate 2 abstention. That is
consistent with the later `gate2_visual_verify` change taking C1 from 8 to 12 answerable. All of it
rests on pre-freeze runs.

**Caveats.** n=88 with +/-2 answerable noise; tier-1 to tier-2 changes the corpus size, the Gate 1
threshold and the prompt together, so no single cause can be assigned; "gold present in answer" is a
loose match (a single digit matches inside a longer number), so (e) and the declined-claim counts are
upper bounds (the whole-token figures are given where they differ).

## 6. Logging fixes so this cannot recur

* `eval_modal/run_matrix.py` writes `payloads_`, `records_` and `summary_<config>.json` to
  `eval_results/matrix/` in the repo, never `/tmp` (also `ablate.py`, `probe_retrieval.py`,
  `inspect_store.py`; `ragas_eval.py` reads from the new place). `records_<config>.json` has the shape of
  `eval_results/results/*.json`, so the classifier reads it directly.
* Every record now carries `context`: `sent_to_llm` (the exact generator input, or null) and `chunks`
  (rank, chunk id, doc, page, type, rerank score and the FULL raw text, which is what Gate 2's NLI is run
  against). It is added by `eval_modal/record_context.py`, which wraps the runner from outside, so
  nothing under `src/` changed. Hooked into `run_matrix.py`, `ablate.py` and
  `scripts/run_mmlongbench_benchmark.py`.
* Tests: `tests/test_eval_outputs_are_durable.py` fails on any `/tmp/claude` path and on any committed
  0-byte results file.

**Size.** The 12 recovered files total 2.2 MB, so they are committed. The new `context` field is about
9 KB per question for the chunks (1,786 chunks, mean 1,195 characters, 8 per question), about 0.8 MB
per 88-question run; the generator context adds up to 8 parents of at most 6,000 characters (an upper
bound, not measured) so up to about 4 MB per run. `eval_results/matrix/payloads_*.json` repeats what
`records_*.json` holds, so it is gitignored and `records_` and `summary_` are the tracked files. If a
single file passes ~10 MB, move that run to Git LFS instead of committing it.

## 7. Still missing

The `final-c2` per-question records and chunk text. The only way to get them back is to re-run C1 once
(`modal run --detach eval_modal/run_matrix.py --config C1`), which now saves everything into the repo.
That is a cost decision and was not done here.
