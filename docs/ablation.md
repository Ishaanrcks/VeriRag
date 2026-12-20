# Ablation log

Every change to the pipeline is measured against the baseline rows below, per tag and per failure
bucket, not just as one headline number. Scores are strict, tier-2 (88 questions: 74 answerable,
14 unanswerable), pooled retrieval, gates on. A cell is `correct/total`.

## Baselines

| Config | Date | Overall | Answerable | Unanswerable | text | table | chart | figure | layout | multiple | unanswerable (tag) | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **`final-c2` (C1: `gate2_visual_verify`)** | 2026-11-03 | **26/88 = 0.295** | **12/74** | **14/14** | not recovered | not recovered | not recovered | not recovered | not recovered | not recovered | 14/14 | `final-c2` tag message; per-question records lost |
| tier2, pre-freeze | 2026-11-01 | 19/88 = 0.216 | 7/74 | 12/14 | 2/12 | 2/14 | 0/9 | 0/18 | 1/3 | 2/17 | 12/14 | `eval_results/results/..._tier2_2026-11-01.json` |
| tier2-v2, pre-freeze | 2026-11-02 | 19/88 = 0.216 | 5/74 | 14/14 | 0/12 | 2/14 | 0/9 | 0/18 | 1/3 | 2/17 | 14/14 | `eval_results/results/..._tier2-v2_2026-11-02.json` |

One more question (`unlabeled_evidence`, 0/1 in both pre-freeze runs) is in the overall count but in no tag column.

**Which row to compare against.**
* For a headline claim ("answerable went from 12 to N"), use the `final-c2` row.
* For a per-tag claim, the `final-c2` per-tag scores do not exist. The two pre-freeze rows are the only
  per-tag data on disk, and they predate `gate2_visual_verify` (no visual checks in their records), so
  they understate the figure and chart columns relative to `final-c2`. Do not use them to claim that a
  change moved a tag unless the change is large against the noise below.
* The fix for the gap is to re-run C1 once with the new record logging
  (`modal run --detach eval_modal/run_matrix.py --config C1`, 4 shards). It then writes
  `eval_results/matrix/records_C1.json` with every question's record and chunk text, and this row can be
  filled in from real data. Not done yet: it costs a full benchmark run.

## Failure buckets (same runs; classifier in `scripts/audit/classify_failures.py`)

| Config | (a) retrieval | (b) false abst. | (d) G2 stripped | (e) format | (c') soft refusal | (c) gen. error | unans. wrong |
|---|---|---|---|---|---|---|---|
| pre-fix tier-1 (n=36) | 5 | 12 (G1 10, G2 2) | 0 | 3 | 6 | 1 | 0 |
| tier2, pre-freeze | 19 | 32 (G1 12, G2 20) | 0 | 7 | 5 | 4 | 2 |
| tier2-v2, pre-freeze | 19 | 31 (G1 13, G2 18) | 3 | 4 | 8 | 4 | 0 |

## Noise: read before believing a difference

* Identical configs M0 and W0 scored 8/74 and 6/74 answerable (`final-c2` tag); the two recovered
  pre-freeze runs scored 7/74 and 5/74. **Treat +/-2 answerable as noise.**
* The two pre-freeze runs have identical retrieval and Gate 1, yet 14 of 88 questions fall in a different
  failure bucket and individual bucket counts move by 2 to 4. A bucket changing by 3 is not a finding.
* A claim about one tag needs a difference well beyond the tag's size: `chart` has 9 questions and
  `layout` 3.

## Adding a row

1. Run the config (`eval_modal/run_matrix.py` for a flag set, `eval_modal/ablate.py` for retrieval
   scope or gates off). Outputs land in `eval_results/matrix/` or `eval_results/ablation/`.
2. `python scripts/audit/classify_failures.py eval_results/matrix/records_<config>.json`
3. Add one row to each table above with the config name, flags, date, per-tag scores and bucket counts.
   Commit `summary_` and `records_` files; `payloads_` files are gitignored (they duplicate `records_`).
4. State the difference from the baseline in answerable questions and, per tag, against the noise rules.
