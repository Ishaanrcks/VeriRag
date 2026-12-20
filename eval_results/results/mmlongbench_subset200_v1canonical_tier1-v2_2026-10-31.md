# MMLongBench-Doc — mmlongbench_subset200_v1canonical_tier1-v2 — 2026-10-31

36 questions scored · scope `pooled` · extractor `deepseek-chat` · 164 skipped (document not in store) · store `/vol/mmlongbench`

## STRICT (headline): extraction restricted to the Verified facts

| accuracy | F1 | recall | precision |
|---|---|---|---|
| **0.278** | **0.190** | 0.133 | 0.333 |

## LENIENT (upper bound, includes unverified statements)

| accuracy | F1 | recall | precision |
|---|---|---|---|
| 0.317 | 0.285 | 0.214 | 0.428 |

## Outcomes

| outcome | count |
|---|---|
| answered (fully verified) | 8 |
| partial (some claims unverified) | 13 |
| declined | 15 |

| metric | value |
|---|---|
| recall (answered in full) | 23.3% |
| recall incl. partial (upper bound) | 60.0% |
| false positive rate (any answer where a decline was expected) | 50.0% |
| false positive rate, verified answers only | 16.7% |
| partial on should-decline (accepted tradeoff) | 2 |
| partial on should-answer | 11 |
| refusal precision | 20.0% |

## By answerability

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| cross_page | 12 | 0.167 | 0.167 |
| single_page | 18 | 0.111 | 0.245 |
| unanswerable | 6 | 1.000 | 0.833 |

## By evidence_source

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| (none) | 7 | 0.857 | 0.714 |
| chart | 5 | 0.000 | 0.171 |
| figure | 6 | 0.167 | 0.167 |
| layout | 3 | 0.667 | 0.854 |
| table | 12 | 0.167 | 0.250 |
| text | 11 | 0.000 | 0.000 |

## By doc_type

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| Academic paper | 9 | 0.111 | 0.111 |
| Administration/Industry file | 4 | 0.250 | 0.391 |
| Brochure | 4 | 0.500 | 0.713 |
| Financial report | 12 | 0.250 | 0.250 |
| Research report / Introduction | 5 | 0.600 | 0.600 |
| Tutorial/Workshop | 2 | 0.000 | 0.000 |

## By group

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| chart | 2 | 0.000 | 0.427 |
| figure | 4 | 0.000 | 0.000 |
| layout | 2 | 0.500 | 0.781 |
| multiple | 8 | 0.125 | 0.125 |
| table | 9 | 0.222 | 0.333 |
| text | 4 | 0.000 | 0.000 |
| unanswerable | 6 | 1.000 | 0.833 |
| unlabeled_evidence | 1 | 0.000 | 0.000 |

## By v2_status

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| corrected | 2 | 1.000 | 1.000 |
| reworded | 4 | 0.000 | 0.000 |
| unchanged | 30 | 0.267 | 0.314 |

## By outcome

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| abstained | 13 | 0.154 | 0.154 |
| answered | 8 | 0.500 | 0.500 |
| partial | 13 | 0.231 | 0.340 |
| refused | 2 | 0.500 | 0.500 |

## Per question

| id | stratum | want | outcome | strict | lenient |
|---|---|---|---|---|---|
| 1 | multiple | answer | refused | 0.00 | 0.00 |
| 2 | table | answer | abstained | 0.00 | 0.00 |
| 8 | unanswerable | decline | answered | 1.00 | 1.00 |
| 20 | multiple | answer | answered | 1.00 | 1.00 |
| 23 | multiple | answer | abstained | 0.00 | 0.00 |
| 29 | table | answer | partial | 1.00 | 1.00 |
| 30 | table | answer | answered | 0.00 | 0.00 |
| 43 | figure | answer | partial | 0.00 | 0.00 |
| 45 | text | answer | partial | 0.00 | 0.00 |
| 50 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 54 | figure | answer | abstained | 0.00 | 0.00 |
| 55 | chart | answer | abstained | 0.00 | 0.00 |
| 63 | text | answer | partial | 0.00 | 0.00 |
| 64 | table | answer | answered | 1.00 | 1.00 |
| 75 | unanswerable | decline | partial | 1.00 | 0.00 |
| 78 | multiple | answer | partial | 0.00 | 0.00 |
| 82 | multiple | answer | abstained | 0.00 | 0.00 |
| 84 | table | answer | abstained | 0.00 | 0.00 |
| 86 | multiple | answer | answered | 0.00 | 0.00 |
| 87 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 93 | table | answer | abstained | 0.00 | 0.00 |
| 96 | unanswerable | decline | partial | 1.00 | 1.00 |
| 113 | table | answer | partial | 0.00 | 0.00 |
| 120 | layout | answer | answered | 1.00 | 1.00 |
| 133 | unanswerable | decline | refused | 1.00 | 1.00 |
| 135 | chart | answer | partial | 0.00 | 0.85 |
| 136 | table | answer | partial | 0.00 | 1.00 |
| 146 | multiple | answer | partial | 0.00 | 0.00 |
| 152 | table | answer | abstained | 0.00 | 0.00 |
| 157 | multiple | answer | abstained | 0.00 | 0.00 |
| 172 | layout | answer | partial | 0.00 | 0.56 |
| 184 | figure | answer | answered | 0.00 | 0.00 |
| 186 | text | answer | answered | 0.00 | 0.00 |
| 190 | text | answer | abstained | 0.00 | 0.00 |
| 196 | unlabeled_evidence | answer | abstained | 0.00 | 0.00 |
| 197 | figure | answer | partial | 0.00 | 0.00 |