# MMLongBench-Doc — mmlongbench_subset200_v1canonical_tier2 — 2026-11-01

88 questions scored · scope `pooled` · extractor `deepseek-chat` · 112 skipped (document not in store) · store `/vol/mmlongbench`

## STRICT (headline): extraction restricted to the Verified facts

| accuracy | F1 | recall | precision |
|---|---|---|---|
| **0.216** | **0.152** | 0.095 | 0.389 |

## LENIENT (upper bound, includes unverified statements)

| accuracy | F1 | recall | precision |
|---|---|---|---|
| 0.227 | 0.176 | 0.108 | 0.470 |

## Outcomes

| outcome | count |
|---|---|
| answered (fully verified) | 11 |
| partial (some claims unverified) | 14 |
| declined | 63 |

| metric | value |
|---|---|
| recall (answered in full) | 12.2% |
| recall incl. partial (upper bound) | 25.7% |
| false positive rate (any answer where a decline was expected) | 42.9% |
| false positive rate, verified answers only | 14.3% |
| partial on should-decline (accepted tradeoff) | 4 |
| partial on should-answer | 10 |
| refusal precision | 12.7% |

## By answerability

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| cross_page | 30 | 0.100 | 0.100 |
| single_page | 44 | 0.091 | 0.113 |
| unanswerable | 14 | 0.857 | 0.857 |

## By evidence_source

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| (none) | 15 | 0.800 | 0.800 |
| chart | 12 | 0.000 | 0.000 |
| figure | 28 | 0.036 | 0.036 |
| layout | 6 | 0.333 | 0.498 |
| table | 18 | 0.167 | 0.167 |
| text | 27 | 0.111 | 0.111 |

## By doc_type

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| Academic paper | 17 | 0.059 | 0.059 |
| Administration/Industry file | 8 | 0.375 | 0.499 |
| Brochure | 12 | 0.333 | 0.333 |
| Financial report | 12 | 0.250 | 0.250 |
| Guidebook | 2 | 0.500 | 0.500 |
| Research report / Introduction | 18 | 0.278 | 0.278 |
| Tutorial/Workshop | 19 | 0.105 | 0.105 |

## By group

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| chart | 9 | 0.000 | 0.000 |
| figure | 18 | 0.000 | 0.000 |
| layout | 3 | 0.333 | 0.663 |
| multiple | 17 | 0.118 | 0.118 |
| table | 14 | 0.143 | 0.143 |
| text | 12 | 0.167 | 0.167 |
| unanswerable | 14 | 0.857 | 0.857 |
| unlabeled_evidence | 1 | 0.000 | 0.000 |

## By v2_status

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| corrected | 6 | 0.667 | 0.667 |
| reworded | 5 | 0.000 | 0.000 |
| unchanged | 77 | 0.195 | 0.208 |

## By outcome

| slice | n | strict acc | lenient acc |
|---|---|---|---|
| abstained | 55 | 0.109 | 0.109 |
| answered | 11 | 0.455 | 0.455 |
| partial | 14 | 0.429 | 0.499 |
| refused | 8 | 0.250 | 0.250 |

## Per question

| id | stratum | want | outcome | strict | lenient |
|---|---|---|---|---|---|
| 1 | multiple | answer | refused | 0.00 | 0.00 |
| 2 | table | answer | abstained | 0.00 | 0.00 |
| 4 | multiple | answer | refused | 0.00 | 0.00 |
| 6 | figure | answer | abstained | 0.00 | 0.00 |
| 8 | unanswerable | decline | answered | 1.00 | 1.00 |
| 11 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 13 | multiple | answer | abstained | 0.00 | 0.00 |
| 14 | figure | answer | abstained | 0.00 | 0.00 |
| 18 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 19 | chart | answer | abstained | 0.00 | 0.00 |
| 20 | multiple | answer | answered | 1.00 | 1.00 |
| 23 | multiple | answer | abstained | 0.00 | 0.00 |
| 29 | table | answer | partial | 1.00 | 1.00 |
| 30 | table | answer | answered | 0.00 | 0.00 |
| 32 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 37 | figure | answer | abstained | 0.00 | 0.00 |
| 41 | figure | answer | abstained | 0.00 | 0.00 |
| 43 | figure | answer | refused | 0.00 | 0.00 |
| 44 | figure | answer | abstained | 0.00 | 0.00 |
| 45 | text | answer | partial | 0.00 | 0.00 |
| 49 | text | answer | abstained | 0.00 | 0.00 |
| 50 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 54 | figure | answer | abstained | 0.00 | 0.00 |
| 55 | chart | answer | abstained | 0.00 | 0.00 |
| 56 | figure | answer | abstained | 0.00 | 0.00 |
| 63 | text | answer | abstained | 0.00 | 0.00 |
| 64 | table | answer | answered | 1.00 | 1.00 |
| 68 | chart | answer | abstained | 0.00 | 0.00 |
| 69 | multiple | answer | abstained | 0.00 | 0.00 |
| 75 | unanswerable | decline | answered | 0.00 | 0.00 |
| 77 | figure | answer | abstained | 0.00 | 0.00 |
| 78 | multiple | answer | refused | 0.00 | 0.00 |
| 79 | table | answer | partial | 0.00 | 0.00 |
| 80 | multiple | answer | abstained | 0.00 | 0.00 |
| 82 | multiple | answer | abstained | 0.00 | 0.00 |
| 83 | figure | answer | refused | 0.00 | 0.00 |
| 84 | table | answer | abstained | 0.00 | 0.00 |
| 86 | multiple | answer | answered | 0.00 | 0.00 |
| 87 | unanswerable | decline | partial | 1.00 | 1.00 |
| 88 | text | answer | abstained | 0.00 | 0.00 |
| 93 | table | answer | abstained | 0.00 | 0.00 |
| 96 | unanswerable | decline | partial | 1.00 | 0.00 |
| 97 | chart | answer | abstained | 0.00 | 0.00 |
| 101 | text | answer | abstained | 0.00 | 0.00 |
| 105 | multiple | answer | answered | 1.00 | 1.00 |
| 106 | chart | answer | abstained | 0.00 | 0.00 |
| 109 | multiple | answer | abstained | 0.00 | 0.00 |
| 110 | chart | answer | abstained | 0.00 | 0.00 |
| 113 | table | answer | partial | 0.00 | 0.00 |
| 117 | chart | answer | abstained | 0.00 | 0.00 |
| 120 | layout | answer | answered | 1.00 | 1.00 |
| 121 | figure | answer | abstained | 0.00 | 0.00 |
| 122 | figure | answer | abstained | 0.00 | 0.00 |
| 123 | unanswerable | decline | refused | 1.00 | 1.00 |
| 128 | figure | answer | abstained | 0.00 | 0.00 |
| 132 | multiple | answer | abstained | 0.00 | 0.00 |
| 133 | unanswerable | decline | partial | 1.00 | 1.00 |
| 134 | figure | answer | abstained | 0.00 | 0.00 |
| 135 | chart | answer | abstained | 0.00 | 0.00 |
| 136 | table | answer | answered | 0.00 | 0.00 |
| 140 | table | answer | abstained | 0.00 | 0.00 |
| 145 | text | answer | abstained | 0.00 | 0.00 |
| 146 | multiple | answer | answered | 0.00 | 0.00 |
| 147 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 151 | unanswerable | decline | refused | 1.00 | 1.00 |
| 152 | table | answer | abstained | 0.00 | 0.00 |
| 153 | multiple | answer | partial | 0.00 | 0.00 |
| 155 | table | answer | partial | 0.00 | 0.00 |
| 157 | multiple | answer | abstained | 0.00 | 0.00 |
| 164 | layout | answer | abstained | 0.00 | 0.00 |
| 165 | unanswerable | decline | abstained | 1.00 | 1.00 |
| 167 | text | answer | partial | 1.00 | 1.00 |
| 168 | text | answer | abstained | 0.00 | 0.00 |
| 170 | multiple | answer | abstained | 0.00 | 0.00 |
| 171 | chart | answer | refused | 0.00 | 0.00 |
| 172 | layout | answer | partial | 0.00 | 0.99 |
| 174 | figure | answer | abstained | 0.00 | 0.00 |
| 176 | text | answer | partial | 1.00 | 1.00 |
| 184 | figure | answer | partial | 0.00 | 0.00 |
| 186 | text | answer | answered | 0.00 | 0.00 |
| 188 | table | answer | abstained | 0.00 | 0.00 |
| 190 | text | answer | abstained | 0.00 | 0.00 |
| 192 | figure | answer | abstained | 0.00 | 0.00 |
| 194 | table | answer | abstained | 0.00 | 0.00 |
| 195 | unanswerable | decline | partial | 0.00 | 1.00 |
| 196 | unlabeled_evidence | answer | abstained | 0.00 | 0.00 |
| 197 | figure | answer | abstained | 0.00 | 0.00 |
| 199 | text | answer | abstained | 0.00 | 0.00 |