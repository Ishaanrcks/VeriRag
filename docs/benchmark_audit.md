# VeriRAG × MMLongBench-Doc — complete benchmark audit

*Analysis-only, 2026-11-15. No code changed; `final-c2` untouched; this file is the
only write. Every number is computed from files in this repo (named inline) or
cited from committed git evidence (the `final-c2` tag message, config comments).
Claims that cannot be verified locally are explicitly marked.*

---

## Results files found — and what is missing

| File | State |
|---|---|
| `eval_results/results/mmlongbench_subset200_v1canonical_tier1_2026-10-31.json` | **complete, 36 per-question records** — the dataset for this audit |
| `…_tier1-v2_2026-10-31.{json,md}`, `…_tier2_2026-11-01.{json,md}`, `…_tier2_PARTIAL.json` | **0 bytes** (committed empty in `af1611b`) |
| C1/C2/M0/W0/R2… matrix summaries | **lost** — `eval_modal/run_matrix.py:148` wrote them to `/tmp/claude-501/matrix/`, since cleaned |
| `eval_data/mmlongbench_subset200_v1canonical.json` | 200-question manifest with `evidence_pages/sources`, `answer_format`, `cross_page`, `group` (159 answer / 41 decline) |

**Caveat that frames everything below:** the one recoverable run predates the three
shipped fixes — Gate 1 threshold 0.5→0.15 + anti-hedging prompt (`0833431`,
2026-10-31 18:38; the run's gate strings prove it used 0.5) and
`gate2_visual_verify=True` (`d0a6142` = `final-c2`). The post-fix tier-2 state
(12/74 answerable, 14/14 unanswerable ⇒ strict 26/88 = 0.295) is committed in the
`final-c2` tag message. This audit shows the failure *mechanisms*; the tier-2
records say how much of each survives the fixes.

**Recovery (no code):**
```bash
modal volume ls veri-rag-mmlongbench results/
modal volume get veri-rag-mmlongbench results/<file> eval_results/results/<file>
```

**Logging to add (when code changes are allowed):**
1. `run_matrix.py:148` — write payloads/summaries under `eval_results/matrix/`, not `/tmp`.
2. Records store `retrieved` (doc/page/type/score) and citation `chunk_ids` but **not
   chunk text** — persist the final-context text per question (one field) so "what
   did the NLI see" is answerable without Volume access (§2 needs this).
3. Re-fetch and re-commit the three 0-byte files.

---

## Section 0 — Error distribution (tier-1, n=36, pre-fix config)

Classifier (scratchpad `audit_part1.py`): per zero-scored question, buckets in
priority order using `evidence_pages` vs `retrieved` pages, abstention state, and
gold-value containment in the raw answer.

| Bucket | n | % of 36 | % of 27 failures |
|---|---|---|---|
| CORRECT | 9 | 25.0 | — |
| **(b) false abstention** (Gate 1: 10 · Gate 2: 2) | **12** | 33.3 | **44 %** |
| **(c′) generated soft refusal** — Gate 1 passed at 0.916–1.000, model wrote "documents do not address this" | **6** | 16.7 | **22 %** |
| **(a) retrieval miss** — no gold page in final context | **5** | 13.9 | **19 %** |
| (e) format/extraction mismatch — gold present in answer prose | 3 | 8.3 | 11 % |
| (c) true generation error | 1 | 2.8 | 4 % |
| (d) Gate-2 stripped a correct claim | 0 | 0 | 0 % |
| (f) multimodal gap as a separate bucket | 0* | — | — |
| Unanswerable answered wrongly | **0** | 0 | 0 % |

\* (f) is real but hides inside (b)/(c′): 5 of 6 soft refusals and 5 of 12 false
abstentions are chart/figure-evidence questions. **11 of 27 failures (41 %) touch
chart/figure evidence.**

By tags (correct/total, strict): unanswerable **6/6** · table 2/9 · layout 1/2 ·
multiple 0/8 · figure 0/4 · text 0/4 · chart 0/2 || single-page 2/18 ·
cross-page 1/12 || Int 1/9 · Float 0/8 · Str 1/7 · List 1/6.

**Suspect-by-suspect verdicts:** retrieval misses — *real but smallest major bucket*
(19 %; gold doc retrieved 30/30, ≥1 gold page 83 %); false abstention — *confirmed
#1* (44 %; run-level 19/36 refused, refusal precision 0.16); table corruption —
*confirmed, digit-level* (§2); missing chart data — *confirmed, disguised as
refusals* (§3); format mismatch — *confirmed, minor* (11 %).

---

## Section 1 — TEXT (single-page)

**Scoring harness** (`src/verirag/eval/mmlongbench_scorer.py`, vendored upstream):
system answer → **LLM extractor** (DeepSeek/Gemini, prompt
`mmlongbench_extraction_prompt.md`) produces a short typed answer → rule scoring:
`is_float_equal` (precision-aware) for numbers, **ANLS ≥ 0.5** for strings, list
parse + per-item match for lists. Not plain exact-match and not an LLM judge — the
LLM only *extracts*; rules score. STRICT reads the verified answer (with a pointer
to "Verified facts" for partials, scorer.py:60–65).

**All 11 text-tagged zero-scored questions** (10 asked; 11 exist):

| Q | gate1 (old cfg) | Gold | Pred | What actually happened |
|---|---|---|---|---|
| 1 | suff 0.997 | 7.0 | Not answerable | soft refusal; chart value |
| 23 | insuf 0.056 | ['Fact Checker'] | Not answerable | Gate-1 abstention |
| 45 | suff 0.573 | "financial performance of our U.S. and Canadian operations" | Not answerable | partial, refusal prose |
| 63 | insuf 0.169 | ['0','0'] | Not answerable | Gate-1 abstention (**passes at 0.15 now**) |
| 78 | suff 0.984 | ['64.3','62.4','62.2'] | Not answerable | answer discussed Figure 4 but never produced the three values (chart) |
| 82 | insuf 0.066 | 2 | Not answerable | Gate-1 abstention |
| 86 | suff 1.000 | 541 | Not answerable | soft refusal; needs arithmetic over text (36 % of 1 503) |
| 146 | suff 0.948 | Subtask | Not answerable | hedged prose → extractor returned Not answerable |
| 157 | insuf 0.032 | 5 | Not answerable | Gate-1 (below low threshold) |
| 186 | suff 0.974 | two full addresses (List) | "Andheri (Mumbai) and Guldhar (Ghaziabad)" | **semantically right, wrong granularity** — the one true format loss here |
| (30) | — | 10314 | 6692 | wrong value from corrupted table text (§2) |

**Semantically-correct-but-formatted-wrong count: 3 of 27 failures (Q136, Q146,
Q186) ≈ 11 %.** Non-trivial but second-order. Spec (benchmark-mode only, flag
`benchmark_short_answers`, default off, applied **after** Gate 2 so it cannot
affect verification): the eval harness appends one instruction to the final
verified answer pass — emit a last line `ANSWER: <value in the question's
format>` — and the extractor is pointed at it. Touches
`eval/mmlongbench_runner.py` + one prompt suffix; zero pipeline-path changes when
off. Note: the related `extractor_format_hint` flag (config.py:150) was tested in
the W1 leave-one-out and dropped as noise — expect +1–3 questions/36, not more.

**Gate 1 threshold:** `gate1_high_threshold = 0.15`, `config.py:115`
(`gate1_low_threshold = 0.05`, :116; escalation band between, judged by one LLM
call, `critic/gate1_coverage.py:155–191`). Text-tagged answerable Gate-1
abstentions with scores: Q63 **0.169**, Q23 0.056, Q82 0.066, Q157 0.032. Against
the *current* 0.15: one clears outright (Q63); two sit in the escalation band
within 0.1 of the threshold (Q23, Q82); one is below low. Across all tags, the
judge went **0-for-8 on answerable borderline questions** in this run — and
gate1_coverage.py:173's own comment records an earlier measurement of the judge
wrong on 8 borderline cases. **Below 0.15 the lever is the judge, not the number.**
Recommended sweep: 30-question Part-B subset × {frozen config; `gate1_advisory=true`
(config.py:123, judge bypassed); judge prompt that includes the top chunks' text} —
report answerable unlocks vs unanswerable losses per arm.

---

## Section 2 — TABLES

**Extraction code** (`src/verirag/loaders/pdf.py`): PyMuPDF `page.find_tables()` →
`resolve_page_tables` (:199; retries unruled-collapse with the "text" strategy,
drops empty columns) → `_table_to_markdown` (:69) → stored as **one atomic GFM
markdown chunk** — never split, never merged (`chunking/chunker.py:102–105`,
`_ATOMIC_CONTENT_TYPES`). Structure nominally survives (rows/columns of markdown);
**cell contents do not** for leader-dot/typeset PDFs:

**Four table chunks AS STORED** (demo `cdc_nchs_databrief_529.pdf`, produced by the
loader's own `extract_tables_from_page`; true published values after each):

```
| Total . . . | 38(35 41) . . – . | 01 . |        → true: 3.8 (3.5–4.1), SE 0.1
| Lessthan100%FPL . . . | 182(71 95) . . – . |    → true: 8.2 (7.1–9.5)
| 18 24 – . . . | 204(02 09) . . – . |            → true ages 18–24: 0.4 (0.2–0.9)
| Nodifficulties . . . | 2 ,31 .3 (1 .1 –1 .5) |  → true: 1.3 (1.1–1.5)
```

**Corruption grade: severe/digit-level.** Dropped decimals (`3.8`→`38`), digits
fused across cells (`8.2`→`182`, `0.4`→`204`), merged words
(`Selectedcharacteristic`, `Lessthan100%FPL`), leader dots retained as cell noise,
stray commas displaced. These are *different numbers*, not messy ones.

**`space/app.py:_clean_table_cell` is display-only — confirmed.** Its only call
sites are `space/app.py:298` (sources render) and `:431` (pipeline-log snippet).
Nothing under `src/` imports it. **The NLI and the generator consume the raw
corrupted markdown.**

**Table-tagged failures classified** (evidence-source `table`: 2 correct / 12):
retrieval miss 3 (Q2, Q84\*, Q152 — gold pages 36–40 of long reports lost to
competition); Gate-2 ungrounded 2 (Q84\*, Q113 — consistent with NLI premises
containing wrong digits); Gate-1 abstention 3 (Q82, Q93, Q157); wrong value 1
(Q30: pred 6692 vs gold 10314); soft refusal/extraction 2 (Q146, Q157 overlaps
multi-tag). *The exact chunk text the NLI saw per question is **not recorded** —
records carry `chunk_ids` only, and the benchmark store lives on the Modal Volume.
The CDC chunks above are the loader-level proof; add logging item #2 to close
this gap per-question.*

**Root fix (spec):** flag `enable_structured_tables`, default **off → byte-identical
chunk set to today**. Backend choice: **pdfplumber** over Docling — pure-python,
word-level extraction with true reading order (exactly the glyph-order failure
here), no model download, trivially CPU; Docling adds layout-model weight and a
heavy dependency for benefits (§4 layout) we haven't justified yet. Tables stored
as markdown **with a real header line**. Touches: `loaders/pdf.py`
(`resolve_page_tables` grows a backend dispatch), new `loaders/table_parsers.py`,
`config.py` (flag), `requirements.txt` (+pdfplumber). Re-ingest required ⇒ new
Volume store under a new tag; the frozen `final-c2` store stays intact.

**Interim (normalize before NLI) — assessed and mostly rejected.** The
`_clean_table_cell` regexes strip dots and split merged CamelCase; they **cannot
recover digits** — nothing can turn the stored `38` back into `3.8` or `182` into
`8.2`. Pre-NLI normalization would mildly help lexical overlap on merged *words*
and is harmless behind a flag, but it cannot fix the dominant numeric corruption.
Don't spend a benchmark run on it alone; fold it into the pdfplumber change.

---

## Section 3 — CHARTS / FIGURES

**Pipeline end-to-end** (`loaders/pdf.py`): embedded images ≥150 px
(config.py:48) are extracted — vector-drawn charts detected and rendered by
`loaders/vector_charts.py` — saved to `images_dir` (`_save_image`, pdf.py:306),
captioned by the vision model (`loaders/captioning.py`,
`deepseek-v4-flash-vision-exp`), and stored as an atomic `figure_caption` chunk
with `image_path` metadata. At query time, `gate2_visual_verify` (on since
`final-c2`) re-reads the figure blind for numeric claims.

**Stored figure chunks:** not printable locally — the benchmark store is on the
Modal Volume and the demo store is an ephemeral tempdir. (Recovery: logging item
#2, or `eval_modal/inspect_store.py` against the Volume.)

**Score on chart/figure questions:** chart 0/5, figure 0/6 in this run. The five
soft refusals with chart/figure evidence (Q1, Q20, Q43, Q78, Q135) all had Gate 1
≥ 0.916 — the page's *text/caption* was in context, the plotted values were not;
Q78 is the cleanest proof (the answer names Figure 4 and its series, then fails
to produce the three F1 values the gold wants).

**The "richer captioning prompt" interim is ALREADY SHIPPED — and exhausted.**
`captioning.py:44` _CAPTION_PROMPT already demands: *"you MUST state the actual
numeric values you can read, each tied to its category… rather than only
describing the trend"*, with 4 096/8 192-token budgets added after measured
truncation on dense charts. Chart questions still score 0 **despite** value-listing
captions. The binding constraint is the vision model's chart-reading accuracy and
caption completeness on dense charts — not the prompt. Do not re-spec this.

**DePlot plan — validated against this code.** Mechanically sound: emit a
`chart_data` chunk (linearized table) *alongside* the caption chunk in
`_figure_document`'s page in `loaders/pdf.py:375` — downstream is agnostic
(chunker treats any new atomic type via `_ATOMIC_CONTENT_TYPES`; retrieval/gates
don't care who made the text; a `chart_data` chunk is honest Gate-2 evidence in a
way a caption is not — it would not hit the `caption_only_uncertified` rule).
Requirements: flag `enable_chart_extraction` default **OFF** — the demo server
(`space/`) imports loaders only through `verirag`, and with the flag off the
DePlot weights must never load, so gate the import *inside* the branch; load once
per process via the same `@lru_cache` pattern as `critic/nli.py:52`'s
`get_nli_model`. Files: `loaders/pdf.py`, new `loaders/chart_tables.py`,
`config.py`, `requirements.txt` (+Pix2Struct/DePlot), `eval_modal/image.py`
(bake weights). GPU helpful, not required (DePlot is small). Re-ingest ⇒ new
store tag. Alternative with zero new models: the existing vision LLM prompted
for a strict markdown table per figure — same chunk design, higher per-ingest
API cost, no GPU; worth running as the A-arm before committing to DePlot.

---

## Section 4 — LAYOUT

**Volume:** 21/200 questions tagged `layout` in the manifest; **3 in this run,
1 correct** — too thin to decide invest-vs-concede alone; re-run this section
after tier-2 recovery.

| Q | Needed | Outcome |
|---|---|---|
| 20 | weeks-to-milestone off a program-structure graphic (16) | soft refusal despite Gate 1 0.918 — really a figure-reading failure |
| 120 | representative courses for the 64-unit major | **correct** — list came from text |
| 172 | "2nd objective of REGULATORY EFFICIENCY" — needs heading-scoped reading order | Gate-1 abstention at 0.383 (old 0.5 cfg) — **passes outright under today's 0.15** |

**Signal we already discard:** `pdf.py:461` uses plain `page.get_text()` — block
bboxes, font sizes, reading order all dropped at ingest.

**Cheap page-region tag (header/body/footer by y-coordinate) — assessed: not
viable as a rescue.** Of the two failures, Q172 is already fixed by the shipped
threshold and Q20 is chart perception; neither is rescued by a region tag, and
nothing in the failure set needed header/footer identity. A *section-heading
prefix* (prepend the nearest preceding heading, detected by font size from
`get_text("dict")`, to each text chunk) is the cheaper layout win if tier-2 data
shows heading-scoped questions failing — spec it only then (flag
`enable_heading_prefix`, touches `loaders/pdf.py` text-document assembly only).
For genuinely visual layout questions, ColPali-class page-image retrieval is the
only real fix and is not justified by n=3; revisit with tier-2 numbers.

---

## Section 5 — CROSS-PAGE

**No chunk ever spans a page boundary — confirmed.** The loader emits per-page
parents (one text Document per page, `pdf.py:8–9`, `:461`; tables/captions per
page), and the chunker only splits *within* a parent
(`chunker.py:99–112`): `pieces = _SPLITTER.split_text(parent.page_content)`.
Nothing concatenates across pages anywhere.

**All 11 cross-page failures classified by gold evidence pages:**

| Bucket | n | Questions |
|---|---|---|
| (c) **all pieces retrieved, generation/verification failed** | **5** | Q20, Q43, Q82, Q86, Q157 (2 Gate-1 abstentions, 3 soft refusals/wrong) |
| (b) scattered non-adjacent evidence, not all retrieved | 4 | Q1, Q30, Q93 (gold 36/38/40/53, got 38), Q152 |
| (a) boundary split — adjacent gold pages, not all retrieved | 2 | Q84 (39+40), Q184 (14–18, got 14+18) |
| correct | 1 | Q120 |

**Bridge chunks (spec, for (a)):** flag `enable_bridge_chunks`, default off. At
ingest, for every adjacent page pair, one extra chunk = last ~200 tokens of page
N + first ~200 tokens of page N+1 (same tokenizer as `_SPLITTER`,
`chunker.py:46`), `content_type="bridge"`, metadata carrying both page numbers.
Touches `chunking/chunker.py` (post-pass) + `config.py`. **Targets only 2 of 11
failures here** — build it cheap or not at all.

**Query decomposition (spec, for (b)):** flag `enable_decomposition`, default
off. Cheap multi-part detection (conjunctions/enumerations/comparatives + the
`multiple` group heuristic); ONE LLM call to split (cap 4 sub-questions);
retrieve per sub-question; pool + dedup by chunk id; **rerank the pool against
the ORIGINAL question**; generation sees the original question with the pooled
context. Touches `graph/nodes.py` (pre-retrieval node), `retrieval/hybrid.py`
(pool entry point), `config.py`. Targets 4 of 11.

**Would raising k alone help?** Params: dense 20 + BM25 20 → RRF → rerank cap
**20** → final **8** (max 4/doc, 5 guaranteed) — config.py:79–94. The (b)-bucket
gold pages (36–53 deep in long 10-Ks) are plausibly dying at the rerank cap of
20, so cap 20→40 + final 8→10 (flagged) is the cheapest first probe — with the
explicit caution that `retrieval_wide` was tested and **dropped for regressing
two unanswerable questions** (config.py:146; `final-c2` tag), so the decline
side must be re-measured.

**Build order from the counts: nothing cross-page-specific first.** (c)=5 says
the biggest cross-page bucket is the same abstention/perception problem as
everywhere else; then decomposition (4) > bridge chunks (2).

---

## Section 6 — UNANSWERABLE (the headline claim — proven on available data)

**Correct-abstention rate: tier-1 6/6 = 100 %; tier-2 14/14 = 100 %**
(`final-c2` tag message). **Wrongly ANSWERED unanswerable questions: zero** —
there is nothing to list; `hallucination_rate: 0.0` and
`false_positive_rate_verified_only: 0.0` in the run's own `outcome_metrics`.

How the 6 declines actually happened (instructive): only 2 came from pipeline
abstention (Q50 Gate 1, Q133 Gate 2); 3 were `partial` and 1 `verified` where
the generated text itself said the documents don't contain it and the extractor
mapped it to "Not answerable". **The scorer-format check therefore finds no free
points**: our abstention prose already extracts to the scorer's literal
`"Not answerable"` with 100 % success on every unanswerable question in both
runs. A benchmark-mode abstention format is unnecessary — do not build it.

**Headline table:**

| | VeriRAG (tier-1, pre-fix) | VeriRAG (tier-2, `final-c2`) | Published baseline |
|---|---|---|---|
| Unanswerable accuracy | **6/6 = 100 %** | **14/14 = 100 %** | **not in repo** |
| Answerable accuracy | 3/30 = 10 % | 12/74 = 16 % | not in repo |
| Overall strict | 9/36 = 25 % | 26/88 = 29.5 % | not in repo |
| Hallucinated answers | 0 | — (records on Volume) | — |

*No published MMLongBench-Doc baseline numbers exist anywhere in this repo* (the
scorer's `gpt-4o` reference, scorer.py:24, is the upstream answer-**extractor**
default, not a baseline score). To make the headline comparison, vendor the
baseline table from the MMLongBench-Doc paper (Ma et al. 2024,
github.com/mayubo2333/MMLongBench-Doc) into `eval_data/` — the paper reports its
LVLM baselines' accuracy both overall and on unanswerable, which is exactly the
two-column story this table needs. The honest framing today: **we trade
answerable recall for a perfect unanswerable record and zero hallucinations**
(19/36 of everything refused; refusal precision 0.16).

---

## Section 7 — MCQ / EXTRACTIVE

**MCQ count: 0 of 200.** No question in the manifest matches any option pattern
(`A)`, `A.`, `(a)`, `option A`, `Choices:` — regex over all 200; formats are
Int 54, Str 46, None 41, List 31, Float 28). **The `enable_mcq` design targets
zero questions in this benchmark — do not build it.** For completeness: the
design itself is mechanically sound and the NLI model is reusable without a
second model (`critic/nli.py:52`, cached `get_nli_model()` returning the
`cross-encoder/nli-deberta-v3-base` CrossEncoder; integration point would be a
branch in `graph/nodes.py` after Gate 1), and off-is-byte-identical is
achievable — but there is nothing to score.

**Prose-vs-span loss on extractive questions:** measured at 3 of 27 failures
(11 %, §1). One shared `benchmark_short_answers` step (§1 spec) covers
everything this section would have wanted; no second mechanism needed.

---

## Section 8 — RETRIEVAL FUNDAMENTALS

| Parameter | Value | Location |
|---|---|---|
| Chunking | 150–500 tokens, 50 overlap; per-page parents; tables/captions atomic | config.py:59–61; chunker.py:46–47, 102–105 |
| Dense | `BAAI/bge-base-en-v1.5`, top-20 | config.py:41, 79 |
| Sparse | BM25 top-20 — **already hybrid** | config.py:80 |
| Fusion | RRF k=60 → candidate cap 20 | config.py:81, 84 |
| Rerank | `BAAI/bge-reranker-base` → final top-8, ≤4/doc, top-5 guaranteed | config.py:42, 85, 90, 94; hybrid.py:77–121 |

**Gold-evidence recall into the FINAL context (the audit's most important number),
answerable n=30:** right document **30/30 = 100 %** · ≥1 gold page **25/30 = 83 %**
· all gold pages **21/30 = 70 %**.

Ranked recall improvements: (1) rerank cap 20→40 + final 8→10, flagged — low
effort, attacks both the 17 % any-page gap and the any→all gap; files
config.py:84–85, hybrid.py; decline-side must be re-measured (`retrieval_wide`
precedent). (2) neighbor-page bridging for selected table chunks — medium;
hybrid.py post-selection. (3) decomposition (§5). *Not* an improvement: adding
hybrid/BM25 (already present); chunk-size tuning (document recall is 100 %,
losses downstream are 4× larger).

---

## FINAL RANKED PLAN

Noise floor: **±2 questions on 88** (M0 8/74 vs W0 6/74, identical configs —
`final-c2` tag). Every item flagged, default off, so tier-2 reruns slot into the
existing ablation protocol (`run_matrix.py` configs name exact flag sets); any
re-ingesting item uses a fresh Volume store tag, never the `final-c2` store.

**Step 0 (before any building): recover the tier-2/C2 per-question records**
(`modal volume get`, above) and rerun this audit's classifier on 74 answerable —
2.5× the sample, decides A2-vs-B1 priority with real post-fix numbers.

### A — Fix existing behavior

| # | Item | Impact | Categories | Effort | Files | GPU | Flag |
|---|---|---|---|---|---|---|---|
| A1 | **pdfplumber table backend** (digit-level corruption fix; §2) | **High** | table (36/200), Gate-2 premises | M + re-ingest | loaders/pdf.py, new loaders/table_parsers.py, config.py | No | `enable_structured_tables` |
| A2 | **Gate-1 escalation-judge recalibration** (judge 0-for-8 on answerable borderlines; §1) | Med-high | all; biggest single abstention lever below 0.15 | S | critic/gate1_coverage.py | No | existing `gate1_advisory` + judge-prompt arm |
| A3 | **Context widening**: rerank cap 20→40, final 8→10 | Med | cross-page, table, scattered evidence | S | config.py, retrieval/hybrid.py | No | yes (decline-side watch) |
| A4 | **`benchmark_short_answers`** post-Gate-2 answer line (§1, §7) | Low-med (~11 % of failures touched) | Int/Float/List/Str formats | S | eval/mmlongbench_runner.py | No | `benchmark_short_answers` |
| — | Rejected after evidence: richer caption prompt (already shipped, §3) · pre-NLI table normalization alone (can't recover digits, §2) · benchmark abstention format (already 100 %, §6) · page-region tag (§4) | | | | | | |

### B — New features

| # | Item | Impact | Categories | Effort | Files | GPU | Flag |
|---|---|---|---|---|---|---|---|
| B1 | **Chart→table at ingest** (vision-LLM structured arm first, DePlot arm second; §3) | **High** — 41 % of failures touch chart/figure | chart, figure | L + re-ingest | loaders/pdf.py, new loaders/chart_tables.py, config.py, eval_modal/image.py | DePlot: small GPU; LLM arm: no | `enable_chart_extraction` |
| B2 | **Query decomposition** (§5) | Med — 4/11 cross-page + `multiple` 0/8 | multiple, cross-page | L | graph/nodes.py, retrieval/hybrid.py, config.py | No | `enable_decomposition` |
| B3 | Bridge chunks (§5) | Low — 2/11 | cross-page adjacent | S-M + re-ingest | chunking/chunker.py, config.py | No | `enable_bridge_chunks` |
| B4 | ColPali page-image retrieval (§4) | Unproven at n=3 layout; revisit after Step 0 | layout, figure | XL | retrieval/*, new index | Yes | yes |
| — | Rejected: `enable_mcq` — **0 MCQ questions in this benchmark** (§7) | | | | | | |

**Order: Step 0 → A1 → A2+A3 (one calibration batch on the 30-question subset)
→ A4 → B1 → B2.** B3/B4 only if Step 0's larger sample re-ranks them.
