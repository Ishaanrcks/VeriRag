# Claim-decomposition and Gate 2 verdict audit

Analysis only — no code changes. Scope: evidence for whether a VeriScore-style
extractor (verifiable-only, neighbouring-sentence context, no rewrite pass)
would materially change Gate 2 outcomes compared to what we do today, which is
closer to FActScore-style "split everything, then check".

Corpus audited: `eval_results/results/mmlongbench_subset200_v1canonical_tier1_2026-10-31.json`
(36 questions; the tier-1-v2 and tier-2 JSONs on disk are empty). All claim-text
quotes below are verbatim from that file.

## 1. Claim decomposition code, end to end

`src/verirag/critic/claims.py::extract_claims` (claims.py:365). ONE LLM call,
no rules/spaCy/regex-based splitter; it is a DeepSeek chat-completion using the
prompt below (claims.py:168-209), temperature 0.0, budget scaled to
`min(8000, max(2000, int(len(answer)*0.75)))` output tokens (claims.py:294).

> Decompose the answer below into atomic, independently checkable claims.
>
> For each claim produce an object with these keys:
> - "text": the claim as a single self-contained sentence. Resolve pronouns so it
>   stands alone. Do NOT include the [n] citation markers inside this text.
>   Never refer to passages by number ("Passage 1 ...") — those numbers exist
>   only in the prompt and mean nothing to the verifier. A claim that merely
>   characterises a passage ("Passage 2 is unrelated") is "meta".
>   State the claim as a BARE PROPOSITION. Strip any attributive wrapper: write
>   "ExpressGNN combines Markov Logic Networks and graph neural networks", NOT
>   "The paper states that ExpressGNN combines...". The wrapper turns the claim
>   into a statement about the text rather than about the subject, which the
>   verifier cannot check.
> - "claim_type": exactly one of:
>     - "factual": a concrete statement about document content that could be
>       checked against a source passage.
>     - "absence": asserts that a specific source does NOT mention or contain
>       something. Example: "The DOCX fixture does not mention any revenue chart."
>     - "meta": a statement about the provided passages or context themselves —
>       what they do not describe, or the limits of the available context —
>       rather than a fact drawn from them. Example: "The passages do not
>       describe how the gates are implemented."
>     - "structural": a statement about how the document is ORGANISED — that a
>       heading, section or chapter with a given title exists or is mentioned, or
>       what such a section covers. Example: 'The section "Methods" covers data
>       collection.' Quote the title exactly as it appears.
>     - "unscorable": content that is not a checkable proposition at all — a
>       formula or equation ("H = GNN(X, E)"), or a pointer to a figure, table
>       or section rather than a statement of fact ("Figure 3 reports the token
>       budget"). Use this whenever the claim's substance is an artifact in the
>       document rather than an assertion about the world.
> - "cited_numbers": a JSON array of integers, the citation numbers taken from
>   the [n] markers attached to that claim in the answer. Use [] if it has none.
>
> Answer to decompose:
> <answer>
> {answer_text}
> </answer>
>
> Respond with ONLY a JSON array of those objects. No markdown fences, no
> commentary, no trailing text.

Post-parse the model's output passes through `_coerce_claim` (claims.py:308),
which runs two DETERMINISTIC overrides the prompt cannot bypass:

- `_HEDGE_RE` (claims.py:53) force-casts any sentence that matches a negative-
  presence pattern ("does not mention X", "no information about Y", "lacks any
  reference to Z") to `claim_type="absence"` regardless of the model's label,
  and extracts the denied topic via `_TOPIC_LEADER_RE` stripping.
- `structural_titles` (claims.py:135) force-casts a claim that quotes a title
  AND mentions `section/chapter/heading/titled` to `claim_type="structural"`,
  with the quoted titles pulled out for later presence matching.

Falls back to a single whole-answer claim on any parse failure (claims.py:216)
and recovers complete claim-objects from truncated JSON (claims.py:251).

Takeaway for the audit: there is **no separate decontextualization pass, no
relevance-filter pass, and no verifiability classifier**. One LLM call, one
prompt, one JSON parse. The prompt asks for all four things at once (atomize
+ decontextualize + classify into 5 types + attach citation numbers).

## 2. Does it decontextualize?

Instructed in the prompt ("Resolve pronouns so it stands alone"; "Strip any
attributive wrapper"), but **not verified, not rewritten, and not reliable in
practice**. The claim as the model emits it goes straight to NLI — there is no
SAFE-style rewrite step, no second LLM call, no check that pronouns were
actually resolved. The hedge and structural overrides in `_coerce_claim` fix
type labels but never rewrite claim TEXT.

Evidence from tier 1 that decontextualization fails in the wild (all are
claims the pipeline then sent to NLI as the hypothesis; sourced from
`verified_facts` and `abstention_reason` in the tier-1 JSON):

- Q2 (supported_single): *"The table's column corresponds to the fiscal year
  ended January 28, 2023."* — "the table" and "the column" are unresolved
  references to a specific markdown table in the context block.
- Q2 (supported_single): *"The filing identifies the fiscal year ended January
  28, 2023 as fiscal 2023."* — "the filing" is not named.
- Q8 (supported_single): *"Every survey cited in the passages is dated April
  25–May 1, 2018."* — "the passages" refers to the prompt itself; the prompt
  tells the extractor this is forbidden ("Never refer to passages by number")
  but allows "in the passages" via the looser phrasing.
- Q45 (supported_single): *"The only passage using the phrase 'rely heavily'
  concerns Best Buy's information technology systems."* — "The only passage"
  is a meta-statement about the retrieval context, not a domain fact.
- Q45 (supported_single): *"The passage using the phrase 'rely heavily' does
  not concern Costco's financial performance."* — same.
- Q96 (supported_single): *"The survey described was conducted April 25–May 1,
  2018."* — "The survey described" relies on the prior sentence to name the
  survey.
- Q190 (supported_single): *"The 318,000 share figure is labeled as the
  fourth quarter only."* — "the 318,000 share figure" has no antecedent in the
  claim itself.
- Q113 (not_supported, from abstention_reason): *"The Costco consolidated
  balance sheet reports 'Total Costco stockholders' equity' of $17,564 million
  at the end of fiscal 2021."* — decontextualized correctly here.
- Q196 (not_supported, from abstention_reason): *"A passage lists captions for
  sensory bandwidths including Sight, Touch, and Hearing/Smell."* — "A passage
  lists" is pure meta; should have been classified `meta`, got `factual` and
  went to NLI.

So: the prompt knows about the problem, the hedge regex covers one slice of
it (negation), but roughly a third of the supported claims pulled from tier 1
still arrive with "the table / the filing / the passage / the survey
described" — context-dependent subjects that NLI cannot resolve without the
ambient context that only existed in the prompt. The NLI model is just getting
lucky because the premise chunks also contain "this table", "this filing" etc.

## 3. Every Gate 2 verdict value, where it is assigned, under what condition

Defined as `ClaimVerdictLabel` at `gate2_groundedness.py:61-74`. Twelve values.

| Verdict | Assigned at | Condition |
|---|---|---|
| `supported_single` | gate2_groundedness.py:796 | A factual claim; at least one cited chunk clears `settings.gate2_entailment_threshold` (default 0.5) under single-chunk NLI, and at least one supporting chunk is LOCAL (not an external web fetch). |
| `supported_combination` | gate2_groundedness.py:820, 898 | A factual claim; either (a) the concatenation of its cited chunks clears the threshold, or (b) only external chunks support it but at least two DISTINCT source URLs do (`_distinct_external_urls`). |
| `supported_presence` | gate2_groundedness.py:274, 703, 720 | Structural, unscorable, or numeric-lookup claim (`_verified_by_table`) whose distinctive tokens / numbers occur in the cited evidence above `gate2_presence_overlap_fraction` (0.7). NLI is not consulted. |
| `supported_numeric` | gate2_groundedness.py:738 | `gate2_numeric_match` flag ON; every number in the claim is present in a cited chunk that also names the subject; the chunk is not model-generated. Default `gate2_numeric_match=False`, so currently off. |
| `caption_only_uncertified` | gate2_groundedness.py:255, 448, 882 | The claim is supported ONLY by chunks whose `content_type` is outside `CERTIFIABLE_CONTENT_TYPES` ({"text","table"}) — in practice a vision-model figure caption. Followed by an optional `VisualChecker.check` against the real image. |
| `visually_verified` | gate2_groundedness.py:440 | Vision model returned MATCH on the figure after the caption-only path; the claim is now certified. |
| `visual_counted` | gate2_groundedness.py:942 | `visual_count.should_count` + two independent vision reads agree on a count. ADDS a claim — not a reclassification of an extracted one. |
| `not_supported` | gate2_groundedness.py:246, 265, 682, 703, 913 | Factual/structural claim; no cited chunk clears the threshold and the joint-chunk NLI does not either. Also used when citations cannot be resolved and `repair_citation` finds nothing. |
| `external_unsupported` | gate2_groundedness.py:822, 900 | Factual claim; support set is ALL external AND fewer than 2 distinct URLs. Blocks grounding (listed in `_BLOCKING_VERDICTS`). |
| `absence_unverified` | gate2_groundedness.py:621, 649 | Claim classified as `absence`; either no extractable topic, no hits to probe, or the topic's token overlap vs every retrieved hit is below 0.7. NON-blocking. |
| `false_hedge` | gate2_groundedness.py:638 | Claim classified as `absence`; the denied topic's token overlap vs at least one retrieved hit is ≥ 0.7, i.e. the hedge contradicts evidence we actually retrieved. Blocks grounding. |
| `meta_excluded` | gate2_groundedness.py:592 | Claim classified as `meta` by the extractor. Short-circuit: no NLI call, no evidence lookup. Non-blocking. |

**Is `excluded` a relevance filter (opinions, hedges, non-checkable
statements)?** No, and this is the audit's main finding on Q3. `meta_excluded`
is narrower than a general relevance filter. Specifically:

- It fires ONLY for claims the LLM labelled `"meta"`, i.e. statements ABOUT the
  retrieved passages ("the passages do not describe …", "Passage 2 is an
  unrelated course document"). Prompt text: *"a statement about the provided
  passages or context themselves"*.
- It does NOT filter opinions ("ProgramFC's approach is elegant"), subjective
  qualifiers, hedges that lack a probable denial pattern, or meta-statements
  about the ANSWER rather than the passages ("my analysis suggests").
- It does NOT filter non-propositional sentences (formulas, "see Figure 3"):
  those get `claim_type="unscorable"` and are checked by token presence, not
  dropped.
- Negative-presence hedges are a separate concept (`absence`) and go to the
  denial probe, not to exclusion.
- Opinion / subjective sentences are not represented in the taxonomy at all —
  they fall through to `factual` and are scored by NLI. This is where VeriScore-
  style relevance filtering would differ most.

So "excluded" here is "commentary about the passage block", not SAFE's
G_relevant — a meaningfully narrower filter.

## 4. Ten tier-1 answers with their extracted claims

Tier 1 does not persist per-claim NLI scores (only the aggregated
`gate2_labels` counter and the TEXTS of supported claims in `verified_facts`;
the per-claim payload exists only in the runtime pipeline_log and LangSmith
traces, neither of which the eval harness writes to disk at
`mmlongbench_runner.py:359-389`). Unsupported claim texts leak into the
abstention_reason when the regeneration loop gives up. The 10 records below
use `verified_facts` for supported-claim text, `abstention_reason` for
unsupported claim text, and the `gate2_labels` counter for everything else. I
flag compound / context-dependent / non-verifiable claims per the task.

### Q2 — table, partial
Question: "What is effective tax ratio of Best Buy for for the fiscal year ending January 28, 2023?"
Answer: "The passages report an effective tax rate of 20.7% and a non-GAAP effective tax rate of 21.0% for the most recent fiscal year shown in the table [1]. The table's column corresponds to the fiscal year ended January 28, 2023, which the filing identifies as fiscal 2023 [1]."
Gate2 labels: supported_single=2, not_supported=2.
- supported_single: "The table's column corresponds to the fiscal year ended January 28, 2023." — **context-dependent** ("the table"). **meta-ish** (statement about the context, not the world).
- supported_single: "The filing identifies the fiscal year ended January 28, 2023 as fiscal 2023." — **context-dependent** ("the filing"), **meta-ish** (talks about what the filing "identifies as", i.e. the DOCUMENT rather than the fact).
- not_supported ×2: text not persisted. From the answer, the two factual sentences that failed would be "an effective tax rate of 20.7%" and "a non-GAAP effective tax rate of 21.0%" — numeric claims against a table (the exact failure mode `gate2_numeric_match` was designed for, but that flag is default-off).

### Q8 — unanswerable, partial
Question: "Among the adults conducted the survey on April 25 - May 1 2022, how many adults rated Trump's government ethical standards as poor?"
Answer: "The passages do not contain any survey conducted April 25–May 1, 2022; every survey cited is dated April 25–May 1, 2018 [1]. For that 2018 survey, 36% of the public rated the ethical standards of top Trump administration officials as 'poor' [1]."
Gate2 labels: false_hedge=1, supported_single=1, not_supported=1, absence_unverified=1.
- supported_single: "Every survey cited in the passages is dated April 25–May 1, 2018." — **meta** ("the passages"), probably mislabelled as `factual` by the extractor; is a statement about retrieval contents, not a domain fact. Should have been `meta_excluded`.
- false_hedge: the 2022 denial, correctly caught by `_HEDGE_RE` and probed.
- absence_unverified + not_supported: texts not persisted.

### Q20 — multiple, answered
Answer: "The passages describe the Work Experience Milestone as including 'Career Compass Starter Workshops' and 'One Internship,' listed at '0 Units' [1]. Separately, the Field Service Project is described as 'A team consulting practicum …' at '8 Units' [1]. The passages do not state how many weeks students need to reach the Work Experience Milestone."
Gate2 labels: supported_single=2, absence_unverified=2. No text in verified_facts (full answer, not partial — text only persisted for partials).

### Q29 — table, partial
Question: "Which executive directors have attended Board Meetings more than 6 times?"
Answer: "Among the executive directors listed, Mr. S.V. Shanbhag attended 7 Board Meetings, which is more than 6 [1]. The other executive directors attended fewer: Mr. K.K. Modi 6, Mr. Lalit Kumar Modi 3, and Mr. Samir Kumar Modi 5 [1]…"
Gate2 labels: supported_single=2, not_supported=3, false_hedge=1.
- supported_single: "Mr. S.V. Shanbhag attended 7 Board Meetings."
- supported_single: "Mr. S.V. Shanbhag attended more than 6 Board Meetings." — **redundant with the above** (not independent; derived by comparison); the extractor emits both.
- not_supported ×3: likely the compound "Mr. K.K. Modi 6, Mr. Lalit Kumar Modi 3, and Mr. Samir Kumar Modi 5" split into three — three numeric claims into a table, with `gate2_numeric_match` off.

### Q84 — table, abstained (hit regen cap)
Abstention_reason lists the unsupported claims verbatim:
- not_supported: "The Best Buy 10-K passages report total deferred tax assets of $1,117 million as of January 28, 2023." — **meta-ish** attribution wrapper ("the passages report X") that the prompt explicitly warned against; the wrapper is exactly what makes NLI neutral here.
- not_supported: "The Best Buy 10-K passages report total deferred tax liabilities of $(1,014) million…" — same.
- not_supported: "The Best Buy 10-K passages report net deferred tax assets (liabilities) of $(47) million…" — same.
All three state numbers that are in a markdown table in the retrieved set; NLI
misreads the table, `gate2_numeric_match` would plausibly rescue them but is off.

### Q96 — text, answered
Verified_facts:
- supported_single: "50% of the public says the Republican Party has good policy ideas."
- supported_single: "50% of the public says the Democratic Party has good policy ideas."
- supported_single: "41% of the public says the Republican Party has high ethical standards."
- supported_single: "42% of the public says the Democratic Party has high ethical standards."
- supported_single: "19% of Americans say they follow news about congressional elections in their state or district very closely."
- supported_single: "The survey described was conducted April 25–May 1, 2018." — **context-dependent** ("The survey described").
- supported_single: "The survey described was not conducted in 2022." — **context-dependent**; also arguably non-verifiable (negative without a specific denial pattern — the hedge regex did not fire because "was not conducted in 2022" lacks a `_HEDGE_RE` verb like "mentioned/discussed").

### Q113 — table, abstained (regen cap)
- not_supported: "The Costco consolidated balance sheet reports 'Total Costco stockholders' equity' of $17,564 million at the end of fiscal 2021." — **compound-with-wrapper**: an attributive wrapper ("the balance sheet reports") + quoted line-item + number. Three sub-assertions bundled.
- not_supported: "The Costco consolidated balance sheet reports 'Noncontrolling interests' of $514 million at the end of fiscal 2021." — same shape.
- not_supported: "The Costco consolidated balance sheet reports 'TOTAL EQUITY' of $18,078 million at the end of fiscal 2021." — same shape.

### Q133 — multiple, abstained (regen cap)
Abstention_reason:
- not_supported: "The survey passages concern Donald Trump, not Joe Biden." — **meta** (statement about retrieval contents); should have been `meta_excluded`.
- not_supported: "One of the other passages concerns a logical-reasoning framework." — **meta**, same.
- not_supported: "One of the other passages concerns a Best Buy annual report." — **meta**, same.
All three are statements about the retrieval set rather than the world. The
`meta` label in the prompt covers exactly this ("Passage 2 is unrelated"), but
the LLM did not apply it, and the `_PASSAGE_IDENTITY_RE` regex only matches
bare "Passage N is …" phrasings, not "the survey passages concern X".

### Q136 — text, answered
Verified_facts (seven of them, three compound):
- supported_single: "With GPT-4 as the base model, Logic-LM without self-refinement scores 83.20 on PrOntoQA."
- supported_single: same, 79.66 on ProofWriter.
- supported_single: same, 87.63 on LogicalDeduction.
- supported_single: same, 43.04 on AR-LSAT.
- supported_single: **COMPOUND (five facts)**: "With GPT-4 as the base model, the Standard scores are 77.40 on PrOntoQA, 52.67 on ProofWriter, 69.11 on FOLIO, 71.33 on LogicalDeduction, and 33.33 on AR-LSAT."
- supported_single: **COMPOUND (five facts)**: "With GPT-4 as the base model, the CoT scores are 98.79 on PrOntoQA, 68.11 on ProofWriter, 70.58 on FOLIO, 75.25 on LogicalDeduction, and 35.06 on AR-LSAT."
- supported_single: "Logic-LM exceeds both the Standard and CoT baselines on LogicalDeduction." — derived comparison. **Context-dependent** on the prior claims; if NLI happened to clear the first premise without the comparator, it would still read as entailed.

The decomposition is inconsistent on splitting granularity: it split
Logic-LM-scores by dataset into four atoms, but bundled Standard and CoT scores
into one five-way compound each. Same answer, same column-vs-row shape, different
split.

### Q190 — figure, partial
Verified_facts:
- supported_single: "The 318,000 share figure is labeled as the fourth quarter only." — **context-dependent** ("The 318,000 share figure"; no antecedent inside the claim), **meta-ish** ("is labeled as" talks about the document's formatting rather than a domain fact).

### Q196 — figure, abstained (regen cap)
Abstention_reason:
- not_supported: "A passage lists captions for sensory bandwidths including Sight, Touch, and Hearing/Smell." — **meta** ("a passage lists"); should have been `meta_excluded`; also **compound** (three items in one claim).
- not_supported: "The caption for Sight is 'Same bandwidth as a computer network'." — **context-dependent** ("the caption for Sight" relies on the prior sentence to name the figure).
- not_supported: "The caption for Touch is 'USB Key'." — same.
- not_supported: "The caption for Hearing/Smell is 'Hard Disk'." — same.

### Flag summary across these 10

- **Compound (multiple facts in one claim):** Q29 compound row ("… 6 … 3 … 5"), Q84 all three deferred-tax lines (attributive + value + date), Q113 all three balance-sheet lines (same shape), Q136 Standard and CoT lines (5-way each), Q196 "lists captions for Sight, Touch, and Hearing/Smell".
- **Context-dependent (unresolved reference):** Q2 "the table" / "the filing", Q96 "the survey described", Q190 "the 318,000 share figure", Q196 "the caption for Sight / Touch / Hearing/Smell", Q29 derived "more than 6", Q136 "Logic-LM exceeds both … baselines".
- **Non-verifiable / meta that slipped past the `meta` label:** Q8 "Every survey cited in the passages is dated …", Q45 "The only passage using the phrase 'rely heavily' …", Q84 and Q113 attributive wrappers "the X 10-K passages report …", Q133 all three "the survey passages concern …", Q196 "A passage lists captions …".

## 5. Whole-run statistics

Computed from the 36-question tier-1 JSON (`gate2_labels` counter per
question).

- **Total claim verdicts:** 141 across 36 answers.
- **Average claims per answer:** 3.92. Min 0 (two `abstained`-with-empty answers, Q23 and Q50 — no answer produced, no claims), max 13 (Q136).
- **Verdict distribution (count, share of total):**

  | Verdict | n | share |
  |---|---|---|
  | supported_single | 56 | 39.7% |
  | not_supported | 36 | 25.5% |
  | absence_unverified | 23 | 16.3% |
  | meta_excluded | 15 | 10.6% |
  | caption_only_uncertified | 4 | 2.8% |
  | supported_presence | 3 | 2.1% |
  | false_hedge | 3 | 2.1% |
  | supported_combination | 1 | 0.7% |

  No `external_unsupported`, no `visually_verified`, no `supported_numeric`,
  no `visual_counted` in this run.

- **Outcome distribution:** abstained=16, partial=9, answered=8, refused=3.
- **Avg regenerations:** 0.94 per answer.

- **NLI score distribution for grounded vs unsupported:** **cannot be computed
  from the saved records.** `entailment_prob` is written to the per-claim log
  inside `pipeline_log.gate2_event` (pipeline_log.py:236-242), but the eval
  harness only materialises `gate2_labels=Counter(verdict)` and
  `verified_facts=[claim_text]` into the JSON (`mmlongbench_runner.py:370-377`);
  it never persists NLI probabilities. To answer "is there a cluster of
  near-threshold claims (0.4-0.6)" would require either (a) re-running tier 1
  with a harness patch that writes `gate2_verdict.claims[*].entailment_prob`
  to each question record, or (b) pulling scores from the LangSmith run for
  this evaluation (project `verirag`, named run `check_groundedness`). Neither
  is in scope for an analysis-only audit; flagging it as the main gap.

  What can be said without the probabilities: 36 `not_supported` verdicts over
  141 total claims is a 25.5% fail-rate, and that rate IS high enough that a
  near-threshold cluster is plausible — Q84, Q113, Q136, Q196 all show the
  "numbers that are in a markdown table but NLI can't read the table" pattern
  (see §4), which is the canonical near-threshold case this codebase already
  knows about (comment at `gate2_groundedness.py:362-366` quotes 0.0057-0.49
  measured scores on true cell values).

## 6. Factual-precision metric over final answers in `eval/`?

**No.** `eval/` has only the MMLongBench answer-level metrics
(`accuracy`, `f1`, `recall`, `precision`) at `mmlongbench_scorer.py:447-457`.
Those metrics treat the whole answer as one unit, extracted to a value (via
`gemini-2.5-flash`) and compared against ground truth. There is no
claim-decomposition pass over the final answer, no per-claim correctness
label, and no FActScore-style supported-claims / total-claims ratio reported
anywhere in `eval/`. The closest adjacent metric is `hallucination_rate` in
`outcome_metrics` (`harness.py:116`), which is answer-level — "of fully
verified answers, how many were factually wrong" — not claim-level.

## Assessment — would VeriScore-style extraction materially change outcomes?

VeriScore's recipe, as a reminder, is: (a) **extract only verifiable claims**
(drop opinions, hedges, meta); (b) give the extractor a **neighbouring-sentence
context window** around each target sentence; (c) no separate decontextualize
or rewrite pass — the context window is expected to produce standalone claims
in one shot.

Mapping each piece onto what we see in tier 1:

**(a) Verifiability filter — materially helpful.** The audit's single biggest
finding is that the `meta` type is NOT acting as a relevance filter. Count
across tier 1: 15 claims were `meta_excluded`, but the ten-answer sample in §4
already shows at least ~9 claims that SHOULD have been meta/non-verifiable and
went to NLI anyway: Q8 "Every survey cited in the passages…", Q45 both
"The … passage concerns…" claims, Q84 and Q113 "the passages report X"
wrappers (6 claims), Q133 all three "the … passages concern …" (3 claims),
Q196 "A passage lists…". Extrapolating conservatively (half of §4's rate) to
36 questions, ~20-30 claims across the full run are meta or non-verifiable
statements that currently reach NLI. Several of them score
`not_supported` because the attributive wrapper ("the passages report …") is
exactly the construction the prompt warns against — NLI reads them as
neutral. A VeriScore-style verifiability filter, correctly applied, would
excluded these instead, which would turn a block of `not_supported`-only
answers (Q84, Q113, Q133) into fully-grounded answers OR into clean refusals.
Q84 and Q113's abstentions are directly attributable: all three unsupported
claims in each are attributive wrappers around table values.

**(b) Neighbouring-sentence context — materially helpful.** The present
extractor sees the whole answer in one shot, which is actually a strictly
larger context than VeriScore's window, so this would not help directly. BUT
VeriScore couples the window with "write the claim so a stranger could read
it alone", and the empirical evidence in §4 says that phrasing works better
than our current "Resolve pronouns so it stands alone" wording for one reason:
VeriScore is given shorter chunks and so has less choice about leaving a
reference unresolved. In a short window "The table's column corresponds to
January 28, 2023" cannot stand because "the table" doesn't exist in the
window; in our current whole-answer prompt it does ("the table" references
an earlier sentence). So the net effect would be fewer context-dependent
claims — in §4 I flagged ~10 such claims out of ~30 I could inspect, i.e. a
third. Most of those cleared NLI anyway, so this helps precision (fewer
claims where NLI is accidentally right) more than it helps grounding rates.

**(c) No decontextualize pass — neutral.** We also don't have one, so no
change.

**Estimated change to tier-1 Gate 2 outcomes:**

- Of 36 questions, **3-5 abstentions** would most plausibly flip to grounded
  answers if the relevance filter were in place: Q84, Q113, Q133 are the
  clearest candidates (their failed-claim lists are 100% meta/attributive
  wrappers; see abstention_reason excerpts in §4). Q136 would still have a
  real compound-splitting problem to resolve separately. Q196 is a figure-
  caption case that `caption_only_uncertified` already handles; relevance
  filtering alone would not rescue it.
- Of 141 total verdicts, roughly **20-30 (14-21%)** would be reclassified: the
  meta/wrapper claims currently in `not_supported` or `supported_single` would
  move to the equivalent of `meta_excluded`. That shrinks the denominator Gate
  2 scores against — same `supported_single` share, cleaner `not_supported`
  share — and reduces the regen loop's workload on claims it cannot ever
  verify.
- The `not_supported` total of 36 is the number to watch. An upper-bound
  estimate from §4: of the ~15 unsupported-claim texts we have explicit
  evidence for (Q84 + Q113 + Q133 + Q196 all shown in abstention_reason),
  10 are meta/attributive-wrapper, 3 are figure captions, 2 are context-
  dependent numeric claims. A VeriScore-style filter plausibly removes the
  10 meta claims — reducing total `not_supported` from 36 to ~26. That alone
  would push three answers from abstained to answered.

**What VeriScore-style extraction would NOT fix:**

- Compound-claim splitting inconsistency (Q136's Standard / CoT rows, Q29's
  "6, 3, 5" bundle). VeriScore does not prescribe a splitter beyond "atomic
  per the extractor's judgement" — we have the same judgement problem.
- NLI's weakness on markdown tables (Q2, Q84, Q113). This is a verifier
  problem, not a claim-extraction problem; VeriScore's own paper leans on a
  Google-search-backed verifier, which is a bigger architectural move than
  swapping extractors.
- Figure-caption claims (Q190, Q196). Already handled by
  `caption_only_uncertified` + optional vision re-check.

**Confidence in the estimate:** moderate-to-low. I am extrapolating from the
per-claim texts that were leaked into the saved records (verified_facts and
abstention_reason), which is a biased sample — supported-single claim texts
are over-represented in `verified_facts` and the only unsupported texts we
have are the ones that survived the regen cap. The per-claim NLI scores and
the full set of claim texts were not persisted (§5), so this analysis cannot
be made rigorous without a harness patch to log them. The relevance-filter
claim (biggest finding) is on the firmest ground: I can point to specific
answers whose abstention_reason is 100% composed of attributive-wrapper
claims, and on those the cause-and-effect is direct.
