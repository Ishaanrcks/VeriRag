# Why queries sometimes take 17-25 minutes: investigation

Branch `feature/llm-timeout`, 2026-12-16. Measured on the dev laptop (Apple, **8 GB RAM**, macOS).
No file under `src/` was changed. Tooling for every number below is in `scripts/perf_investigation/`.

## Verdict on the suspected cause: REFUTED

Suspected (from an earlier session, never measured): the LLM client in `src/verirag/llm/client.py:86`
keeps one pooled connection forever, a stale keep-alive socket in `CLOSE_WAIT` blocks a call for up to
the SDK's 600 s default timeout, and that is the stall.

Decision rule: CONFIRMED needs *all four* of: a stall observed; time spent waiting on the socket rather
than on CPU; a dead or `CLOSE_WAIT` connection held to the API host; an independent request succeeding
at the same moment.

| Required for CONFIRMED | Observed |
|---|---|
| A stall was observed | Yes, twice (1498 s and 1391 s) |
| Time spent waiting on the socket | **No.** No LLM call was in flight for more than ~1.6 s at any point; the stall was in local work |
| Process held a `CLOSE_WAIT` connection | Yes, but irrelevant: nothing was using it |
| Independent request succeeded at that moment | Yes (1.06 s on a fresh connection) |

It is not merely "unproven": the evidence contradicts it for every stall I captured.

## What the time was actually spent on: memory thrashing

Same pipeline, instrumented (`trace_llm.py` records each SDK call, and samples CPU, memory, page-ins and
sockets every 5 s).

| Run / stage | Wall | LLM wait | Process state | Page-ins | Resident size |
|---|---|---|---|---|---|
| Run 1, Q1 (healthy) | 24 s | 1.9 s | mostly sleeping | 181k | 23-168 MB |
| Run 1, Q2 (healthy) | 28 s | 2.2 s | mostly sleeping | 160k | 14-85 MB |
| **Run 1, Q3 (stalled)** | **1498 s** | **1.9 s** | **`U` in 242 of 272 samples** | **6,401,403** | 4-143 MB |
| Run 2, Q1 | 45 s | 2.4 s | | 206k | |
| Run 2, Q2 | 180 s | 3.5 s | | 1.17M | |
| **Run 2, Q3 (stalled, then finished)** | **1391 s** | **2.3 s** | **`U` in 217 of 258 samples** | **4,479,376** | 6-84 MB |

In Run 1's stall the query's two LLM calls finished within the first ~8 seconds (about 1 s each). For the
remaining ~25 minutes no call existed at all; the process sat in uninterruptible disk wait (`U`), almost
entirely evicted from RAM, paging itself back in (8,000-57,000 pages per 5 s). Run 2's Q3 shows the same
signature (2.3 s of total LLM wait over 1391 s, `U` in 84% of samples) but I did not keep per-call timestamps
for it.

The pipeline process needs about **3.6 GB** (`footprint`, three local models loaded: embedder, reranker,
NLI). During the stalls the machine had ~7.4 GB of 8 GB in use, with 4.2 GB wired and 2 GB compressed
(Chrome, VS Code and others open), leaving the pipeline too little. After the runs the same machine
showed 3.2 GB used and 4.4 GB free, so available memory swings widely. The slow state is not constant,
which is why it looked random.

A second, network-free reproduction: starting a fresh process that only loads the three models took
**472 s** once (reranker load 174 s, one inference per model 209 s) and **17-22 s** on the three other
runs with identical code. No LLM call is made in that script.

Causal proof was not attempted (it would mean deliberately forcing this laptop into swap). The case is
observational but consistent across three independent signatures: per-sample process state, page-in
counts, and stalls with no call in flight. Closing memory-heavy applications before a run is the cheapest
test of it.

### The `CLOSE_WAIT` socket is a red herring

During Run 1's stall the process held `CLOSE_WAIT` connections to the API host (126 sightings across 68
snapshots). They are idle pooled connections the server had already closed, which the HTTP client
discards when it next needs one. They were present while nothing was waiting on them. An earlier
session saw one on a hung server and read it as the cause.

### Experiment A: the cached client does not stall after idle gaps

One long-lived client (like the `lru_cache`d one) and a fresh client, called after idle gaps. Timeout 60 s
and no retries inside the experiment only, so a stale connection would appear as a timeout.

| Idle gap | Cached client | Fresh client |
|---|---|---|
| 10 s | ok 1.44 s | ok 0.50 s |
| 60 s | ok 0.54 s | ok 0.46 s |
| 120 s | ok 0.68 s | ok 0.47 s |
| 240 s | ok 0.54 s | ok 0.50 s |
| 420 s | ok 0.92 s | ok 0.59 s |
| 600 s | ok 0.88 s | ok 0.90 s |

Back to back: cached 0.36-0.82 s, fresh 0.48-0.67 s. Connection reuse saves ~0.1-0.2 s per call. This
tested idle up to 10 minutes on one network; it does not prove a stale socket can never happen (for
example after the laptop sleeps), only that it is not what happened here.

## Startup

A cold `H.startup()` takes ~101-108 s, and **~82-86 s of it is 116 serial LLM calls** (contextual
prefixing of the demo corpus, ~0.7 s each). Local model loading is ~8-11 s when the machine is healthy.

Hugging Face Hub update checks cost **~2-3 s** per start, not minutes:

| Run (fresh process, alternating) | Hub | Model loads | Total |
|---|---|---|---|
| default_1 | online | 247.9 s | 472 s (thrashing) |
| offline_1 | offline | 7.6 s | 17 s |
| default_2 | online | 10.7 s | 20 s |
| offline_2 | offline | 8.7 s | 22 s |

An earlier session reported startup falling from 27 minutes to ~2 minutes with the Hub disabled. That is
not supported: identical default runs took 20 s, and the slow one was the first run regardless of the
setting. The 27-minute start was the same thrash described above.

`scripts/run_demo.sh` still sets `HF_HUB_OFFLINE=1`, because it removes a network dependency and ~2-3 s,
but only when all three models are already cached; otherwise it stays online so a first run downloads.
It also refuses to start when port 7860 is taken (Gradio otherwise silently moves to 7861).

## Verification: three real queries, Hub offline

45 s, 180 s, 1391 s. The Hub-offline setting did **not** prevent the stall, as the diagnosis predicts. Those
stalls are not the LLM client and not the Hub.

## Corrections to earlier claims

* The machine has **8 GB** RAM, not 6 GB. The 6144 MB figure was the swap total.
* "Startup 27 min -> 2 min from disabling the Hub" is not supported (above).
* A `CLOSE_WAIT` socket on a hung process does not imply a hung connection (above).

## What changed

Nothing under `src/`. Phase 2 (timeout, keep-alive expiry) was not done because the diagnosis was not
confirmed: a shorter timeout would have added spurious failures without removing the stalls. Added:
`scripts/run_demo.sh` (+ `tests/test_run_demo_script.py`) and `scripts/perf_investigation/`.

The 600 s default timeout is still a latent risk in principle. It was never observed to bite here, and a
short timeout changes failure behaviour, so it should wait for evidence of a genuine socket stall.

## What to investigate next

1. **Reduce the pipeline's working set, or free memory for it.** 3.6 GB for three models on an 8 GB laptop
   with a browser and an editor open is the problem. Options that do not change outputs: close memory-
   heavy apps for runs; run the demo and benchmark off-laptop (Modal, HF Space); load the reranker and NLI
   models lazily or release them between stages. Anything that changes numerics (fp16, quantisation) would
   change scores and is not a free fix.
2. **Find what is holding 4.2 GB wired** during the first run (it was 1.2 GB in the second). Nothing else
   in this investigation explains it.
3. **Make memory pressure visible.** The tracer's page-in and process-state samples distinguish this
   from a network stall in seconds; a cheap guard in the demo (warn when page-ins per 5 s stay high)
   would have saved the long waits.
4. Only if a stall ever appears with an LLM call in flight for 150 s or more (the tracer's snapshot will
   record it), revisit Phase 2.

## Re-running

```
PERF_OUT=/tmp/perf python scripts/perf_investigation/breakdown.py       # IDLE_GAPS="0,0,300,600" by default
python scripts/perf_investigation/analyze_B.py /tmp/perf/events_B.jsonl
python scripts/perf_investigation/probe_idle.py                          # GAPS=10,60,120,240,420,600
python scripts/perf_investigation/startup_probe.py LABEL                 # run with and without HF_HUB_OFFLINE=1
```
