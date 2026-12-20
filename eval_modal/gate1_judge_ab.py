"""Gate 1 escalation judge A/B (v1 vs v2) on the real MMLongBench index.

    modal run eval_modal/gate1_judge_ab.py::probe_main            # which questions hit the judge
    modal run --detach eval_modal/gate1_judge_ab.py::arms --ids 3,9,...

Two stages, because only questions whose max rerank score falls in the escalation
band can be affected by the judge version:

  probe  retrieval + rerank + the REAL check_coverage threshold logic for all 88
         tier-2 questions, with the judge stubbed and every verdict forced to
         "abstain", so nothing is generated. A question is in band iff
         check_coverage chose decision_path == "llm_escalation".
  arms   for the in-band ids only, the full pipeline (retrieve -> Gate 1 -> generate
         -> Gate 2 -> extractor -> scorer) once per judge version, in two parallel
         containers. Both arms use the C1 flag set (= production after final-c2).

The judge's raw response and the real chunk text it was shown are captured per call so
quotes can be re-verified offline. The Volume is never committed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import modal  # noqa: E402

from eval_modal.image import (  # noqa: E402
    APP_PREFIX, CPU, MEMORY_MIB, STORE, TIMEOUT_SECONDS, image, secret, volume, volumes,
)

SUBSET = "eval_data/mmlongbench_subset200_v1canonical.json"
C1_FLAGS = "gate2_visual_verify"  # run_matrix.py C1: production after the final-c2 freeze
OUT = Path(__file__).resolve().parent.parent / "eval_results" / "gate1_v2"

app = modal.App(f"{APP_PREFIX}-gate1-judge-ab", image=image)


def _prepare(version: str | None) -> dict:
    from verirag.config import settings
    from verirag.eval.flags import active_flags, apply_flags

    apply_flags(C1_FLAGS)
    if version is not None:
        settings.gate1_judge_version = version
    assert settings.gate1_high_threshold == 0.15 and settings.gate1_low_threshold == 0.05
    return dict(
        flags=active_flags(), judge_version=settings.gate1_judge_version,
        gate1_high=settings.gate1_high_threshold, gate1_low=settings.gate1_low_threshold,
        max_critic_iterations=settings.max_critic_iterations,
        generation_temperature=settings.generation_temperature,
    )


def _hit_summary(h) -> dict:
    return dict(chunk_id=h.chunk_id,
                doc=Path(str(h.metadata.get("source_path") or "")).name,
                page=h.metadata.get("page"), content_type=h.metadata.get("content_type"),
                rerank_score=h.rerank_score)


@app.function(cpu=CPU, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS, retries=0,
              volumes=volumes, secrets=[secret()])
def probe(ids: str) -> dict:
    volume.reload()
    import verirag.critic.gate1_coverage as g1
    import verirag.graph.nodes as nodes
    from verirag.eval.harness import configure_store
    from verirag.generation.generator import AnswerFormat
    from verirag.graph.build import run_query

    config = _prepare(None)
    configure_store(STORE)
    wanted = [int(x) for x in ids.split(",") if x.strip()]
    rows = {q["id"]: q for q in json.loads(Path(SUBSET).read_text())["questions"]}

    calls: list[dict] = []
    real_check = g1.check_coverage
    g1._dispatch_llm_judge = lambda query, hits: ("insufficient", "probe stub")

    def probing_check(query, hits):
        v = real_check(query, hits)
        calls.append(dict(decision_path=v.decision_path, max_rerank_score=v.max_rerank_score,
                          real_verdict=v.verdict, hits=[_hit_summary(h) for h in hits]))
        # Force an abstention so the graph stops here: no generation, no Gate 2.
        return g1.Gate1Verdict(verdict="insufficient", decision_path=v.decision_path,
                               max_rerank_score=v.max_rerank_score,
                               score_spread=v.score_spread, llm_reason="probe")

    nodes.check_coverage = probing_check
    out = {}
    for qid in wanted:
        row = rows[qid]
        before = len(calls)
        run_query(row["question"], AnswerFormat.CONCISE, corpus_only=True)
        got = calls[before:]
        out[str(qid)] = dict(
            id=qid, group=row["group"], expected_verdict=row["expected_verdict"],
            gate1_calls=len(got), **(got[-1] if got else {}),
        )
        print(f"Q{qid:>4} {row['expected_verdict']:7} "
              + (f"{got[-1]['max_rerank_score']:.4f} {got[-1]['decision_path']}" if got else "NO GATE1 CALL"),
              flush=True)
    return dict(config=config, questions=out)


@app.function(cpu=CPU, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS, retries=0,
              volumes=volumes, secrets=[secret()])
def run_arm(version: str, ids: str) -> dict:
    volume.reload()
    import verirag.critic.gate1_coverage as g1
    from verirag.eval.mmlongbench_runner import run_benchmark

    config = _prepare(version)
    trace: list[dict] = []
    seen = {"raw": None}

    real_chat = g1.chat_completion

    def chat(*args, **kwargs):
        seen["raw"] = real_chat(*args, **kwargs)
        return seen["raw"]

    g1.chat_completion = chat

    def wrap(name: str, max_chunks: int | None):
        real = getattr(g1, name)

        def wrapped(query, hits):
            seen["raw"] = None
            verdict, reason = real(query, hits)
            judged = hits if max_chunks is None else hits[:max_chunks]
            trace.append(dict(
                judge=name, query=query, verdict=verdict, reason=reason,
                raw_response=seen["raw"],
                chunks=[dict(_hit_summary(h), raw_text=h.raw_text) for h in judged],
            ))
            return verdict, reason

        setattr(g1, name, wrapped)

    wrap("_llm_judge_coverage", None)
    wrap("_llm_judge_coverage_v2", g1._V2_MAX_CHUNKS)

    payload = run_benchmark(
        SUBSET, STORE, out_dir=f"/tmp/gate1ab/{version}", scope="pooled", gates=True,
        ids=[int(x) for x in ids.split(",") if x.strip()], only_ingested=True,
        resume=False, tag=f"gate1{version}", max_seconds_per_question=0,
    )
    return dict(version=version, config=config, payload=payload, trace=trace)


@app.local_entrypoint()
def probe_main(ids: str = ""):
    wanted = ids or ",".join(str(i) for i in json.loads((OUT / "tier2_ids.json").read_text()))
    result = probe.remote(wanted)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe_band.json").write_text(json.dumps(result, indent=2))
    band = [q["id"] for q in result["questions"].values() if q.get("decision_path") == "llm_escalation"]
    print(f"in band: {len(band)} of {len(result['questions'])}: {sorted(band)}")


@app.local_entrypoint()
def arms(ids: str):
    calls = {v: run_arm.spawn(v, ids) for v in ("v1", "v2")}
    OUT.mkdir(parents=True, exist_ok=True)
    for version, call in calls.items():
        result = call.get()
        (OUT / f"arm_{version}.json").write_text(json.dumps(result, indent=2, default=str))
        s = result["payload"]["metrics_strict"]
        print(f"{version}: strict accuracy {s['accuracy']:.3f} over {s['n']} questions", flush=True)
