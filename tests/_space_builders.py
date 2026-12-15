"""Small builders shared by the demo's tests (real pipeline dataclasses, no mocks)."""

from __future__ import annotations

from verirag.critic.gate1_coverage import Gate1Verdict
from verirag.critic.gate2_groundedness import ClaimVerdict, Gate2Verdict

_BLOCKING = {"not_supported", "external_unsupported", "caption_only_uncertified", "false_hedge"}


def g1(path: str, verdict: str = "insufficient") -> Gate1Verdict:
    return Gate1Verdict(verdict=verdict, decision_path=path, max_rerank_score=0.01, score_spread=0.0)


def cv(text: str, verdict: str, ids=(), prob: float | None = 0.9) -> ClaimVerdict:
    return ClaimVerdict(claim_text=text, claim_type="factual", verdict=verdict,
                        evidence_chunk_ids=list(ids), entailment_prob=prob)


def g2(*claims: ClaimVerdict) -> Gate2Verdict:
    blocking = [c for c in claims if c.verdict in _BLOCKING]
    return Gate2Verdict(overall_grounded=not blocking, claims=list(claims), unsupported_claims=blocking)


def handler(demo, name: str):
    """The first Python function registered on the Blocks under ``name``."""
    for dep in demo.fns.values():
        if dep.fn is not None and dep.fn.__name__ == name:
            return dep.fn
    raise KeyError(name)
