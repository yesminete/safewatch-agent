"""
src/agent/verifier.py — Verifier node (Layer 4: Critical Verification).

Runs one API call per hypothesis. Relations are the primary evaluation signal.
"""

from __future__ import annotations
import json, time
from openai import OpenAI
from pydantic import ValidationError

from src.agent.models import (
    EvidenceStore, Hypothesis,
    VerifiedHypothesis, VerificationDecision, EvidenceStrength,
)
from src.agent.prompts import verifier as verifier_prompts
from src.agent.json_utils import extract_json, AgentJsonError


def _verify_one(
    hyp: Hypothesis,
    store: EvidenceStore,
    client: OpenAI,
    model: str,
) -> tuple[VerifiedHypothesis, float]:
    t0 = time.time()

    hyp_json = json.dumps({
        "hypothesis_id":        hyp.hypothesis_id,
        "incident_type":        hyp.incident_type,
        "supporting_evidence":  hyp.supporting_evidence,
        "supporting_relations": hyp.supporting_relations,
        "missing_evidence":     hyp.missing_evidence,
        "confidence":           hyp.confidence,
        "reasoning":            hyp.reasoning,
        "timestamp_start":      hyp.timestamp_start,
        "timestamp_end":        hyp.timestamp_end,
    }, indent=2)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": verifier_prompts.SYSTEM},
                {"role": "user",   "content": verifier_prompts.build_user_prompt(
                    hyp_json, store.to_prompt_repr()
                )},
            ],
            max_tokens=700,
            temperature=0.05,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content.strip()
        parsed = extract_json(raw)

        decision_raw = parsed.get("decision", "reject").lower().replace(" ", "_")
        try:
            decision = VerificationDecision(decision_raw)
        except ValueError:
            decision = VerificationDecision.REJECT

        strength_raw = parsed.get("evidence_strength", "weak").lower()
        try:
            strength = EvidenceStrength(strength_raw)
        except ValueError:
            strength = EvidenceStrength.WEAK

        final_conf = float(parsed.get("final_confidence", hyp.confidence))
        delta      = round(final_conf - hyp.confidence, 4)

        return VerifiedHypothesis(
            hypothesis_id=              hyp.hypothesis_id,
            decision=                   decision,
            final_confidence=           final_conf,
            evidence_strength=          strength,
            accepted_evidence_ids=      parsed.get("accepted_evidence_ids", []),
            accepted_relation_ids=      parsed.get("accepted_relation_ids", []),
            weak_evidence_ids=          parsed.get("weak_evidence_ids", []),
            contradictory_evidence_ids= parsed.get("contradictory_evidence_ids", []),
            confidence_delta=           delta,
            critique=                   parsed.get("critique", "No critique provided."),
        ), round(time.time() - t0, 2)

    except Exception as e:
        return VerifiedHypothesis(
            hypothesis_id=hyp.hypothesis_id,
            decision=VerificationDecision.REJECT,
            final_confidence=0.0,
            evidence_strength=EvidenceStrength.WEAK,
            accepted_evidence_ids=[], accepted_relation_ids=[],
            weak_evidence_ids=hyp.supporting_evidence,
            contradictory_evidence_ids=[],
            confidence_delta=-hyp.confidence,
            critique=f"Verifier error — defaulting to reject: {e}",
        ), round(time.time() - t0, 2)


def run_verifier(
    hypotheses: list[Hypothesis],
    store: EvidenceStore,
    client: OpenAI,
    model: str,
) -> tuple[list[VerifiedHypothesis], float]:
    t0 = time.time()
    verified: list[VerifiedHypothesis] = []
    for hyp in hypotheses:
        vh, _ = _verify_one(hyp, store, client, model)
        verified.append(vh)
    return verified, round(time.time() - t0, 2)
