"""
src/agent/reviewer.py — Reviewer node (Layer 5: Decision Making).
"""

from __future__ import annotations
import json, time
from openai import OpenAI

from src.agent.models import (
    EvidenceStore, Hypothesis, VerifiedHypothesis,
    VerificationDecision, EscalationDecision, EscalationLevel,
)
from src.agent.prompts import reviewer as reviewer_prompts
from src.agent.json_utils import extract_json, AgentJsonError


def _apply_hard_rules(
    verified: list[VerifiedHypothesis],
    hypotheses: list[Hypothesis],
) -> EscalationLevel | None:
    accepted = [v for v in verified if v.decision == VerificationDecision.ACCEPT]
    if not accepted:
        return EscalationLevel.LOG_ONLY

    max_conf = max(v.final_confidence for v in accepted)
    hyp_map  = {h.hypothesis_id: h for h in hypotheses}
    accepted_types = {
        hyp_map[v.hypothesis_id].incident_type
        for v in accepted if v.hypothesis_id in hyp_map
    }

    if max_conf < 0.45:
        return EscalationLevel.LOG_ONLY
    if accepted_types == {"normal"} and max_conf > 0.80:
        return EscalationLevel.IGNORE
    if max_conf > 0.85 and bool({"robbery","fighting","trespassing"} & accepted_types):
        return EscalationLevel.ESCALATE_IMMEDIATELY

    return None


def run_reviewer(
    verified: list[VerifiedHypothesis],
    hypotheses: list[Hypothesis],
    store: EvidenceStore,
    client: OpenAI,
    model: str,
) -> tuple[EscalationDecision, float]:
    t0 = time.time()
    hard_override = _apply_hard_rules(verified, hypotheses)
    hyp_map = {h.hypothesis_id: h for h in hypotheses}

    accepted = [v for v in verified if v.decision == VerificationDecision.ACCEPT]
    review   = [v for v in verified if v.decision == VerificationDecision.NEEDS_HUMAN_REVIEW]

    accepted_json_list = []
    for v in accepted + review:
        h = hyp_map.get(v.hypothesis_id)
        if h:
            accepted_json_list.append({
                "hypothesis_id":        v.hypothesis_id,
                "incident_type":        h.incident_type,
                "final_confidence":     v.final_confidence,
                "evidence_strength":    v.evidence_strength.value,
                "accepted_relations":   v.accepted_relation_ids,
                "accepted_evidence":    v.accepted_evidence_ids,
                "critique":             v.critique,
            })

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": reviewer_prompts.SYSTEM},
                {"role": "user",   "content": reviewer_prompts.build_user_prompt(
                    json.dumps(accepted_json_list, indent=2),
                    store.to_prompt_repr(),
                )},
            ],
            max_tokens=500,
            temperature=0.05,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content.strip()
        parsed = extract_json(raw)

        level_raw = parsed.get("level", "log_only").lower().replace(" ", "_")
        try:
            level = EscalationLevel(level_raw)
        except ValueError:
            level = EscalationLevel.LOG_ONLY

        if hard_override is not None:
            level = hard_override

        return EscalationDecision(
            level=           level,
            justification=   parsed.get("justification", ""),
            cited_evidence=  parsed.get("cited_evidence", []),
            cited_relations= parsed.get("cited_relations", []),
            urgency_seconds= parsed.get("urgency_seconds"),
            operator_note=   parsed.get("operator_note", ""),
        ), round(time.time() - t0, 2)

    except Exception as e:
        level = hard_override or EscalationLevel.NOTIFY_OPERATOR
        return EscalationDecision(
            level=level,
            justification=f"Reviewer error — fallback: {e}",
            cited_evidence=[], cited_relations=[],
            urgency_seconds=None,
            operator_note="Reviewer node failed. Manual review recommended.",
        ), round(time.time() - t0, 2)
