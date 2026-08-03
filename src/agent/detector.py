"""
src/agent/detector.py — Detector node (Layer 3: Hypothesis Generation).

Receives EvidenceStore (evidence + relations) and generates Hypotheses.
Relations are the primary signal — they carry the causal-temporal story.
Evidence anchors entity states.
"""

from __future__ import annotations
import json, time
from openai import OpenAI
from pydantic import ValidationError

from src.agent.models import EvidenceStore, Hypothesis
from src.agent.prompts import detector as detector_prompts
from src.agent.json_utils import extract_json, AgentJsonError


def run_detector(
    store: EvidenceStore,
    client: OpenAI,
    model: str,
    max_hypotheses: int = 4,
    max_retries: int = 2,
) -> tuple[list[Hypothesis], str, float]:
    """
    Run the Detector node.

    Returns:
        (list[Hypothesis], raw_response, duration_seconds)
    """
    t0 = time.time()
    evidence_repr = store.to_prompt_repr()
    n_ev  = len(store.all())
    n_rel = len(store.relations)

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": detector_prompts.SYSTEM},
                    {"role": "user",   "content": detector_prompts.build_user_prompt(
                        evidence_repr, n_ev, n_rel
                    )},
                ],
                max_tokens=1800,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content.strip()
            parsed = extract_json(raw)

            hypotheses: list[Hypothesis] = []
            for raw_hyp in parsed.get("hypotheses", [])[:max_hypotheses]:
                try:
                    # supporting_relations is new — default to [] if absent
                    raw_hyp.setdefault("supporting_relations", [])
                    hypotheses.append(Hypothesis(**raw_hyp))
                except (ValidationError, TypeError, KeyError):
                    pass

            if not hypotheses:
                # Smarter fallback: look at relation types before defaulting to normal
                all_ev  = store.all()
                all_rel = store.relations
                high_signal_types = {"causal_sequence", "spatial_contact", "state_change"}
                has_incident_signal = any(
                    r.relation_type.value in high_signal_types for r in all_rel
                )
                if has_incident_signal and all_rel:
                    best_rel = max(all_rel, key=lambda r: r.confidence)
                    hypotheses = [Hypothesis(
                        hypothesis_id=1,
                        incident_type="suspicious_behavior",
                        supporting_evidence=[ev.id for ev in all_ev[:3]],
                        supporting_relations=[best_rel.id],
                        missing_evidence=[],
                        confidence=best_rel.confidence * 0.8,
                        reasoning=f"R{best_rel.id:03d} ({best_rel.relation_type.value}) suggests incident activity but parsing failed. Manual classification needed.",
                        timestamp_start=best_rel.timestamp_start,
                        timestamp_end=best_rel.timestamp_end,
                    )]
                else:
                    hypotheses = [Hypothesis(
                        hypothesis_id=1,
                        incident_type="normal",
                        supporting_evidence=[all_ev[0].id] if all_ev else [1],
                        supporting_relations=[],
                        missing_evidence=[],
                        confidence=0.65,
                        reasoning="Detector found no incident-pattern relations in the evidence store.",
                        timestamp_start=0.0,
                        timestamp_end=all_ev[-1].timestamp if all_ev else 0.0,
                    )]

            return hypotheses, raw, round(time.time() - t0, 2)

        except (AgentJsonError, Exception) as e:
            last_err = e
            time.sleep(1.0)

    # Fallback
    all_ev = store.all()
    fallback = [Hypothesis(
        hypothesis_id=1, incident_type="unknown",
        supporting_evidence=[all_ev[0].id] if all_ev else [1],
        supporting_relations=[],
        missing_evidence=[], confidence=0.0,
        reasoning=f"Detector failed: {last_err}",
        timestamp_start=0.0, timestamp_end=all_ev[-1].timestamp if all_ev else 0.0,
    )]
    return fallback, f"[Detector error: {last_err}]", round(time.time() - t0, 2)
