"""
src/agent/report_builder.py — Deterministic report builder (Layer 6).

Converts verified hypotheses + evidence + relations + escalation → IncidentReport.
Only the summary field uses an LLM call, and it is grounded only in verified hypothesis text.
"""

from __future__ import annotations
import time
from openai import OpenAI

from src.agent.models import (
    EvidenceStore, Hypothesis, VerifiedHypothesis,
    VerificationDecision, EscalationDecision, EscalationLevel,
)
from src.reporting.schema import (
    IncidentReport, IncidentType, SeverityLevel,
    FalseAlarmLikelihood, PrivacyStatus,
)

_INCIDENT_TYPE_MAP: dict[str, IncidentType] = {
    "robbery":             IncidentType.ROBBERY,
    "vandalism":           IncidentType.VANDALISM,
    "fighting":            IncidentType.FIGHTING,
    "loitering":           IncidentType.LOITERING,
    "trespassing":         IncidentType.TRESPASSING,
    "theft":               IncidentType.THEFT,
    "suspicious_behavior": IncidentType.SUSPICIOUS_BEHAVIOR,
    "normal":              IncidentType.NORMAL,
    "unknown":             IncidentType.UNKNOWN,
}
_ESC_SEVERITY: dict[EscalationLevel, SeverityLevel] = {
    EscalationLevel.IGNORE:               SeverityLevel.LOW,
    EscalationLevel.LOG_ONLY:             SeverityLevel.LOW,
    EscalationLevel.NOTIFY_OPERATOR:      SeverityLevel.MEDIUM,
    EscalationLevel.ESCALATE_IMMEDIATELY: SeverityLevel.CRITICAL,
}
_ESC_REVIEW: dict[EscalationLevel, bool] = {
    EscalationLevel.IGNORE: False, EscalationLevel.LOG_ONLY: False,
    EscalationLevel.NOTIFY_OPERATOR: True, EscalationLevel.ESCALATE_IMMEDIATELY: True,
}
_ESC_FALSE_ALARM: dict[EscalationLevel, FalseAlarmLikelihood] = {
    EscalationLevel.IGNORE: FalseAlarmLikelihood.HIGH,
    EscalationLevel.LOG_ONLY: FalseAlarmLikelihood.MEDIUM,
    EscalationLevel.NOTIFY_OPERATOR: FalseAlarmLikelihood.LOW,
    EscalationLevel.ESCALATE_IMMEDIATELY: FalseAlarmLikelihood.LOW,
}
_ESC_ACTION: dict[EscalationLevel, str] = {
    EscalationLevel.IGNORE:               "No action required. Continue routine monitoring.",
    EscalationLevel.LOG_ONLY:             "Log for audit. No immediate response needed.",
    EscalationLevel.NOTIFY_OPERATOR:      "Notify a security operator for investigation.",
    EscalationLevel.ESCALATE_IMMEDIATELY: "Immediate response required. Dispatch security now.",
}


def _generate_summary(
    accepted_hyps: list[Hypothesis],
    verified: list[VerifiedHypothesis],
    escalation: EscalationDecision,
    client: OpenAI,
    model: str,
) -> str:
    if not accepted_hyps:
        return "No suspicious activity detected. The scene appears normal based on available evidence and relations."

    ver_map = {v.hypothesis_id: v for v in verified}
    context = []
    for h in accepted_hyps:
        v = ver_map.get(h.hypothesis_id)
        conf = v.final_confidence if v else h.confidence
        context.append(f"{h.incident_type} (conf {conf:.0%}): {h.reasoning}")

    prompt = (
        "Write a 2–3 sentence incident summary for a security operator. "
        "Base it ONLY on these verified hypotheses — do not add information:\n\n"
        + "\n\n".join(context)
        + f"\n\nEscalation: {escalation.level.value} — {escalation.justification}"
        + "\n\nBe factual. Do not name or identify anyone."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200, temperature=0.1,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        types = list({h.incident_type for h in accepted_hyps})
        return (
            f"Potential {' and '.join(types)} incident detected. "
            f"{len(accepted_hyps)} hypothesis(es) accepted. "
            f"Escalation: {escalation.level.value}."
        )


def build_report(
    store: EvidenceStore,
    hypotheses: list[Hypothesis],
    verified: list[VerifiedHypothesis],
    escalation: EscalationDecision,
    client: OpenAI,
    model: str,
    privacy_status: PrivacyStatus = PrivacyStatus.RAW,
    frame_count: int = 0,
) -> IncidentReport:
    hyp_map       = {h.hypothesis_id: h for h in hypotheses}
    accepted_vh   = [v for v in verified if v.decision == VerificationDecision.ACCEPT]
    review_vh     = [v for v in verified if v.decision == VerificationDecision.NEEDS_HUMAN_REVIEW]
    accepted_hyps = [hyp_map[v.hypothesis_id] for v in accepted_vh if v.hypothesis_id in hyp_map]
    review_hyps   = [hyp_map[v.hypothesis_id] for v in review_vh  if v.hypothesis_id in hyp_map]
    all_active    = accepted_hyps + review_hyps

    # Primary incident type
    if not all_active:
        primary_type = IncidentType.NORMAL
        primary_conf = 0.75
        all_ev = store.all()
        ts_start, ts_end = 0.0, (all_ev[-1].timestamp if all_ev else 0.0)
    else:
        non_normal = [h for h in accepted_hyps if h.incident_type != "normal"]
        primary_h  = max(non_normal or accepted_hyps or review_hyps,
                         key=lambda h: h.confidence)
        primary_type = _INCIDENT_TYPE_MAP.get(primary_h.incident_type, IncidentType.UNKNOWN)
        primary_conf = max(
            (v.final_confidence for v in accepted_vh if v.hypothesis_id == primary_h.hypothesis_id),
            default=primary_h.confidence,
        )
        ts_start = primary_h.timestamp_start
        ts_end   = primary_h.timestamp_end

    # Severity
    severity = _ESC_SEVERITY[escalation.level]
    if primary_type.value in {"robbery","fighting","trespassing"} and primary_conf > 0.70 and severity == SeverityLevel.MEDIUM:
        severity = SeverityLevel.HIGH

    # Evidence strings — prefer relations as primary citations
    evidence_strings: list[str] = []
    for rid in escalation.cited_relations:
        rel = store.relation_by_id(rid)
        if rel:
            evidence_strings.append(
                f"[R{rid:03d}] {rel.description} (t={rel.timestamp_start:.1f}–{rel.timestamp_end:.1f}s, conf={rel.confidence:.0%})"
            )
    cited_ev_ids: set[int] = set()
    for v in accepted_vh:
        cited_ev_ids.update(v.accepted_evidence_ids)
    for h in accepted_hyps:
        cited_ev_ids.update(h.supporting_evidence)
    for eid in sorted(cited_ev_ids):
        ev = store.by_id(eid)
        if ev:
            evidence_strings.append(f"[E{eid:03d}] {ev.description} (t={ev.timestamp:.1f}s, conf={ev.confidence:.0%})")

    if not evidence_strings:
        evidence_strings = ["No strong evidence — see decision log."]

    # Scene context
    env_desc = [e.description for e in store.environment[:3]]
    scene_context = " ".join(env_desc) if env_desc else None

    # Summary (one grounded LLM call)
    summary = _generate_summary(accepted_hyps, verified, escalation, client, model)

    return IncidentReport(
        incident_type=      primary_type,
        severity=           severity,
        start_timestamp=    ts_start,
        end_timestamp=      max(ts_end, ts_start + 0.1),
        summary=            summary,
        evidence=           evidence_strings[:10],
        confidence=         round(primary_conf, 3),
        false_alarm_likelihood= _ESC_FALSE_ALARM[escalation.level],
        recommended_action= escalation.operator_note or _ESC_ACTION[escalation.level],
        needs_human_review= _ESC_REVIEW[escalation.level],
        privacy_status=     privacy_status,
        analyzed_frame_count= frame_count,
        scene_context=      scene_context,
    )
