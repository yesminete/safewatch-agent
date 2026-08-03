"""
src/agent/metrics.py — DecisionGraph builder and RunMetrics computation.
Purely deterministic — no LLM.
"""

from __future__ import annotations
from src.agent.models import (
    EvidenceStore, Hypothesis, VerifiedHypothesis,
    VerificationDecision, EscalationDecision,
    DecisionGraph, GraphNode, GraphNodeType,
    RunMetrics,
)


def build_decision_graph(
    store: EvidenceStore,
    hypotheses: list[Hypothesis],
    verified: list[VerifiedHypothesis],
    escalation: EscalationDecision,
    report_incident_type: str,
) -> DecisionGraph:
    graph   = DecisionGraph()
    hyp_map = {h.hypothesis_id: h for h in hypotheses}
    ver_map = {v.hypothesis_id: v for v in verified}

    # ── Evidence nodes ────────────────────────────────────────────────────
    for ev in store.all():
        label = f"E{ev.id:03d}: {ev.description}"
        graph.add_node(GraphNode(
            node_id=f"E{ev.id:03d}", node_type=GraphNodeType.EVIDENCE,
            label=label[:80] + "…" if len(label) > 80 else label,
            metadata={"timestamp": ev.timestamp, "confidence": ev.confidence, "type": ev.type.value},
        ))

    # ── Relation nodes + Evidence → Relation edges ────────────────────────
    for rel in store.relations:
        rid   = f"R{rel.id:03d}"
        label = f"R{rel.id:03d}: [{rel.relation_type.value}] {rel.description}"
        graph.add_node(GraphNode(
            node_id=rid, node_type=GraphNodeType.RELATION,
            label=label[:80] + "…" if len(label) > 80 else label,
            metadata={"type": rel.relation_type.value,
                      "timestamp_start": rel.timestamp_start,
                      "timestamp_end": rel.timestamp_end,
                      "confidence": rel.confidence},
        ))
        for eid in rel.involved_evidence:
            if store.by_id(eid):
                graph.add_edge(f"E{eid:03d}", rid, "involved_in")

    # ── Hypothesis nodes + Evidence/Relation → Hypothesis edges ──────────
    for hyp in hypotheses:
        hid = f"H{hyp.hypothesis_id}"
        graph.add_node(GraphNode(
            node_id=hid, node_type=GraphNodeType.HYPOTHESIS,
            label=f"H{hyp.hypothesis_id}: {hyp.incident_type} ({hyp.confidence:.0%})",
            metadata={"confidence": hyp.confidence, "incident_type": hyp.incident_type},
        ))
        for eid in hyp.supporting_evidence:
            if store.by_id(eid):
                graph.add_edge(f"E{eid:03d}", hid, "supports")
        for rid in hyp.supporting_relations:
            if store.relation_by_id(rid):
                graph.add_edge(f"R{rid:03d}", hid, "supports")

    # ── Verification nodes ────────────────────────────────────────────────
    for vh in verified:
        vid   = f"V{vh.hypothesis_id}"
        delta = f"Δ{vh.confidence_delta:+.2f}"
        graph.add_node(GraphNode(
            node_id=vid, node_type=GraphNodeType.VERIFICATION,
            label=f"Verifier: {vh.decision.value.upper()} ({delta})",
            metadata={"decision": vh.decision.value,
                      "final_confidence": vh.final_confidence,
                      "confidence_delta": vh.confidence_delta,
                      "evidence_strength": vh.evidence_strength.value},
        ))
        graph.add_edge(f"H{vh.hypothesis_id}", vid, vh.decision.value)
        for eid in vh.weak_evidence_ids:
            graph.add_edge(f"E{eid:03d}", vid, "weak")
        for eid in vh.contradictory_evidence_ids:
            # could be E or R ID
            if store.by_id(eid):
                graph.add_edge(f"E{eid:03d}", vid, "contradicts")
            elif store.relation_by_id(eid):
                graph.add_edge(f"R{eid:03d}", vid, "contradicts")

    # ── Decision node ─────────────────────────────────────────────────────
    graph.add_node(GraphNode(
        node_id="DECISION", node_type=GraphNodeType.DECISION,
        label=f"Escalation: {escalation.level.value.upper()}",
        metadata={"level": escalation.level.value, "urgency_seconds": escalation.urgency_seconds},
    ))
    for vh in verified:
        if vh.decision in (VerificationDecision.ACCEPT, VerificationDecision.NEEDS_HUMAN_REVIEW):
            graph.add_edge(f"V{vh.hypothesis_id}", "DECISION", "informs")

    # ── Report node ───────────────────────────────────────────────────────
    graph.add_node(GraphNode(
        node_id="REPORT", node_type=GraphNodeType.REPORT,
        label=f"Report: {report_incident_type.upper()}",
        metadata={"incident_type": report_incident_type},
    ))
    graph.add_edge("DECISION", "REPORT", "generates")
    return graph


def compute_metrics(
    store: EvidenceStore,
    hypotheses: list[Hypothesis],
    verified: list[VerifiedHypothesis],
    escalation: EscalationDecision,
    total_api_calls: int,
    total_duration_s: float,
) -> RunMetrics:
    n_hyp      = len(hypotheses)
    n_accepted = sum(1 for v in verified if v.decision == VerificationDecision.ACCEPT)
    n_rejected = sum(1 for v in verified if v.decision == VerificationDecision.REJECT)
    n_review   = sum(1 for v in verified if v.decision == VerificationDecision.NEEDS_HUMAN_REVIEW)
    suppression_rate = n_rejected / n_hyp if n_hyp > 0 else 0.0

    # Evidence utilization
    cited_ev_ids: set[int] = set()
    for h in hypotheses:
        cited_ev_ids.update(h.supporting_evidence)
    ev_util = len(cited_ev_ids) / len(store.ids()) if store.ids() else 0.0

    # Relation utilization
    cited_rel_ids: set[int] = set()
    for h in hypotheses:
        cited_rel_ids.update(h.supporting_relations)
    rel_util = len(cited_rel_ids) / len(store.relation_ids()) if store.relation_ids() else 0.0

    avg_ev  = sum(len(h.supporting_evidence)  for h in hypotheses) / n_hyp if n_hyp > 0 else 0.0
    avg_rel = sum(len(h.supporting_relations) for h in hypotheses) / n_hyp if n_hyp > 0 else 0.0

    conf_delta = (sum(v.confidence_delta for v in verified) / len(verified)) if verified else 0.0
    high_conf  = sum(1 for e in store.all() if e.confidence >= 0.75)

    dist: dict[str, int] = {"very_low": 0, "low": 0, "medium": 0, "high": 0}
    for v in verified:
        c = v.final_confidence
        if   c < 0.40: dist["very_low"] += 1
        elif c < 0.60: dist["low"]      += 1
        elif c < 0.80: dist["medium"]   += 1
        else:          dist["high"]     += 1

    hyp_map       = {h.hypothesis_id: h for h in hypotheses}
    accepted_ids  = {v.hypothesis_id for v in verified if v.decision == VerificationDecision.ACCEPT}
    accepted_types = {hyp_map[hid].incident_type for hid in accepted_ids if hid in hyp_map}
    esc_justified = bool(accepted_types - {"normal"}) and escalation.level.value != "ignore"

    return RunMetrics(
        hypotheses_generated=n_hyp,
        hypotheses_accepted=n_accepted,
        hypotheses_rejected=n_rejected,
        hypotheses_needs_review=n_review,
        suppression_rate=round(suppression_rate, 4),
        total_evidence=len(store.all()),
        total_relations=len(store.relations),
        avg_evidence_per_hypothesis=round(avg_ev, 2),
        avg_relations_per_hypothesis=round(avg_rel, 2),
        evidence_utilization_rate=round(ev_util, 4),
        relation_utilization_rate=round(rel_util, 4),
        high_confidence_evidence=high_conf,
        verifier_confidence_delta=round(conf_delta, 4),
        escalation_level=escalation.level.value,
        escalation_justified=esc_justified,
        total_api_calls=total_api_calls,
        total_duration_s=round(total_duration_s, 2),
        confidence_distribution=dist,
    )
