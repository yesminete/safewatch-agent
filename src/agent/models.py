"""
src/agent/models.py — Central data models for SafeWatch Agent (final).

Hierarchy:
  Evidence          → atomic visual observation (what the Observer saw)
  EvidenceRelation  → relational observation (how entities relate across time)
  EvidenceStore     → container for both Evidence and EvidenceRelation
  Hypothesis        → candidate incident, referencing Evidence/Relation IDs
  VerifiedHypothesis→ Hypothesis after Verifier critique
  EscalationDecision→ operational decision from Reviewer
  DecisionGraph     → full audit trail as a directed graph
  RunMetrics        → per-run statistics

Design principle:
  The Observer produces facts. The Detector and Verifier produce interpretations.
  No component downstream of the Observer may introduce new visual information.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional, Any
from pydantic import BaseModel, Field, model_validator


# ══════════════════════════════════════════════════════════════════════════════
# EVIDENCE — atomic observations
# ══════════════════════════════════════════════════════════════════════════════

class EvidenceType(str, Enum):
    PERSON      = "person"
    OBJECT      = "object"
    ACTION      = "action"
    LOCATION    = "location"
    ENVIRONMENT = "environment"
    UNCERTAIN   = "uncertain"


class Evidence(BaseModel):
    """
    A single atomic visual observation produced by the Observer.
    Immutable after creation. Referenced by ID downstream.
    """
    id:          int           = Field(description="Globally unique E-ID (E001, E002, …)")
    timestamp:   float         = Field(ge=0.0)
    frame_index: Optional[int] = Field(default=None)
    type:        EvidenceType
    description: str           = Field(min_length=5)
    confidence:  float         = Field(ge=0.0, le=1.0)
    source:      str           = Field(default="observer")

    class Config:
        frozen = True


# ══════════════════════════════════════════════════════════════════════════════
# EVIDENCE RELATION — inter-entity relational observations
# ══════════════════════════════════════════════════════════════════════════════

class RelationType(str, Enum):
    CAUSAL_SEQUENCE = "causal_sequence"  # A directly caused B
    SPATIAL_CONTACT = "spatial_contact"  # A and B made physical contact
    CONVERGENCE     = "convergence"      # entities move toward each other
    DEPARTURE       = "departure"        # entity leaves scene or other entity
    STATE_CHANGE    = "state_change"     # entity changes posture/position/state
    PERSISTENCE     = "persistence"      # condition continues across multiple frames
    INTERACTION     = "interaction"      # general inter-entity event


class EvidenceRelation(BaseModel):
    """
    A relational observation connecting two or more Evidence objects.

    This is what the Observer produces when it sees something *happening between*
    entities across frames — not just what is present, but what connects them.

    Example:
      R012 | causal_sequence | t=8–12s |
      "Following contact between the individuals, the second person ends up on the ground"
      involves: [E002, E003] | confidence: 0.82

    The Detector uses relations to build hypotheses about incident type.
    The Verifier checks whether the relations are consistent with a hypothesis.
    """
    id:               int           = Field(description="Globally unique R-ID (R001, R002, …)")
    timestamp_start:  float         = Field(ge=0.0)
    timestamp_end:    float         = Field(ge=0.0)
    relation_type:    RelationType
    description:      str           = Field(min_length=10,
                          description="Factual description of the relationship — no incident classification")
    involved_evidence: list[int]    = Field(min_length=1,
                          description="Evidence IDs that participate in this relation")
    confidence:       float         = Field(ge=0.0, le=1.0)
    source:           str           = Field(default="observer")

    @model_validator(mode="after")
    def end_after_start(self):
        if self.timestamp_end < self.timestamp_start:
            raise ValueError("timestamp_end must be >= timestamp_start")
        return self

    class Config:
        frozen = True


# ══════════════════════════════════════════════════════════════════════════════
# EVIDENCE STORE
# ══════════════════════════════════════════════════════════════════════════════

class EvidenceStore(BaseModel):
    """
    Container for all Observer output: atomic Evidence + EvidenceRelations.
    Read-only by all downstream agents.
    """
    people:                 list[Evidence]         = Field(default_factory=list)
    objects:                list[Evidence]         = Field(default_factory=list)
    actions:                list[Evidence]         = Field(default_factory=list)
    locations:              list[Evidence]         = Field(default_factory=list)
    environment:            list[Evidence]         = Field(default_factory=list)
    uncertain_observations: list[Evidence]         = Field(default_factory=list)
    timeline:               list[Evidence]         = Field(default_factory=list)
    relations:              list[EvidenceRelation] = Field(default_factory=list)

    # ── Evidence accessors ─────────────────────────────────────────────────

    def _raw_all(self) -> list[Evidence]:
        return (self.people + self.objects + self.actions +
                self.locations + self.environment + self.uncertain_observations)

    def all(self) -> list[Evidence]:
        """Deduplicated Evidence objects sorted by timestamp."""
        seen: set[int] = set()
        result: list[Evidence] = []
        for ev in self._raw_all():
            if ev.id not in seen:
                seen.add(ev.id)
                result.append(ev)
        return sorted(result, key=lambda e: e.timestamp)

    def by_id(self, evidence_id: int) -> Optional[Evidence]:
        for ev in self.all():
            if ev.id == evidence_id:
                return ev
        return None

    def ids(self) -> set[int]:
        return {ev.id for ev in self.all()}

    def confidence_above(self, threshold: float) -> list[Evidence]:
        return [ev for ev in self.all() if ev.confidence >= threshold]

    # ── Relation accessors ─────────────────────────────────────────────────

    def relation_by_id(self, relation_id: int) -> Optional[EvidenceRelation]:
        for r in self.relations:
            if r.id == relation_id:
                return r
        return None

    def relation_ids(self) -> set[int]:
        return {r.id for r in self.relations}

    def relations_for_evidence(self, evidence_id: int) -> list[EvidenceRelation]:
        """Return all relations that involve a given Evidence ID."""
        return [r for r in self.relations if evidence_id in r.involved_evidence]

    # ── Prompt representations ─────────────────────────────────────────────

    def to_prompt_repr(self) -> str:
        """Combined evidence + relations representation for LLM prompts."""
        lines = ["EVIDENCE:"]
        for ev in self.all():
            lines.append(
                f"  [E{ev.id:03d}] t={ev.timestamp:.1f}s | {ev.type.value:<11} | "
                f"conf={ev.confidence:.2f} | {ev.description}"
            )
        if self.relations:
            lines.append("\nRELATIONS:")
            for r in sorted(self.relations, key=lambda x: x.timestamp_start):
                ev_refs = ", ".join(f"E{eid:03d}" for eid in r.involved_evidence)
                lines.append(
                    f"  [R{r.id:03d}] t={r.timestamp_start:.1f}–{r.timestamp_end:.1f}s | "
                    f"{r.relation_type.value:<18} | conf={r.confidence:.2f} | "
                    f"{r.description}  [{ev_refs}]"
                )
        return "\n".join(lines) if len(lines) > 1 else "  (no evidence)"

    def summary(self) -> dict:
        all_ev = self.all()
        return {
            "total_evidence":   len(all_ev),
            "total_relations":  len(self.relations),
            "by_type": {
                "people":      len(self.people),
                "objects":     len(self.objects),
                "actions":     len(self.actions),
                "locations":   len(self.locations),
                "environment": len(self.environment),
                "uncertain":   len(self.uncertain_observations),
            },
            "confidence": {
                "mean": round(sum(e.confidence for e in all_ev) / max(len(all_ev), 1), 3),
                "high": sum(1 for e in all_ev if e.confidence >= 0.75),
                "low":  sum(1 for e in all_ev if e.confidence < 0.50),
            },
        }


# ══════════════════════════════════════════════════════════════════════════════
# HYPOTHESIS
# ══════════════════════════════════════════════════════════════════════════════

class Hypothesis(BaseModel):
    """
    A candidate incident produced by the Detector.
    References both Evidence IDs (E###) and Relation IDs (R###).
    """
    hypothesis_id:        int
    incident_type:        str
    supporting_evidence:  list[int] = Field(min_length=1,
                              description="Evidence IDs (E###) that support this hypothesis")
    supporting_relations: list[int] = Field(default_factory=list,
                              description="Relation IDs (R###) that support this hypothesis")
    missing_evidence:     list[int] = Field(default_factory=list)
    confidence:           float     = Field(ge=0.0, le=1.0)
    reasoning:            str       = Field(min_length=10)
    timestamp_start:      float     = Field(ge=0.0)
    timestamp_end:        float     = Field(ge=0.0)

    @model_validator(mode="after")
    def end_after_start(self):
        if self.timestamp_end < self.timestamp_start:
            raise ValueError("timestamp_end must be >= timestamp_start")
        return self


# ══════════════════════════════════════════════════════════════════════════════
# VERIFIED HYPOTHESIS
# ══════════════════════════════════════════════════════════════════════════════

class VerificationDecision(str, Enum):
    ACCEPT             = "accept"
    REJECT             = "reject"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class EvidenceStrength(str, Enum):
    STRONG   = "strong"
    MODERATE = "moderate"
    WEAK     = "weak"


class VerifiedHypothesis(BaseModel):
    hypothesis_id:              int
    decision:                   VerificationDecision
    final_confidence:           float = Field(ge=0.0, le=1.0)
    evidence_strength:          EvidenceStrength
    accepted_evidence_ids:      list[int] = Field(default_factory=list)
    accepted_relation_ids:      list[int] = Field(default_factory=list,
                                    description="Relation IDs the Verifier found credible")
    weak_evidence_ids:          list[int] = Field(default_factory=list)
    contradictory_evidence_ids: list[int] = Field(default_factory=list)
    confidence_delta:           float
    critique:                   str   = Field(min_length=10)


# ══════════════════════════════════════════════════════════════════════════════
# ESCALATION DECISION
# ══════════════════════════════════════════════════════════════════════════════

class EscalationLevel(str, Enum):
    IGNORE               = "ignore"
    LOG_ONLY             = "log_only"
    NOTIFY_OPERATOR      = "notify_operator"
    ESCALATE_IMMEDIATELY = "escalate_immediately"


class EscalationDecision(BaseModel):
    level:           EscalationLevel
    justification:   str            = Field(min_length=10)
    cited_evidence:  list[int]      = Field(default_factory=list)
    cited_relations: list[int]      = Field(default_factory=list,
                         description="Relation IDs central to the escalation decision")
    urgency_seconds: Optional[int]  = Field(default=None)
    operator_note:   str            = Field(default="")


# ══════════════════════════════════════════════════════════════════════════════
# DECISION GRAPH
# ══════════════════════════════════════════════════════════════════════════════

class GraphNodeType(str, Enum):
    EVIDENCE     = "evidence"
    RELATION     = "relation"
    HYPOTHESIS   = "hypothesis"
    VERIFICATION = "verification"
    DECISION     = "decision"
    REPORT       = "report"


class GraphNode(BaseModel):
    node_id:   str
    node_type: GraphNodeType
    label:     str
    metadata:  dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    from_id: str
    to_id:   str
    label:   str = ""


class DecisionGraph(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    def add_node(self, node: GraphNode) -> None:
        self.nodes.append(node)

    def add_edge(self, from_id: str, to_id: str, label: str = "") -> None:
        self.edges.append(GraphEdge(from_id=from_id, to_id=to_id, label=label))

    def to_mermaid(self) -> str:
        lines = ["flowchart TD"]
        type_styles = {
            GraphNodeType.EVIDENCE:     ":::evidence",
            GraphNodeType.RELATION:     ":::relation",
            GraphNodeType.HYPOTHESIS:   ":::hypothesis",
            GraphNodeType.VERIFICATION: ":::verification",
            GraphNodeType.DECISION:     ":::decision",
            GraphNodeType.REPORT:       ":::report",
        }
        for node in self.nodes:
            safe_id    = node.node_id.replace("-", "_")
            safe_label = node.label.replace('"', "'")[:60]
            style      = type_styles.get(node.node_type, "")
            lines.append(f'    {safe_id}["{safe_label}"]{style}')
        for edge in self.edges:
            src = edge.from_id.replace("-", "_")
            dst = edge.to_id.replace("-", "_")
            lbl = f"|{edge.label}|" if edge.label else ""
            lines.append(f"    {src} -->{lbl} {dst}")
        lines += [
            "    classDef evidence     fill:#3498db,color:#fff,stroke:#2980b9",
            "    classDef relation     fill:#1abc9c,color:#fff,stroke:#16a085",
            "    classDef hypothesis   fill:#e67e22,color:#fff,stroke:#d35400",
            "    classDef verification fill:#9b59b6,color:#fff,stroke:#8e44ad",
            "    classDef decision     fill:#e74c3c,color:#fff,stroke:#c0392b",
            "    classDef report       fill:#27ae60,color:#fff,stroke:#229954",
        ]
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# RUN METRICS
# ══════════════════════════════════════════════════════════════════════════════

class RunMetrics(BaseModel):
    hypotheses_generated:        int
    hypotheses_accepted:         int
    hypotheses_rejected:         int
    hypotheses_needs_review:     int
    suppression_rate:            float
    total_evidence:              int
    total_relations:             int
    avg_evidence_per_hypothesis: float
    avg_relations_per_hypothesis: float
    evidence_utilization_rate:   float
    relation_utilization_rate:   float
    high_confidence_evidence:    int
    verifier_confidence_delta:   float
    escalation_level:            str
    escalation_justified:        bool
    total_api_calls:             int
    total_duration_s:            float
    confidence_distribution:     dict[str, int]

    def to_text(self) -> str:
        lines = [
            "─" * 55,
            "RUN METRICS",
            "─" * 55,
            f"  Hypotheses generated   : {self.hypotheses_generated}",
            f"  Hypotheses accepted    : {self.hypotheses_accepted}",
            f"  Hypotheses rejected    : {self.hypotheses_rejected}",
            f"  Suppression rate       : {self.suppression_rate:.1%}",
            f"  Evidence total         : {self.total_evidence}",
            f"  Relations total        : {self.total_relations}",
            f"  Evidence utilization   : {self.evidence_utilization_rate:.1%}",
            f"  Relation utilization   : {self.relation_utilization_rate:.1%}",
            f"  Verifier conf delta    : {self.verifier_confidence_delta:+.3f}",
            f"  Escalation level       : {self.escalation_level.upper()}",
            f"  API calls              : {self.total_api_calls}",
            f"  Duration               : {self.total_duration_s:.1f}s",
            "─" * 55,
        ]
        return "\n".join(lines)
