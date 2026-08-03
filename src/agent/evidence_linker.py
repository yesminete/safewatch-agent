"""
src/agent/evidence_linker.py — Pure Python evidence validation layer.

Runs between Observer output and Detector input.
No LLM involved — this is deterministic validation only.

Responsibilities:
  1. Validate all Evidence IDs are unique across the EvidenceStore
  2. Build the timeline (sorted by timestamp)
  3. Flag contradictory evidence pairs
  4. Flag low-confidence evidence clusters
  5. Validate any hypothesis's evidence references (used by Detector output)

This catches Observer errors before they propagate into reasoning.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from src.agent.models import Evidence, EvidenceStore, Hypothesis


# ── Validation result ─────────────────────────────────────────────────────────

@dataclass
class LinkResult:
    valid: bool
    store: EvidenceStore
    warnings: list[str] = field(default_factory=list)
    errors: list[str]   = field(default_factory=list)
    contradictions: list[tuple[int, int, str]] = field(default_factory=list)
    # ^ (evidence_id_a, evidence_id_b, reason)


# ── EvidenceLinker ────────────────────────────────────────────────────────────

class EvidenceLinker:
    """
    Validates an EvidenceStore produced by the Observer.

    Usage:
        linker = EvidenceLinker()
        result = linker.validate(raw_store)
        if result.valid:
            proceed_with(result.store)
    """

    LOW_CONFIDENCE_THRESHOLD = 0.35
    CONTRADICTION_KEYWORDS = [
        ("running", "stationary"),
        ("standing", "lying"),
        ("entering", "exiting"),
        ("crowd", "alone"),
        ("daytime", "night"),
        ("armed", "unarmed"),
    ]

    def validate(self, store: EvidenceStore) -> LinkResult:
        """
        Run all validation checks. Returns a LinkResult.
        The returned store has its timeline rebuilt correctly.
        """
        errors: list[str]   = []
        warnings: list[str] = []
        contradictions: list[tuple[int, int, str]] = []

        all_ev = store._raw_all()

        # ── Check 1: ID uniqueness ─────────────────────────────────────────
        seen_ids: dict[int, int] = {}  # id → count
        for ev in all_ev:
            seen_ids[ev.id] = seen_ids.get(ev.id, 0) + 1
        duplicates = {k: v for k, v in seen_ids.items() if v > 1}
        if duplicates:
            for eid, count in duplicates.items():
                errors.append(f"Duplicate Evidence ID {eid} appears {count} times")

        # ── Check 2: Timestamp sanity ──────────────────────────────────────
        for ev in all_ev:
            if ev.timestamp < 0:
                errors.append(f"Evidence E{ev.id:03d} has negative timestamp {ev.timestamp}")

        # ── Check 3: Low-confidence cluster ───────────────────────────────
        low_conf = [ev for ev in all_ev if ev.confidence < self.LOW_CONFIDENCE_THRESHOLD]
        if len(low_conf) > len(all_ev) * 0.5 and len(all_ev) > 3:
            warnings.append(
                f"{len(low_conf)}/{len(all_ev)} evidence objects have confidence "
                f"< {self.LOW_CONFIDENCE_THRESHOLD:.0%} — footage may be low quality"
            )

        # ── Check 4: Empty store ───────────────────────────────────────────
        if not all_ev:
            errors.append("EvidenceStore is empty — Observer produced no observations")

        # ── Check 5: Contradiction detection (keyword heuristic) ──────────
        descriptions = {ev.id: ev.description.lower() for ev in all_ev}
        for id_a, desc_a in descriptions.items():
            for id_b, desc_b in descriptions.items():
                if id_a >= id_b:
                    continue
                for kw_a, kw_b in self.CONTRADICTION_KEYWORDS:
                    if kw_a in desc_a and kw_b in desc_b:
                        contradictions.append((id_a, id_b, f"'{kw_a}' vs '{kw_b}'"))
                    elif kw_b in desc_a and kw_a in desc_b:
                        contradictions.append((id_a, id_b, f"'{kw_b}' vs '{kw_a}'"))

        if contradictions:
            for id_a, id_b, reason in contradictions:
                warnings.append(f"Possible contradiction: E{id_a:03d} vs E{id_b:03d} ({reason})")

        # ── Rebuild timeline (sorted by timestamp) ─────────────────────────
        sorted_ev = sorted(all_ev, key=lambda e: e.timestamp)
        store = store.model_copy(update={"timeline": sorted_ev})

        valid = len(errors) == 0
        return LinkResult(
            valid=valid,
            store=store,
            warnings=warnings,
            errors=errors,
            contradictions=contradictions,
        )

    def validate_hypothesis_references(
        self,
        hypotheses: list[Hypothesis],
        store: EvidenceStore,
    ) -> list[str]:
        """
        Check that every Evidence/Relation ID referenced in hypotheses actually exists.
        Returns list of error strings (empty = all valid).
        """
        valid_ev_ids  = store.ids()
        valid_rel_ids = store.relation_ids()
        errors: list[str] = []
        for hyp in hypotheses:
            for eid in hyp.supporting_evidence:
                if eid not in valid_ev_ids:
                    errors.append(
                        f"Hypothesis #{hyp.hypothesis_id} references non-existent Evidence ID {eid}"
                    )
            for rid in hyp.supporting_relations:
                if rid not in valid_rel_ids:
                    errors.append(
                        f"Hypothesis #{hyp.hypothesis_id} references non-existent Relation ID {rid}"
                    )
        return errors
