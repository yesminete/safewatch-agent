"""
src/agent/workflow.py — SafeWatch Agent v2 workflow orchestrator (final).

Pipeline:
  1. Perception       → Observer → EvidenceStore (evidence + relations)
  2. Validation       → EvidenceLinker (pure Python)
  3. Hypothesis Gen   → Detector → list[Hypothesis]
  4. Verification     → Verifier (per-hypothesis) → list[VerifiedHypothesis]
  5. Decision         → Reviewer → EscalationDecision
  6. Report Gen       → ReportBuilder (deterministic) → IncidentReport
"""

from __future__ import annotations
import json, time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from openai import OpenAI

from src.video.sampler import SampledFrame
from src.video.loader import VideoMetadata
from src.reporting.schema import IncidentReport, PrivacyStatus
from src.reporting.report_generator import save_report

from src.agent.models import (
    EvidenceStore, Hypothesis, VerifiedHypothesis,
    EscalationDecision, DecisionGraph, RunMetrics,
    VerificationDecision, EscalationLevel,
)
from src.agent.evidence_linker import EvidenceLinker
from src.agent.observer       import run_observer
from src.agent.detector       import run_detector
from src.agent.verifier       import run_verifier
from src.agent.reviewer       import run_reviewer
from src.agent.report_builder import build_report
from src.agent.metrics        import build_decision_graph, compute_metrics


@dataclass
class WorkflowResult:
    report:          IncidentReport | None
    store:           EvidenceStore
    hypotheses:      list[Hypothesis]
    verified:        list[VerifiedHypothesis]
    escalation:      EscalationDecision
    graph:           DecisionGraph
    metrics:         RunMetrics
    link_warnings:   list[str]
    pipeline_errors: list[str]
    report_path:     str  = ""
    success:         bool = True

    def save_artifacts(self, output_dir: str, stem: str) -> dict[str, str]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        paths: dict[str, str] = {}

        if self.report:
            self.report_path = save_report(self.report, output_dir=output_dir, video_filename=stem)
            paths["report"] = self.report_path

        for name, content in [
            (f"{stem}_graph_{ts}.json",   self.graph.model_dump_json(indent=2)),
            (f"{stem}_graph_{ts}.mmd",    self.graph.to_mermaid()),
            (f"{stem}_metrics_{ts}.json", self.metrics.model_dump_json(indent=2)),
            (f"{stem}_evidence_{ts}.json",self.store.model_dump_json(indent=2)),
        ]:
            p = out / name
            p.write_text(content, encoding="utf-8")
            paths[name.split("_")[1]] = str(p)

        return paths


def run_agentic_workflow(
    frames:         list[SampledFrame],
    metadata:       VideoMetadata,
    api_key:        str,
    model:          str  = "gpt-4o",
    was_anonymized: bool = False,
    output_dir:     str  = "examples/reports",
    verbose:        bool = True,
) -> WorkflowResult:
    t_global = time.time()
    client   = OpenAI(api_key=api_key)
    api_calls = 0
    pipeline_errors: list[str] = []
    stem = Path(metadata.filename).stem

    def _log(layer: str, msg: str, icon: str = "✅"):
        if verbose:
            print(f"  {icon} [{layer}] {msg}")

    if verbose:
        print(f"\n{'═'*60}")
        print(f"  SafeWatch Agent — {metadata.filename}")
        print(f"{'═'*60}")

    # ══ Layer 1: Perception ═══════════════════════════════════════════════
    if verbose: print("\n  ── Layer 1: Perception ──")
    store, _, obs_dur = run_observer(frames, metadata, client, model)
    api_calls += 1

    all_ev = store.all()
    observer_failed = (
        len(all_ev) == 1 and all_ev[0].confidence == 0.0
        and "OBSERVER_FAILED" in all_ev[0].description
    )
    if observer_failed:
        full_err = all_ev[0].description.replace("OBSERVER_FAILED: ", "")
        _log("Observer", f"FAILED — {full_err}", "❌")
        pipeline_errors.append(f"Observer: {full_err}")
        empty_esc = EscalationDecision(
            level=EscalationLevel.LOG_ONLY,
            justification="Observer failed — no evidence extracted.",
            cited_evidence=[], cited_relations=[], urgency_seconds=None,
            operator_note="Pipeline error. Manual review required."
        )
        empty_metrics = RunMetrics(
            hypotheses_generated=0, hypotheses_accepted=0, hypotheses_rejected=0,
            hypotheses_needs_review=0, suppression_rate=0.0,
            total_evidence=0, total_relations=0,
            avg_evidence_per_hypothesis=0.0, avg_relations_per_hypothesis=0.0,
            evidence_utilization_rate=0.0, relation_utilization_rate=0.0,
            high_confidence_evidence=0, verifier_confidence_delta=0.0,
            escalation_level="log_only", escalation_justified=False,
            total_api_calls=api_calls, total_duration_s=round(time.time()-t_global, 2),
            confidence_distribution={"very_low":0,"low":0,"medium":0,"high":0},
        )
        return WorkflowResult(
            report=None, store=store, hypotheses=[], verified=[],
            escalation=empty_esc, graph=DecisionGraph(), metrics=empty_metrics,
            link_warnings=[], pipeline_errors=pipeline_errors, success=False,
        )

    _log("Observer",
         f"{len(all_ev)} evidence + {len(store.relations)} relations in {obs_dur:.1f}s")

    # ══ Layer 2: Validation ════════════════════════════════════════════════
    if verbose: print("  ── Layer 2: Evidence Validation ──")
    linker      = EvidenceLinker()
    link_result = linker.validate(store)
    store       = link_result.store

    if link_result.errors:
        for e in link_result.errors:
            pipeline_errors.append(f"EvidenceLinker: {e}")
        _log("EvidenceLinker", f"{len(link_result.errors)} error(s)", "❌")
    else:
        warn = f" | {len(link_result.warnings)} warning(s)" if link_result.warnings else ""
        _log("EvidenceLinker",
             f"Validated — {len(store.all())} evidence, {len(store.relations)} relations{warn}")

    # ══ Layer 3: Hypothesis Generation ════════════════════════════════════
    if verbose: print("  ── Layer 3: Hypothesis Generation ──")
    hypotheses, _, det_dur = run_detector(store, client, model)
    api_calls += 1
    types_str = ", ".join(
        f"{h.incident_type}(R:{len(h.supporting_relations)})" for h in hypotheses
    )
    _log("Detector", f"{len(hypotheses)} hypothesis(es) in {det_dur:.1f}s: [{types_str}]")

    # ══ Layer 4: Verification ══════════════════════════════════════════════
    if verbose: print("  ── Layer 4: Critical Verification ──")
    verified, ver_dur = run_verifier(hypotheses, store, client, model)
    api_calls += len(hypotheses)

    accepted = [v for v in verified if v.decision == VerificationDecision.ACCEPT]
    rejected = [v for v in verified if v.decision == VerificationDecision.REJECT]
    review   = [v for v in verified if v.decision == VerificationDecision.NEEDS_HUMAN_REVIEW]

    _log("Verifier",
         f"✔ {len(accepted)} accepted | ✘ {len(rejected)} rejected | "
         f"⚠ {len(review)} review | suppression={len(rejected)/max(len(hypotheses),1):.0%} in {ver_dur:.1f}s")

    if verbose:
        hyp_map = {h.hypothesis_id: h for h in hypotheses}
        ICONS = {"accept":"✔","reject":"✘","needs_human_review":"⚠️"}
        for v in verified:
            h     = hyp_map.get(v.hypothesis_id)
            htype = h.incident_type if h else "?"
            icon  = ICONS.get(v.decision.value, "•")
            rels  = f"R:{v.accepted_relation_ids}" if v.accepted_relation_ids else ""
            print(f"       {icon} H{v.hypothesis_id} ({htype}): {v.decision.value.upper()} "
                  f"conf={v.final_confidence:.0%} (Δ{v.confidence_delta:+.2f}) {rels}")
            print(f"         {v.critique[:100]}{'…' if len(v.critique)>100 else ''}")

    # ══ Layer 5: Decision ══════════════════════════════════════════════════
    if verbose: print("  ── Layer 5: Decision ──")
    escalation, rev_dur = run_reviewer(verified, hypotheses, store, client, model)
    api_calls += 1
    _log("Reviewer",
         f"{escalation.level.value.upper()} in {rev_dur:.1f}s "
         f"[E:{escalation.cited_evidence} R:{escalation.cited_relations}]")

    # ══ Layer 6: Report Generation ══════════════════════════════════════════
    if verbose: print("  ── Layer 6: Report Generation ──")
    privacy = PrivacyStatus.ANONYMIZED if was_anonymized else PrivacyStatus.RAW
    report  = build_report(
        store=store, hypotheses=hypotheses, verified=verified,
        escalation=escalation, client=client, model=model,
        privacy_status=privacy, frame_count=len(frames),
    )
    api_calls += 1
    _log("ReportBuilder",
         f"{report.incident_type.value.upper()} | severity={report.severity.value} | "
         f"confidence={report.confidence:.0%} | review={'YES' if report.needs_human_review else 'NO'}")

    # ══ Artifacts ══════════════════════════════════════════════════════════
    graph   = build_decision_graph(store, hypotheses, verified, escalation, report.incident_type.value)
    metrics = compute_metrics(store, hypotheses, verified, escalation,
                              api_calls, round(time.time() - t_global, 2))

    if verbose:
        print(f"\n{metrics.to_text()}")

    result = WorkflowResult(
        report=report, store=store, hypotheses=hypotheses, verified=verified,
        escalation=escalation, graph=graph, metrics=metrics,
        link_warnings=link_result.warnings, pipeline_errors=pipeline_errors, success=True,
    )
    result.save_artifacts(output_dir=output_dir, stem=stem)
    return result
