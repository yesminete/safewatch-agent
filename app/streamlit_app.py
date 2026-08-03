"""
SafeWatch Agent — Streamlit Demo (Milestone 3 v2)
Tabs:
  1. Analyze Clip   — full agentic pipeline with evidence/hypothesis/graph display
  2. Batch Results  — validation summary and CSV viewer
  3. Example Reports — browse saved reports
"""

import os, json, tempfile, cv2
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from src.video.loader import load_video, release_video
from src.video.sampler import sample_frames
from src.vlm.client import VLMClient
from src.reporting.report_generator import generate_report, save_report
from src.reporting.schema import PrivacyStatus, SeverityLevel, IncidentReport
from src.reporting.validator import validate_reports_dir

load_dotenv()

st.set_page_config(page_title="SafeWatch Agent", page_icon="🎥", layout="wide")

SEV_COLOR = {
    "low": "#2ecc71", "medium": "#f39c12",
    "high": "#e67e22", "critical": "#e74c3c",
}
DEC_COLOR = {
    "accept": "#2ecc71", "reject": "#e74c3c",
    "needs_human_review": "#f39c12",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/security-camera.png", width=60)
    st.title("SafeWatch Agent")
    st.caption("Privacy-Aware VLM Agent · M3 v2")
    st.divider()
    api_key    = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY",""), type="password")
    st.subheader("Mode")
    mode       = st.radio("Analysis mode", ["🤖 Agentic v2 (5 layers)", "⚡ Single-call (baseline)"], index=0)
    use_agentic = mode.startswith("🤖")
    st.subheader("Sampling")
    target_fps = st.slider("Frame rate (fps)", 0.5, 5.0, 1.0, 0.5)
    max_frames = st.slider("Max frames", 3, 20, 8)
    model      = st.selectbox("GPT model", ["gpt-4o", "gpt-4o-mini"])
    st.divider()
    st.caption("Milestone 3 v2 · SafeWatch Agent")

tab_analyze, tab_batch, tab_examples = st.tabs([
    "🎥 Analyze Clip", "📊 Batch Results", "📋 Example Reports"
])


# ── Shared: render IncidentReport ─────────────────────────────────────────────
def render_report(report: IncidentReport, filename: str = "clip"):
    color = SEV_COLOR.get(report.severity.value, "#95a5a6")
    c1,c2,c3,c4 = st.columns(4)
    for col, label, val in [(c1,"Incident Type",report.incident_type.value.upper()),
                             (c2,"Severity",report.severity.value.upper())]:
        col.markdown(
            f"<div style='background:{color};padding:12px;border-radius:8px;text-align:center;'>"
            f"<b style='color:white;font-size:18px;'>{val}</b>"
            f"<br><small style='color:white;'>{label}</small></div>", unsafe_allow_html=True)
    c3.metric("Confidence", f"{report.confidence:.0%}")
    c4.metric("Human Review", "Required ⚠️" if report.needs_human_review else "Not needed ✅")
    st.markdown(""); st.markdown("**Summary**"); st.info(report.summary)
    l, r = st.columns(2)
    with l:
        st.markdown("**Evidence**")
        for i,e in enumerate(report.evidence,1): st.markdown(f"{i}. {e}")
        st.markdown(f"**Timestamps:** `{report.start_timestamp:.1f}s → {report.end_timestamp:.1f}s`")
    with r:
        st.markdown("**Recommended Action**"); st.warning(report.recommended_action)
        st.markdown("**Scene Context**"); st.markdown(report.scene_context or "_Not provided_")
        st.markdown(f"**False Alarm:** `{report.false_alarm_likelihood.value.upper()}`")
    with st.expander("🔧 Raw JSON"): st.json(report.model_dump())
    st.download_button("⬇️  Download JSON Report",
        data=json.dumps(report.model_dump(), indent=2),
        file_name=f"{Path(filename).stem}_report.json", mime="application/json")


# ── Shared: render v2 agentic artifacts ──────────────────────────────────────
def render_agentic_artifacts(result):
    from src.agent.models import VerificationDecision

    st.divider()
    st.subheader("🔬 Pipeline Artifacts")

    # ── Metrics bar ──
    m = result.metrics
    col1,col2,col3,col4,col5 = st.columns(5)
    col1.metric("Evidence",          m.total_evidence)
    col2.metric("Hypotheses",        m.hypotheses_generated)
    col3.metric("Accepted",          m.hypotheses_accepted)
    col4.metric("Suppressed",        m.hypotheses_rejected,
                help="False alarms eliminated by the Verifier")
    col5.metric("Suppression Rate",  f"{m.suppression_rate:.0%}")

    esc_colors = {"ignore":"#95a5a6","log_only":"#3498db",
                  "notify_operator":"#f39c12","escalate_immediately":"#e74c3c"}
    esc_color  = esc_colors.get(result.escalation.level.value, "#95a5a6")
    st.markdown(
        f"<div style='background:{esc_color};padding:10px;border-radius:6px;text-align:center;margin:8px 0;'>"
        f"<b style='color:white;'>Escalation: {result.escalation.level.value.upper()}</b>"
        f"{'  |  Urgency: ' + str(result.escalation.urgency_seconds) + 's' if result.escalation.urgency_seconds else ''}"
        f"</div>", unsafe_allow_html=True)

    # ── Evidence table ──
    with st.expander(f"👁️  Evidence Store ({m.total_evidence} objects)", expanded=True):
        ev_rows = []
        for ev in result.store.all():
            ev_rows.append({
                "ID": f"E{ev.id:03d}",
                "Time (s)": f"{ev.timestamp:.1f}",
                "Type": ev.type.value,
                "Confidence": f"{ev.confidence:.0%}",
                "Description": ev.description,
            })
        if ev_rows:
            st.dataframe(ev_rows, use_container_width=True, hide_index=True)

    # ── Hypotheses + Verification ──
    with st.expander(f"🔍  Hypotheses & Verification ({m.hypotheses_generated} generated)", expanded=True):
        hyp_map = {h.hypothesis_id: h for h in result.hypotheses}
        ver_map = {v.hypothesis_id: v for v in result.verified}
        for hyp in result.hypotheses:
            vh = ver_map.get(hyp.hypothesis_id)
            dec = vh.decision.value if vh else "unknown"
            color = DEC_COLOR.get(dec, "#95a5a6")
            icon  = {"accept":"✅","reject":"❌","needs_human_review":"⚠️"}.get(dec, "•")

            with st.container():
                st.markdown(
                    f"<div style='border-left:4px solid {color};padding:8px 12px;margin:4px 0;'>"
                    f"<b>H{hyp.hypothesis_id}: {hyp.incident_type.upper()}</b> "
                    f"| Initial conf: {hyp.confidence:.0%} "
                    + (f"| Final conf: {vh.final_confidence:.0%} (Δ{vh.confidence_delta:+.2f}) " if vh else "")
                    + f"| {icon} {dec.upper()}</div>",
                    unsafe_allow_html=True)
                st.caption(f"Supporting evidence: {hyp.supporting_evidence} | Missing: {hyp.missing_evidence or 'none'}")
                if vh:
                    st.caption(f"Verifier: {vh.critique}")
                st.markdown("")

    # ── Escalation detail ──
    with st.expander("🚦  Escalation Decision"):
        st.markdown(f"**Level:** `{result.escalation.level.value.upper()}`")
        st.markdown(f"**Justification:** {result.escalation.justification}")
        if result.escalation.cited_evidence:
            st.markdown(f"**Cited Evidence IDs:** {result.escalation.cited_evidence}")
        if result.escalation.operator_note:
            st.info(f"**Operator note:** {result.escalation.operator_note}")

    # ── Decision graph ──
    with st.expander("📊  Decision Graph (Mermaid)"):
        mermaid_code = result.graph.to_mermaid()
        st.code(mermaid_code, language="text")
        st.caption("Paste this into https://mermaid.live to visualize the full reasoning chain.")

    # ── Run metrics ──
    with st.expander("📈  Run Metrics"):
        st.text(result.metrics.to_text())
        st.json(result.metrics.model_dump())

    # ── Pipeline warnings ──
    if result.pipeline_errors:
        with st.expander("⚠️  Pipeline Warnings"):
            for e in result.pipeline_errors: st.warning(e)


# ════════════════════════════════════════════════════════════
# TAB 1 — Analyze Clip
# ════════════════════════════════════════════════════════════
with tab_analyze:
    st.title("🎥 Analyze a Surveillance Clip")

    if use_agentic:
        st.info(
            "**Agentic v2 mode** — 5-layer pipeline: "
            "Perception → Evidence Validation → Hypothesis Generation → "
            "Critical Verification → Decision → Deterministic Report Builder."
        )
    else:
        st.info("**Single-call mode** — one GPT-4o call, M1/M2 baseline for comparison.")

    uploaded = st.file_uploader("Upload a surveillance clip", type=["mp4","avi","mov","mkv"])

    if not uploaded:
        st.info("👆 Upload a video clip to get started.")
    elif not api_key:
        st.error("Enter your OpenAI API key in the sidebar.")
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.read()); tmp_path = tmp.name

        try:
            cap, metadata = load_video(tmp_path)
        except Exception as e:
            st.error(f"Could not open video: {e}"); st.stop()

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Duration",     f"{metadata.duration_seconds:.1f}s")
        c2.metric("Resolution",   f"{metadata.width}×{metadata.height}")
        c3.metric("Source FPS",   f"{metadata.fps:.0f}")
        c4.metric("Total Frames", f"{metadata.total_frames:,}")
        st.divider()

        with st.spinner("Sampling frames..."):
            frames = sample_frames(cap, metadata, target_fps=target_fps, max_frames=max_frames)
            release_video(cap)

        st.subheader(f"📸 Sampled Frames ({len(frames)})")
        cols_n = 5
        for row_start in range(0, len(frames), cols_n):
            row_f = frames[row_start:row_start+cols_n]
            grid  = st.columns(len(row_f))
            for col, f in zip(grid, row_f):
                rgb = cv2.cvtColor(f.image, cv2.COLOR_BGR2RGB)
                col.image(rgb, caption=f"{f.timestamp_seconds:.1f}s", use_container_width=True)

        st.divider()
        btn_label = "▶  Run Agentic Pipeline (v2)" if use_agentic else "▶  Analyze Clip (Single-call)"
        if st.button(btn_label, type="primary", use_container_width=True):
            if use_agentic:
                from src.agent.workflow import run_agentic_workflow
                prog = st.progress(0, text="Layer 1/5: Perception (Observer)...")
                with st.spinner("Running 5-layer agentic pipeline..."):
                    result = run_agentic_workflow(
                        frames=frames, metadata=metadata,
                        api_key=api_key, model=model,
                        output_dir="examples/reports", verbose=False,
                    )
                prog.progress(100, text="Complete.")

                if not result.report:
                    st.error("Pipeline failed to produce a valid report. Check pipeline warnings below.")
                else:
                    st.divider()
                    st.subheader("📋 Incident Report")
                    render_report(result.report, uploaded.name)
                    render_agentic_artifacts(result)

            else:
                with st.spinner("Analyzing with GPT-4o..."):
                    try:
                        client_vlm = VLMClient(api_key=api_key, model=model)
                        vlm_out    = client_vlm.analyze(frames, metadata)
                        report     = generate_report(vlm_out, privacy_status=PrivacyStatus.RAW)
                        save_report(report, output_dir="examples/reports", video_filename=uploaded.name)
                    except Exception as e:
                        st.error(f"Analysis failed: {e}"); st.stop()
                st.divider()
                st.subheader("📋 Incident Report")
                render_report(report, uploaded.name)

        try: os.unlink(tmp_path)
        except: pass


# ════════════════════════════════════════════════════════════
# TAB 2 — Batch Results
# ════════════════════════════════════════════════════════════
with tab_batch:
    st.title("📊 Batch Results & Validation")
    st.subheader("Report Validator")
    reports_dir = st.text_input("Reports directory", value="examples/reports")
    if st.button("Run Validator", type="secondary"):
        with st.spinner("Validating..."):
            summary = validate_reports_dir(reports_dir, verbose=False)
        if not summary:
            st.warning("No reports found.")
        else:
            vr    = summary["validity_rate"]
            color = "#2ecc71" if summary["target_met"] else "#e74c3c"
            label = "✅ TARGET MET" if summary["target_met"] else "❌ BELOW TARGET"
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Total", summary["total"]); m2.metric("Valid", summary["valid"])
            m3.metric("Validity Rate", f"{vr:.1%}"); m4.metric("Avg Completeness", f"{summary['avg_completeness']:.1%}")
            st.markdown(
                f"<div style='background:{color};padding:10px;border-radius:6px;text-align:center;'>"
                f"<b style='color:white;'>M2 Target (≥ 95%): {label}</b></div>", unsafe_allow_html=True)
            for r in summary["results"]:
                icon = "✅" if r["valid"] else "❌"
                with st.expander(f"{icon} {r['file']}"):
                    for err in r.get("errors",[]): st.error(f"⛔ {err}")
                    if r["valid"]: st.success("Valid.")

    st.divider()
    st.subheader("Batch Results CSV")
    csv_path = st.text_input("CSV path", value="examples/batch_results.csv")
    if Path(csv_path).exists():
        import csv as csv_m
        with open(csv_path) as f: rows = list(csv_m.DictReader(f))
        if rows: st.dataframe(rows, use_container_width=True)
    else:
        st.info("No batch CSV found. Run the batch runner first.")
        st.code("python -m src.evaluation.batch_runner --metadata data/sample_metadata.csv --video-dir data/clips/", language="bash")


# ════════════════════════════════════════════════════════════
# TAB 3 — Example Reports
# ════════════════════════════════════════════════════════════
with tab_examples:
    st.title("📋 Example Incident Reports")
    reports_path = Path("examples/reports")
    report_files = sorted(
        f for f in reports_path.glob("*.json")
        if not any(x in f.name for x in ["decision_log","graph","metrics","evidence"])
    ) if reports_path.exists() else []

    if not report_files:
        st.info("No reports yet. Analyze a clip to generate one.")
    else:
        selected = st.selectbox("Select a report", options=[f.name for f in report_files])
        if selected:
            with open(reports_path / selected) as f: data = json.load(f)
            try:
                report = IncidentReport(**data)
                render_report(report, selected)
                st.divider(); st.text(report.to_human_readable())
            except Exception as e:
                st.error(f"Could not parse: {e}"); st.json(data)
