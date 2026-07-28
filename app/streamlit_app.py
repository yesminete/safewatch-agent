"""
SafeWatch Agent — Streamlit Demo (Milestone 2)
Tabs:
  1. Analyze Clip   — upload video, get structured incident report
  2. Batch Results  — view batch_results.csv and validation summary
  3. Example Reports — browse pre-generated example reports
"""

import os
import json
import tempfile
import cv2
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.video.loader import load_video, release_video
from src.video.sampler import sample_frames
from src.vlm.client import VLMClient
from src.reporting.report_generator import generate_report, save_report
from src.reporting.schema import PrivacyStatus, SeverityLevel
from src.reporting.validator import validate_reports_dir

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="SafeWatch Agent", page_icon="🎥", layout="wide")

SEVERITY_COLOR = {
    SeverityLevel.LOW:      "#2ecc71",
    SeverityLevel.MEDIUM:   "#f39c12",
    SeverityLevel.HIGH:     "#e67e22",
    SeverityLevel.CRITICAL: "#e74c3c",
}
SEVERITY_COLOR_STR = {
    "low": "#2ecc71", "medium": "#f39c12",
    "high": "#e67e22", "critical": "#e74c3c",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/security-camera.png", width=60)
    st.title("SafeWatch Agent")
    st.caption("Privacy-Aware VLM Incident Reporting · M2")
    st.divider()

    api_key = st.text_input(
        "OpenAI API Key", value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
    )
    st.subheader("Sampling Parameters")
    target_fps  = st.slider("Frame rate (fps)", 0.5, 5.0, 1.0, 0.5)
    max_frames  = st.slider("Max frames to VLM", 3, 20, 8)
    model       = st.selectbox("GPT model", ["gpt-4o", "gpt-4o-mini"])
    st.divider()
    st.caption("Milestone 2 · SafeWatch Agent")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_analyze, tab_batch, tab_examples = st.tabs([
    "🎥 Analyze Clip",
    "📊 Batch Results",
    "📋 Example Reports",
])


# ════════════════════════════════════════════════════════════
# TAB 1 — Analyze Clip
# ════════════════════════════════════════════════════════════
def _render_report(report, filename="clip"):
    severity_color = SEVERITY_COLOR.get(report.severity, "#95a5a6")
    r1, r2, r3, r4 = st.columns(4)
    r1.markdown(
        f"<div style='background:{severity_color};padding:12px;border-radius:8px;text-align:center;'>"
        f"<b style='color:white;font-size:18px;'>{report.incident_type.value.upper()}</b>"
        f"<br><small style='color:white;'>Incident Type</small></div>",
        unsafe_allow_html=True,
    )
    r2.markdown(
        f"<div style='background:{severity_color};padding:12px;border-radius:8px;text-align:center;'>"
        f"<b style='color:white;font-size:18px;'>{report.severity.value.upper()}</b>"
        f"<br><small style='color:white;'>Severity</small></div>",
        unsafe_allow_html=True,
    )
    r3.metric("Confidence", f"{report.confidence:.0%}")
    r4.metric("Human Review", "Required ⚠️" if report.needs_human_review else "Not needed ✅")

    st.markdown("")
    st.markdown("**Summary**")
    st.info(report.summary)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Evidence**")
        for i, ev in enumerate(report.evidence, 1):
            st.markdown(f"{i}. {ev}")
        st.markdown("**Timestamps**")
        st.markdown(f"`{report.start_timestamp:.1f}s` → `{report.end_timestamp:.1f}s`")

    with col_r:
        st.markdown("**Recommended Action**")
        st.warning(report.recommended_action)
        st.markdown("**Scene Context**")
        st.markdown(report.scene_context or "_Not provided_")
        st.markdown("**False Alarm Likelihood**")
        st.markdown(f"`{report.false_alarm_likelihood.value.upper()}`")

    with st.expander("🔧 Raw JSON"):
        st.json(report.model_dump())

    json_str = json.dumps(report.model_dump(), indent=2)
    st.download_button(
        "⬇️  Download JSON Report", data=json_str,
        file_name=f"{Path(filename).stem}_report.json",
        mime="application/json",
    )


with tab_analyze:
    st.title("🎥 Analyze a Surveillance Clip")
    uploaded = st.file_uploader(
        "Upload a video clip", type=["mp4", "avi", "mov", "mkv"],
    )

    if not uploaded:
        st.info("👆 Upload a video clip to get started.")
    elif not api_key:
        st.error("Enter your OpenAI API key in the sidebar.")
    else:
        # Save to temp file
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(uploaded.name).suffix
        ) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        try:
            cap, metadata = load_video(tmp_path)
        except Exception as e:
            st.error(f"Could not open video: {e}")
            st.stop()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duration", f"{metadata.duration_seconds:.1f}s")
        c2.metric("Resolution", f"{metadata.width}×{metadata.height}")
        c3.metric("Source FPS", f"{metadata.fps:.0f}")
        c4.metric("Total Frames", f"{metadata.total_frames:,}")

        st.divider()

        with st.spinner("Sampling frames..."):
            frames = sample_frames(cap, metadata, target_fps=target_fps, max_frames=max_frames)
            release_video(cap)

        st.subheader(f"📸 Sampled Frames ({len(frames)})")
        cols_per_row = 5
        for row_start in range(0, len(frames), cols_per_row):
            row_f = frames[row_start: row_start + cols_per_row]
            grid = st.columns(len(row_f))
            for col, f in zip(grid, row_f):
                rgb = cv2.cvtColor(f.image, cv2.COLOR_BGR2RGB)
                col.image(rgb, caption=f"{f.timestamp_seconds:.1f}s", use_container_width=True)

        st.divider()
        st.subheader("🔍 Run Incident Analysis")
        st.caption(f"Sending {len(frames)} frames to {model}.")

        if st.button("▶  Analyze Clip", type="primary", use_container_width=True):
            with st.spinner("Analyzing with GPT-4o..."):
                try:
                    client = VLMClient(api_key=api_key, model=model)
                    vlm_output = client.analyze(frames, metadata)
                    report = generate_report(vlm_output, privacy_status=PrivacyStatus.RAW)
                    save_report(report, output_dir="examples/reports", video_filename=uploaded.name)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

            st.divider()
            st.subheader("📋 Incident Report")
            _render_report(report, uploaded.name)

        try:
            os.unlink(tmp_path)
        except Exception:
            pass


# ════════════════════════════════════════════════════════════
# TAB 2 — Batch Results
# ════════════════════════════════════════════════════════════
with tab_batch:
    st.title("📊 Batch Results & Validation")

    # Validator section
    st.subheader("Report Validator")
    reports_dir = st.text_input("Reports directory", value="examples/reports")

    if st.button("Run Validator", type="secondary"):
        with st.spinner("Validating reports..."):
            summary = validate_reports_dir(reports_dir, verbose=False)

        if not summary:
            st.warning("No reports found.")
        else:
            # Top-level metrics
            validity_rate = summary["validity_rate"]
            target_met    = summary["target_met"]
            color = "#2ecc71" if target_met else "#e74c3c"
            label = "✅ TARGET MET" if target_met else "❌ BELOW TARGET"

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Reports", summary["total"])
            m2.metric("Valid Reports", summary["valid"])
            m3.metric("JSON Validity Rate", f"{validity_rate:.1%}")
            m4.metric("Avg Completeness", f"{summary['avg_completeness']:.1%}")

            st.markdown(
                f"<div style='background:{color};padding:10px;border-radius:6px;"
                f"text-align:center;margin:8px 0;'>"
                f"<b style='color:white;'>Milestone 2 Target (≥ 95%): {label}</b>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Per-file table
            st.subheader("Per-Report Details")
            for r in summary["results"]:
                status_icon = "✅" if r["valid"] else "❌"
                itype = r.get("incident_type", "—")
                conf  = f"{r['confidence']:.0%}" if "confidence" in r else "—"
                compl = f"{r['completeness']:.0%}"

                with st.expander(f"{status_icon} {r['file']}  |  {itype}  |  conf: {conf}  |  completeness: {compl}"):
                    if r["errors"]:
                        for err in r["errors"]:
                            st.error(f"⛔ {err}")
                    if r["warnings"]:
                        for w in r["warnings"]:
                            st.warning(f"⚠️ {w}")
                    if r["valid"]:
                        st.success("All required fields present and valid.")

    st.divider()

    # Batch results CSV viewer
    st.subheader("Batch Run Results CSV")
    csv_path = st.text_input("Batch results CSV", value="examples/batch_results.csv")
    if Path(csv_path).exists():
        import csv as csv_module
        with open(csv_path) as f:
            rows = list(csv_module.DictReader(f))
        if rows:
            st.dataframe(rows, use_container_width=True)
        else:
            st.info("CSV is empty.")
    else:
        st.info(f"No batch results file found at `{csv_path}`. Run the batch runner first.")
        st.code(
            "python -m src.evaluation.batch_runner \\\n"
            "    --metadata data/sample_metadata.csv \\\n"
            "    --video-dir data/clips/ \\\n"
            "    --output-dir examples/reports",
            language="bash",
        )


# ════════════════════════════════════════════════════════════
# TAB 3 — Example Reports
# ════════════════════════════════════════════════════════════
with tab_examples:
    st.title("📋 Example Incident Reports")
    st.caption("Pre-generated reports from the UCF-Crime evaluation subset.")

    reports_path = Path("examples/reports")
    report_files = sorted(reports_path.glob("*.json")) if reports_path.exists() else []

    if not report_files:
        st.info("No reports found in examples/reports/. Run the batch runner or analyze a clip first.")
    else:
        selected = st.selectbox(
            "Select a report to view",
            options=[f.name for f in report_files],
        )
        if selected:
            fpath = reports_path / selected
            with open(fpath) as f:
                data = json.load(f)

            from src.reporting.schema import IncidentReport
            try:
                report = IncidentReport(**data)
                severity_color = SEVERITY_COLOR_STR.get(report.severity.value, "#95a5a6")

                st.markdown(f"### {selected}")
                _render_report(report, selected)

                st.divider()
                st.subheader("Human-Readable Report")
                st.text(report.to_human_readable())

            except Exception as e:
                st.error(f"Could not parse report: {e}")
                st.json(data)
