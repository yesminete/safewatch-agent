"""
SafeWatch Agent — Streamlit Demo (Milestone 1)
Upload a video clip, tune parameters, and get a structured incident report.
"""

import os
import json
import tempfile
import cv2
import numpy as np
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.video.loader import load_video, release_video
from src.video.sampler import sample_frames
from src.vlm.client import VLMClient
from src.reporting.report_generator import generate_report, save_report
from src.reporting.schema import PrivacyStatus, SeverityLevel

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SafeWatch Agent",
    page_icon="🎥",
    layout="wide",
)

# ── Severity color mapping ────────────────────────────────────────────────────

SEVERITY_COLOR = {
    SeverityLevel.LOW: "#2ecc71",
    SeverityLevel.MEDIUM: "#f39c12",
    SeverityLevel.HIGH: "#e67e22",
    SeverityLevel.CRITICAL: "#e74c3c",
}


# ── Helper: frame grid display ────────────────────────────────────────────────

def display_frame_grid(frames, timestamps, cols=5):
    """Display sampled frames in a grid with timestamps."""
    for row_start in range(0, len(frames), cols):
        row_frames = frames[row_start: row_start + cols]
        row_ts = timestamps[row_start: row_start + cols]
        grid_cols = st.columns(len(row_frames))
        for col, (frame_bgr, ts) in zip(grid_cols, zip(row_frames, row_ts)):
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            col.image(frame_rgb, caption=f"{ts:.1f}s", use_container_width=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/color/96/security-camera.png", width=60)
    st.title("SafeWatch Agent")
    st.caption("Privacy-Aware VLM Incident Reporting")
    st.divider()

    api_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Your OpenAI API key (sk-...)",
    )

    st.subheader("Sampling Parameters")
    target_fps = st.slider(
        "Frame rate (fps)", min_value=0.5, max_value=5.0, value=1.0, step=0.5,
        help="How many frames per second to extract from the video."
    )
    max_frames = st.slider(
        "Max frames to VLM", min_value=3, max_value=20, value=8,
        help="Hard cap on frames sent to GPT-4o. More = better accuracy, higher cost."
    )

    st.subheader("Model")
    model = st.selectbox("GPT model", ["gpt-4o", "gpt-4o-mini"], index=0)

    st.divider()
    st.caption("Milestone 1 MVP · SafeWatch Agent")


# ── Main layout ───────────────────────────────────────────────────────────────

st.title("🎥 SafeWatch Agent")
st.subheader("Privacy-Aware VLM Incident Reporting")
st.markdown(
    "Upload a short surveillance clip. The agent will sample frames, "
    "analyze the scene with GPT-4o, and generate a structured incident report."
)

uploaded_file = st.file_uploader(
    "Upload a surveillance video clip",
    type=["mp4", "avi", "mov", "mkv"],
    help="Short clips (10–120 seconds) work best for the MVP.",
)

if not uploaded_file:
    st.info("👆 Upload a video clip to get started.")
    st.stop()

if not api_key:
    st.error("Please enter your OpenAI API key in the sidebar.")
    st.stop()

# ── Save upload to temp file ──────────────────────────────────────────────────

with tempfile.NamedTemporaryFile(
    delete=False, suffix=Path(uploaded_file.name).suffix
) as tmp:
    tmp.write(uploaded_file.read())
    tmp_path = tmp.name

# ── Load video metadata ───────────────────────────────────────────────────────

try:
    cap, metadata = load_video(tmp_path)
except Exception as e:
    st.error(f"Could not open video: {e}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Duration", f"{metadata.duration_seconds:.1f}s")
col2.metric("Resolution", f"{metadata.width}×{metadata.height}")
col3.metric("Source FPS", f"{metadata.fps:.0f}")
col4.metric("Total Frames", f"{metadata.total_frames:,}")

st.divider()

# ── Frame sampling ────────────────────────────────────────────────────────────

with st.spinner("Sampling frames..."):
    frames = sample_frames(
        cap, metadata,
        target_fps=target_fps,
        max_frames=max_frames,
    )
    release_video(cap)

st.subheader(f"📸 Sampled Frames ({len(frames)})")
frame_images = [f.image for f in frames]
frame_timestamps = [f.timestamp_seconds for f in frames]
display_frame_grid(frame_images, frame_timestamps)

st.divider()

# ── Analyze button ────────────────────────────────────────────────────────────

st.subheader("🔍 Run Incident Analysis")
st.caption(
    f"Sending {len(frames)} frames to {model}. "
    "This takes ~5–15 seconds for a short clip."
)

analyze_btn = st.button("▶  Analyze Clip", type="primary", use_container_width=True)

if analyze_btn:
    with st.spinner("Analyzing with GPT-4o..."):
        try:
            client = VLMClient(api_key=api_key, model=model)
            vlm_output = client.analyze(frames, metadata)
            report = generate_report(vlm_output, privacy_status=PrivacyStatus.RAW)
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

    # Save the report
    report_path = save_report(
        report,
        output_dir="examples/reports",
        video_filename=uploaded_file.name,
    )

    # ── Report display ────────────────────────────────────────────────────────

    st.divider()
    st.subheader("📋 Incident Report")

    # Summary cards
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
    r4.metric(
        "Human Review",
        "Required ⚠️" if report.needs_human_review else "Not needed ✅",
    )

    st.markdown("")

    # Narrative
    st.markdown("**Summary**")
    st.info(report.summary)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("**Evidence**")
        for i, ev in enumerate(report.evidence, 1):
            st.markdown(f"{i}. {ev}")

        st.markdown("**Timestamps**")
        st.markdown(
            f"Event window: `{report.start_timestamp:.1f}s` → `{report.end_timestamp:.1f}s`"
        )

    with col_r:
        st.markdown("**Recommended Action**")
        st.warning(report.recommended_action)

        st.markdown("**Scene Context**")
        st.markdown(report.scene_context or "_Not provided_")

        st.markdown("**False Alarm Likelihood**")
        st.markdown(f"`{report.false_alarm_likelihood.value.upper()}`")

    # Raw JSON expander
    with st.expander("🔧 Raw JSON Report"):
        st.json(report.model_dump())

    # Download button
    json_str = json.dumps(report.model_dump(), indent=2)
    st.download_button(
        "⬇️  Download JSON Report",
        data=json_str,
        file_name=Path(report_path).name,
        mime="application/json",
    )

    st.success(f"Report saved locally → `{report_path}`")

# Cleanup temp file
try:
    os.unlink(tmp_path)
except Exception:
    pass
