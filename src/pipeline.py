"""
SafeWatch Agent — Unified Pipeline (Milestone 3)
Supports two modes:
  --mode single   : M1/M2 single VLM call (fast, cheaper)
  --mode agentic  : M3 six-node agentic workflow (auditable, false-alarm reduction)

Usage:
    python -m src.pipeline --video clip.mp4 --mode agentic
    python -m src.pipeline --video clip.mp4 --mode single --fps 1.0 --max-frames 8
"""

import argparse
import os
from dotenv import load_dotenv

from src.video.loader import load_video, release_video
from src.video.sampler import sample_frames
from src.reporting.schema import PrivacyStatus


def run_pipeline(
    video_path: str,
    api_key: str,
    mode: str = "agentic",
    target_fps: float = 1.0,
    max_frames: int = 10,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    output_dir: str = "examples/reports",
    verbose: bool = True,
) -> dict:
    """
    End-to-end pipeline. Returns dict with report, metadata, and (if agentic) decision_log.

    Args:
        mode: "agentic" (6-node workflow) or "single" (one VLM call, M1/M2 style)
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"SafeWatch Agent — {'Agentic Workflow' if mode == 'agentic' else 'Single-Call'} Mode")
        print(f"{'='*60}")

    # ── Load ──────────────────────────────────────────────────────────────────
    if verbose:
        print(f"[1/2] Loading: {video_path}")
    cap, metadata = load_video(video_path)
    if verbose:
        print(f"      → {metadata.duration_seconds:.1f}s | {metadata.width}×{metadata.height} | {metadata.fps:.0f}fps")

    # ── Sample ────────────────────────────────────────────────────────────────
    if verbose:
        print(f"[2/2] Sampling at {target_fps}fps (max {max_frames} frames)...")
    frames = sample_frames(
        cap, metadata,
        target_fps=target_fps,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        max_frames=max_frames,
    )
    release_video(cap)
    if verbose:
        ts = [f"{f.timestamp_seconds:.1f}s" for f in frames]
        print(f"      → {len(frames)} frames: {ts}")

    # ── Analyze ───────────────────────────────────────────────────────────────
    if mode == "agentic":
        from src.agent.workflow import run_agentic_workflow
        if verbose:
            print("\nRunning agentic workflow (5 layers)...")
        result = run_agentic_workflow(
            frames=frames,
            metadata=metadata,
            api_key=api_key,
            output_dir=output_dir,
            verbose=verbose,
        )
        return {
            "report":      result.report,
            "store":       result.store,
            "hypotheses":  result.hypotheses,
            "verified":    result.verified,
            "escalation":  result.escalation,
            "graph":       result.graph,
            "metrics":     result.metrics,
            "report_path": result.report_path,
            "metadata":    metadata,
            "frame_count": len(frames),
            "mode":        "agentic",
        }

    else:  # single-call mode (M1/M2)
        from src.vlm.client import VLMClient
        from src.reporting.report_generator import generate_report, save_report
        if verbose:
            print("\nRunning single-call analysis...")
        client = VLMClient(api_key=api_key)
        vlm_output = client.analyze(frames, metadata)
        report = generate_report(vlm_output, privacy_status=PrivacyStatus.RAW)
        report_path = save_report(report, output_dir=output_dir, video_filename=metadata.filename)
        if verbose:
            print(report.to_human_readable())
        return {
            "report": report,
            "report_path": report_path,
            "metadata": metadata,
            "frame_count": len(frames),
            "mode": "single",
        }


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="SafeWatch Agent Pipeline")
    parser.add_argument("--video",       required=True)
    parser.add_argument("--mode",        default="agentic", choices=["agentic", "single"])
    parser.add_argument("--fps",         type=float, default=1.0)
    parser.add_argument("--max-frames",  type=int,   default=10)
    parser.add_argument("--start",       type=float, default=None)
    parser.add_argument("--end",         type=float, default=None)
    parser.add_argument("--output-dir",  default="examples/reports")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set.")

    run_pipeline(
        video_path=args.video,
        api_key=api_key,
        mode=args.mode,
        target_fps=args.fps,
        max_frames=args.max_frames,
        start_seconds=args.start,
        end_seconds=args.end,
        output_dir=args.output_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
