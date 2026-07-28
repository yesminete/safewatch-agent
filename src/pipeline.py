"""
SafeWatch Agent — Milestone 1 Pipeline
Orchestrates: load → sample → analyze → report → save.

Usage:
    python -m src.pipeline --video path/to/clip.mp4 --fps 1.0 --max-frames 10
"""

import argparse
import os
from dotenv import load_dotenv

from src.video.loader import load_video, release_video
from src.video.sampler import sample_frames
from src.vlm.client import VLMClient
from src.reporting.report_generator import generate_report, save_report
from src.reporting.schema import PrivacyStatus


def run_pipeline(
    video_path: str,
    api_key: str,
    target_fps: float = 1.0,
    max_frames: int = 10,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    output_dir: str = "examples/reports",
    verbose: bool = True,
) -> dict:
    """
    End-to-end pipeline for a single video clip.

    Returns:
        Dict with keys: report, report_path, metadata, frame_count
    """

    # ── Step 1: Load video ────────────────────────────────────────────────────
    if verbose:
        print(f"\n[1/4] Loading video: {video_path}")
    cap, metadata = load_video(video_path)
    if verbose:
        print(f"      → {metadata.total_frames} frames | "
              f"{metadata.fps:.1f} fps | "
              f"{metadata.duration_seconds:.1f}s | "
              f"{metadata.width}×{metadata.height}")

    # ── Step 2: Sample frames ─────────────────────────────────────────────────
    if verbose:
        print(f"[2/4] Sampling frames at {target_fps} fps (max {max_frames})")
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
        print(f"      → {len(frames)} frames extracted: {ts}")

    # ── Step 3: VLM analysis ──────────────────────────────────────────────────
    if verbose:
        print("[3/4] Sending frames to GPT-4o for analysis...")
    vlm_client = VLMClient(api_key=api_key)
    vlm_output = vlm_client.analyze(frames, metadata)

    # ── Step 4: Generate + save report ───────────────────────────────────────
    if verbose:
        print("[4/4] Validating and saving report...")
    report = generate_report(vlm_output, privacy_status=PrivacyStatus.RAW)
    report_path = save_report(report, output_dir=output_dir, video_filename=metadata.filename)

    if verbose:
        print(f"\n{'=' * 60}")
        print(report.to_human_readable())
        print(f"\nReport saved → {report_path}")

    return {
        "report": report,
        "report_path": report_path,
        "metadata": metadata,
        "frame_count": len(frames),
    }


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="SafeWatch Agent — Milestone 1 Pipeline")
    parser.add_argument("--video", required=True, help="Path to the video clip")
    parser.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate (default: 1 fps)")
    parser.add_argument("--max-frames", type=int, default=10, help="Max frames to send to VLM (default: 10)")
    parser.add_argument("--start", type=float, default=None, help="Start time in seconds (optional)")
    parser.add_argument("--end", type=float, default=None, help="End time in seconds (optional)")
    parser.add_argument("--output-dir", default="examples/reports", help="Output directory for JSON reports")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Add it to your .env file or export it."
        )

    run_pipeline(
        video_path=args.video,
        api_key=api_key,
        target_fps=args.fps,
        max_frames=args.max_frames,
        start_seconds=args.start,
        end_seconds=args.end,
        output_dir=args.output_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
