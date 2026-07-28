"""
tests/test_batch_eval.py

Batch evaluation script for SafeWatch Agent.
Reads ground-truth annotations, converts frames to seconds (30 FPS),
and runs src.pipeline across all downloaded test videos.
"""

import os
import json
import logging
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from src.pipeline import run_pipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Constants
FPS = 30.0
DATA_DIR = Path("data/test_videos")
ANNOTATION_FILE = DATA_DIR / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
# Fallback annotation filename if you renamed it:
if not ANNOTATION_FILE.exists():
    ANNOTATION_FILE = DATA_DIR / "Temporal_Anomaly_Annotation.txt"

OUTPUT_DIR = Path("examples/reports")


def parse_annotations(annotation_path: Path) -> dict:
    """
    Parses the UCF-Crime temporal annotation file.
    Returns a dict mapping video filename -> dict of metadata/timestamps.
    """
    annotations = {}
    if not annotation_path.exists():
        logger.warning(f"Annotation file not found at {annotation_path}. Will process videos without temporal trimming.")
        return annotations

    with open(annotation_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            
            video_name = parts[0]
            category = parts[1]
            start_frame = int(parts[2]) if len(parts) > 2 else -1
            end_frame = int(parts[3]) if len(parts) > 3 else -1

            # Convert 30 FPS frames to seconds
            start_sec = round(start_frame / FPS, 2) if start_frame > 0 else None
            end_sec = round(end_frame / FPS, 2) if end_frame > 0 else None

            annotations[video_name] = {
                "category": category,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_seconds": start_sec,
                "end_seconds": end_sec,
            }

    return annotations


def run_batch_evaluation(
    target_fps: float = 1.0,
    max_frames: int = 10,
    output_summary_csv: str = "examples/evaluation_summary.csv",
):
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is missing. Check your .env file.")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Directory '{DATA_DIR}' does not exist. Place your test videos in '{DATA_DIR}'.")

    # Load annotations lookup map
    annotations = parse_annotations(ANNOTATION_FILE)

    # Find all MP4 files in data/test_videos/
    video_files = list(DATA_DIR.glob("*.mp4"))
    if not video_files:
        logger.error(f"No .mp4 video files found inside {DATA_DIR}")
        return

    logger.info(f"Found {len(video_files)} video clips in {DATA_DIR}. Starting batch run...")

    results = []

    for idx, video_path in enumerate(video_files, 1):
        filename = video_path.name
        ann_info = annotations.get(filename, {})
        
        start_sec = ann_info.get("start_seconds")
        end_sec = ann_info.get("end_seconds")
        expected_category = ann_info.get("category", "Unknown")

        logger.info(f"\n============================================================")
        logger.info(f"Processing [{idx}/{len(video_files)}]: {filename}")
        logger.info(f"Expected Category : {expected_category}")
        if start_sec is not None and end_sec is not None:
            logger.info(f"Window (Seconds)  : {start_sec}s -> {end_sec}s")
        else:
            logger.info(f"Window (Seconds)  : Full Video / Normal")
        logger.info(f"============================================================")

        try:
            # Run pipeline
            pipeline_result = run_pipeline(
                video_path=str(video_path),
                api_key=api_key,
                target_fps=target_fps,
                max_frames=max_frames,
                start_seconds=start_sec,
                end_seconds=end_sec,
                output_dir=str(OUTPUT_DIR),
                verbose=True,
            )

            report = pipeline_result["report"]

            results.append({
                "video_file": filename,
                "expected_category": expected_category,
                "predicted_type": report.incident_type.value,
                "severity": report.severity.value,
                "confidence": report.confidence,
                "false_alarm_likelihood": report.false_alarm_likelihood.value,
                "needs_human_review": report.needs_human_review,
                "frames_analyzed": pipeline_result["frame_count"],
                "start_seconds": start_sec,
                "end_seconds": end_sec,
                "report_path": pipeline_result["report_path"],
                "status": "SUCCESS",
            })

        except Exception as e:
            logger.error(f"Failed to process {filename}: {e}", exc_info=True)
            results.append({
                "video_file": filename,
                "expected_category": expected_category,
                "predicted_type": "ERROR",
                "status": f"FAILED: {str(e)}",
            })

    # Export summary CSV
    df = pd.DataFrame(results)
    Path(output_summary_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_summary_csv, index=False)
    
    logger.info(f"\nBatch test complete! Summary saved to: {output_summary_csv}")


if __name__ == "__main__":
    run_batch_evaluation(target_fps=1.0, max_frames=15)