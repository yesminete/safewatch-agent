"""
Milestone 2 — Batch Runner
Processes multiple clips from the dataset metadata CSV and saves:
- One JSON report per clip (examples/reports/)
- A consolidated results CSV (examples/batch_results.csv)
- A run summary JSON (examples/batch_summary.json)

Usage:
    python -m src.evaluation.batch_runner \
        --metadata data/sample_metadata.csv \
        --video-dir data/clips/ \
        --output-dir examples/reports \
        --fps 1.0 \
        --max-frames 8
"""

import os
import csv
import json
import time
import argparse
import traceback
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from src.video.loader import load_video, release_video
from src.video.sampler import sample_frames
from src.vlm.client import VLMClient
from src.reporting.report_generator import generate_report, save_report, ReportGenerationError
from src.reporting.schema import PrivacyStatus, IncidentReport


# ── Result record ─────────────────────────────────────────────────────────────

def make_result_record(
    clip_id: str,
    filename: str,
    ground_truth_type: str,
    ground_truth_severity: str,
    report: IncidentReport | None,
    error: str | None,
    processing_time: float,
    frame_count: int,
) -> dict:
    """Build a flat dict for CSV/JSON export."""
    base = {
        "clip_id": clip_id,
        "filename": filename,
        "ground_truth_type": ground_truth_type,
        "ground_truth_severity": ground_truth_severity,
        "processing_time_s": round(processing_time, 2),
        "frame_count": frame_count,
        "error": error or "",
        "json_valid": report is not None,
    }

    if report:
        base.update({
            "predicted_type":             report.incident_type.value,
            "predicted_severity":         report.severity.value,
            "confidence":                 report.confidence,
            "false_alarm_likelihood":     report.false_alarm_likelihood.value,
            "needs_human_review":         report.needs_human_review,
            "evidence_count":             len(report.evidence),
            "summary_length":             len(report.summary),
            "type_correct":               report.incident_type.value == ground_truth_type,
            "has_scene_context":          report.scene_context is not None,
            # Completeness score: fraction of optional fields that are filled
            "completeness_score":         _completeness_score(report),
        })
    else:
        base.update({
            "predicted_type":         "",
            "predicted_severity":     "",
            "confidence":             None,
            "false_alarm_likelihood": "",
            "needs_human_review":     None,
            "evidence_count":         0,
            "summary_length":         0,
            "type_correct":           False,
            "has_scene_context":      False,
            "completeness_score":     0.0,
        })

    return base


def _completeness_score(report: IncidentReport) -> float:
    """
    Score 0–1 based on how many fields are meaningfully filled.
    Required fields all count equally; bonus for optional ones.
    """
    checks = [
        len(report.summary) >= 30,            # non-trivial summary
        len(report.evidence) >= 2,             # at least 2 evidence items
        report.confidence > 0.0,               # real confidence
        report.scene_context is not None,      # optional but valuable
        report.analyzed_frame_count is not None,
        report.start_timestamp < report.end_timestamp,  # valid time window
        report.end_timestamp > 0,
    ]
    return round(sum(checks) / len(checks), 3)


# ── Batch processing ──────────────────────────────────────────────────────────

def run_batch(
    metadata_path: str,
    video_dir: str,
    output_dir: str,
    api_key: str,
    target_fps: float = 1.0,
    max_frames: int = 8,
    model: str = "gpt-4o",
    delay_between_clips: float = 1.0,
    verbose: bool = True,
) -> list[dict]:
    """
    Process all clips listed in the metadata CSV.

    Args:
        metadata_path:        Path to data/sample_metadata.csv
        video_dir:            Directory containing the video files
        output_dir:           Where to save individual JSON reports
        api_key:              OpenAI API key
        target_fps:           Frame sampling rate
        max_frames:           Max frames per VLM call
        model:                GPT model to use
        delay_between_clips:  Seconds to wait between API calls (rate limiting)
        verbose:              Print progress

    Returns:
        List of result dicts (one per clip).
    """
    video_dir_path = Path(video_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load metadata
    with open(metadata_path, newline="") as f:
        reader = csv.DictReader(f)
        clips = list(reader)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"SafeWatch Agent — Batch Runner")
        print(f"{'=' * 60}")
        print(f"Clips to process : {len(clips)}")
        print(f"Video directory  : {video_dir}")
        print(f"Output directory : {output_dir}")
        print(f"Model            : {model}")
        print(f"Sampling         : {target_fps} fps, max {max_frames} frames")
        print(f"{'=' * 60}\n")

    client = VLMClient(api_key=api_key, model=model)
    results = []

    for i, clip in enumerate(clips, 1):
        clip_id   = clip["clip_id"]
        filename  = clip["filename"]
        gt_type   = clip["ground_truth_type"]
        gt_sev    = clip["ground_truth_severity"]

        video_path = video_dir_path / filename

        if verbose:
            print(f"[{i:02d}/{len(clips)}] {clip_id} — {filename}")

        start_time = time.time()
        report = None
        error = None
        frame_count = 0

        # Skip missing files gracefully
        if not video_path.exists():
            error = f"File not found: {video_path}"
            if verbose:
                print(f"         ⚠️  SKIPPED — {error}")
            results.append(make_result_record(
                clip_id, filename, gt_type, gt_sev,
                None, error, 0.0, 0,
            ))
            continue

        try:
            # Load + sample
            cap, metadata = load_video(str(video_path))
            frames = sample_frames(
                cap, metadata,
                target_fps=target_fps,
                max_frames=max_frames,
            )
            release_video(cap)
            frame_count = len(frames)

            # VLM analysis — note: we do NOT pass the filename to the VLM
            vlm_output = client.analyze(frames, metadata)

            # Validate
            report = generate_report(vlm_output, privacy_status=PrivacyStatus.RAW)

            # Save individual report
            save_report(report, output_dir=output_dir, video_filename=f"{clip_id}.json")

            elapsed = time.time() - start_time
            if verbose:
                type_match = "✅" if report.incident_type.value == gt_type else "❌"
                print(
                    f"         {type_match} predicted={report.incident_type.value} "
                    f"gt={gt_type} | conf={report.confidence:.0%} | "
                    f"{elapsed:.1f}s | {frame_count} frames"
                )

        except ReportGenerationError as e:
            error = f"Validation error: {e}"
            if verbose:
                print(f"         ❌ VALIDATION FAILED — {error}")
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"         ❌ ERROR — {error}")
            if verbose:
                traceback.print_exc()

        elapsed = time.time() - start_time
        results.append(make_result_record(
            clip_id, filename, gt_type, gt_sev,
            report, error, elapsed, frame_count,
        ))

        # Rate-limit courtesy delay
        if i < len(clips):
            time.sleep(delay_between_clips)

    return results


# ── Summary computation ───────────────────────────────────────────────────────

def compute_summary(results: list[dict]) -> dict:
    """Compute aggregate metrics from batch results."""
    total = len(results)
    valid = [r for r in results if r["json_valid"]]
    n_valid = len(valid)

    if n_valid == 0:
        return {"total": total, "valid": 0, "json_validity_rate": 0.0}

    type_correct = sum(1 for r in valid if r["type_correct"])
    avg_confidence  = sum(r["confidence"] for r in valid) / n_valid
    avg_completeness = sum(r["completeness_score"] for r in valid) / n_valid
    avg_evidence     = sum(r["evidence_count"] for r in valid) / n_valid
    avg_time         = sum(r["processing_time_s"] for r in results) / total

    # Per-category breakdown
    categories = {}
    for r in valid:
        gt = r["ground_truth_type"]
        if gt not in categories:
            categories[gt] = {"total": 0, "correct": 0}
        categories[gt]["total"] += 1
        if r["type_correct"]:
            categories[gt]["correct"] += 1

    for cat in categories:
        n = categories[cat]["total"]
        c = categories[cat]["correct"]
        categories[cat]["accuracy"] = round(c / n, 3) if n else 0.0

    return {
        "run_timestamp":        datetime.now().isoformat(),
        "total_clips":          total,
        "valid_reports":        n_valid,
        "json_validity_rate":   round(n_valid / total, 3),
        "type_accuracy":        round(type_correct / n_valid, 3),
        "avg_confidence":       round(avg_confidence, 3),
        "avg_completeness":     round(avg_completeness, 3),
        "avg_evidence_count":   round(avg_evidence, 2),
        "avg_processing_time_s": round(avg_time, 2),
        "per_category":         categories,
        "failed_clips":         [r["clip_id"] for r in results if not r["json_valid"]],
    }


# ── Save outputs ──────────────────────────────────────────────────────────────

def save_batch_results(results: list[dict], summary: dict, output_dir: str = "examples"):
    """Save results CSV and summary JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Results CSV
    csv_path = out / "batch_results.csv"
    if results:
        fieldnames = list(results[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    # Summary JSON
    summary_path = out / "batch_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return str(csv_path), str(summary_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="SafeWatch Agent — Batch Runner")
    parser.add_argument("--metadata",   default="data/sample_metadata.csv")
    parser.add_argument("--video-dir",  default="data/clips/")
    parser.add_argument("--output-dir", default="examples/reports")
    parser.add_argument("--fps",        type=float, default=1.0)
    parser.add_argument("--max-frames", type=int,   default=8)
    parser.add_argument("--model",      default="gpt-4o")
    parser.add_argument("--delay",      type=float, default=1.0,
                        help="Seconds between API calls (default: 1.0)")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set.")

    results = run_batch(
        metadata_path=args.metadata,
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        api_key=api_key,
        target_fps=args.fps,
        max_frames=args.max_frames,
        model=args.model,
        delay_between_clips=args.delay,
    )

    summary = compute_summary(results)
    csv_path, summary_path = save_batch_results(results, summary)

    print(f"\n{'=' * 60}")
    print("BATCH SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total clips       : {summary['total_clips']}")
    print(f"Valid reports     : {summary['valid_reports']}")
    print(f"JSON validity     : {summary['json_validity_rate']:.0%}")
    print(f"Type accuracy     : {summary['type_accuracy']:.0%}")
    print(f"Avg confidence    : {summary['avg_confidence']:.0%}")
    print(f"Avg completeness  : {summary['avg_completeness']:.0%}")
    print(f"Avg time/clip     : {summary['avg_processing_time_s']:.1f}s")
    print(f"\nPer-category accuracy:")
    for cat, stats in summary["per_category"].items():
        print(f"  {cat:<20} {stats['correct']}/{stats['total']} = {stats['accuracy']:.0%}")
    if summary["failed_clips"]:
        print(f"\nFailed clips: {summary['failed_clips']}")
    print(f"\nResults  → {csv_path}")
    print(f"Summary  → {summary_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
