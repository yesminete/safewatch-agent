"""
Module 1b — Frame Sampler
Extracts frames from a video at a configurable rate and returns them
with accurate timestamps.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional

from src.video.loader import VideoMetadata


@dataclass
class SampledFrame:
    frame_index: int          # original frame index in the video
    timestamp_seconds: float  # time position in the video
    image: np.ndarray         # BGR image array (H x W x 3)


def sample_frames(
    cap: cv2.VideoCapture,
    metadata: VideoMetadata,
    target_fps: float = 1.0,
    start_seconds: Optional[float] = None,
    end_seconds: Optional[float] = None,
    max_frames: int = 20,
) -> list[SampledFrame]:
    """
    Sample frames from a VideoCapture at a given rate.

    Args:
        cap:            OpenCV VideoCapture (already opened).
        metadata:       VideoMetadata from loader.load_video().
        target_fps:     How many frames per second to extract (default 1 fps).
        start_seconds:  Start time in seconds (default: beginning).
        end_seconds:    End time in seconds (default: end of video).
        max_frames:     Hard cap on the number of frames returned (default 20).
                        This avoids sending hundreds of frames to the VLM.

    Returns:
        List of SampledFrame objects ordered by timestamp.
    """
    src_fps = metadata.fps
    duration = metadata.duration_seconds

    # Apply time window
    t_start = max(0.0, start_seconds if start_seconds is not None else 0.0)
    t_end = min(duration, end_seconds if end_seconds is not None else duration)

    if t_start >= t_end:
        raise ValueError(f"Invalid time range: [{t_start}, {t_end}]")

    # Compute the interval between sampled frames (in source frames)
    interval_frames = max(1, int(round(src_fps / target_fps)))

    # Compute frame indices within the time window
    start_frame = int(t_start * src_fps)
    end_frame = int(t_end * src_fps)
    candidate_indices = list(range(start_frame, end_frame, interval_frames))

    # If we still exceed max_frames, subsample evenly
    if len(candidate_indices) > max_frames:
        step = len(candidate_indices) // max_frames
        candidate_indices = candidate_indices[::step][:max_frames]

    sampled: list[SampledFrame] = []

    for frame_idx in candidate_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        timestamp = round(frame_idx / src_fps, 3)
        sampled.append(SampledFrame(
            frame_index=frame_idx,
            timestamp_seconds=timestamp,
            image=frame,
        ))

    return sampled


def frames_to_timestamps(frames: list[SampledFrame]) -> list[float]:
    """Return just the timestamps from a list of SampledFrames."""
    return [f.timestamp_seconds for f in frames]
