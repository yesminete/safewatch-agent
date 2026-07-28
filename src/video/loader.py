"""
Module 1a — Video Loader
Loads a video file and extracts metadata.
"""

import cv2
from pathlib import Path
from dataclasses import dataclass


@dataclass
class VideoMetadata:
    path: str
    filename: str
    total_frames: int
    fps: float
    duration_seconds: float
    width: int
    height: int
    codec: str


def load_video(video_path: str) -> tuple[cv2.VideoCapture, VideoMetadata]:
    """
    Load a video file and return the capture object + metadata.

    Args:
        video_path: Path to the video file.

    Returns:
        (cap, metadata) tuple.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If OpenCV cannot open the file.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    duration = total_frames / fps if fps > 0 else 0.0

    metadata = VideoMetadata(
        path=str(path.resolve()),
        filename=path.name,
        total_frames=total_frames,
        fps=fps,
        duration_seconds=round(duration, 2),
        width=width,
        height=height,
        codec=codec.strip(),
    )

    return cap, metadata


def release_video(cap: cv2.VideoCapture) -> None:
    """Release the video capture object."""
    if cap and cap.isOpened():
        cap.release()
