"""
Module 4 — VLM Client (GPT-4o Vision)
Sends sampled frames to GPT-4o and returns the raw JSON string.
Handles encoding, retries, and basic error reporting.
"""

import base64
import json
import time
import cv2
import numpy as np
from openai import OpenAI

from src.vlm.prompts import SYSTEM_PROMPT, build_user_prompt
from src.vlm.fallback_parser import parse_vlm_response, FallbackParseError
from src.video.sampler import SampledFrame
from src.video.loader import VideoMetadata


# ── Image helpers ─────────────────────────────────────────────────────────────

def _encode_frame(frame: np.ndarray, max_dim: int = 768) -> str:
    """
    Resize a BGR frame so its longest side ≤ max_dim, then base64-encode as JPEG.
    Smaller images = fewer tokens = lower cost without much quality loss
    for surveillance footage.
    """
    h, w = frame.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    # Encode to JPEG in memory
    success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise RuntimeError("Failed to encode frame as JPEG.")
    return base64.b64encode(buffer).decode("utf-8")


def _frame_to_content_block(frame: np.ndarray) -> dict:
    """Return an OpenAI image_url content block for a single frame."""
    b64 = _encode_frame(frame)
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{b64}",
            "detail": "low",   # use "high" for better detail at higher cost
        },
    }


# ── VLM Client ────────────────────────────────────────────────────────────────

class VLMClient:
    """
    Thin wrapper around the OpenAI client for VLM-based incident analysis.

    Usage:
        client = VLMClient(api_key="sk-...")
        raw_json = client.analyze(frames, metadata)
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def analyze(
        self,
        frames: list[SampledFrame],
        metadata: VideoMetadata,
    ) -> dict:
        """
        Send frames to GPT-4o and return the parsed incident report dict.

        Args:
            frames:   Sampled frames (SampledFrame objects).
            metadata: Video metadata for context.

        Returns:
            Parsed dict ready for IncidentReport(**result).

        Raises:
            ValueError: If the model response is not valid JSON after retries.
        """
        if not frames:
            raise ValueError("No frames provided for analysis.")

        timestamps = [f.timestamp_seconds for f in frames]
        user_text = build_user_prompt(
            frame_timestamps=timestamps,
            video_duration=metadata.duration_seconds,
            video_filename=metadata.filename,
        )

        # Build multimodal content: text prompt + one image block per frame
        user_content = [{"type": "text", "text": user_text}]
        for f in frames:
            user_content.append(_frame_to_content_block(f.image))

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=1200,
                    temperature=0.1,   # low temperature for structured output
                    response_format={"type": "json_object"},
                )

                raw = response.choices[0].message.content.strip()

                # Use the fallback parser — handles markdown fences, trailing
                # commas, casing issues, and missing optional fields.
                parsed = parse_vlm_response(raw)

                # Inject metadata the VLM doesn't know about
                parsed["analyzed_frame_count"] = len(frames)

                return parsed

            except FallbackParseError as e:
                last_error = f"Parse error on attempt {attempt}: {e}"
            except Exception as e:
                last_error = f"API error on attempt {attempt}: {e}"

            if attempt < self.max_retries:
                time.sleep(self.retry_delay)

        raise ValueError(
            f"VLM analysis failed after {self.max_retries} attempts. "
            f"Last error: {last_error}"
        )
