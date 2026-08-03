"""
src/agent/observer.py — Observer node (Layer 1: Perception).

The ONLY component that processes image frames.
Produces an EvidenceStore containing:
  - Atomic Evidence objects (what the Observer saw)
  - EvidenceRelation objects (how entities relate across frames)
"""

from __future__ import annotations
import base64, time
import cv2
import numpy as np
from openai import OpenAI
from pydantic import ValidationError

from src.video.sampler import SampledFrame
from src.video.loader import VideoMetadata
from src.agent.models import (
    Evidence, EvidenceType, EvidenceStore,
    EvidenceRelation, RelationType,
)
from src.agent.prompts import observer as observer_prompts
from src.agent.json_utils import extract_json, AgentJsonError

# Token budget: 8 frames × ~85 tokens (low detail) = well under 30k TPM
OBSERVER_MAX_FRAMES = 15
OBSERVER_MAX_DIM    = 512   # px — reduces token cost vs 768


def _subsample_frames(frames: list[SampledFrame], n: int) -> list[SampledFrame]:
    """Return n evenly-spaced frames, preserving first and last."""
    if len(frames) <= n:
        return frames
    indices = [round(i * (len(frames) - 1) / (n - 1)) for i in range(n)]
    return [frames[i] for i in sorted(set(indices))]


def _encode_frame(frame: np.ndarray, max_dim: int = OBSERVER_MAX_DIM) -> str:
    h, w = frame.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Frame encoding failed")
    return base64.b64encode(buf).decode()


def _frame_block(frame: np.ndarray) -> dict:
    return {"type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_encode_frame(frame)}", "detail": "low"}}


def _parse_evidence_list(raw: list[dict], ev_type: EvidenceType) -> list[Evidence]:
    result = []
    for item in raw:
        try:
            item["type"] = ev_type.value
            item["source"] = "observer"
            result.append(Evidence(**item))
        except (ValidationError, TypeError, KeyError):
            pass
    return result


def _parse_relations(raw: list[dict]) -> list[EvidenceRelation]:
    result = []
    for item in raw:
        try:
            # Normalize relation_type casing
            if "relation_type" in item:
                item["relation_type"] = item["relation_type"].lower()
            item["source"] = "observer"
            result.append(EvidenceRelation(**item))
        except (ValidationError, TypeError, KeyError, ValueError):
            pass
    return result


def run_observer(
    frames: list[SampledFrame],
    metadata: VideoMetadata,
    client: OpenAI,
    model: str,
    max_retries: int = 2,
    max_frames: int = OBSERVER_MAX_FRAMES,
) -> tuple[EvidenceStore, str, float]:
    """
    Run the Observer node.

    Returns:
        (EvidenceStore, raw_response_str, duration_seconds)
    """
    t0 = time.time()

    selected = _subsample_frames(frames, max_frames)
    if len(frames) != len(selected):
        print(f"  ℹ️  Observer: subsampled {len(frames)} → {len(selected)} frames")

    timestamps = [f.timestamp_seconds for f in selected]
    user_content = [
        {"type": "text",
         "text": observer_prompts.build_user_prompt(timestamps, metadata.filename, metadata.duration_seconds)}
    ]
    for f in selected:
        user_content.append(_frame_block(f.image))

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": observer_prompts.SYSTEM},
                    {"role": "user",   "content": user_content},
                ],
                max_tokens=2200,
                temperature=0.05,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content.strip()
            parsed = extract_json(raw)

            store = EvidenceStore(
                people=                 _parse_evidence_list(parsed.get("people", []),                 EvidenceType.PERSON),
                objects=                _parse_evidence_list(parsed.get("objects", []),                EvidenceType.OBJECT),
                actions=                _parse_evidence_list(parsed.get("actions", []),                EvidenceType.ACTION),
                locations=              _parse_evidence_list(parsed.get("locations", []),              EvidenceType.LOCATION),
                environment=            _parse_evidence_list(parsed.get("environment", []),            EvidenceType.ENVIRONMENT),
                uncertain_observations= _parse_evidence_list(parsed.get("uncertain_observations", []), EvidenceType.UNCERTAIN),
                relations=              _parse_relations(parsed.get("relations", [])),
            )
            return store, raw, round(time.time() - t0, 2)

        except (AgentJsonError, ValidationError, Exception) as e:
            last_err = e
            print(f"\n  ⚠️  Observer attempt {attempt}/{max_retries} failed:")
            print(f"     {type(e).__name__}: {e}")
            if attempt < max_retries:
                time.sleep(1.0)

    # Fallback
    full_error = f"{type(last_err).__name__}: {last_err}"
    print(f"\n  ❌ Observer failed: {full_error}")
    print(f"     Run: python diagnose.py --video <clip.mp4>")
    short_desc = f"OBSERVER_FAILED: {full_error}"[:200]
    fallback_store = EvidenceStore(
        environment=[Evidence(
            id=1, timestamp=0.0, type=EvidenceType.ENVIRONMENT,
            description=short_desc if len(short_desc) >= 5 else "OBSERVER_FAILED: unknown",
            confidence=0.0, source="observer",
        )]
    )
    return fallback_store, f"[Observer error: {full_error}]", round(time.time() - t0, 2)
