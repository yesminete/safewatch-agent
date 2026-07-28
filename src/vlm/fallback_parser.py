"""
Module 2a — Fallback JSON Parser
Handles the cases where the model returns slightly malformed JSON:
  - JSON wrapped in markdown fences (```json ... ```)
  - Trailing commas
  - Single quotes instead of double quotes
  - Extra text before/after the JSON object
  - Missing optional fields (filled with safe defaults)
  - Enum values with wrong casing (e.g. "Low" instead of "low")

Goal: push JSON validity rate from ~90% to ≥ 95% without ever silently
accepting a report that is semantically wrong.
"""

import json
import re
from typing import Any

# ── Known enum value sets ─────────────────────────────────────────────────────

_INCIDENT_TYPES = {
    "normal", "loitering", "robbery", "vandalism",
    "fighting", "trespassing", "theft", "suspicious_behavior", "unknown",
}
_SEVERITY_LEVELS = {"low", "medium", "high", "critical"}
_FALSE_ALARM_VALUES = {"low", "medium", "high"}
_PRIVACY_STATUSES = {"raw", "anonymized", "partially_anonymized"}

# Safe defaults used when a non-critical optional field is absent
_OPTIONAL_DEFAULTS: dict[str, Any] = {
    "scene_context": None,
    "analyzed_frame_count": None,
    "privacy_status": "raw",
}

# Required fields — if any of these are missing after all recovery attempts,
# we raise rather than silently accept a broken report.
_REQUIRED_FIELDS = {
    "incident_type", "severity", "start_timestamp", "end_timestamp",
    "summary", "evidence", "confidence", "false_alarm_likelihood",
    "recommended_action", "needs_human_review",
}


class FallbackParseError(Exception):
    """Raised when a VLM response cannot be recovered into valid JSON."""
    pass


# ── Step 1: Extract JSON from raw text ────────────────────────────────────────

def _extract_json_block(raw: str) -> str:
    """
    Strip markdown fences, leading/trailing prose, and extract the first
    {...} block from the response.
    """
    # Remove ```json ... ``` or ``` ... ``` fences
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    raw = raw.replace("```", "").strip()

    # Find the first { and last } to isolate the JSON object
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise FallbackParseError(
            "No JSON object found in VLM response. "
            f"Raw response (first 200 chars): {raw[:200]!r}"
        )
    return raw[start: end + 1]


# ── Step 2: Light syntactic repair ───────────────────────────────────────────

def _repair_json(text: str) -> str:
    """
    Apply a sequence of safe transformations to fix common VLM JSON mistakes.
    We never change values, only syntax.
    """
    # 1. Replace Python-style True/False/None with JSON equivalents
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b", "null", text)

    # 2. Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    # 3. Replace single-quoted strings with double-quoted
    #    (only safe if values don't contain apostrophes — good enough for our schema)
    if "'" in text and '"' not in text:
        text = text.replace("'", '"')

    return text


# ── Step 3: Normalize enum values ─────────────────────────────────────────────

def _normalize_enums(data: dict) -> dict:
    """
    Lowercase known enum fields so "High" → "high", "Robbery" → "robbery", etc.
    """
    for field, valid_set in [
        ("incident_type", _INCIDENT_TYPES),
        ("severity", _SEVERITY_LEVELS),
        ("false_alarm_likelihood", _FALSE_ALARM_VALUES),
        ("privacy_status", _PRIVACY_STATUSES),
    ]:
        if field in data and isinstance(data[field], str):
            normalized = data[field].lower().strip().replace(" ", "_")
            if normalized in valid_set:
                data[field] = normalized
            # If still not valid, leave as-is; Pydantic will catch it with a clear error

    return data


# ── Step 4: Fill optional defaults ────────────────────────────────────────────

def _fill_defaults(data: dict) -> dict:
    """Insert safe defaults for optional fields that are missing."""
    for field, default in _OPTIONAL_DEFAULTS.items():
        if field not in data:
            data[field] = default
    return data


# ── Step 5: Validate required fields ─────────────────────────────────────────

def _check_required_fields(data: dict) -> None:
    missing = _REQUIRED_FIELDS - set(data.keys())
    if missing:
        raise FallbackParseError(
            f"VLM response is missing required fields: {sorted(missing)}"
        )


# ── Public API ────────────────────────────────────────────────────────────────

def parse_vlm_response(raw: str) -> dict:
    """
    Parse a raw VLM string response into a clean dict ready for IncidentReport(**data).

    Pipeline:
        raw text → extract JSON block → repair syntax → parse JSON
        → normalize enums → fill optional defaults → check required fields

    Args:
        raw: The raw string returned by the VLM (may contain markdown, extra prose, etc.)

    Returns:
        Cleaned dict ready for Pydantic validation.

    Raises:
        FallbackParseError: If the response cannot be recovered after all repair steps.
    """
    # Step 1 — extract
    try:
        json_str = _extract_json_block(raw)
    except FallbackParseError:
        raise

    # Step 2 — repair syntax
    json_str = _repair_json(json_str)

    # Step 3 — parse
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise FallbackParseError(
            f"JSON still invalid after repair: {e}\n"
            f"Repaired text (first 300 chars): {json_str[:300]!r}"
        ) from e

    if not isinstance(data, dict):
        raise FallbackParseError(
            f"Parsed JSON is not a dict (got {type(data).__name__}). "
            "The VLM may have returned a JSON array or primitive."
        )

    # Step 4 — normalize enums
    data = _normalize_enums(data)

    # Step 5 — fill optional defaults
    data = _fill_defaults(data)

    # Step 6 — check required fields (raises if anything critical is missing)
    _check_required_fields(data)

    return data
