"""
src/agent/json_utils.py — Generic JSON extraction for agent nodes.

The fallback_parser in src/vlm/ was designed specifically for IncidentReport
schema validation (checking for incident_type, severity, etc.).

Agent nodes (Observer, Detector, Verifier, Reviewer) each produce different
JSON schemas, so they need a simpler extractor that:
  1. Strips markdown fences
  2. Extracts the first {...} block
  3. Repairs common syntax issues (trailing commas, Python booleans)
  4. Parses with json.loads
  5. Does NOT validate against any specific schema

Schema validation is the responsibility of the caller (Pydantic models).
"""

import json
import re


class AgentJsonError(Exception):
    """Raised when a raw agent response cannot be parsed as JSON."""
    pass


def extract_json(raw: str) -> dict:
    """
    Extract and parse a JSON object from a raw LLM response string.

    Handles:
    - Markdown fences  (```json ... ```)
    - Leading/trailing prose
    - Trailing commas before } or ]
    - Python True/False/None → JSON true/false/null

    Args:
        raw: Raw string from the LLM.

    Returns:
        Parsed dict.

    Raises:
        AgentJsonError: If no valid JSON object can be extracted.
    """
    if not raw or not raw.strip():
        raise AgentJsonError("Empty response from LLM.")

    # Strip markdown fences
    text = re.sub(r"```(?:json)?\s*", "", raw)
    text = text.replace("```", "").strip()

    # Extract first { ... } block
    start = text.find("{")
    end   = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise AgentJsonError(
            f"No JSON object found in response. "
            f"First 200 chars: {raw[:200]!r}"
        )
    text = text[start: end + 1]

    # Fix Python-style literals
    text = re.sub(r"\bTrue\b",  "true",  text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b",  "null",  text)

    # Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    try:
        result = json.loads(text)
    except json.JSONDecodeError as e:
        raise AgentJsonError(
            f"JSON parse failed after cleanup: {e}. "
            f"Cleaned text (first 300 chars): {text[:300]!r}"
        ) from e

    if not isinstance(result, dict):
        raise AgentJsonError(
            f"Parsed JSON is {type(result).__name__}, expected dict."
        )

    return result
