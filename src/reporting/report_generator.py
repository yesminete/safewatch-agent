"""
Module 5b — Report Generator
Validates VLM output against the Pydantic schema and saves the report.
"""

import json
from pathlib import Path
from datetime import datetime
from pydantic import ValidationError

from src.reporting.schema import IncidentReport, PrivacyStatus


class ReportGenerationError(Exception):
    """Raised when the VLM output cannot be validated into an IncidentReport."""
    pass


def generate_report(
    vlm_output: dict,
    privacy_status: PrivacyStatus = PrivacyStatus.RAW,
) -> IncidentReport:
    """
    Validate a VLM output dict into a structured IncidentReport.

    Args:
        vlm_output:     Dict returned by VLMClient.analyze().
        privacy_status: Whether the frames were anonymized before analysis.

    Returns:
        A validated IncidentReport object.

    Raises:
        ReportGenerationError: If validation fails, with details of missing/invalid fields.
    """
    vlm_output["privacy_status"] = privacy_status.value

    try:
        report = IncidentReport(**vlm_output)
    except ValidationError as e:
        field_errors = []
        for err in e.errors():
            field = " → ".join(str(x) for x in err["loc"])
            field_errors.append(f"  • {field}: {err['msg']}")
        raise ReportGenerationError(
            "Incident report validation failed:\n" + "\n".join(field_errors)
        ) from e

    return report


def save_report(
    report: IncidentReport,
    output_dir: str = "examples/reports",
    video_filename: str = "unknown",
) -> str:
    """
    Save a report as a JSON file.

    Returns:
        Path to the saved file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stem = Path(video_filename).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{stem}_{report.incident_type.value}_{timestamp}.json"
    filepath = out_path / filename

    with open(filepath, "w") as f:
        json.dump(report.model_dump(), f, indent=2)

    return str(filepath)


def load_report(filepath: str) -> IncidentReport:
    """Load a previously saved report from JSON."""
    with open(filepath) as f:
        data = json.load(f)
    return IncidentReport(**data)
