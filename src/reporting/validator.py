"""
Milestone 2 — Report Validator
Audits all JSON files in a reports directory against the IncidentReport schema
and prints a detailed validity report.

Usage:
    python -m src.reporting.validator
    python -m src.reporting.validator --reports-dir examples/reports --verbose
"""

import json
import argparse
from pathlib import Path
from pydantic import ValidationError

from src.reporting.schema import IncidentReport


# ── Field completeness weights ────────────────────────────────────────────────
# Maps each field to whether it's required (True) or optional (False).
# Used to compute a per-report completeness score.

FIELD_WEIGHTS = {
    "incident_type":          True,
    "severity":               True,
    "start_timestamp":        True,
    "end_timestamp":          True,
    "summary":                True,
    "evidence":               True,
    "confidence":             True,
    "false_alarm_likelihood": True,
    "recommended_action":     True,
    "needs_human_review":     True,
    "scene_context":          False,   # optional but valuable
    "analyzed_frame_count":   False,
    "privacy_status":         False,
}


def _completeness_score(data: dict) -> float:
    """Score 0–1: fraction of schema fields present and non-empty."""
    hits = 0
    total = len(FIELD_WEIGHTS)
    for field in FIELD_WEIGHTS:
        val = data.get(field)
        if val is not None and val != "" and val != []:
            hits += 1
    return round(hits / total, 3)


def _quality_checks(report: IncidentReport) -> list[str]:
    """
    Run soft quality checks on a valid report.
    Returns a list of warning strings (empty = all good).
    """
    warnings = []
    if len(report.summary) < 40:
        warnings.append("Summary is very short (< 40 chars) — may lack detail")
    if len(report.evidence) < 2:
        warnings.append("Only 1 evidence item — consider requiring ≥ 2")
    if report.confidence == 0.0:
        warnings.append("Confidence is exactly 0.0 — likely a default, not a real estimate")
    if report.start_timestamp == report.end_timestamp:
        warnings.append("start_timestamp == end_timestamp — event has zero duration")
    if report.incident_type.value != "normal" and not report.needs_human_review:
        warnings.append(
            f"incident_type='{report.incident_type.value}' but needs_human_review=False "
            "— check escalation logic"
        )
    return warnings


def validate_reports_dir(
    reports_dir: str = "examples/reports",
    verbose: bool = True,
) -> dict:
    """
    Validate all .json files in a directory against the IncidentReport schema.

    Returns:
        Summary dict with validity_rate, counts, per-file results.
    """
    dir_path = Path(reports_dir)
    json_files = sorted(dir_path.glob("*.json"))

    if not json_files:
        print(f"No JSON files found in {reports_dir}")
        return {}

    results = []

    for fpath in json_files:
        record = {
            "file": fpath.name,
            "valid": False,
            "completeness": 0.0,
            "warnings": [],
            "errors": [],
        }

        # Step 1: parse as JSON
        try:
            with open(fpath) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            record["errors"].append(f"Invalid JSON file: {e}")
            results.append(record)
            continue

        # Step 2: compute completeness before Pydantic (catches missing fields)
        record["completeness"] = _completeness_score(data)

        # Step 3: validate with Pydantic
        try:
            report = IncidentReport(**data)
            record["valid"] = True
            record["incident_type"] = report.incident_type.value
            record["severity"] = report.severity.value
            record["confidence"] = report.confidence
            record["needs_review"] = report.needs_human_review

            # Step 4: soft quality checks
            record["warnings"] = _quality_checks(report)

        except ValidationError as e:
            for err in e.errors():
                field = " → ".join(str(x) for x in err["loc"])
                record["errors"].append(f"{field}: {err['msg']}")

        results.append(record)

    # ── Compute summary ───────────────────────────────────────────────────────
    total = len(results)
    valid_count = sum(1 for r in results if r["valid"])
    validity_rate = valid_count / total if total > 0 else 0.0
    avg_completeness = (
        sum(r["completeness"] for r in results) / total if total > 0 else 0.0
    )
    warned = sum(1 for r in results if r.get("warnings"))

    # ── Print report ──────────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("SAFEWATCH AGENT — REPORT VALIDATOR")
        print("=" * 60)
        print(f"  Directory       : {reports_dir}")
        print(f"  Reports found   : {total}")
        print(f"  Valid           : {valid_count}  ({validity_rate:.1%})")
        print(f"  Invalid         : {total - valid_count}")
        print(f"  Avg completeness: {avg_completeness:.1%}")
        print(f"  With warnings   : {warned}")

        target_met = validity_rate >= 0.95
        print(f"\n  Milestone 2 target (≥ 95% validity): "
              f"{'✅ MET' if target_met else '❌ NOT YET MET'}")

        if not target_met:
            needed = int(0.95 * total) - valid_count + 1
            print(f"  Need {needed} more valid report(s) to reach target.")

        # Per-file breakdown
        print("\n" + "-" * 60)
        print(f"{'FILE':<40} {'VALID':<7} {'COMPL':<7} {'TYPE':<22} {'CONF':<6}")
        print("-" * 60)
        for r in results:
            status = "✅" if r["valid"] else "❌"
            itype = r.get("incident_type", "—")
            conf = f"{r['confidence']:.0%}" if "confidence" in r else "—"
            print(f"{r['file']:<40} {status:<7} {r['completeness']:<7.0%} {itype:<22} {conf:<6}")
            if r["errors"] and verbose:
                for err in r["errors"]:
                    print(f"  {'':40} ⛔ {err}")
            if r["warnings"] and verbose:
                for w in r["warnings"]:
                    print(f"  {'':40} ⚠️  {w}")

        print("=" * 60)

    return {
        "total": total,
        "valid": valid_count,
        "invalid": total - valid_count,
        "validity_rate": round(validity_rate, 4),
        "avg_completeness": round(avg_completeness, 4),
        "target_met": validity_rate >= 0.95,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="SafeWatch Agent — Report Validator")
    parser.add_argument("--reports-dir", default="examples/reports",
                        help="Directory containing JSON reports")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()
    validate_reports_dir(args.reports_dir, verbose=args.verbose)


if __name__ == "__main__":
    main()
