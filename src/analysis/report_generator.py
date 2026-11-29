"""Markdown agronomic advisory report generator for TerraSpectra."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Tuple

_REQUIRED_SUMMARY_KEYS = (
    "severity_level",
    "infected_percentage",
    "infected_area_hectares",
    "mean_disease_probability",
    "mean_ndvi_healthy",
    "mean_ndvi_infected",
)

_RECOMMENDATIONS: Dict[str, str] = {
    "Low": (
        "**Routine Monitoring**: Disease pressure is currently low. Continue scheduled "
        "aerial/satellite hyperspectral scans every 7 days and maintain standard irrigation "
        "and nutrient management."
    ),
    "Moderate": (
        "**Targeted Spot-Spraying in High-Risk Zones**: Localized early fungal blight stress "
        "detected. Dispatch ground scouting teams to flagged red-edge hotspots and apply "
        "precision spot-spraying to prevent lateral spore dispersal."
    ),
    "High": (
        "**Immediate Containment & Fungicide Intervention**: Widespread blight outbreak "
        "detected across the canopy. Initiate immediate field-wide fungicide intervention, "
        "establish containment buffers, and re-scan within 48 hours to verify treatment efficacy."
    ),
}


def generate_advisory_report(
    summary: Dict[str, Any],
    model_type: str,
    raster_shape: Tuple[int, int],
) -> str:
    """Generate a structured Markdown agronomic advisory report from a field health summary.

    Args:
        summary: Diagnostic dictionary returned by ``summarize_field_health``.
        model_type: Neural architecture identifier (e.g., ``"hybrid"`` or ``"cnn3d"``).
        raster_shape: Spatial dimensions ``(height, width)`` in pixels.

    Returns:
        Formatted Markdown report string ready for download or archiving.

    Raises:
        ValueError: If required keys are missing from ``summary`` or ``raster_shape``
            is invalid.
    """
    if not isinstance(summary, dict):
        raise ValueError(f"summary must be a dict, got {type(summary)}")

    missing_keys = [k for k in _REQUIRED_SUMMARY_KEYS if k not in summary]
    if missing_keys:
        raise ValueError(
            f"Missing required summary keys: {', '.join(missing_keys)}"
        )

    if len(raster_shape) != 2:
        raise ValueError(f"raster_shape must be (height, width), got {raster_shape}")

    height, width = int(raster_shape[0]), int(raster_shape[1])
    severity = str(summary["severity_level"])
    infected_pct = float(summary["infected_percentage"])
    infected_ha = float(summary["infected_area_hectares"])
    mean_prob = float(summary["mean_disease_probability"])
    ndvi_healthy = float(summary["mean_ndvi_healthy"])
    ndvi_infected = float(summary["mean_ndvi_infected"])
    ndvi_delta = ndvi_healthy - ndvi_infected

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    recommendation = _RECOMMENDATIONS.get(
        severity,
        f"**Custom Review Required**: Unrecognized severity level '{severity}'. "
        "Inspect spatial probability map before field intervention.",
    )

    lines = [
        "# TerraSpectra Agronomic Advisory Report",
        "",
        "## 1. Scan Metadata",
        f"- **Timestamp:** {timestamp}",
        f"- **Model Architecture:** `{model_type}`",
        f"- **Raster Shape:** {height} x {width} px",
        f"- **Severity Level:** **{severity}**",
        "",
        "## 2. Field Health Metrics",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Infected Area (%) | {infected_pct:.2f}% |",
        f"| Infected Area (ha) | {infected_ha:.4f} ha |",
        f"| Mean Disease Risk | {mean_prob:.2%} |",
        f"| Healthy Canopy NDVI | {ndvi_healthy:.3f} |",
        f"| Infected Canopy NDVI | {ndvi_infected:.3f} |",
        f"| Foliar Contrast Delta | {ndvi_delta:.3f} |",
        "",
        "## 3. Targeted Action Recommendation",
        recommendation,
        "",
    ]
    return "\n".join(lines)
