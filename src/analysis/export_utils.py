"""Export utilities for TerraSpectra hotspot extraction, CSV, and JSON serialization."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List

_HOTSPOT_CSV_FIELDS = (
    "row",
    "col",
    "lat",
    "lon",
    "probability",
    "ndvi",
    "stress",
    "risk_label",
)


def extract_top_hotspots(
    geogrid: List[Dict[str, Any]],
    min_probability: float = 0.5,
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Filter and rank the highest-risk geospatial hotspot records.

    Args:
        geogrid: List of georeferenced pixel dictionaries produced by
            ``raster_to_geogrid``.
        min_probability: Minimum disease probability cutoff in ``[0.0, 1.0]``.
        top_k: Maximum number of hotspot records to return (must be > 0).

    Returns:
        List of up to ``top_k`` hotspot dictionaries sorted descending by
        ``probability``.

    Raises:
        ValueError: If ``top_k <= 0`` or ``min_probability`` is outside ``[0.0, 1.0]``.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k}")
    if not (0.0 <= min_probability <= 1.0):
        raise ValueError(
            f"min_probability must be in range [0.0, 1.0], got {min_probability}"
        )

    filtered = [
        record
        for record in geogrid
        if float(record.get("probability", 0.0)) >= min_probability
    ]
    filtered.sort(key=lambda r: float(r.get("probability", 0.0)), reverse=True)
    return filtered[:top_k]


def hotspots_to_csv(hotspots: List[Dict[str, Any]]) -> str:
    """Serialize hotspot records into a CSV string with standard GIS columns.

    Always writes the header row (``row,col,lat,lon,probability,ndvi,stress,risk_label``)
    even when ``hotspots`` is empty.

    Args:
        hotspots: List of hotspot dictionaries.

    Returns:
        UTF-8 CSV formatted string.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(_HOTSPOT_CSV_FIELDS),
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    for record in hotspots:
        writer.writerow(record)
    return buffer.getvalue()


def forecast_to_json(
    summary: Dict[str, Any],
    hotspots: List[Dict[str, Any]],
    model_type: str,
) -> str:
    """Serialize a field health summary and hotspot list into formatted JSON.

    Args:
        summary: Field health summary dictionary from ``summarize_field_health``.
        hotspots: Ranked hotspot records from ``extract_top_hotspots``.
        model_type: Neural architecture identifier (e.g., ``"hybrid"`` or ``"cnn3d"``).

    Returns:
        Pretty-printed JSON string containing ``model_type``, ``health_summary``,
        ``hotspot_count``, and ``hotspots``.
    """
    payload = {
        "model_type": model_type,
        "health_summary": summary,
        "hotspot_count": len(hotspots),
        "hotspots": hotspots,
    }
    return json.dumps(payload, indent=2)
