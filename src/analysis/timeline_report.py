"""Temporal epidemic progression summarization utilities for TerraSpectra."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from src.analysis.spectral_index import summarize_field_health


def summarize_temporal_progression(
    temporal_frames: Dict[int, np.ndarray],
    threshold: float = 0.5,
    pixel_area_sq_m: float = 1.0,
) -> List[Dict[str, Any]]:
    """Summarize disease spread metrics across sequential forecast timeline days.

    Args:
        temporal_frames: Non-empty dictionary mapping forecast day integers
            (e.g., ``{0: ..., 3: ..., 7: ..., 14: ...}``) to 2D probability rasters
            of shape ``(H, W)``.
        threshold: Blight classification probability cutoff in ``[0.0, 1.0]``.
        pixel_area_sq_m: Ground sampling area per pixel in square meters (``> 0``).

    Returns:
        List of dictionaries sorted ascending by ``day``, each containing:
            - ``day`` *(int)*
            - ``infected_pixels`` *(int)*
            - ``infected_percentage`` *(float)*
            - ``infected_area_hectares`` *(float)*
            - ``mean_disease_probability`` *(float)*
            - ``severity_level`` *(str — "Low", "Moderate", or "High")*

    Raises:
        ValueError: If ``temporal_frames`` is empty, any frame is not 2D, or
            parameters are out of bounds.
    """
    if not isinstance(temporal_frames, dict) or len(temporal_frames) == 0:
        raise ValueError("temporal_frames must be a non-empty dictionary of day -> 2D raster.")

    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in range [0.0, 1.0], got {threshold}")

    if pixel_area_sq_m <= 0.0:
        raise ValueError(f"pixel_area_sq_m must be strictly positive, got {pixel_area_sq_m}")

    timeline_records: List[Dict[str, Any]] = []

    for day in sorted(temporal_frames.keys()):
        frame = temporal_frames[day]
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu().numpy()

        if not isinstance(frame, np.ndarray):
            raise ValueError(
                f"Frame for day {day} must be a numpy ndarray, got {type(frame)}"
            )
        if frame.ndim != 2:
            raise ValueError(
                f"Frame for day {day} must be a 2D (H, W) array, got {frame.ndim}D shape {frame.shape}"
            )

        summary = summarize_field_health(
            prob_map=frame,
            ndvi_map=np.zeros_like(frame, dtype=np.float32),
            threshold=threshold,
            pixel_area_sq_m=pixel_area_sq_m,
        )

        timeline_records.append(
            {
                "day": int(day),
                "infected_pixels": int(summary["infected_pixels"]),
                "infected_percentage": float(summary["infected_percentage"]),
                "infected_area_hectares": float(summary["infected_area_hectares"]),
                "mean_disease_probability": float(summary["mean_disease_probability"]),
                "severity_level": str(summary["severity_level"]),
            }
        )

    return timeline_records
