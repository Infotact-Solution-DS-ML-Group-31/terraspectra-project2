"""Unit tests for src.analysis.export_utils."""

from __future__ import annotations

import csv
import io
import json
import unittest

from src.analysis.export_utils import (
    extract_top_hotspots,
    forecast_to_json,
    hotspots_to_csv,
)


def _sample_geogrid() -> list[dict]:
    return [
        {
            "row": 0,
            "col": 0,
            "lat": 18.5204,
            "lon": 73.8567,
            "probability": 0.25,
            "ndvi": 0.85,
            "stress": 0.12,
            "risk_label": "Healthy",
            "color_rgba": [0, 200, 0, 180],
        },
        {
            "row": 0,
            "col": 1,
            "lat": 18.5204,
            "lon": 73.85685,
            "probability": 0.72,
            "ndvi": 0.76,
            "stress": 0.35,
            "risk_label": "Infected",
            "color_rgba": [255, 60, 0, 220],
        },
        {
            "row": 1,
            "col": 0,
            "lat": 18.52055,
            "lon": 73.8567,
            "probability": 0.91,
            "ndvi": 0.68,
            "stress": 0.44,
            "risk_label": "Infected",
            "color_rgba": [255, 60, 0, 220],
        },
        {
            "row": 1,
            "col": 1,
            "lat": 18.52055,
            "lon": 73.85685,
            "probability": 0.55,
            "ndvi": 0.79,
            "stress": 0.28,
            "risk_label": "Infected",
            "color_rgba": [255, 165, 0, 200],
        },
    ]


class TestExportUtils(unittest.TestCase):
    """Tests for hotspot extraction, CSV serialization, and JSON export."""

    def test_extract_top_hotspots_filtering_sorting_and_limit(self) -> None:
        """Filters by min_probability, sorts descending, and respects top_k."""
        geogrid = _sample_geogrid()
        hotspots = extract_top_hotspots(geogrid, min_probability=0.5, top_k=2)

        self.assertEqual(len(hotspots), 2)
        self.assertAlmostEqual(hotspots[0]["probability"], 0.91)
        self.assertAlmostEqual(hotspots[1]["probability"], 0.72)

    def test_extract_top_hotspots_validation_errors(self) -> None:
        """Raises ValueError on invalid top_k or min_probability."""
        geogrid = _sample_geogrid()
        with self.assertRaises(ValueError):
            extract_top_hotspots(geogrid, min_probability=0.5, top_k=0)
        with self.assertRaises(ValueError):
            extract_top_hotspots(geogrid, min_probability=1.2, top_k=5)
        with self.assertRaises(ValueError):
            extract_top_hotspots(geogrid, min_probability=-0.1, top_k=5)

    def test_hotspots_to_csv_valid_rows_and_headers(self) -> None:
        """Serializes hotspots into valid CSV with expected columns and values."""
        hotspots = extract_top_hotspots(_sample_geogrid(), min_probability=0.5, top_k=10)
        csv_text = hotspots_to_csv(hotspots)

        reader = csv.DictReader(io.StringIO(csv_text))
        expected_cols = ["row", "col", "lat", "lon", "probability", "ndvi", "stress", "risk_label"]
        self.assertEqual(reader.fieldnames, expected_cols)

        rows = list(reader)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["row"], "1")
        self.assertEqual(rows[0]["col"], "0")
        self.assertEqual(rows[0]["probability"], "0.91")

    def test_hotspots_to_csv_empty_list_has_header_only(self) -> None:
        """Produces header-only CSV when hotspots list is empty."""
        csv_text = hotspots_to_csv([])
        lines = [line for line in csv_text.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0], "row,col,lat,lon,probability,ndvi,stress,risk_label")

    def test_forecast_to_json_parseable_with_expected_keys(self) -> None:
        """Produces valid JSON containing model_type, health_summary, hotspot_count, and hotspots."""
        summary = {"severity_level": "Moderate", "infected_percentage": 15.0}
        hotspots = extract_top_hotspots(_sample_geogrid(), min_probability=0.5, top_k=2)

        json_str = forecast_to_json(summary=summary, hotspots=hotspots, model_type="hybrid")
        parsed = json.loads(json_str)

        self.assertEqual(parsed["model_type"], "hybrid")
        self.assertEqual(parsed["health_summary"], summary)
        self.assertEqual(parsed["hotspot_count"], 2)
        self.assertEqual(len(parsed["hotspots"]), 2)


if __name__ == "__main__":
    unittest.main()
