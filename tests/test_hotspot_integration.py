"""Integration tests for dashboard pipeline hotspot extraction and export."""

from __future__ import annotations

import csv
import io
import json
import unittest

from app import run_dashboard_pipeline
from src.analysis import (
    extract_top_hotspots,
    forecast_to_json,
    hotspots_to_csv,
)


class TestHotspotIntegration(unittest.TestCase):
    """Verify hotspot extraction, CSV, and JSON export on pipeline output."""

    def test_pipeline_hotspot_extraction_and_exports(self) -> None:
        """Runs run_dashboard_pipeline and verifies hotspot CSV and JSON exports."""
        results = run_dashboard_pipeline("hybrid", 32, 0.5, 42)
        geogrid = results["geogrid_records"]
        summary = results["health_summary"]

        hotspots = extract_top_hotspots(geogrid, min_probability=0.5, top_k=15)
        self.assertLessEqual(len(hotspots), 15)
        if len(hotspots) >= 2:
            self.assertGreaterEqual(hotspots[0]["probability"], hotspots[1]["probability"])

        csv_text = hotspots_to_csv(hotspots)
        reader = csv.DictReader(io.StringIO(csv_text))
        expected_cols = ["row", "col", "lat", "lon", "probability", "ndvi", "stress", "risk_label"]
        self.assertEqual(reader.fieldnames, expected_cols)
        rows = list(reader)
        self.assertEqual(len(rows), len(hotspots))

        json_text = forecast_to_json(summary, hotspots, model_type="hybrid")
        parsed = json.loads(json_text)
        self.assertEqual(parsed["model_type"], "hybrid")
        self.assertEqual(parsed["health_summary"], summary)
        self.assertEqual(parsed["hotspot_count"], len(hotspots))
        self.assertEqual(len(parsed["hotspots"]), len(hotspots))


if __name__ == "__main__":
    unittest.main()
