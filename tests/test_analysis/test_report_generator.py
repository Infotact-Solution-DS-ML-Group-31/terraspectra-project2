"""Unit tests for src.analysis.report_generator."""

from __future__ import annotations

import unittest

from src.analysis.report_generator import generate_advisory_report


def _base_summary(severity: str, infected_pct: float) -> dict:
    return {
        "total_pixels": 1024,
        "infected_pixels": int(1024 * infected_pct / 100.0),
        "infected_percentage": infected_pct,
        "infected_area_hectares": round(1024 * (infected_pct / 100.0) / 10000.0, 4),
        "mean_disease_probability": infected_pct / 100.0,
        "mean_ndvi_healthy": 0.842,
        "mean_ndvi_infected": 0.691,
        "severity_level": severity,
    }


class TestReportGenerator(unittest.TestCase):
    """Tests for Markdown agronomic advisory report generation."""

    def test_low_severity_report(self) -> None:
        """Verifies Low severity report contains figures and routine monitoring guidance."""
        summary = _base_summary("Low", 4.5)
        report = generate_advisory_report(summary, model_type="hybrid", raster_shape=(32, 32))

        self.assertIn("hybrid", report)
        self.assertIn("32 x 32", report)
        self.assertIn("Low", report)
        self.assertIn("4.50%", report)
        self.assertIn("0.842", report)
        self.assertIn("0.691", report)
        self.assertIn("Routine Monitoring", report)

    def test_moderate_severity_report(self) -> None:
        """Verifies Moderate severity report contains spot-spraying guidance."""
        summary = _base_summary("Moderate", 18.25)
        report = generate_advisory_report(summary, model_type="cnn3d", raster_shape=(64, 64))

        self.assertIn("cnn3d", report)
        self.assertIn("64 x 64", report)
        self.assertIn("Moderate", report)
        self.assertIn("18.25%", report)
        self.assertIn("Targeted Spot-Spraying", report)

    def test_high_severity_report(self) -> None:
        """Verifies High severity report contains immediate containment guidance."""
        summary = _base_summary("High", 42.0)
        report = generate_advisory_report(summary, model_type="hybrid", raster_shape=(64, 64))

        self.assertIn("High", report)
        self.assertIn("42.00%", report)
        self.assertIn("Immediate Containment & Fungicide Intervention", report)

    def test_missing_required_keys_raises_value_error(self) -> None:
        """Raises ValueError when any required summary key is missing."""
        incomplete = {"severity_level": "Low", "infected_percentage": 5.0}
        with self.assertRaises(ValueError):
            generate_advisory_report(incomplete, model_type="hybrid", raster_shape=(32, 32))


if __name__ == "__main__":
    unittest.main()
