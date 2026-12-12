"""Integration tests for 14-day outbreak progression summary on dashboard pipeline."""

from __future__ import annotations

import unittest

from app import run_dashboard_pipeline
from src.analysis import summarize_temporal_progression


class TestTimelineUI(unittest.TestCase):
    """Verify temporal progression integration with run_dashboard_pipeline."""

    def test_pipeline_temporal_progression_four_days(self) -> None:
        """run_dashboard_pipeline temporal_frames yield 4 valid progression rows."""
        results = run_dashboard_pipeline("hybrid", 32, 0.5, 42)
        progression = summarize_temporal_progression(
            results["temporal_frames"],
            threshold=0.5,
        )

        self.assertEqual(len(progression), 4)
        self.assertEqual([row["day"] for row in progression], [0, 3, 7, 14])

        required_cols = (
            "day",
            "infected_percentage",
            "infected_area_hectares",
            "mean_disease_probability",
            "severity_level",
        )
        for row in progression:
            for col in required_cols:
                self.assertIn(col, row)
            self.assertIn(row["severity_level"], {"Low", "Moderate", "High"})
            self.assertGreaterEqual(row["infected_percentage"], 0.0)
            self.assertLessEqual(row["infected_percentage"], 100.0)


if __name__ == "__main__":
    unittest.main()
