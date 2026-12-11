"""Unit tests for src.analysis.timeline_report."""

from __future__ import annotations

import unittest
import numpy as np

from src.analysis.geospatial import simulate_temporal_spread
from src.analysis.timeline_report import summarize_temporal_progression


class TestTimelineReport(unittest.TestCase):
    """Tests for temporal disease progression summarization."""

    def test_summarize_temporal_progression_across_days(self) -> None:
        """Summarizes simulated spread over days [0, 3, 7, 14] in sorted order."""
        base_prob = np.zeros((16, 16), dtype=np.float32)
        base_prob[6:10, 6:10] = 0.72

        days = [14, 0, 7, 3]  # Intentionally unsorted input keys
        frames = simulate_temporal_spread(base_prob, days=days, growth_rate=0.06)

        records = summarize_temporal_progression(frames, threshold=0.5, pixel_area_sq_m=9.0)
        self.assertEqual(len(records), 4)
        self.assertEqual([r["day"] for r in records], [0, 3, 7, 14])

        expected_keys = {
            "day",
            "infected_pixels",
            "infected_percentage",
            "infected_area_hectares",
            "mean_disease_probability",
            "severity_level",
        }
        for rec in records:
            self.assertEqual(set(rec.keys()), expected_keys)
            self.assertIn(rec["severity_level"], {"Low", "Moderate", "High"})
            self.assertGreaterEqual(rec["infected_pixels"], 0)
            self.assertGreaterEqual(rec["infected_percentage"], 0.0)
            self.assertLessEqual(rec["infected_percentage"], 100.0)
            self.assertGreaterEqual(rec["infected_area_hectares"], 0.0)

        # Verify monotonic non-decreasing mean probability across forecast days
        mean_probs = [r["mean_disease_probability"] for r in records]
        for earlier, later in zip(mean_probs, mean_probs[1:]):
            self.assertGreaterEqual(later, earlier - 1e-6)

    def test_empty_temporal_frames_raises_value_error(self) -> None:
        """Raises ValueError when temporal_frames dictionary is empty."""
        with self.assertRaises(ValueError):
            summarize_temporal_progression({})

    def test_non_2d_frame_raises_value_error(self) -> None:
        """Raises ValueError when any frame array is not 2D."""
        bad_frames_3d = {0: np.zeros((1, 8, 8), dtype=np.float32)}
        with self.assertRaises(ValueError):
            summarize_temporal_progression(bad_frames_3d)

        bad_frames_1d = {0: np.zeros((16,), dtype=np.float32)}
        with self.assertRaises(ValueError):
            summarize_temporal_progression(bad_frames_1d)


if __name__ == "__main__":
    unittest.main()
