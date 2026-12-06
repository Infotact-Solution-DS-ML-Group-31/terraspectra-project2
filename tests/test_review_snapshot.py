"""Unit tests for scripts.export_review_snapshot."""

from __future__ import annotations

import unittest

from scripts.export_review_snapshot import build_review_snapshot, main as snapshot_main


class TestReviewSnapshot(unittest.TestCase):
    """Tests for mentor review snapshot builder."""

    def test_build_review_snapshot_structure_and_values(self) -> None:
        """build_review_snapshot returns PASS and both cnn3d/hybrid architectures."""
        snapshot = build_review_snapshot()

        self.assertEqual(snapshot["status"], "PASS")
        self.assertEqual(snapshot["raster_shape"], [32, 32])
        self.assertIn(snapshot["severity_level"], {"Low", "Moderate", "High"})

        architectures = snapshot["architectures"]
        self.assertEqual(len(architectures), 2)

        by_name = {entry["model_name"]: entry for entry in architectures}
        self.assertIn("cnn3d", by_name)
        self.assertIn("hybrid", by_name)

        for name, entry in by_name.items():
            with self.subTest(architecture=name):
                self.assertGreater(entry["trainable_params"], 0)
                self.assertGreater(entry["mean_latency_ms"], 0.0)
                self.assertIn("iou", entry)
                self.assertIn("dice", entry)
                self.assertIn("pixel_accuracy", entry)

    def test_export_review_snapshot_main_exit_zero(self) -> None:
        """export_review_snapshot.main() runs cleanly and returns exit code 0."""
        self.assertEqual(snapshot_main(), 0)


if __name__ == "__main__":
    unittest.main()
