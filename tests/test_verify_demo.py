"""Unit tests for scripts.verify_demo pre-flight verification."""

from __future__ import annotations

import unittest

from scripts.verify_demo import main as verify_demo_main, run_preflight_checks


class TestVerifyDemo(unittest.TestCase):
    """Tests for the TerraSpectra demo pre-flight verification script."""

    def test_run_preflight_checks_passes(self) -> None:
        """run_preflight_checks returns PASS, all 6 packages, and valid severity."""
        result = run_preflight_checks()

        self.assertEqual(result["status"], "PASS")
        expected_packages = {"torch", "fastapi", "streamlit", "pydeck", "numpy", "sklearn"}
        self.assertEqual(set(result["checked_packages"]), expected_packages)
        self.assertEqual(len(result["checked_packages"]), 6)
        self.assertEqual(result["raster_shape"], (32, 32))
        self.assertIn(result["severity_level"], {"Low", "Moderate", "High"})
        self.assertGreater(result["elapsed_seconds"], 0.0)

    def test_verify_demo_cli_exit_zero(self) -> None:
        """verify_demo.main() exits cleanly with code 0."""
        self.assertEqual(verify_demo_main(), 0)


if __name__ == "__main__":
    unittest.main()
