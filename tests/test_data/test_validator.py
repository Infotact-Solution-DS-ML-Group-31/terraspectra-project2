"""Unit tests for src.data.validator — hyperspectral cube quality validation."""

from __future__ import annotations

import unittest
import numpy as np

from src.data.cube_loader import HyperspectralCube, generate_synthetic_hyperspectral_cube
from src.data.validator import validate_cube_quality


class TestCubeValidator(unittest.TestCase):
    """Tests for validate_cube_quality."""

    def test_healthy_synthetic_cube_is_valid(self) -> None:
        """Healthy synthetic cube returns is_valid=True and dead_band_count=0."""
        cube, _ = generate_synthetic_hyperspectral_cube(
            height=32,
            width=32,
            num_bands=224,
            seed=42,
        )
        report = validate_cube_quality(cube)

        self.assertTrue(report["is_valid"])
        self.assertFalse(report["has_nan"])
        self.assertFalse(report["has_inf"])
        self.assertEqual(report["dead_band_count"], 0)
        self.assertGreaterEqual(report["min_reflectance"], 0.0)
        self.assertLessEqual(report["max_reflectance"], 1.0)
        self.assertEqual(report["warnings"], [])

    def test_detects_nan_values(self) -> None:
        """Injected NaN value sets has_nan=True and is_valid=False."""
        cube, _ = generate_synthetic_hyperspectral_cube(
            height=16,
            width=16,
            num_bands=20,
            seed=42,
        )
        bad_data = cube.data.copy()
        bad_data[3, 5, 5] = np.nan
        corrupt_cube = HyperspectralCube(data=bad_data, wavelengths=cube.wavelengths)

        report = validate_cube_quality(corrupt_cube)
        self.assertTrue(report["has_nan"])
        self.assertFalse(report["is_valid"])
        self.assertTrue(any("nan" in w.lower() for w in report["warnings"]))

    def test_detects_inf_values(self) -> None:
        """Injected Inf value sets has_inf=True and is_valid=False."""
        cube, _ = generate_synthetic_hyperspectral_cube(
            height=16,
            width=16,
            num_bands=20,
            seed=42,
        )
        bad_data = cube.data.copy()
        bad_data[1, 2, 3] = np.inf
        corrupt_cube = HyperspectralCube(data=bad_data, wavelengths=cube.wavelengths)

        report = validate_cube_quality(corrupt_cube)
        self.assertTrue(report["has_inf"])
        self.assertFalse(report["is_valid"])
        self.assertTrue(any("inf" in w.lower() for w in report["warnings"]))

    def test_detects_constant_zeroed_dead_band(self) -> None:
        """Zeroed constant spectral band increments dead_band_count >= 1."""
        cube, _ = generate_synthetic_hyperspectral_cube(
            height=16,
            width=16,
            num_bands=20,
            seed=42,
        )
        bad_data = cube.data.copy()
        bad_data[0, :, :] = 0.0
        bad_cube = HyperspectralCube(data=bad_data, wavelengths=cube.wavelengths)

        report = validate_cube_quality(bad_cube)
        self.assertGreaterEqual(report["dead_band_count"], 1)
        self.assertFalse(report["is_valid"])
        self.assertTrue(any("dead" in w.lower() for w in report["warnings"]))

    def test_non_cube_input_raises_type_error(self) -> None:
        """Raises TypeError when input is not a HyperspectralCube."""
        with self.assertRaises(TypeError):
            validate_cube_quality(np.zeros((15, 16, 16), dtype=np.float32))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
