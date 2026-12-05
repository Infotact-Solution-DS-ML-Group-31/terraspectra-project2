"""Hyperspectral datacube quality validation utilities for TerraSpectra."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from src.data.cube_loader import HyperspectralCube


def validate_cube_quality(cube: HyperspectralCube) -> Dict[str, Any]:
    """Validate numerical integrity, spectral variance, and wavelength metadata of a cube.

    Checks ``cube.data`` for ``NaN`` and ``Inf`` values, counts zero-variance
    (dead) spectral bands, verifies reflectance min/max bounds, and checks
    wavelength monotonicity and range (400–2500 nm).

    Args:
        cube: A :class:`HyperspectralCube` instance to inspect.

    Returns:
        Dictionary quality report containing:
            - ``is_valid`` *(bool)*
            - ``has_nan`` *(bool)*
            - ``has_inf`` *(bool)*
            - ``dead_band_count`` *(int)*
            - ``min_reflectance`` *(float)*
            - ``max_reflectance`` *(float)*
            - ``warnings`` *(list[str])*

    Raises:
        TypeError: If ``cube`` is not a :class:`HyperspectralCube`.
    """
    if not isinstance(cube, HyperspectralCube):
        raise TypeError(f"Expected HyperspectralCube, got {type(cube)}")

    data = cube.data
    has_nan = bool(np.isnan(data).any())
    has_inf = bool(np.isinf(data).any())

    finite_mask = np.isfinite(data)
    if np.any(finite_mask):
        finite_vals = data[finite_mask]
        min_reflectance = float(np.min(finite_vals))
        max_reflectance = float(np.max(finite_vals))
    else:
        min_reflectance = 0.0
        max_reflectance = 0.0

    # Check per-band spatial variance across all C spectral bands
    flat_bands = data.reshape(data.shape[0], -1)
    dead_band_count = 0
    for idx in range(flat_bands.shape[0]):
        band = flat_bands[idx]
        finite_band = band[np.isfinite(band)]
        if finite_band.size == 0 or float(np.var(finite_band)) <= 1e-12:
            dead_band_count += 1

    # Inspect wavelengths (supports wavelengths_nm alias or wavelengths attribute)
    wavelengths = getattr(cube, "wavelengths_nm", None)
    if wavelengths is None:
        wavelengths = getattr(cube, "wavelengths", None)

    warnings: List[str] = []
    if has_nan:
        warnings.append("Datacube contains NaN reflectance values.")
    if has_inf:
        warnings.append("Datacube contains Inf reflectance values.")
    if dead_band_count > 0:
        warnings.append(
            f"Detected {dead_band_count} dead or constant spectral band(s) with zero variance."
        )
    if min_reflectance < 0.0 or max_reflectance > 1.0:
        warnings.append(
            f"Reflectance range [{min_reflectance:.4f}, {max_reflectance:.4f}] lies outside [0.0, 1.0]."
        )

    is_monotonic = True
    in_spectral_range = True
    if wavelengths is not None and len(wavelengths) > 0:
        if len(wavelengths) > 1 and bool(np.any(np.diff(wavelengths) <= 0)):
            is_monotonic = False
            warnings.append("Wavelength array is not strictly monotonically increasing.")
        wl_min = float(np.min(wavelengths))
        wl_max = float(np.max(wavelengths))
        if wl_min < 400.0 or wl_max > 2500.0:
            in_spectral_range = False
            warnings.append(
                f"Wavelength bounds [{wl_min:.1f}, {wl_max:.1f}] nm fall outside 400–2500 nm."
            )
    else:
        is_monotonic = False
        warnings.append("Cube is missing wavelength metadata.")

    is_valid = (
        not has_nan
        and not has_inf
        and dead_band_count == 0
        and is_monotonic
        and in_spectral_range
    )

    return {
        "is_valid": is_valid,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "dead_band_count": dead_band_count,
        "min_reflectance": min_reflectance,
        "max_reflectance": max_reflectance,
        "warnings": warnings,
    }
