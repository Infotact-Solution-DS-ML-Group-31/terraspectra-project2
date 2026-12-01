"""Pre-flight verification script for TerraSpectra live demos.

Verifies that all core Pure-Python dependencies import cleanly and executes a
lightweight end-to-end smoke check across data simulation, biophysical index
computation, PCA compression, Hybrid ViT inference, field health summarization,
and advisory report generation.

Usage:
    python -m scripts.verify_demo
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Ensure repository root is importable if invoked directly
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_REQUIRED_PACKAGES = (
    "torch",
    "fastapi",
    "streamlit",
    "pydeck",
    "numpy",
    "sklearn",
)


def run_preflight_checks() -> Dict[str, Any]:
    """Verify dependencies and execute a lightweight end-to-end smoke check.

    Returns:
        Dictionary containing:
            - ``status``: ``"PASS"`` when all checks succeed.
            - ``checked_packages``: List of verified package names.
            - ``raster_shape``: Tuple ``(height, width)`` of the smoke-test cube.
            - ``severity_level``: Computed severity level (``Low`` / ``Moderate`` / ``High``).
            - ``elapsed_seconds``: Total wall-clock duration in seconds.
    """
    t0 = time.perf_counter()

    # 1. Verify core Pure-Python dependencies import cleanly
    checked_packages: List[str] = []
    for pkg in _REQUIRED_PACKAGES:
        importlib.import_module(pkg)
        checked_packages.append(pkg)

    # 2. Import TerraSpectra pipeline components
    from src.analysis.report_generator import generate_advisory_report
    from src.analysis.spectral_index import (
        compute_ndvi,
        compute_red_edge_stress,
        summarize_field_health,
    )
    from src.api.tiling import TilingConfig, predict_full_raster
    from src.data.cube_loader import generate_synthetic_hyperspectral_cube
    from src.data.pca_reducer import SpectralPCAReducer
    from src.models.hybrid import HybridSpectralSpatialViT

    # 3. Lightweight end-to-end smoke check on (224, 32, 32)
    cube, _ = generate_synthetic_hyperspectral_cube(
        height=32,
        width=32,
        num_bands=224,
        disease_zone_radius=4,
        seed=42,
    )
    ndvi_map = compute_ndvi(cube)
    _stress_map = compute_red_edge_stress(cube)

    reducer = SpectralPCAReducer(n_components=15, random_state=42)
    reduced_raster = reducer.fit_transform(cube)

    model = HybridSpectralSpatialViT(
        in_channels=1,
        cnn_features=32,
        vit_embed_dim=64,
        patch_size=4,
        num_classes=2,
    )
    model.eval()

    tiling_cfg = TilingConfig(patch_size=16, stride=8, batch_size=8, device="cpu")
    prob_map = predict_full_raster(model, reduced_raster, config=tiling_cfg)

    summary = summarize_field_health(
        prob_map=prob_map,
        ndvi_map=ndvi_map,
        threshold=0.5,
        pixel_area_sq_m=1.0,
    )
    report_md = generate_advisory_report(
        summary=summary,
        model_type="hybrid",
        raster_shape=(cube.height, cube.width),
    )
    if not report_md.strip():
        raise RuntimeError("Generated advisory report is unexpectedly empty.")

    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "status": "PASS",
        "checked_packages": checked_packages,
        "raster_shape": (cube.height, cube.width),
        "severity_level": str(summary["severity_level"]),
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    """CLI entry point for pre-flight demo verification."""
    try:
        result = run_preflight_checks()
    except Exception as exc:
        print(f"[FAIL] Pre-flight verification failed: {exc}", file=sys.stderr)
        return 1

    print("\nTerraSpectra Demo Pre-Flight Verification")
    print("=" * 45)
    print(f"[PASS] Core packages imported : {', '.join(result['checked_packages'])}")
    print(f"[PASS] Synthetic cube & PCA   : (224, {result['raster_shape'][0]}, {result['raster_shape'][1]}) -> 15 bands")
    print(f"[PASS] Hybrid ViT & Advisory  : severity={result['severity_level']}")
    print(f"[PASS] Overall Status         : {result['status']} ({result['elapsed_seconds']:.2f}s)")
    print("=" * 45)
    return 0


if __name__ == "__main__":
    sys.exit(main())
