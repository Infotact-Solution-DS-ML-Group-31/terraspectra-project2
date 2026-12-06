"""Export a concise JSON review snapshot combining pre-flight checks and model benchmarks.

Usage:
    python -m scripts.export_review_snapshot
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.verify_demo import run_preflight_checks
from src.models.benchmark import compare_architectures


def build_review_snapshot() -> Dict[str, Any]:
    """Build a structured mentor-review snapshot from pre-flight checks and benchmarks.

    Returns:
        Dictionary containing ``status``, ``raster_shape``, ``severity_level``,
        and ``architectures`` (parameter count, mean latency in ms, IoU, Dice,
        and pixel accuracy per architecture).
    """
    preflight = run_preflight_checks()
    bench_results = compare_architectures(
        height=32,
        width=32,
        pca_components=15,
        seed=42,
    )

    architectures: List[Dict[str, Any]] = []
    for item in bench_results:
        metrics = item.get("metrics") or {}
        architectures.append(
            {
                "model_name": item["model_name"],
                "trainable_params": int(item["trainable_params"]),
                "mean_latency_ms": round(float(item["mean_latency_ms"]), 3),
                "iou": round(float(metrics.get("iou", 0.0)), 4),
                "dice": round(float(metrics.get("dice", 0.0)), 4),
                "pixel_accuracy": round(float(metrics.get("pixel_accuracy", 0.0)), 4),
            }
        )

    return {
        "status": preflight["status"],
        "raster_shape": list(preflight["raster_shape"]),
        "severity_level": preflight["severity_level"],
        "architectures": architectures,
    }


def main() -> int:
    """Generate and print the JSON review snapshot to stdout."""
    snapshot = build_review_snapshot()
    print(json.dumps(snapshot, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
