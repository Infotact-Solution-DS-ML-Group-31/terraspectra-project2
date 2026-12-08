"""OpenAPI and endpoint contract tests for TerraSpectra FastAPI service."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


class TestAPIContract(unittest.TestCase):
    """Verify OpenAPI schema coverage and core endpoint JSON contracts."""

    def test_openapi_schema_includes_all_expected_routes(self) -> None:
        """GET /openapi.json returns HTTP 200 and exposes all 5 TerraSpectra paths."""
        response = client.get("/openapi.json")
        self.assertEqual(response.status_code, 200, response.text)

        schema = response.json()
        self.assertIn("paths", schema)
        paths = schema["paths"]

        expected_routes = (
            "/health",
            "/api/v1/models",
            "/api/v1/forecast",
            "/api/v1/benchmark",
            "/api/v1/hotspots",
        )
        for route in expected_routes:
            self.assertIn(route, paths, f"OpenAPI schema missing route: {route}")

    def test_health_and_models_contracts(self) -> None:
        """GET /health and GET /api/v1/models return HTTP 200 with expected fields."""
        health_resp = client.get("/health")
        self.assertEqual(health_resp.status_code, 200, health_resp.text)
        health_data = health_resp.json()
        self.assertEqual(health_data["status"], "ok")
        self.assertTrue(health_data["model_loaded"])
        self.assertIn("hybrid", health_data["available_models"])
        self.assertIn("cnn3d", health_data["available_models"])

        models_resp = client.get("/api/v1/models")
        self.assertEqual(models_resp.status_code, 200, models_resp.text)
        models_data = models_resp.json()
        self.assertIn("hybrid", models_data["architectures"])
        self.assertIn("cnn3d", models_data["architectures"])
        self.assertEqual(models_data["default_pca_components"], 15)
        self.assertIn("checkpoint_dir_exists", models_data)
        self.assertIn("checkpoint_dir", models_data)

    def test_forecast_hybrid_32x32_contract(self) -> None:
        """POST /api/v1/forecast with hybrid & 32x32 returns matching shape and valid summary."""
        payload = {
            "height": 32,
            "width": 32,
            "bands": 224,
            "pca_components": 15,
            "model_type": "hybrid",
            "disease_threshold": 0.5,
            "pixel_area_sq_m": 1.0,
            "seed": 42,
        }
        response = client.post("/api/v1/forecast", json=payload)
        self.assertEqual(response.status_code, 200, response.text)

        data = response.json()
        self.assertEqual(data["model_type"], "hybrid")
        self.assertEqual(data["raster_shape"], [32, 32])

        summary = data["health_summary"]
        self.assertEqual(summary["total_pixels"], 32 * 32)
        self.assertIn(summary["severity_level"], {"Low", "Moderate", "High"})
        for key in (
            "infected_pixels",
            "infected_percentage",
            "infected_area_hectares",
            "mean_disease_probability",
            "mean_ndvi_healthy",
            "mean_ndvi_infected",
        ):
            self.assertIn(key, summary, f"health_summary missing key: {key}")

        self.assertEqual(len(data["probability_map"]), 32)
        self.assertEqual(len(data["probability_map"][0]), 32)


if __name__ == "__main__":
    unittest.main()
