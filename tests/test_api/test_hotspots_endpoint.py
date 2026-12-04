"""Integration tests for POST /api/v1/hotspots endpoint."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


class TestHotspotsEndpoint(unittest.TestCase):
    """Tests for POST /api/v1/hotspots hotspot extraction endpoint."""

    def test_hotspots_endpoint_valid_request(self) -> None:
        """POST /api/v1/hotspots returns HTTP 200 with up to top_k ranked hotspots."""
        payload = {
            "height": 32,
            "width": 32,
            "pca_components": 15,
            "model_type": "hybrid",
            "min_probability": 0.0,
            "top_k": 10,
            "seed": 42,
        }
        response = client.post("/api/v1/hotspots", json=payload)
        self.assertEqual(response.status_code, 200, response.text)

        data = response.json()
        self.assertEqual(data["model_type"], "hybrid")
        self.assertIn(data["severity_level"], ["Low", "Moderate", "High"])
        self.assertLessEqual(data["hotspot_count"], 10)
        self.assertEqual(data["hotspot_count"], len(data["hotspots"]))
        self.assertGreater(data["hotspot_count"], 0)

        first = data["hotspots"][0]
        self.assertIn("lat", first)
        self.assertIn("lon", first)
        self.assertIn("probability", first)
        self.assertGreaterEqual(first["probability"], 0.0)
        self.assertLessEqual(first["probability"], 1.0)

        # Verify descending probability order
        probs = [h["probability"] for h in data["hotspots"]]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_hotspots_endpoint_default_threshold_count_limit(self) -> None:
        """POST /api/v1/hotspots with height=32, width=32, top_k=10 returns HTTP 200."""
        response = client.post(
            "/api/v1/hotspots",
            json={"height": 32, "width": 32, "top_k": 10},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertLessEqual(data["hotspot_count"], 10)
        self.assertEqual(data["hotspot_count"], len(data["hotspots"]))
        for hotspot in data["hotspots"]:
            self.assertIn("lat", hotspot)
            self.assertIn("lon", hotspot)
            self.assertIn("probability", hotspot)
            self.assertGreaterEqual(hotspot["probability"], 0.5)

    def test_hotspots_endpoint_invalid_top_k_returns_422(self) -> None:
        """Invalid top_k=0 triggers HTTP 422 Unprocessable Entity."""
        response = client.post(
            "/api/v1/hotspots",
            json={"height": 32, "width": 32, "top_k": 0},
        )
        self.assertEqual(response.status_code, 422, response.text)


if __name__ == "__main__":
    unittest.main()
