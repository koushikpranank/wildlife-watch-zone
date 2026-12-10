import tempfile
import unittest
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from src.config import load_config


@unittest.skipIf(TestClient is None, "Install the optional dashboard and HTTP test dependencies.")
class DashboardTests(unittest.TestCase):
    def setUp(self):
        from app.dashboard_api import create_app

        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.cfg = load_config()
        self.cfg["logging"]["out_dir"] = folder
        self.enterContext(patch("app.dashboard_api.load_config", return_value=self.cfg))
        self.client = self.enterContext(TestClient(create_app(), base_url="http://127.0.0.1"))
        self.headers = {"X-Watch-Zone-Request": "1"}

    def test_multipart_validation_and_local_request_header(self):
        self.assertEqual(self.client.post("/api/live/stop").status_code, 403)
        self.assertEqual(self.client.post("/api/live/stop", headers=self.headers).status_code, 200)
        response = self.client.post("/api/jobs/photo", files={"media": ("bad.txt", b"test")},
                                    headers=self.headers)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "Choose a supported media file.")

    def test_complete_photo_job_serves_only_known_artifacts(self):
        import cv2
        import numpy as np

        class EmptyDetector:
            def detect(self, frame, *, image_size=None):
                return []

        _, photo = cv2.imencode(".png", np.full((150, 200, 3), 90, dtype=np.uint8))
        with patch("src.pipeline.build_detector", return_value=EmptyDetector()):
            response = self.client.post("/api/jobs/photo", files={"media": ("test.png", photo.tobytes())},
                                        headers=self.headers)
            self.assertEqual(response.status_code, 202, response.text)
            job_id = response.json()["id"]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                job = self.client.get("/api/jobs/" + job_id).json()
                if job["state"] != "analyzing":
                    break
                sleep(0.025)
        self.assertEqual(job["state"], "complete", job)
        self.assertEqual(self.client.get(job["result"]["explanation_url"]).json()["status"], "CLEAR")
        self.assertTrue(self.client.get(job["result"]["media_url"]).content.startswith(b"\xff\xd8"))
        self.assertEqual(self.client.get("/api/jobs/" + job_id + "/files/input.png").status_code, 404)
        self.assertFalse((Path(self.cfg["logging"]["out_dir"]) / "dashboard" / job_id / "input.png").exists())
