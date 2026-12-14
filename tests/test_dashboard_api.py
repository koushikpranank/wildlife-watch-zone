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

    def test_recording_decision_image_uses_the_matching_sample(self):
        import cv2
        import numpy as np

        class EmptyDetector:
            def detect(self, frame, *, image_size=None):
                return []

        source = Path(self.cfg["logging"]["out_dir"]) / "input.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5, (200, 150))
        self.assertTrue(writer.isOpened())
        for brightness in (35, 100, 175):
            writer.write(np.full((150, 200, 3), brightness, dtype=np.uint8))
        writer.release()
        with patch("src.pipeline.build_detector", return_value=EmptyDetector()):
            response = self.client.post("/api/jobs/video", files={"media": (source.name, source.read_bytes())},
                                        headers=self.headers)
            self.assertEqual(response.status_code, 202, response.text)
            path = "/api/jobs/" + response.json()["id"]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                job = self.client.get(path).json()
                if job["state"] != "analyzing":
                    break
                sleep(0.025)
        self.assertEqual(job["state"], "complete", job)
        trace = self.client.get(path + "/sample", params={"at": 0.4}).json()
        response = self.client.get(path + "/sample-image", params={"at": trace["source_seconds"]})
        self.assertEqual(response.status_code, 200, response.text if not response.is_success else "")
        image = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertGreater(image[80, 100].mean(), 150)
        self.assertEqual(self.client.get(path + "/sample-image", params={"at": 1}).status_code, 404)

    def test_camera_profiles_persist_without_rtsp_secrets(self):
        from app.dashboard_api import create_app

        self.cfg["camera_profiles"] = {"rtsp_sources": {"Barn": "WATCH_ZONE_TEST_BARN"}}
        with patch.dict("os.environ", {"WATCH_ZONE_TEST_BARN": "rtsp://keeper:private-password@barn.local/cam"}):
            r = self.client.post("/api/camera-profiles", headers=self.headers, json={
                "name": "North fence", "options": {"source": "rtsp", "rtsp_source": "Barn",
                                                    "rtsp": "rtsp://keeper:private-password@barn.local/cam"},
            })
            self.assertEqual(r.status_code, 200, r.text)
            self.assertNotIn("private-password", r.text)
            with TestClient(create_app(), base_url="http://127.0.0.1") as replacement:
                listing = replacement.get("/api/camera-profiles")
            self.assertEqual(listing.json()["profiles"]["North fence"]["rtsp_source"], "Barn")
            self.assertNotIn("private-password", listing.text)
            saved = Path(self.cfg["logging"]["out_dir"]) / "camera-profiles.json"
            self.assertNotIn("private-password", saved.read_text())
        r = self.client.post("/api/camera-profiles", headers=self.headers, json={
            "name": "Invalid", "options": {"source": "rtsp", "rtsp_source": "PATH"},
        })
        self.assertEqual(r.status_code, 422)
