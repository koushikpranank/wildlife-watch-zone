"""Check that fence references wait past startup-black webcam frames."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.live_capture import VideoSource
from src.reference import reference_image


class FakeCapture:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


class ReferenceImageTests(unittest.TestCase):
    def test_skips_initial_black_frames_and_returns_a_later_camera_frame(self):
        black = np.zeros((40, 60, 3), dtype=np.uint8)
        clear = np.full((40, 60, 3), 100, dtype=np.uint8)
        capture = FakeCapture([black, black, clear, clear])

        with patch("src.reference.open_capture", return_value=capture):
            encoded = reference_image(VideoSource.webcam(0), timeout_ms=1000)

        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertGreater(float(decoded.mean()), 90)
        self.assertTrue(capture.released)

    def test_reports_a_clear_error_when_camera_returns_only_black_frames(self):
        black = np.zeros((40, 60, 3), dtype=np.uint8)
        capture = FakeCapture([black] * 24)

        with patch("src.reference.open_capture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "only blank frames"):
                reference_image(VideoSource.webcam(0), timeout_ms=300)

        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
