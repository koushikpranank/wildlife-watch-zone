"""Exercise the dataset preflight with temporary manifests and clip files."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.validate_dataset_split import main


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_dataset_split.py"


class ValidateDatasetSplitTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "manifests").mkdir()

    def write_json(self, path, data):
        full_path = self.root / path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(json.dumps(data), encoding="utf-8")

    def clip(self, clip_id, site, **overrides):
        clip = {
            "id": clip_id,
            "file": f"clips/{clip_id}.mp4",
            "camera_site_id": site,
            "source_clip_id": None,
            "events": [{
                "track_id": "deer-01",
                "lighting_mode": "day",
                "is_negative_only": False,
                "crossing_frame": 25,
                "crossing_timestamp": 1.0,
            }],
        }
        clip.update(overrides)
        media = self.root / "clips" / f"{clip_id}.mp4"
        media.parent.mkdir(exist_ok=True)
        media.touch()
        return clip

    def manifests(self, tuning, holdout):
        self.write_json("manifests/tuning.json", {"sessions": tuning})
        self.write_json("manifests/holdout.json", {"sessions": holdout})

    def invoke(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main([str(self.root)])
        return status, stdout.getvalue(), stderr.getvalue()

    def assert_invalid(self, *details):
        status, stdout, stderr = self.invoke()
        self.assertNotEqual(status, 0)
        self.assertEqual(stdout, "")
        for detail in details:
            self.assertIn(detail, stderr)
        self.assertNotIn("Traceback", stderr)

    def test_separate_sites_with_variants_and_a_negative_annotation_pass(self):
        original = self.clip("zebras", "savanna")
        compressed = self.clip("zebras-small", "savanna", source_clip_id="zebras")
        night = self.clip("night", "forest", annotation="annotations/night.json")
        del night["events"]
        self.write_json("annotations/night.json", {
            "camera_site_id": "forest",
            "events": [{
                "track_id": None, "lighting_mode": "ir", "is_negative_only": True,
                "crossing_frame": None, "crossing_timestamp": None,
            }],
        })
        self.manifests([original, compressed], [night])
        status, stdout, stderr = self.invoke()
        self.assertEqual(status, 0, stderr)
        self.assertIn("tuning: 2 clips, 1 site", stdout)
        self.assertIn("holdout: 1 clip, 1 site", stdout)
        self.assertEqual(stderr, "")

    def test_site_leakage_reports_both_manifests_and_clips(self):
        self.manifests([self.clip("north", "farm-17")], [self.clip("south", "FARM-17")])
        self.assert_invalid("camera_site_id", "farm-17", "FARM-17", "tuning.json",
                            "holdout.json", "north.mp4", "south.mp4")

    def test_compressed_original_cannot_cross_split_with_a_changed_site(self):
        original = self.clip("bear", "forest")
        compressed = self.clip("bear-compressed", "meadow", source_clip_id="bear")
        self.manifests([original], [compressed])
        self.assert_invalid("source_clip_id", "bear.mp4", "bear-compressed.mp4",
                            "forest", "meadow", "tuning.json", "holdout.json")

    def test_variant_cannot_change_the_site_within_one_split(self):
        original = self.clip("bear", "forest")
        compressed = self.clip("bear-compressed", "meadow", source_clip_id="bear")
        self.manifests([original, compressed], [self.clip("deer", "hill")])
        self.assert_invalid("source_clip_id", "camera_site_id", "forest", "meadow",
                            "bear.mp4", "bear-compressed.mp4")

    def test_variant_source_must_name_an_original_in_the_manifests(self):
        variant = self.clip("first-encoding", "forest", source_clip_id="missing-original")
        self.manifests([variant], [self.clip("deer", "hill")])
        self.assert_invalid("source_clip_id", "missing-original", "first-encoding.mp4", "forest")
        original = self.clip("original", "forest")
        variant["source_clip_id"] = "original"
        second = self.clip("second-encoding", "forest", source_clip_id="first-encoding")
        self.manifests([original, variant, second], [self.clip("deer", "hill")])
        self.assert_invalid("source_clip_id", "first-encoding.mp4", "second-encoding.mp4", "original")

    def test_clip_needs_explicit_site_and_provenance(self):
        for field in ("camera_site_id", "source_clip_id"):
            with self.subTest(field=field):
                clip = self.clip("bear", "forest")
                del clip[field]
                self.manifests([clip], [self.clip("deer", "hill")])
                self.assert_invalid("tuning.json", "bear.mp4", field)

    def test_each_required_event_field_is_checked(self):
        for field in ("track_id", "lighting_mode", "is_negative_only",
                      "crossing_frame", "crossing_timestamp"):
            with self.subTest(field=field):
                clip = self.clip("bear", "forest")
                del clip["events"][0][field]
                self.manifests([clip], [self.clip("deer", "hill")])
                self.assert_invalid("tuning.json", "bear.mp4", "forest", "events[0]", field)

    def test_bad_event_values_include_the_event_and_site(self):
        cases = (
            ("track_id", ""), ("track_id", True), ("lighting_mode", "night"),
            ("lighting_mode", []), ("is_negative_only", 0), ("crossing_frame", -1),
            ("crossing_frame", True), ("crossing_frame", 25.0), ("crossing_timestamp", "1.0"),
            ("crossing_timestamp", -0.1), ("crossing_timestamp", float("inf")),
            ("crossing_timestamp", None),
        )
        for field, value in cases:
            with self.subTest(field=field, value=value):
                clip = self.clip("bear", "forest")
                clip["events"][0][field] = value
                self.manifests([clip], [self.clip("deer", "hill")])
                self.assert_invalid("bear.mp4", "forest", "events[0]", field)

    def test_negative_record_must_not_claim_crossing_coordinates(self):
        clip = self.clip("empty", "forest")
        clip["events"][0]["is_negative_only"] = True
        self.manifests([clip], [self.clip("deer", "hill")])
        self.assert_invalid("empty.mp4", "forest", "events[0]", "crossing_frame", "null")

    def test_annotation_errors_include_the_sidecar_and_video_paths(self):
        clip = self.clip("bear", "forest", annotation="annotations/bear.json")
        events = clip.pop("events")
        del events[0]["lighting_mode"]
        self.write_json(clip["annotation"], {"events": events})
        self.manifests([clip], [self.clip("deer", "hill")])
        self.assert_invalid("annotations/bear.json", "bear.mp4", "forest", "lighting_mode")
        self.write_json(clip["annotation"], {"camera_site_id": "swamp", "events": events})
        self.assert_invalid("annotations/bear.json", "bear.mp4", "forest", "swamp", "camera_site_id")

    def test_missing_and_out_of_dataset_clip_paths(self):
        clip = self.clip("bear", "forest")
        self.manifests([clip], [self.clip("deer", "hill")])
        (self.root / clip["file"]).unlink()
        self.assert_invalid("bear.mp4", "forest", "tuning.json")
        clip["file"] = "../outside.mp4"
        self.manifests([clip], [self.clip("deer", "hill")])
        self.assert_invalid("../outside.mp4", "forest", "dataset directory")

    def test_same_video_cannot_be_declared_twice_with_different_ids_and_sites(self):
        clip = self.clip("bear", "forest")
        duplicate = self.clip("copy", "hill", file=clip["file"])
        self.manifests([clip], [duplicate])
        self.assert_invalid("bear.mp4", "forest", "hill", "tuning.json", "holdout.json")

    def test_missing_or_invalid_manifest_reports_its_path(self):
        self.write_json("manifests/tuning.json", {"sessions": []})
        self.assert_invalid("holdout.json")
        (self.root / "manifests/holdout.json").write_text("{", encoding="utf-8")
        self.assert_invalid("holdout.json", "line 1")
        self.write_json("manifests/holdout.json", {"sessions": "invalid"})
        self.assert_invalid("holdout.json", "sessions", "array")

    def test_cli_reports_nonzero_exit_for_invalid_dataset(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.root)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("manifests/tuning.json", result.stderr.replace("\\", "/"))


if __name__ == "__main__":
    unittest.main()
