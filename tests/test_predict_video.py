"""Check release input ordering and branch routing without downloading model weights."""

import csv
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from predict_video import assemble_predictions, read_frames, t0_position, write_csv


class ReleasePredictionTests(unittest.TestCase):
    def test_folder_and_zip_use_the_same_numbered_rgb_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "frames"
            folder.mkdir()
            archive = Path(tmp) / "recording.zip"
            with zipfile.ZipFile(archive, "w") as output:
                for number in (3, 1, 2):
                    frame = folder / f"frame_{number:03d}.png"
                    Image.new("L", (4, 5), color=number).save(frame)
                    output.write(frame, f"nested/{frame.name}")
                output.write(frame, "preview.png")
                Image.new("L", (4, 5), color=0).save(folder / "preview.png")

            for path in (folder, archive):
                with self.subTest(path=path):
                    frames = read_frames(path, max_frames=2)
                    self.assertEqual(
                        [frame.getpixel((0, 0)) for frame in frames],
                        [(1, 1, 1), (2, 2, 2)],
                    )

    def test_csv_preserves_source_columns_threshold_ties_and_one_based_t0(self):
        settings = {
            "target_names": ["roi", "blood"],
            "label_sources": {"blood": "quality", "roi": "roi_branch"},
            "sources": {
                "roi_branch": {"target_names": ["roi"], "thresholds": [0.75]},
                "quality": {
                    "target_names": ["blood", "roi"],
                    "thresholds": [0.25, 0.1],
                },
                "location": {"t0_prediction": "argmax"},
            },
            "t0_source": "location",
            "t0_presence_source": "event",
            "t0_presence_threshold": 0.5,
        }
        outputs = {
            "quality": {"label_scores": np.array([[0.25, 1], [0, 0]])},
            "location": {"t0_scores": np.array([[0.2, 0.8]])},
            "event": {"t0_present": np.array([0.5])},
        }
        result = assemble_predictions(settings, outputs, np.array([[0.5], [0.75]]), 2)
        np.testing.assert_array_equal(result["flags"], [[False, True], [True, False]])
        self.assertEqual(result["t0_frame"], 2)
        self.assertTrue(result["t0_present"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            write_csv(path, result)
            with path.open(newline="") as source:
                first, second = csv.DictReader(source)
        self.assertEqual(first["blood_score"], "0.250000")
        self.assertEqual(second["roi_score"], "0.750000")
        self.assertEqual((first["t0"], second["t0"]), ("0", "1"))
        self.assertEqual(second["t0_recorded"], "1")

    def test_expected_position_can_differ_from_the_peak(self):
        probabilities = np.array([0.5, 0.1, 0.4])
        self.assertEqual(t0_position(probabilities, "argmax"), 0)
        self.assertEqual(t0_position(probabilities, "expected"), 1)
