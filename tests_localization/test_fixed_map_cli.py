"""Fixed-map CLI CPU tests using real writers, preprocessing and video PTS."""

import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

import localize_fixed_map
from test_fixed_map_tracker import Solver, candidate, reject, seed
from view_localization import trajectory_segments


class FixedMapCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.map_path = self.root / "map.pth"
        torch.save({"images": torch.zeros((2, 3, 64, 80), dtype=torch.uint8),
                    "disps": torch.full((2, 64, 80), .25),
                    "poses": torch.tensor([[0., 0., 0., 0., 0., 0., 1.], [1., 0., 0., 0., 0., 0., 1.]]),
                    "intrinsics": torch.tensor([[40., 42., 5., 4.], [40., 42., 5., 4.]]),
                    "tstamps": torch.tensor([0., 1.])}, self.map_path)
        self.calib = self.root / "calib.txt"
        self.calib.write_text("60 62 40 32\n")
        self.weights = self.root / "weights.pth"
        self.weights.write_bytes(b"mock weights for hash provenance")
        self.output = self.root / "result"
        self.database = Mock()
        self.database.localize.side_effect = [(seed(), "ok")]

    def args(self, source_kind, path, *extra):
        return localize_fixed_map.parse_args(["--map", str(self.map_path), "--" + source_kind, str(path),
                                             "--calib", str(self.calib), "--calib-size", "80", "64",
                                             "--weights", str(self.weights), "--output", str(self.output), *extra])

    def run_mock(self, args, solver):
        with patch.object(localize_fixed_map, "create_solver", return_value=solver) as create_solver, \
                patch.object(localize_fixed_map.FeatureDatabase, "build", return_value=self.database):
            report = localize_fixed_map.run(args)
        self.assertEqual(create_solver.call_args.args[1], self.weights)
        self.assertTrue(report["completed"])
        return report

    def read_rows(self):
        with (self.output / "trajectory.csv").open() as stream:
            return list(csv.DictReader(stream))

    def read_diagnostics(self):
        return [json.loads(line) for line in (self.output / "diagnostics.jsonl").read_text().splitlines()]

    def make_video(self):
        import av
        path = self.root / "variable_rate.mkv"
        with av.open(str(path), "w") as output:
            stream = output.add_stream("ffv1", rate=30)
            stream.width, stream.height = 80, 64
            stream.pix_fmt = "bgr0"
            stream.time_base = Fraction(1, 1000)
            stream.codec_context.time_base = Fraction(1, 1000)
            for i, pts in enumerate([100, 133, 200, 267, 300]):
                frame = av.VideoFrame.from_ndarray(np.full((64, 80, 3), i * 40, np.uint8), format="bgr24")
                frame.pts = pts
                frame.time_base = Fraction(1, 1000)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        return path

    def test_image_metadata_and_writer_conventions_and_output_protection(self):
        image = self.root / "image.png"
        self.assertTrue(cv2.imwrite(str(image), np.zeros((64, 80, 3), np.uint8)))
        source_files = [self.map_path, image, self.calib, self.weights]
        hashes = [sha256(path.read_bytes()).hexdigest() for path in source_files]
        solver = Solver([[candidate(2., degrees=90)]])
        args = self.args("image", image, "--window-size", "2")
        report = self.run_mock(args, solver)
        rows = self.read_rows()
        self.assertEqual(len(rows), 1)  # EOF flush even with an unpaired query.
        row = rows[0]
        self.assertEqual(row["timestamp_source"], "still_image")
        self.assertEqual(row["status"], "localized")
        self.assertEqual(row["method"], "droid_fixed_map")
        self.assertEqual(row["frame_index"], "0")
        np.testing.assert_allclose([float(row[k]) for k in ("x", "y", "z")], [2, 0, 0], atol=1e-10)
        orientation = Rotation.from_quat([float(row[k]) for k in ("qx", "qy", "qz", "qw")])
        np.testing.assert_allclose(orientation.apply([1., 0., 0.]), [0., 1., 0.], atol=1e-9)
        self.assertEqual(row["matches"], "0")
        self.assertEqual(row["inliers"], "0")
        self.assertEqual(row["reprojection_error_px"], "")
        self.assertIsNone(report["median_reprojection_error_px"])
        diagnostics = self.read_diagnostics()[0]
        self.assertEqual(diagnostics["dense"]["dense_observations"], 250)
        self.assertEqual(diagnostics["reference_ids"], [1, 2])
        self.assertEqual(diagnostics["bootstrap_pnp_calls"], 1)
        metadata = json.loads((self.output / "metadata.json").read_text())
        self.assertEqual(metadata["mode"], "droid_fixed_map")
        self.assertEqual([metadata[key] for key in ("map_sha256", "input_sha256", "calib_sha256", "weights_sha256")], hashes)
        self.assertEqual([metadata[key] for key in ("map", "input", "calib", "weights")],
                         [str(path.resolve()) for path in source_files])
        self.assertEqual(metadata["window_size"], 2)
        self.assertEqual(metadata["orientation"], "camera_to_world")
        self.assertEqual(metadata["tracker_stats"]["bootstrap_pnp_calls"], 1)
        self.assertEqual(metadata["solver"], solver.parameters)
        self.assertEqual([sha256(path.read_bytes()).hexdigest() for path in source_files], hashes)
        # A second invocation must preserve every artifact byte for byte.
        saved = {file.name: file.read_bytes() for file in self.output.iterdir()}
        with patch.object(localize_fixed_map, "create_solver", side_effect=AssertionError("initialized despite protected output")):
            with self.assertRaisesRegex(ValueError, "existing results are protected"):
                localize_fixed_map.run(args)
        self.assertEqual({file.name: file.read_bytes() for file in self.output.iterdir()}, saved)

    def test_video_pts_window_count_lost_recovery_and_viewer_compatibility(self):
        video = self.make_video()
        solver = Solver([[candidate(0)], [candidate(1)], [reject()], [reject()], [candidate(3)]])
        report = self.run_mock(self.args("video", video, "--max-frames", "4", "--window-size", "2"), solver)
        self.assertEqual(report["processed_frames"], 4)
        self.assertEqual(report["status_counts"], {"localized": 2, "relocalized": 1, "lost": 1})
        self.assertEqual(report["tracker_stats"]["temporal_edges"], 1)
        rows = self.read_rows()
        self.assertEqual([int(row["frame_index"]) for row in rows], [0, 1, 2, 3])
        self.assertEqual([int(row["pts"]) for row in rows], [100, 133, 200, 267])
        np.testing.assert_allclose([float(row["timestamp_sec"]) for row in rows], [0., .033, .1, .167], atol=1e-6)
        for key in ("x", "y", "z", "qx", "qy", "qz", "qw"):
            self.assertTrue(np.isnan(float(rows[2][key])))
        self.assertEqual(rows[3]["method"], "droid_fixed_map")
        diagnostics = self.read_diagnostics()
        self.assertEqual([row["frame_index"] for row in diagnostics], [0, 1, 2, 3])
        self.assertEqual([row["bootstrap_pnp_calls"] for row in diagnostics], [1, 1, 1, 1])
        self.assertEqual(self.database.localize.call_count, 1)
        self.assertEqual(diagnostics[3]["initialization"], "global_recovery")
        self.assertEqual(diagnostics[2]["reason"], "insufficient_dense_support")
        self.assertTrue(diagnostics[0]["windows"][0]["accepted"])
        metadata = json.loads((self.output / "metadata.json").read_text())
        self.assertEqual(metadata["video"]["decoded_frames"], 4)
        self.assertEqual(metadata["input"], str(video.resolve()))
        self.assertEqual(metadata["video"]["first_pts_seconds"], .1)
        points, segments = trajectory_segments(rows)
        self.assertEqual(len(points), 3)
        self.assertEqual(segments.tolist(), [[0, 1]])

    def test_empty_output_allowed_and_existing_unrelated_contents_protected(self):
        image = self.root / "image.png"
        self.assertTrue(cv2.imwrite(str(image), np.zeros((64, 80, 3), np.uint8)))
        self.output.mkdir()
        existing = self.output / "previous-data"
        existing.write_bytes(b"preserve")
        args = self.args("image", image)
        with self.assertRaisesRegex(ValueError, "existing results are protected"):
            localize_fixed_map.run(args)
        self.assertEqual(existing.read_bytes(), b"preserve")
        existing.unlink()
        report = self.run_mock(args, Solver([[candidate(0.)]]))
        self.assertEqual(report["processed_frames"], 1)


if __name__ == "__main__":
    unittest.main()
