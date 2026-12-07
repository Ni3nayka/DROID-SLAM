"""Synthetic MCAP coverage for offline RGB-D preparation."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from rgbd_reconstruction import bag


class MatchTests(unittest.TestCase):
    def test_unique_nearest_and_tolerance(self):
        def frames(times):
            return [bag._Frame(i, t, "") for i, t in enumerate(times)]

        rgb = frames([100, 107, 150, 200])
        depth = frames([105, 160, 211])
        matched = bag._match_unique(rgb, depth, 10)
        self.assertEqual({i: d.timestamp_ns for i, d in matched.items()}, {1: 105, 2: 160})
        selected_match = bag._match_unique(rgb[::2], depth, 10)
        self.assertEqual({i: d.timestamp_ns for i, d in selected_match.items()}, {0: 105, 1: 160})

    def test_default_geometry_and_precrop_intrinsics(self):
        cam = {"width": 1920, "height": 1080, "fx": 1200., "fy": 1300.,
               "cx": 960., "cy": 540.}
        pre, out, k = bag._resize_geometry(cam, 196608)
        self.assertEqual(pre, (591, 332))
        self.assertEqual(out, (584, 328))
        np.testing.assert_allclose(k, [1200 * 591 / 1920, 1300 * 332 / 1080,
                                      960 * 591 / 1920, 540 * 332 / 1080])

    def test_compressed_depth_transport_rejected(self):
        msg = SimpleNamespace(format="16UC1; compressedDepth png", data=np.zeros(33, np.uint8))
        with self.assertRaisesRegex(ValueError, "compressedDepth"):
            bag._decode_png(msg, depth=True, dimensions=(32, 24))


class McapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bag_path = self.root / "recording"
        self.cal_path = self.root / "calibration.json"
        self.out = self.root / "prepared"
        self.typestore = get_typestore(Stores.ROS2_JAZZY)
        self.types = self.typestore.types
        self.cam = {"width": 32, "height": 24, "fx": 30., "fy": 29.,
                    "cx": 15.5, "cy": 11.5, "coefficients": [0.] * 5,
                    "distortion_model": "plumb_bob"}
        calibration = {
            "color": dict(self.cam, frame_id="color"),
            "depth": dict(self.cam, frame_id="depth"),
            "depth_to_color": {"rotation": np.eye(3).tolist(),
                               "translation_m": [0., 0., 0.]},
            "depth_scale_m_per_unit": .001,
        }
        self.cal_path.write_text(json.dumps(calibration))

    def _header(self, ms, frame):
        return self.types["std_msgs/msg/Header"](
            self.types["builtin_interfaces/msg/Time"](1, ms * 1_000_000), frame
        )

    def _info(self, ms, frame, *, delta=0.):
        fx, fy, cx, cy = self.cam["fx"] + delta, self.cam["fy"], self.cam["cx"], self.cam["cy"]
        return self.types["sensor_msgs/msg/CameraInfo"](
            self._header(ms, frame), 24, 32, "plumb_bob",
            np.zeros(5, dtype=np.float64),
            np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.array([fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0], dtype=np.float64),
            0, 0, self.types["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False),
        )

    def _image(self, ms, frame, *, fmt=None, bad_dimensions=False):
        width = 31 if bad_dimensions else 32
        if frame == "color":
            # Strong different channel values verify that BGR is preserved.
            image = np.full((24, width, 3), [10, 40, 200], dtype=np.uint8)
            fmt = fmt or "bgr8; png compressed bgr8"
        else:
            image = np.full((24, width), 2000, dtype=np.uint16)
            fmt = fmt or "16UC1; png compressed"
        success, png = cv2.imencode(".png", image)
        assert success
        return self.types["sensor_msgs/msg/CompressedImage"](
            self._header(ms, frame), fmt, png.ravel()
        )

    def _write_bag(self, *, bad_dimensions=False, duplicate=False, changed_info=False,
                   bad_encoding=False):
        # Cached images at 1 ms have no matching CameraInfo. The RGB at
        # 107 ms is closer to the depth at 105 ms than the selected RGB
        # at 100 ms, but stride=2 drops the 107ms RGB before matching.
        images = {"color": [1, 100, 107, 150, 180, 220],
                  "depth": [1, 105, 159, 300]}
        with Writer(self.bag_path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
            connections = {}
            for role in ("color", "depth"):
                topic = {
                    "color": "/camera/color/image_raw/png",
                    "depth": "/camera/depth/image_rect_raw/png",
                }[role]
                connections[role, "img"] = writer.add_connection(
                    topic, "sensor_msgs/msg/CompressedImage", typestore=self.typestore
                )
                connections[role, "info"] = writer.add_connection(
                    f"/camera/{role}/camera_info", "sensor_msgs/msg/CameraInfo",
                    typestore=self.typestore
                )
            events = []
            for role, times in images.items():
                for ms in times:
                    bad = role == "color" and ms == 107
                    events.append((ms, role, "img", self._image(
                        ms, role, bad_dimensions=bad and bad_dimensions,
                        fmt="mono8; png compressed" if bad and bad_encoding else None,
                    )))
                    if ms != 1:
                        delta = 1. if changed_info and bad else 0.
                        events.append((ms, role, "info", self._info(ms, role, delta=delta)))
                    if bad and duplicate:
                        events.append((ms, role, "img", self._image(ms, role)))
            # Record timestamp intentionally offset and different from header.
            for i, (_, role, kind, msg) in enumerate(sorted(events, key=lambda x: x[0])):
                connection = connections[role, kind]
                writer.write(connection, 1_000_000_000_000 + i * 1000,
                             self.typestore.serialize_cdr(msg, connection.msgtype))

    def _prepare(self, **kwargs):
        return bag.prepare_bag(self.bag_path, self.out, calibration_path=self.cal_path,
                               pixels=500, **kwargs)

    def test_prepare_synthetic_mcap(self):
        self._write_bag()
        with patch.object(bag, "_decode_png", wraps=bag._decode_png) as decoder:
            result = self._prepare(stride=2)
        self.assertEqual(decoder.call_count, 5)  # RGB 3 + selected depth 2, nothing else
        self.assertEqual(result, json.loads((self.out / "manifest.json").read_text()))
        self.assertEqual(result["image_size"], [16, 24])
        np.testing.assert_allclose(result["intrinsics"],
                                   [30 * 25 / 32, 29 * 19 / 24,
                                    15.5 * 25 / 32, 11.5 * 19 / 24])
        entries = result["images"]
        self.assertEqual([e["index"] for e in entries], [0, 1, 2])
        self.assertEqual([e["source_index"] for e in entries], [1, 3, 5])
        self.assertEqual([e["timestamp_ns"] for e in entries],
                         [1_100_000_000, 1_150_000_000, 1_220_000_000])
        self.assertEqual([e["depth_timestamp_ns"] for e in entries[:2]],
                         [1_105_000_000, 1_159_000_000])
        self.assertEqual([e["rgb_minus_depth_ms"] for e in entries[:2]], [-5., -9.])
        self.assertNotIn("depth", entries[2])
        self.assertEqual(result["stats"], {
            "rgb_input": 6, "depth_input": 4,
            "rgb_camera_info": 5, "depth_camera_info": 3,
            "rgb_excluded_no_camera_info": 1, "depth_excluded_no_camera_info": 1,
            "rgb_valid": 5, "depth_valid": 3,
            "rgb_sync_matched": 2, "rgb_sync_unmatched": 3,
            "rgb_selected": 3, "depth_selected": 2, "rgb_selected_unmatched": 1,
        })
        self.assertEqual(len(list((self.out / "rgb").glob("*.png"))), 3)
        self.assertEqual(len(list((self.out / "depth").glob("*.npy"))), 2)
        for entry in entries:
            image = cv2.imread(str(self.out / entry["rgb"]), cv2.IMREAD_UNCHANGED)
            self.assertEqual(image.shape, (16, 24, 3))
            np.testing.assert_array_equal(image[5, 5], [10, 40, 200])
            if "depth" in entry:
                depth = np.load(self.out / entry["depth"], allow_pickle=False)
                self.assertEqual(depth.shape, (16, 24))
                self.assertEqual(depth.dtype, np.float32)
                self.assertGreater(np.count_nonzero(depth), depth.size // 2)
                np.testing.assert_allclose(depth[depth > 0], 2.)
        with self.assertRaises(FileExistsError):
            self._prepare()

    def test_max_frames_applied_before_decode(self):
        self._write_bag()
        with patch.object(bag, "_decode_png", wraps=bag._decode_png) as decoder:
            result = self._prepare(stride=2, max_frames=1)
        self.assertEqual(decoder.call_count, 2)
        self.assertEqual(result["stats"]["rgb_selected"], 1)
        self.assertEqual(result["stats"]["depth_selected"], 1)

    def test_bad_dimensions_on_unselected_frame_rejected(self):
        self._write_bag(bad_dimensions=True)
        with self.assertRaisesRegex(ValueError, "PNG size"):
            self._prepare()
        self.assertFalse(self.out.exists())

    def test_bad_encoding_on_unselected_frame_rejected(self):
        self._write_bag(bad_encoding=True)
        with self.assertRaisesRegex(ValueError, "Unsupported CompressedImage"):
            self._prepare()

    def test_duplicate_header_timestamp_rejected(self):
        self._write_bag(duplicate=True)
        with self.assertRaisesRegex(ValueError, "duplicate header timestamp"):
            self._prepare()

    def test_calibration_change_rejected(self):
        self._write_bag(changed_info=True)
        with self.assertRaisesRegex(ValueError, "differs from supplied calibration"):
            self._prepare()

    def test_partial_output_refuses_reuse(self):
        self._write_bag()
        with patch.object(bag, "register_depth", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                self._prepare()
        self.assertTrue(self.out.exists())
        self.assertFalse((self.out / "manifest.json").exists())
        with self.assertRaises(FileExistsError):
            self._prepare()


if __name__ == "__main__":
    unittest.main()
