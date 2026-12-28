"""Synthetic ROS 1 coverage for raw offline RGB-D preparation."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from rgbd_reconstruction import ros1_bag


class RawImageTests(unittest.TestCase):
    def test_depth_byte_order_and_padded_rows(self):
        for flag, rows in (
            (0, (b"\x02\x01\x00\x80x", b"\x00\x00\xff\xffy")),
            (1, (b"\x01\x02\x80\x00x", b"\x00\x00\xff\xffy")),
        ):
            with self.subTest(big_endian=flag):
                msg = SimpleNamespace(encoding="16UC1", is_bigendian=flag, width=2,
                                      height=2, step=5, data=b"".join(rows))
                image = ros1_bag.decode_raw_image(msg, depth=True, dimensions=(2, 2))
                self.assertEqual(image.dtype, np.uint16)
                np.testing.assert_array_equal(image, [[258, 32768], [0, 65535]])

    def test_rgb_and_bgr_byte_order_and_padding(self):
        for encoding, data in (("rgb8", b"\x01\x02\x03x\x04\x05\x06y"),
                               ("bgr8", b"\x03\x02\x01x\x06\x05\x04y")):
            with self.subTest(encoding=encoding):
                msg = SimpleNamespace(encoding=encoding, is_bigendian=1, width=1,
                                      height=2, step=4, data=data)
                image = ros1_bag.decode_raw_image(msg, depth=False, dimensions=(1, 2))
                self.assertEqual(image.dtype, np.uint8)
                np.testing.assert_array_equal(image, [[[3, 2, 1]], [[6, 5, 4]]])

    def test_invalid_metadata(self):
        metadata = {"encoding": "16UC1", "is_bigendian": 0, "width": 2,
                    "height": 2, "step": 4, "data": bytes(8)}
        for bad, reason in (({"step": 3}, "step"), ({"data": bytes(7)}, "byte buffer"),
                            ({"data": bytes(9)}, "byte buffer"), ({"is_bigendian": 2}, "is_bigendian")):
            with self.subTest(bad=bad):
                msg = SimpleNamespace(**(metadata | bad))
                with self.assertRaisesRegex(ValueError, reason):
                    ros1_bag.decode_raw_image(msg, depth=True, dimensions=(2, 2))


class Ros1BagTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bag_path = self.root / "recording.bag"
        self.calibration_path = self.root / "calibration.json"
        self.output = self.root / "prepared"
        self.typestore = get_typestore(Stores.ROS1_NOETIC)
        self.types = self.typestore.types
        camera = {
            "width": 32, "height": 24, "fx": 32., "fy": 24., "cx": 16., "cy": 12.,
            "coefficients": [0.] * 5, "distortion_model": "none",
        }
        self.calibration = {
            "source": "Synthetic optical profiles",
            "depth_scale_source": "Synthetic recorded raw depth units",
            "color": dict(camera, frame_id="color"),
            "depth": dict(camera, frame_id="depth"),
            "depth_to_color": {"rotation": np.eye(3).tolist(), "translation_m": [.5, 0., .25]},
            "depth_scale_m_per_unit": .002,
        }
        self._write_calibration()

    def _write_calibration(self):
        self.calibration_path.write_text(json.dumps(self.calibration), encoding="utf-8")

    def _header(self, ms, frame):
        return self.types["std_msgs/msg/Header"](
            0, self.types["builtin_interfaces/msg/Time"](1_770_000_000, ms * 1_000_000 + 17), frame
        )

    def _image(self, ms, role):
        if role == "color":
            encoding, big_endian = "rgb8", 0
            pixels = np.full((24, 32, 3), [200, 40, 10], dtype=np.uint8)
        else:
            encoding, big_endian = "16UC1", 1
            pixels = np.zeros((24, 32), dtype=">u2")
            pixels[8, 8] = 1000
            pixels[10, 10] = 65535
        rows = np.full((24, pixels.strides[0] + 3), 255, dtype=np.uint8)
        rows[:, :-3] = pixels.view(np.uint8).reshape(24, -1)
        return self.types["sensor_msgs/msg/Image"](
            self._header(ms, role), 24, 32, encoding, big_endian, rows.strides[0], rows.ravel()
        )

    def _write_bag(self, *, encoding=None, duplicate=False, changed_frame=False,
                   truncated=False, camera_info=False):
        times = {"color": [100, 107, 150, 180, 220], "depth": [105, 159, 300]}
        topics = {"color": "/camera/color/image_raw", "depth": "/camera/depth/image_rect_raw"}
        with Writer(self.bag_path) as writer:
            connections = {
                role: writer.add_connection(topic, "sensor_msgs/msg/Image", typestore=self.typestore)
                for role, topic in topics.items()
            }
            events = sorted((ms, role) for role, stream_times in times.items() for ms in stream_times)
            for index, (ms, role) in enumerate(events):
                msg = self._image(ms, role)
                if ms == 107:
                    if encoding is not None:
                        msg.encoding = encoding
                    if duplicate:
                        msg.header = self._header(100, role)
                    if changed_frame:
                        msg.header.frame_id = "other"
                    if truncated:
                        msg.data = msg.data[:-1]
                connection = connections[role]
                writer.write(connection, 100_000_000_000 + index * 1000,
                             self.typestore.serialize_ros1(msg, connection.msgtype))
            if camera_info:
                info = writer.add_connection("/camera/color/camera_info", "sensor_msgs/msg/CameraInfo",
                                             typestore=self.typestore)
                msg = self.types[info.msgtype](
                    self._header(100, "color"), 24, 32, "none", np.zeros(5),
                    np.eye(3).ravel(), np.eye(3).ravel(), np.zeros(12), 0, 0,
                    self.types["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False),
                )
                writer.write(info, 100_000_000_000 + len(events) * 1000,
                             self.typestore.serialize_ros1(msg, info.msgtype))

    def _prepare(self, *, allow_missing_camera_info=True, **kwargs):
        return ros1_bag.prepare_ros1_bag(
            self.bag_path, self.output, calibration_path=self.calibration_path, pixels=500,
            allow_missing_camera_info=allow_missing_camera_info, **kwargs,
        )

    def test_prepare_ros1_with_external_calibration(self):
        self._write_bag()
        with patch.object(ros1_bag, "decode_raw_image", wraps=ros1_bag.decode_raw_image) as decode:
            manifest = self._prepare()
        self.assertEqual(decode.call_count, 5)
        self.assertEqual(json.loads((self.output / "manifest.json").read_text()), manifest)
        self.assertEqual(manifest["image_size"], [16, 24])
        np.testing.assert_allclose(manifest["intrinsics"], [25., 19., 12.5, 9.5])
        self.assertEqual(manifest["source"]["storage"], "rosbag1")
        self.assertEqual(manifest["source"]["bag_fingerprint"],
                         {"size_bytes": self.bag_path.stat().st_size, "mtime_ns": self.bag_path.stat().st_mtime_ns})
        self.assertTrue(manifest["source"]["missing_camera_info_ack"])
        self.assertTrue(manifest["calibration_snapshot"]["missing_camera_info_ack"])
        self.assertEqual(manifest["calibration_snapshot"]["source"], self.calibration["source"])
        self.assertEqual(manifest["stats"]["rgb_camera_info"], 0)
        self.assertEqual(manifest["stats"]["depth_selected"], 2)
        self.assertEqual(manifest["stats"]["rgb_selected_unmatched"], 1)
        entries = manifest["images"]
        self.assertEqual([row["index"] for row in entries], [0, 1, 2])
        self.assertEqual([row["source_index"] for row in entries], [0, 2, 4])
        base = 1_770_000_000_000_000_000 + 17
        self.assertEqual([row["timestamp_ns"] for row in entries],
                         [base + ms * 1_000_000 for ms in (100, 150, 220)])
        self.assertEqual([row["depth_timestamp_ns"] for row in entries[:2]],
                         [base + ms * 1_000_000 for ms in (105, 159)])
        self.assertEqual([row["rgb_minus_depth_ms"] for row in entries[:2]], [-5., -9.])
        self.assertNotIn("depth", entries[2])
        color = cv2.imread(str(self.output / entries[0]["rgb"]))
        self.assertEqual(color.shape, (16, 24, 3))
        np.testing.assert_array_equal(color[5, 5], [10, 40, 200])
        for row in entries[:2]:
            depth = np.load(self.output / row["depth"], allow_pickle=False)
            self.assertEqual(depth.dtype, np.float32)
            self.assertEqual(depth.shape, (16, 24))
            self.assertEqual(np.count_nonzero(depth), 1)
            self.assertAlmostEqual(depth[7, 13], 2.25)
        with self.assertRaises(FileExistsError):
            self._prepare()

    def test_requires_acknowledgment_and_calibration_provenance(self):
        self._write_bag()
        with self.assertRaisesRegex(ValueError, "allow_missing_camera_info=True"):
            self._prepare(allow_missing_camera_info=False)
        del self.calibration["depth_scale_source"]
        self._write_calibration()
        with self.assertRaisesRegex(ValueError, "depth_scale_source"):
            self._prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_mismatched_calibration_dimensions(self):
        self._write_bag()
        self.calibration["color"]["width"] = 31
        self._write_calibration()
        with self.assertRaisesRegex(ValueError, "size .* does not match supplied calibration"):
            self._prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_camera_info_connections(self):
        self._write_bag(camera_info=True)
        with self.assertRaisesRegex(ValueError, "without CameraInfo connections"):
            self._prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_invalid_unselected_image_metadata_and_timestamps(self):
        self.calibration["color"]["frame_id"] = ""
        self._write_calibration()
        for options, reason in (({"encoding": "mono8"}, "Unsupported raw Image encoding"),
                                ({"duplicate": True}, "duplicate header timestamp"),
                                ({"changed_frame": True}, "frame_id changed"),
                                ({"truncated": True}, "byte buffer")):
            with self.subTest(options=options):
                self._write_bag(**options)
                with self.assertRaisesRegex(ValueError, reason):
                    self._prepare(max_frames=1)
                self.assertFalse(self.output.exists())
                self.bag_path.unlink()

    def test_partial_output_is_not_published_or_reused(self):
        self._write_bag()
        with patch.object(ros1_bag, "register_depth", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                self._prepare()
        self.assertTrue(self.output.is_dir())
        self.assertFalse((self.output / "manifest.json").exists())
        with self.assertRaises(FileExistsError):
            self._prepare()


if __name__ == "__main__":
    unittest.main()
