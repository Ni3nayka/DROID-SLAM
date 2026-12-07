import contextlib
import copy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rgbd_reconstruction.calibration import camera_from_info, register_depth, validate_calibration
from tools import export_rgbd_calibration as exporter


def camera(width=3, height=2, fx=1.0, fy=1.0, cx=0.0, cy=0.0):
    return dict(
        width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy,
        coefficients=[0.0] * 5, distortion_model="plumb_bob", frame_id="optical_frame",
    )


def calibration(depth=None, color=None, rotation=None, translation=(0, 0, 0)):
    return dict(
        color=camera() if color is None else color,
        depth=camera() if depth is None else depth,
        depth_to_color=dict(
            rotation=np.eye(3).tolist() if rotation is None else rotation,
            translation_m=list(translation),
        ),
        depth_scale_m_per_unit=0.001,
    )


def info():
    return SimpleNamespace(
        width=640, height=480, distortion_model="plumb_bob", d=np.zeros(5),
        k=np.array([500., 0, 320, 0, 501, 240, 0, 0, 1]),
        r=np.eye(3).ravel(),
        p=np.array([500., 0, 320, 0, 0, 501, 240, 0, 0, 0, 1, 0]),
        header=SimpleNamespace(frame_id="optical"),
    )


class CalibrationTests(unittest.TestCase):
    def test_camera_info_preserves_intrinsics(self):
        c = camera_from_info(info())
        self.assertEqual(c, camera(640, 480, 500., 501., 320., 240.) | {"frame_id": "optical"})

    def test_camera_info_rejects_unsupported_geometry(self):
        for field, index, value in (("d", 0, 0.1), ("p", 3, 0.1), ("r", 1, 0.1), ("k", 1, 0.1)):
            m = info()
            getattr(m, field)[index] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                camera_from_info(m)

    def test_calibration_rejects_invalid_transform_intrinsics_and_scale(self):
        valid = calibration()
        for key, value in (
            ("rotation", np.diag((-1., 1., 1.)).tolist()),
            ("rotation", np.zeros((3, 3)).tolist()),
            ("translation_m", [0, 0, float("nan")]),
        ):
            bad = copy.deepcopy(valid)
            bad["depth_to_color"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_calibration(bad)
        for key, value in (
            ("fx", 0.0), ("coefficients", [0.1, 0, 0, 0, 0]), ("distortion_model", "equidistant"),
            ("width", 3.5),
        ):
            bad = copy.deepcopy(valid)
            bad["depth"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_calibration(bad)
        for scale in (0.0, -1, float("inf"), float("nan")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                validate_calibration(valid | {"depth_scale_m_per_unit": scale})

    def test_identity_and_invalid_depth(self):
        raw = np.array([[0, 65535, 299], [300, 8000, 8001]], np.uint16)
        result = register_depth(raw, calibration())
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, [[0, 0, 0], [0.3, 8, 0]])

    def test_nondefault_scale(self):
        raw = np.array([[1, 2, 3], [4, 5, 6]], np.uint16)
        cal = calibration() | {"depth_scale_m_per_unit": 0.5}
        np.testing.assert_allclose(register_depth(raw, cal), raw * 0.5)

    def test_known_rotation_translation_and_color_z(self):
        # 90 degrees around optical Z takes depth X into Y. Translation then
        # changes the color-camera Z, and the projected position as well.
        raw = np.array([[0, 1000, 0], [0, 0, 0]], np.uint16)
        rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        cal = calibration(
            color=camera(width=4, height=4, fx=2., fy=2.),
            rotation=rotation, translation=(1., 0., 1.),
        )
        expected = np.zeros((4, 4), np.float32)
        expected[1, 1] = 2.
        np.testing.assert_allclose(register_depth(raw, cal), expected)

    def test_depth_zbuffer_uses_closest_surface_independent_of_input_order(self):
        cal = calibration(color=camera(width=1, height=1, fx=0.1, fy=0.1))
        for values in ([2000, 1000, 3000], [1000, 3000, 2000]):
            raw = np.array([values, [0, 0, 0]], np.uint16)
            np.testing.assert_allclose(register_depth(raw, cal), [[1.0]])

    def test_resize_scales_intrinsics_and_preserves_nearest_depth(self):
        raw = np.array([[0, 0, 0], [0, 1000, 0]], np.uint16)
        cal = calibration(depth=camera(cx=1, cy=1), color=camera(width=6, height=4, cx=2, cy=2))
        expected = np.zeros((2, 3), np.float32)
        expected[1, 1] = 1
        np.testing.assert_allclose(register_depth(raw, cal, target_size=(3, 2)), expected)

    def test_out_of_view_and_transformed_range_limit(self):
        raw = np.full((2, 3), 1000, np.uint16)
        for offset in ((10, 0, 0), (0, 0, -2), (0, 0, 8), (0, 0, -0.9)):
            self.assertFalse(register_depth(raw, calibration(translation=offset)).any())

    def test_reject_invalid_input_shape_dtype_and_limits(self):
        for raw in (np.ones((2, 3), np.float32), np.ones((3, 2), np.uint16)):
            with self.assertRaises(ValueError):
                register_depth(raw, calibration())
        with self.assertRaises(ValueError):
            register_depth(np.ones((2, 3), np.uint16), calibration(), min_depth=2, max_depth=1)


class ExportCalibrationTests(unittest.TestCase):
    def fake_sdk(self, *, duplicate_depth=False):
        rs = SimpleNamespace(
            stream=SimpleNamespace(color="color", depth="depth"),
            format=SimpleNamespace(rgb8="rgb8", z16="z16"),
            camera_info=SimpleNamespace(serial_number="serial", name="name", firmware_version="firmware"),
        )
        rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        ext = SimpleNamespace(
            rotation=np.array(rotation).ravel(order="F"), translation=[0.01, 0.02, 0.03]
        )

        def profile(stream, fmt, width, height, fps):
            p = SimpleNamespace(
                stream_type=lambda: stream, format=lambda: fmt, fps=lambda: fps,
                is_video_stream_profile=lambda: True,
                width=lambda: width, height=lambda: height,
                get_intrinsics=lambda: SimpleNamespace(
                    width=width, height=height, fx=500., fy=501., ppx=width / 2,
                    ppy=height / 2, coeffs=[0.] * 5, model="distortion.brown_conrady",
                ),
                get_extrinsics_to=lambda target: ext,
            )
            p.as_video_stream_profile = lambda: p
            return p

        color_profiles = [profile("color", "rgb8", 1920, 1080, 30),
                          profile("color", "rgb8", 1920, 1080, 15),
                          profile("color", "bgr8", 1920, 1080, 30)]
        depth_profiles = [profile("depth", "z16", 1280, 720, 30),
                          profile("depth", "z16", 640, 480, 30)]
        if duplicate_depth:
            depth_profiles.append(depth_profiles[0])
        depth_sensor = SimpleNamespace(
            get_stream_profiles=lambda: depth_profiles,
            as_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: .002),
        )
        color_sensor = SimpleNamespace(get_stream_profiles=lambda: color_profiles)
        device = SimpleNamespace(
            supports=lambda key: True,
            get_info=lambda key: {"serial": "test_serial", "name": "D435", "firmware": "test_fw"}[key],
            query_sensors=lambda: [color_sensor, depth_sensor],
        )
        rs.context = lambda: SimpleNamespace(query_devices=lambda: [device])
        return rs, rotation

    def test_export_uses_exact_profiles_and_column_major_sdk_rotation(self):
        rs, rotation = self.fake_sdk()
        cal = exporter.read_calibration(rs, "test_serial", (1920, 1080), (1280, 720), 30, .001)
        self.assertEqual(cal["serial"], "test_serial")
        self.assertEqual((cal["color"]["width"], cal["color"]["height"]), (1920, 1080))
        self.assertEqual((cal["depth"]["width"], cal["depth"]["height"]), (1280, 720))
        self.assertEqual(cal["depth_to_color"]["rotation"], rotation)
        self.assertEqual(cal["depth_to_color"]["translation_m"], [.01, .02, .03])
        self.assertEqual(cal["depth_scale_m_per_unit"], .001)
        self.assertEqual(cal["native_depth_scale_m_per_unit"], .002)

    def test_export_rejects_unknown_serial_and_ambiguous_profile(self):
        rs, _ = self.fake_sdk(duplicate_depth=True)
        for serial in ("unknown", "test_serial"):
            with self.subTest(serial=serial), self.assertRaises(ValueError):
                exporter.read_calibration(rs, serial, (1920, 1080), (1280, 720), 30, .001)

    def test_cli_wont_overwrite_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "calibration.json"
            output.write_text("keep", encoding="utf-8")
            argv = [
                "export_rgbd_calibration.py", "--serial", "test_serial",
                "--color-size", "1920", "1080", "--depth-size", "1280", "720",
                "--output", str(output),
            ]
            with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                exporter.main()
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
