#!/usr/bin/env python3
"""Export factory intrinsics/extrinsics without opening camera streams.

Use the system Python that has pyrealsense2 installed. The selected profiles
must match the recorded bag's CameraInfo; the bag loader checks this again.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbd_reconstruction.calibration import validate_calibration


def _profile(device, stream, fmt, size, fps):
    matches = []
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if (
                profile.stream_type() != stream
                or profile.format() != fmt
                or profile.fps() != fps
                or not profile.is_video_stream_profile()
            ):
                continue
            video = profile.as_video_stream_profile()
            if (video.width(), video.height()) == tuple(size):
                matches.append((sensor, video))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {stream} {fmt} {size[0]}x{size[1]} @{fps}fps "
            f"profile, found {len(matches)}"
        )
    return matches[0]


def _intrinsics(profile):
    intr = profile.get_intrinsics()
    return {
        "width": intr.width,
        "height": intr.height,
        "fx": intr.fx,
        "fy": intr.fy,
        "cx": intr.ppx,
        "cy": intr.ppy,
        "coefficients": list(intr.coeffs),
        "distortion_model": str(intr.model).split(".")[-1],
        # Optical frame names are ROS namespace dependent, not in SDK profiles.
        "frame_id": "",
    }


def read_calibration(rs, serial, color_size, depth_size, fps, depth_scale):
    """Read the requested exact RGB8/Z16 profiles and factory calibration."""
    context = rs.context()
    matches = [
        d for d in context.query_devices()
        if d.supports(rs.camera_info.serial_number)
        and d.get_info(rs.camera_info.serial_number) == serial
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one connected RealSense with serial {serial}, found {len(matches)}")
    device = matches[0]
    _, color = _profile(device, rs.stream.color, rs.format.rgb8, color_size, fps)
    depth_sensor, depth = _profile(device, rs.stream.depth, rs.format.z16, depth_size, fps)
    ext = depth.get_extrinsics_to(color)
    # SDK's flat rotation is column-major, unlike our JSON schema.
    rotation = np.asarray(ext.rotation, dtype=np.float64).reshape((3, 3), order="F")
    native_scale = float(depth_sensor.as_depth_sensor().get_depth_scale())
    if not np.isfinite(native_scale) or native_scale <= 0:
        raise ValueError("Device reported invalid native depth scale")
    calibration = {
        "serial": serial,
        "source": "Factory calibration read from specified connected device; no streams started",
        "device_name": device.get_info(rs.camera_info.name),
        "firmware": device.get_info(rs.camera_info.firmware_version),
        "fps": fps,
        "color": _intrinsics(color),
        "depth": _intrinsics(depth),
        "depth_to_color": {
            "rotation": rotation.tolist(),
            "translation_m": list(ext.translation),
        },
        "depth_scale_m_per_unit": depth_scale,
        "native_depth_scale_m_per_unit": native_scale,
        "depth_scale_source": "Recorded ROS uint16 units (operator-specified, default millimetres)",
    }
    return validate_calibration(calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--color-size", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--depth-size", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-scale", type=float, default=0.001,
                        help="metres per recorded ROS depth unit, default 0.001")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if min(*args.color_size, *args.depth_size, args.fps) <= 0:
        parser.error("Profile dimensions and fps must be positive")
    if not np.isfinite(args.depth_scale) or args.depth_scale <= 0:
        parser.error("Recorded depth scale must be positive and finite")
    try:
        import pyrealsense2 as rs

        calibration = read_calibration(
            rs, args.serial, args.color_size, args.depth_size, args.fps, args.depth_scale
        )
        payload = json.dumps(calibration, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Calibration export failed: {exc}\n")
    print(f"Exported calibration for {args.serial} to {args.output}")


if __name__ == "__main__":
    main()
