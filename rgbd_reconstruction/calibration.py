"""Pinhole calibration and metric depth registration for RGB-D recordings.

Only undistorted pinhole cameras with identity rectification are supported.
Depth samples are optical-axis Z coordinates, not distances along camera rays.
"""

from collections.abc import Mapping

import numpy as np


_PINHOLE_MODELS = {
    "",
    "none",
    "plumb_bob",
    "rational_polynomial",
    "brown_conrady",
    "modified_brown_conrady",
    "inverse_brown_conrady",
}


def _positive_int(value, label):
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if isinstance(value, (bool, np.bool_)) or result != value or result <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return result


def _finite_array(value, shape, label):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be finite with shape {shape}")
    return array


def _camera(camera, label):
    if not isinstance(camera, Mapping):
        raise ValueError(f"{label} camera must be a mapping")
    try:
        width = _positive_int(camera["width"], f"{label}.width")
        height = _positive_int(camera["height"], f"{label}.height")
        intrinsics = _finite_array(
            [camera[k] for k in ("fx", "fy", "cx", "cy")], (4,), label
        )
        fx, fy, cx, cy = intrinsics.tolist()
        coefficients = np.asarray(camera["coefficients"], dtype=np.float64)
        model = str(camera["distortion_model"])
    except KeyError as exc:
        raise ValueError(f"{label} camera missing field {exc}") from exc
    if fx <= 0 or fy <= 0:
        raise ValueError(f"{label} focal lengths must be positive")
    if model not in _PINHOLE_MODELS:
        raise ValueError(f"{label}: unsupported distortion model {model!r}")
    if (
        coefficients.ndim != 1
        or not np.all(np.isfinite(coefficients))
        or not np.all(coefficients == 0)
    ):
        raise ValueError(f"{label}: nonzero or invalid distortion is unsupported")
    return {
        **camera,
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "coefficients": coefficients.tolist(),
        "distortion_model": model,
        "frame_id": str(camera.get("frame_id", "")),
    }


def camera_from_info(msg):
    """Convert a ROS 2 CameraInfo message to a validated pinhole camera.

    Reject different raw and rectified intrinsics, nonidentity rectification,
    binning and cropped ROIs rather than silently using the wrong image model.
    """
    k = _finite_array(msg.k, (9,), "CameraInfo.K").reshape(3, 3)
    expected_k = np.array(
        [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]]
    )
    if not np.allclose(k, expected_k, rtol=0, atol=1e-9):
        raise ValueError("CameraInfo.K is not a supported pinhole matrix")
    r = _finite_array(msg.r, (9,), "CameraInfo.R").reshape(3, 3)
    if not np.allclose(r, np.eye(3), rtol=0, atol=1e-9):
        raise ValueError("CameraInfo nonidentity rectification is unsupported")
    p = _finite_array(msg.p, (12,), "CameraInfo.P").reshape(3, 4)
    if not np.allclose(p, np.column_stack((k, np.zeros(3))), rtol=0, atol=1e-9):
        raise ValueError("CameraInfo rectified projection differs from K")
    if getattr(msg, "binning_x", 0) not in (0, 1) or getattr(
        msg, "binning_y", 0
    ) not in (0, 1):
        raise ValueError("CameraInfo binning is unsupported")
    roi = getattr(msg, "roi", None)
    if roi is not None and (
        roi.x_offset
        or roi.y_offset
        or roi.width not in (0, msg.width)
        or roi.height not in (0, msg.height)
        or roi.do_rectify
    ):
        raise ValueError("CameraInfo cropped or rectified ROI is unsupported")
    return _camera(
        {
            "width": msg.width,
            "height": msg.height,
            "fx": k[0, 0],
            "fy": k[1, 1],
            "cx": k[0, 2],
            "cy": k[1, 2],
            "coefficients": msg.d,
            "distortion_model": msg.distortion_model,
            "frame_id": msg.header.frame_id,
        },
        "CameraInfo",
    )


def validate_calibration(cal):
    """Validate depth→color calibration, retaining additional source metadata.

    Rotation is a proper 3x3 row-major rotation matrix and translation a
    three-vector in metres. The recorded depth unit scale is independent of
    what the currently connected camera is configured to output.
    """
    if not isinstance(cal, Mapping):
        raise ValueError("Calibration must be a mapping")
    try:
        color = _camera(cal["color"], "color")
        depth = _camera(cal["depth"], "depth")
        transform = cal["depth_to_color"]
        rotation = _finite_array(transform["rotation"], (3, 3), "depth_to_color.rotation")
        translation = _finite_array(
            transform["translation_m"], (3,), "depth_to_color.translation_m"
        )
        scale = float(cal["depth_scale_m_per_unit"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid or missing calibration field: {exc}") from exc
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-4, rtol=0
    ):
        raise ValueError("depth_to_color.rotation must be a proper orthonormal rotation")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("depth_scale_m_per_unit must be positive and finite")
    return {
        **cal,
        "color": color,
        "depth": depth,
        "depth_to_color": {
            **transform,
            "rotation": rotation.tolist(),
            "translation_m": translation.tolist(),
        },
        "depth_scale_m_per_unit": scale,
    }


def register_depth(raw, calibration, *, target_size=None, min_depth=0.3, max_depth=8.0):
    """Project raw uint16 depth to a float32 metric COLOR-camera Z image.

    Each valid depth pixel is projected through depth→color extrinsics to the
    nearest target pixel; collisions retain the closest surface (z-buffer).
    Missing pixels remain zero, not interpolated. Depth is range-filtered both
    before and after transformation; the 0 and 65535 codes are invalid.

    `target_size=(width, height)` projects directly into resized RGB coordinates
    using the same proportional intrinsic scaling as DROID's demo. This avoids
    allocating a full-resolution alignment merely to discard pixels on resize.
    """
    cal = validate_calibration(calibration)
    d, c = cal["depth"], cal["color"]
    raw = np.asarray(raw)
    if raw.dtype != np.uint16 or raw.shape != (d["height"], d["width"]):
        raise ValueError(
            f"Expected uint16 depth with shape {(d['height'], d['width'])}; "
            f"got {raw.dtype} {raw.shape}"
        )
    if not (np.isfinite(min_depth) and np.isfinite(max_depth) and 0 < min_depth <= max_depth):
        raise ValueError("Depth range must satisfy 0 < min_depth <= max_depth < infinity")
    if target_size is None:
        width, height = c["width"], c["height"]
    else:
        width, height = target_size
        width = _positive_int(width, "target width")
        height = _positive_int(height, "target height")
    sx, sy = width / c["width"], height / c["height"]
    fx, cx = c["fx"] * sx, c["cx"] * sx
    fy, cy = c["fy"] * sy, c["cy"] * sy

    z = raw.astype(np.float32) * cal["depth_scale_m_per_unit"]
    valid = (raw != 0) & (raw != 65535) & (z >= min_depth) & (z <= max_depth)
    y, x = np.nonzero(valid)
    z = z[valid]
    x = ((x.astype(np.float32) - d["cx"]) / d["fx"]) * z
    y = ((y.astype(np.float32) - d["cy"]) / d["fy"]) * z
    transform = cal["depth_to_color"]
    r = np.asarray(transform["rotation"], np.float32)
    t = np.asarray(transform["translation_m"], np.float32)
    xc = r[0, 0] * x + r[0, 1] * y + r[0, 2] * z + t[0]
    yc = r[1, 0] * x + r[1, 1] * y + r[1, 2] * z + t[1]
    zc = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z + t[2]
    good = np.isfinite(zc) & (zc >= min_depth) & (zc <= max_depth)
    zc = zc[good]
    u = fx * xc[good] / zc + cx
    v = fy * yc[good] / zc + cy
    # Use float bounds prior to casting, to avoid overflow on off-image rays.
    u = np.floor(u + 0.5)
    v = np.floor(v + 0.5)
    good = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v = u[good].astype(np.intp), v[good].astype(np.intp)
    target = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(target, (v, u), zc[good])
    target[~np.isfinite(target)] = 0
    return target
