"""Prepare raw ROS 1 RGB-D recordings with operator-confirmed calibration."""

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

from .bag import _Frame, _append_stamp, _connections, _match_unique, _resize_geometry, _stamp
from .calibration import register_depth, validate_calibration


def _raw_buffer(msg, *, depth, dimensions):
    encodings = ("16UC1",) if depth else ("rgb8", "bgr8")
    if msg.encoding not in encodings:
        raise ValueError(f"Unsupported raw Image encoding {msg.encoding!r}; expected {encodings}")
    width, height = dimensions
    if (msg.width, msg.height) != dimensions:
        raise ValueError(
            f"Raw Image size {(msg.width, msg.height)} does not match supplied calibration {dimensions}"
        )
    if msg.is_bigendian not in (0, 1):
        raise ValueError(f"Invalid raw Image is_bigendian flag: {msg.is_bigendian}")
    minimum_step = width * (2 if depth else 3)
    if msg.step < minimum_step:
        raise ValueError(f"Raw Image step {msg.step} is smaller than the packed row size {minimum_step}")
    data = memoryview(msg.data)
    expected_length = msg.step * height
    if data.format != "B" or data.ndim != 1 or not data.c_contiguous or data.nbytes != expected_length:
        raise ValueError(f"Invalid raw Image byte buffer; expected {expected_length} bytes")
    return data


def decode_raw_image(msg, *, depth, dimensions):
    """Decode an Image as native uint16 optical Z units or uint8 BGR."""
    width, height = dimensions
    data = _raw_buffer(msg, depth=depth, dimensions=dimensions)
    if depth:
        dtype = ">u2" if msg.is_bigendian else "<u2"
        image = np.ndarray((height, width), dtype, buffer=data, strides=(msg.step, 2))
        return image.astype(np.uint16, order="C", copy=False)
    image = np.ndarray((height, width, 3), np.uint8, buffer=data, strides=(msg.step, 3, 1))
    if msg.encoding == "rgb8":
        image = image[:, :, ::-1]
    return np.ascontiguousarray(image)


def _scan(reader, connections, roles, calibration):
    frames = {role: [] for role in roles.values()}
    for connection, _, raw in reader.messages(connections=connections):
        role = roles[connection.topic]
        items = frames[role]
        msg = reader.deserialize(raw, connection.msgtype)
        stamp = _append_stamp(items[-1].timestamp_ns if items else None, _stamp(msg), connection.topic)
        camera = calibration[role]
        try:
            _raw_buffer(msg, depth=role == "depth", dimensions=(camera["width"], camera["height"]))
        except ValueError as exc:
            raise ValueError(f"{connection.topic}: {exc}") from exc
        frame_id = msg.header.frame_id
        if camera["frame_id"] and frame_id != camera["frame_id"]:
            raise ValueError(f"{connection.topic} image frame_id differs from supplied calibration")
        if items and frame_id != items[0].frame_id:
            raise ValueError(f"{connection.topic} image frame_id changed during recording")
        items.append(_Frame(len(items), stamp, frame_id))
    for role, items in frames.items():
        if not items:
            raise ValueError(f"No {role} images in bag")
    return frames


def _save_selected(reader, connections, roles, calibration, lookup, output, pre_size, out_size,
                   min_depth, max_depth):
    output.mkdir(parents=True, exist_ok=False)
    (output / "rgb").mkdir()
    (output / "depth").mkdir()
    width, height = out_size
    for connection, _, raw in reader.messages(connections=connections):
        role = roles[connection.topic]
        msg = reader.deserialize(raw, connection.msgtype)
        entry = lookup[role].pop(_stamp(msg), None)
        if entry is None:
            continue
        camera = calibration[role]
        image = decode_raw_image(msg, depth=role == "depth",
                                 dimensions=(camera["width"], camera["height"]))
        if role == "color":
            resized = cv2.resize(image, pre_size, interpolation=cv2.INTER_LINEAR)[:height, :width]
            ok, png = cv2.imencode(".png", resized)
            if not ok:
                raise RuntimeError("Failed to encode prepared RGB PNG")
            with (output / entry["rgb"]).open("xb") as stream:
                stream.write(png.tobytes())
        else:
            aligned = register_depth(image, calibration, target_size=pre_size,
                                     min_depth=min_depth, max_depth=max_depth)[:height, :width]
            if aligned.shape != (height, width) or aligned.dtype != np.float32:
                raise RuntimeError("Registration returned invalid depth shape/dtype")
            with (output / entry["depth"]).open("xb") as stream:
                np.save(stream, aligned, allow_pickle=False)
        if not lookup["color"] and not lookup["depth"]:
            return
    raise RuntimeError("Bag changed or selected frames were missing during second pass")


def _bag_fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino


def prepare_ros1_bag(
    bag_path, output_dir, *, calibration_path,
    rgb_topic="/camera/color/image_raw",
    depth_topic="/camera/depth/image_rect_raw",
    stride=2, sync_tolerance_ms=10.0, max_frames=None, pixels=196608,
    min_depth=0.3, max_depth=8.0, allow_missing_camera_info=False,
):
    """Prepare a CameraInfo-free ROS 1 bag for the existing RGB-D mapper.

    With ``allow_missing_camera_info=True`` the operator confirms that the
    external calibration describes the physical device, recorded image
    profiles and recorded depth units. The image headers establish dimensions,
    optical frame names and measurement timestamps.
    """
    if allow_missing_camera_info is not True:
        raise ValueError("ROS 1 preparation requires allow_missing_camera_info=True and an "
                         "external calibration confirmed for the recording device, profiles and depth units")
    bag_path = Path(bag_path).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    calibration_path = Path(calibration_path).expanduser().resolve(strict=True)
    if bag_path.suffix != ".bag" or not bag_path.is_file():
        raise ValueError("Expected a ROS 1 .bag file")
    if output.exists():
        raise FileExistsError(f"Preparation output already exists: {output}; choose a fresh directory")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if not isinstance(pixels, int) or pixels < 1:
        raise ValueError("pixels must be a positive integer")
    if not math.isfinite(sync_tolerance_ms) or sync_tolerance_ms < 0:
        raise ValueError("sync_tolerance_ms must be nonnegative and finite")
    if not (math.isfinite(min_depth) and math.isfinite(max_depth) and 0 < min_depth < max_depth):
        raise ValueError("Require 0 < min_depth < max_depth, both finite")
    if rgb_topic == depth_topic:
        raise ValueError("RGB and depth topics must be distinct")
    with calibration_path.open(encoding="utf-8") as stream:
        calibration = validate_calibration(json.load(stream))
    for field in ("source", "depth_scale_source"):
        value = calibration.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"ROS 1 calibration requires nonempty provenance field {field!r}")
    calibration["missing_camera_info_ack"] = True

    pre_size, out_size, intrinsics = _resize_geometry(calibration["color"], pixels)
    tolerance_ns = round(sync_tolerance_ms * 1_000_000)
    fingerprint = _bag_fingerprint(bag_path)
    roles = {rgb_topic: "color", depth_topic: "depth"}
    topics = dict.fromkeys(roles, "sensor_msgs/msg/Image")
    with AnyReader([bag_path]) as reader:
        if any(c.msgtype == "sensor_msgs/msg/CameraInfo" for c in reader.connections):
            raise ValueError("This ROS 1 preparation mode requires a bag without CameraInfo connections")
        connections = _connections(reader, topics)
        frames = _scan(reader, connections, roles, calibration)
        color, depth = frames["color"], frames["depth"]
        full_matches = _match_unique(color, depth, tolerance_ns)
        selected = color[::stride][:max_frames]
        matches = _match_unique(selected, depth, tolerance_ns)
        entries = []
        lookup = {"color": {}, "depth": {}}
        for index, rgb in enumerate(selected):
            entry = {
                "index": index,
                "source_index": rgb.source_index,
                "timestamp_ns": rgb.timestamp_ns,
                "rgb": f"rgb/{index:06d}.png",
            }
            lookup["color"][rgb.timestamp_ns] = entry
            if index in matches:
                pair = matches[index]
                entry.update(
                    depth=f"depth/{index:06d}.npy",
                    depth_timestamp_ns=pair.timestamp_ns,
                    rgb_minus_depth_ms=(rgb.timestamp_ns - pair.timestamp_ns) / 1_000_000,
                )
                lookup["depth"][pair.timestamp_ns] = entry
            entries.append(entry)
        _save_selected(reader, connections, roles, calibration, lookup, output, pre_size, out_size,
                       min_depth, max_depth)

    if _bag_fingerprint(bag_path) != fingerprint:
        raise RuntimeError("Bag file changed during preparation")
    manifest = {
        "schema_version": 1,
        "bag": str(bag_path),
        "calibration": str(calibration_path),
        "calibration_snapshot": calibration,
        "image_size": [out_size[1], out_size[0]],
        "intrinsics": intrinsics,
        "images": entries,
        "stats": {
            "rgb_input": len(color),
            "depth_input": len(depth),
            "rgb_camera_info": 0,
            "depth_camera_info": 0,
            "rgb_excluded_no_camera_info": 0,
            "depth_excluded_no_camera_info": 0,
            "rgb_valid": len(color),
            "depth_valid": len(depth),
            "rgb_sync_matched": len(full_matches),
            "rgb_sync_unmatched": len(color) - len(full_matches),
            "rgb_selected": len(selected),
            "depth_selected": len(matches),
            "rgb_selected_unmatched": len(selected) - len(matches),
        },
        "source": {
            "storage": "rosbag1",
            "bag_fingerprint": {"size_bytes": fingerprint[0], "mtime_ns": fingerprint[1]},
            "topics": {"rgb": rgb_topic, "depth": depth_topic, "color_info": None, "depth_info": None},
            "cameras": {role: dict(calibration[role], frame_id=items[0].frame_id)
                        for role, items in frames.items()},
            "sync_tolerance_ms": sync_tolerance_ms,
            "stride": stride,
            "max_frames": max_frames,
            "pixels": pixels,
            "pre_crop_image_size": [pre_size[1], pre_size[0]],
            "min_depth": min_depth,
            "max_depth": max_depth,
            "camera_info_policy": "unavailable in recording; external calibration confirmed by operator",
            "missing_camera_info_ack": True,
            "synchronization_policy": "closest unique pairs after RGB selection",
        },
    }
    temporary = output / ".manifest.json.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, output / "manifest.json")
    temporary.unlink()
    return manifest
