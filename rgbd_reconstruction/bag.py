"""Prepare offline ROS 2 RGB-D recordings for DROID-SLAM.

The first pass reads headers, PNG metadata and CameraInfo, not decoded pixels.
The second pass decodes only the selected RGB frames and their matched depth
frames. A fresh output directory is required for every preparation; the
manifest is published atomically only after all selected files are written.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import struct

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

from .calibration import camera_from_info, register_depth, validate_calibration


@dataclass(frozen=True)
class _Frame:
    source_index: int
    timestamp_ns: int
    frame_id: str


def _stamp(msg):
    stamp = msg.header.stamp
    sec, nanosec = int(stamp.sec), int(stamp.nanosec)
    if not 0 <= nanosec < 1_000_000_000:
        raise ValueError(f"Invalid header timestamp: {sec}, {nanosec}")
    t = sec * 1_000_000_000 + nanosec
    if not 0 < t <= np.iinfo(np.int64).max:
        raise ValueError(f"Invalid header timestamp: {t} ns")
    return t


def _append_stamp(previous, stamp, topic):
    if previous is not None and stamp <= previous:
        raise ValueError(
            f"Nonmonotonic or duplicate header timestamp on {topic}: "
            f"{stamp} <= {previous}"
        )
    return stamp


def _png_metadata(msg, *, depth):
    """Validate ordinary PNG header without decoding unselected images."""
    fmt = msg.format.strip().lower()
    if "compresseddepth" in fmt:
        raise ValueError("compressedDepth transport is unsupported; use ordinary 16UC1 PNG")
    encoding_pattern = (
        r"16uc1\s*;\s*png\s+compressed(?:\s+16uc1)?"
        if depth
        else r"(?:bgr8|rgb8)\s*;\s*png\s+compressed(?:\s+(?:bgr8|rgb8))?"
    )
    if re.fullmatch(encoding_pattern, fmt) is None:
        raise ValueError(f"Unsupported CompressedImage format: {msg.format!r}")
    data = memoryview(msg.data)
    if len(data) < 33 or bytes(data[:8]) != b"\x89PNG\r\n\x1a\n":
        raise ValueError("CompressedImage does not contain an ordinary PNG")
    size, name, width, height, bits, kind, codec, filtering, interlace = (
        struct.unpack(">I4sIIBBBBB", data[8:29])
    )
    if (size, name, bits, kind, codec, filtering) != (
        13, b"IHDR", 16 if depth else 8, 0 if depth else 2, 0, 0
    ) or width <= 0 or height <= 0 or interlace not in (0, 1):
        raise ValueError("Invalid PNG header or incompatible PNG pixel format")
    return width, height


def _decode_png(msg, *, depth, dimensions):
    if _png_metadata(msg, depth=depth) != dimensions:
        raise ValueError(f"PNG dimensions do not match calibration: expected {dimensions}")
    # OpenCV and DROID both use BGR for color; preserve 16-bit depth unchanged.
    image = cv2.imdecode(np.asarray(msg.data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    width, height = dimensions
    shape = (height, width) if depth else (height, width, 3)
    dtype = np.uint16 if depth else np.uint8
    if image is None or image.shape != shape or image.dtype != dtype:
        raise ValueError(f"Invalid decoded PNG; expected shape {shape}, dtype {dtype}")
    return image


def _same_camera(a, b, *, compare_frame=True):
    """Compare supported zero-distortion camera models; no model-name equivalence
    is required between ROS and SDK when both are validated as zero distortion.
    """
    if (a["width"], a["height"]) != (b["width"], b["height"]):
        return False
    if compare_frame and a["frame_id"] != b["frame_id"]:
        return False
    return bool(np.allclose(
        [a[k] for k in ("fx", "fy", "cx", "cy")],
        [b[k] for k in ("fx", "fy", "cx", "cy")],
        rtol=1e-6, atol=1e-6,
    ))


def _connections(reader, topics):
    selected = [c for c in reader.connections if c.topic in topics]
    missing = set(topics) - {c.topic for c in selected}
    if missing:
        raise ValueError(f"Bag is missing required topics: {sorted(missing)}")
    for c in selected:
        expected = topics[c.topic]
        if c.msgtype != expected:
            raise ValueError(f"{c.topic} has type {c.msgtype}; expected {expected}")
    return selected


def _scan(reader, img_topics, info_topics, calibration):
    """Collect lightweight frame records; CameraInfo header stamps exclude
    transient/cached images which predate the actual recording.
    """
    topics = {t: "sensor_msgs/msg/CompressedImage" for t in img_topics.values()}
    topics.update({t: "sensor_msgs/msg/CameraInfo" for t in info_topics.values()})
    roles = {t: ("image", k) for k, t in img_topics.items()}
    roles.update({t: ("info", k) for k, t in info_topics.items()})
    previous = {}
    frames = {k: [] for k in img_topics}
    info_stamps = {k: set() for k in info_topics}
    cameras = {}
    for connection, _, raw in reader.messages(connections=_connections(reader, topics)):
        topic = connection.topic
        role, stream = roles[topic]
        msg = reader.deserialize(raw, connection.msgtype)
        stamp = _stamp(msg)
        previous[topic] = _append_stamp(previous.get(topic), stamp, topic)
        expected = calibration[stream]
        if role == "image":
            dims = _png_metadata(msg, depth=stream == "depth")
            if dims != (expected["width"], expected["height"]):
                raise ValueError(f"{topic} PNG size {dims} does not match supplied calibration")
            frames[stream].append(_Frame(len(frames[stream]), stamp, msg.header.frame_id))
        else:
            camera = camera_from_info(msg)
            if not _same_camera(camera, expected, compare_frame=bool(expected["frame_id"])):
                raise ValueError(f"{topic} CameraInfo differs from supplied calibration")
            if stream in cameras:
                old = cameras[stream]
                if camera != old:
                    raise ValueError(f"{topic} CameraInfo changed during recording")
            else:
                cameras[stream] = camera
            info_stamps[stream].add(stamp)
    for stream in img_topics:
        if stream not in cameras or not frames[stream]:
            raise ValueError(f"No {stream} images or CameraInfo messages in bag")
    usable = {}
    for stream, items in frames.items():
        usable[stream] = [f for f in items if f.timestamp_ns in info_stamps[stream]]
        if not usable[stream]:
            raise ValueError(f"No {stream} images with matching CameraInfo header timestamps")
        if any(f.frame_id != cameras[stream]["frame_id"] for f in usable[stream]):
            raise ValueError(f"{stream} image frame_id differs from CameraInfo")
    stats = {
        "rgb_input": len(frames["color"]),
        "depth_input": len(frames["depth"]),
        "rgb_camera_info": len(info_stamps["color"]),
        "depth_camera_info": len(info_stamps["depth"]),
        "rgb_excluded_no_camera_info": len(frames["color"]) - len(usable["color"]),
        "depth_excluded_no_camera_info": len(frames["depth"]) - len(usable["depth"]),
        "rgb_valid": len(usable["color"]),
        "depth_valid": len(usable["depth"]),
    }
    return usable, cameras, stats


def _match_unique(rgb, depth, tolerance_ns):
    """Match the globally closest available timestamps first.

    Consider every pair within the tolerance; prefer smallest absolute skew,
    breaking ties by earlier RGB then depth time. No frame may be reused.
    Each stream must already be chronological.
    """
    depth_times = [f.timestamp_ns for f in depth]
    candidates = []
    for i, r in enumerate(rgb):
        lower = bisect_left(depth_times, r.timestamp_ns - tolerance_ns)
        upper = bisect_right(depth_times, r.timestamp_ns + tolerance_ns)
        for j in range(lower, upper):
            candidates.append((abs(r.timestamp_ns - depth_times[j]), i, j))
    matches = {}
    used_depth = set()
    for _, i, j in sorted(candidates):
        if i not in matches and j not in used_depth:
            matches[i] = depth[j]
            used_depth.add(j)
    return matches


def _resize_geometry(camera, pixels):
    width, height = camera["width"], camera["height"]
    scale = math.sqrt(pixels / (width * height))
    pre_width, pre_height = int(width * scale), int(height * scale)
    out_width, out_height = pre_width // 8 * 8, pre_height // 8 * 8
    if out_width == 0 or out_height == 0:
        raise ValueError("Pixel budget is too small for DROID input dimensions")
    sx, sy = pre_width / width, pre_height / height
    intrinsics = [camera["fx"] * sx, camera["fy"] * sy,
                  camera["cx"] * sx, camera["cy"] * sy]
    return (pre_width, pre_height), (out_width, out_height), intrinsics


def prepare_bag(
    bag_path, output_dir, *,
    rgb_topic="/camera/color/image_raw/png",
    depth_topic="/camera/depth/image_rect_raw/png",
    color_info_topic="/camera/color/camera_info",
    depth_info_topic="/camera/depth/camera_info",
    calibration_path,
    sync_tolerance_ms=10.0,
    stride=2,
    max_frames=None,
    pixels=196608,
    min_depth=0.3,
    max_depth=8.0,
):
    """Prepare one MCAP recording, preserving timestamp and source provenance.

    Exact CameraInfo timestamp matches are required independently for each
    image stream. RGB stride/max_frames are applied to this filtered RGB
    sequence, before final unique depth matching. Unmatched selected RGB
    frames remain available for monocular tracking.
    """
    bag_path = Path(bag_path).expanduser().resolve(strict=True)
    calibration_path = Path(calibration_path).expanduser().resolve(strict=True)
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Preparation output already exists: {output_dir}; choose a fresh directory")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if not isinstance(pixels, int) or pixels < 1:
        raise ValueError("pixels must be a positive integer")
    if not math.isfinite(sync_tolerance_ms) or sync_tolerance_ms < 0:
        raise ValueError("sync_tolerance_ms must be nonnegative and finite")
    if not (math.isfinite(min_depth) and math.isfinite(max_depth)
            and 0 < min_depth < max_depth):
        raise ValueError("Require 0 < min_depth < max_depth, both finite")
    img_topics = {"color": rgb_topic, "depth": depth_topic}
    info_topics = {"color": color_info_topic, "depth": depth_info_topic}
    if len(set(img_topics.values()) | set(info_topics.values())) != 4:
        raise ValueError("RGB, depth and CameraInfo topics must all be distinct")
    with calibration_path.open() as f:
        calibration = validate_calibration(json.load(f))
    pre_size, out_size, intrinsics = _resize_geometry(calibration["color"], pixels)
    tolerance_ns = round(sync_tolerance_ms * 1_000_000)

    with AnyReader([bag_path]) as reader:
        usable, cameras, stats = _scan(reader, img_topics, info_topics, calibration)
        all_matches = _match_unique(usable["color"], usable["depth"], tolerance_ns)
        selected = usable["color"][::stride][:max_frames]
        matches = _match_unique(selected, usable["depth"], tolerance_ns)
        stats.update(
            rgb_sync_matched=len(all_matches),
            rgb_sync_unmatched=len(usable["color"]) - len(all_matches),
            rgb_selected=len(selected),
            depth_selected=len(matches),
            rgb_selected_unmatched=len(selected) - len(matches),
        )
        entries = []
        lookup = {"color": {}, "depth": {}}
        for idx, rgb in enumerate(selected):
            entry = {
                "index": idx,
                "source_index": rgb.source_index,
                "timestamp_ns": rgb.timestamp_ns,
                "rgb": f"rgb/{idx:06d}.png",
            }
            lookup["color"][rgb.timestamp_ns] = entry
            if idx in matches:
                d = matches[idx]
                entry.update(
                    depth=f"depth/{idx:06d}.npy",
                    depth_timestamp_ns=d.timestamp_ns,
                    rgb_minus_depth_ms=(rgb.timestamp_ns - d.timestamp_ns) / 1_000_000,
                )
                lookup["depth"][d.timestamp_ns] = entry
            entries.append(entry)

        # Exclusive creation (even an empty directory is not reusable).
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "rgb").mkdir()
        (output_dir / "depth").mkdir()
        roles = {topic: role for role, topic in img_topics.items()}
        topics = {topic: "sensor_msgs/msg/CompressedImage" for topic in roles}
        for connection, _, raw in reader.messages(connections=_connections(reader, topics)):
            role = roles[connection.topic]
            msg = reader.deserialize(raw, connection.msgtype)
            entry = lookup[role].pop(_stamp(msg), None)
            if entry is None:
                continue
            camera = calibration[role]
            image = _decode_png(msg, depth=role == "depth",
                                dimensions=(camera["width"], camera["height"]))
            w, h = out_size
            if role == "color":
                image = cv2.resize(image, pre_size, interpolation=cv2.INTER_LINEAR)[:h, :w]
                ok, png = cv2.imencode(".png", image)
                if not ok:
                    raise RuntimeError("Failed to encode prepared RGB PNG")
                with (output_dir / entry["rgb"]).open("xb") as f:
                    f.write(png.tobytes())
            else:
                aligned = register_depth(image, calibration, target_size=pre_size,
                                         min_depth=min_depth, max_depth=max_depth)[:h, :w]
                if aligned.shape != (h, w) or aligned.dtype != np.float32:
                    raise RuntimeError("Registration returned invalid depth shape/dtype")
                with (output_dir / entry["depth"]).open("xb") as f:
                    np.save(f, aligned, allow_pickle=False)
            if not lookup["color"] and not lookup["depth"]:
                break

    if lookup["color"] or lookup["depth"]:
        raise RuntimeError("Bag changed or selected frames were missing during second pass")
    manifest = {
        "schema_version": 1,
        "bag": str(bag_path),
        "calibration": str(calibration_path),
        "calibration_snapshot": calibration,
        "image_size": [out_size[1], out_size[0]],
        "intrinsics": intrinsics,
        "images": entries,
        "stats": stats,
        "source": {
            "topics": {
                "rgb": rgb_topic,
                "depth": depth_topic,
                "color_info": color_info_topic,
                "depth_info": depth_info_topic,
            },
            "cameras": cameras,
            "sync_tolerance_ms": sync_tolerance_ms,
            "stride": stride,
            "max_frames": max_frames,
            "pixels": pixels,
            "pre_crop_image_size": [pre_size[1], pre_size[0]],
            "min_depth": min_depth,
            "max_depth": max_depth,
            "camera_info_policy": "exact header timestamp match",
            "synchronization_policy": "closest unique pairs after RGB selection",
        },
    }
    # Publish only a finished manifest. A failure leaves a partial directory
    # without a manifest and no implicit recovery/reuse.
    temporary = output_dir / ".manifest.json.tmp"
    with temporary.open("x") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    # A hard link publishes the finished file atomically, but unlike replace
    # cannot overwrite an unexpectedly existing manifest.
    os.link(temporary, output_dir / "manifest.json")
    temporary.unlink()
    return manifest
