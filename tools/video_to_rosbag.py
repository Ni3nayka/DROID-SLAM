#!/usr/bin/env python3
"""Convert a calibrated monocular video into a ROS 2 MCAP bag at its source cadence."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import chain, islice
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from localization.map import intrinsic_matrix
from localization.video import VideoReader


IMAGE_TOPIC = "/camera/color/image_raw/png"
INFO_TOPIC = "/camera/color/camera_info"
IMAGE_TYPE = "sensor_msgs/msg/CompressedImage"
INFO_TYPE = "sensor_msgs/msg/CameraInfo"
IMAGE_FORMAT = "bgr8; png compressed bgr8"
FRAME_ID = "romanov_camera_optical_frame"
NS_PER_SECOND = 1_000_000_000
BASE_TIME_NS = 1_700_000_000_000_000_000
MAX_TIME_NS = (2**31) * NS_PER_SECOND - 1
DISTORTION_MODELS = {0: "none", 5: "plumb_bob", 8: "rational_polynomial"}


def encode_png(sample, parameters):
    ok, data = cv2.imencode(".png", sample.image, parameters)
    if not ok:
        raise RuntimeError(f"PNG encoding failed at frame {sample.index}")
    return data


def png_frames(samples, executor, workers, parameters):
    pending = deque()
    for sample in samples:
        pending.append((sample, executor.submit(encode_png, sample, parameters)))
        if len(pending) == 2 * workers:
            oldest, result = pending.popleft()
            yield oldest, result.result()
    for sample, result in pending:
        yield sample, result.result()


def convert_video(
    video: Path,
    output: Path,
    calib: Path,
    calib_size: tuple[int, int],
    *,
    png_compression: int = 1,
    fast_png: bool = False,
    max_frames: int | None = None,
    base_time_ns: int = BASE_TIME_NS,
    frame_id: str = FRAME_ID,
    decode_threads: int = 2,
    encode_workers: int = 1,
    progress_interval: int = 1000,
) -> dict:
    """Write paired CameraInfo and PNG images with exact PTS-derived header and bag stamps."""
    video, output, calib = Path(video), Path(output), Path(calib)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    width, height = calib_size
    if min(width, height) <= 0 or max(width, height) >= 2**32:
        raise ValueError("Calibration dimensions must be positive uint32 values")
    if not 0 <= png_compression <= 9:
        raise ValueError("PNG compression must be between 0 and 9")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("Frame limit must be positive")
    if min(decode_threads, encode_workers) <= 0 or progress_interval < 0:
        raise ValueError("Decode threads and encode workers must be positive, and progress interval nonnegative")
    if not 0 <= base_time_ns <= MAX_TIME_NS:
        raise ValueError("Base time must be in the nonnegative ROS Time range")

    png_parameters = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
    use_fast_png = fast_png and hasattr(cv2, "IMWRITE_PNG_FILTER_UP")
    if use_fast_png:
        png_parameters.extend([
            cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_UP,
            cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE,
        ])

    values = np.loadtxt(calib, dtype=np.float64).reshape(-1)
    distortion = values[4:]
    if (len(values) < 4 or len(distortion) not in DISTORTION_MODELS
            or not np.isfinite(values).all() or np.any(values[:2] <= 0)):
        raise ValueError("Calibration must contain finite fx fy cx cy and 0, 5 or 8 distortion coefficients")
    k = intrinsic_matrix(values[:4])
    model = DISTORTION_MODELS[len(distortion)]
    typestore = get_typestore(Stores.ROS2_JAZZY)
    camera_info = typestore.types[INFO_TYPE](
        header=typestore.types["std_msgs/msg/Header"](
            typestore.types["builtin_interfaces/msg/Time"](*divmod(base_time_ns, NS_PER_SECOND)),
            frame_id,
        ),
        height=height,
        width=width,
        distortion_model=model,
        d=distortion,
        k=k.ravel(),
        r=np.eye(3).ravel(),
        p=np.c_[k, np.zeros(3)].ravel(),
        binning_x=0,
        binning_y=0,
        roi=typestore.types["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False),
    )
    compressed_image = typestore.types[IMAGE_TYPE]
    manifest_path = output / "conversion.json"
    timestamps_path = output / "frame_timestamps.jsonl"
    manifest = {
        "status": "incomplete",
        "source_video": str(video.resolve()),
        "source_size_bytes": video.stat().st_size,
        "calibration": {
            "path": str(calib.resolve()),
            "values": values.tolist(),
            "size": [width, height],
            "distortion_model": model,
            "orientation": "displayed image",
        },
        "storage": "mcap",
        "image_topic": IMAGE_TOPIC,
        "camera_info_topic": INFO_TOPIC,
        "image_format": IMAGE_FORMAT,
        "frame_id": frame_id,
        "png_compression": png_compression,
        "png_filter": "up" if use_fast_png else "opencv_default",
        "png_strategy": "rle" if use_fast_png else "opencv_default",
        "max_frames": max_frames,
        "base_time_ns": base_time_ns,
        "timestamp_basis": "Synthetic base plus source presentation time relative to the first video frame",
        "frame_timestamps_file": timestamps_path.name,
    }

    started = time.monotonic()
    frame_count = 0
    png_bytes = 0
    last_stamp = base_time_ns
    with VideoReader(video) as reader:
        reader.stream.codec_context.thread_count = decode_threads
        samples = iter(reader)
        first = next(samples, None)
        if first is None:
            raise ValueError("Video has no decodable frames")
        if first.image.shape[:2] != (height, width):
            actual_height, actual_width = first.image.shape[:2]
            raise ValueError(f"Displayed video size {actual_width}x{actual_height} differs from "
                             f"calibration size {width}x{height}")
        source_origin = first.pts * Fraction(first.time_base)
        manifest["first_source_pts"] = first.pts
        manifest["first_source_time_base"] = first.time_base
        samples = islice(chain((first,), samples), max_frames)

        with Writer(output, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            infos = writer.add_connection(INFO_TOPIC, INFO_TYPE, typestore=typestore)
            images = writer.add_connection(IMAGE_TOPIC, IMAGE_TYPE, typestore=typestore)
            with (
                timestamps_path.open("w", encoding="utf-8") as timestamps,
                ThreadPoolExecutor(max_workers=encode_workers) as executor,
            ):
                for sample, data in png_frames(samples, executor, encode_workers, png_parameters):
                    if sample.image.shape[:2] != (height, width) or sample.rotation != first.rotation:
                        raise ValueError(f"Displayed video dimensions or rotation changed at frame {sample.index}")
                    source_time = sample.pts * Fraction(sample.time_base)
                    stamp = base_time_ns + round((source_time - source_origin) * NS_PER_SECOND)
                    if not last_stamp <= stamp <= MAX_TIME_NS:
                        raise ValueError(f"Invalid ROS timestamp at frame {sample.index}: {stamp}")

                    header = camera_info.header
                    header.stamp.sec, header.stamp.nanosec = divmod(stamp, NS_PER_SECOND)
                    image = compressed_image(header=header, format=IMAGE_FORMAT, data=data)
                    writer.write(infos, stamp, typestore.serialize_cdr(camera_info, INFO_TYPE))
                    writer.write(images, stamp, typestore.serialize_cdr(image, IMAGE_TYPE))
                    timestamps.write(json.dumps({
                        "index": sample.index, "pts": sample.pts,
                        "time_base": sample.time_base, "stamp_ns": stamp,
                    }, separators=(",", ":")) + "\n")
                    frame_count += 1
                    png_bytes += data.nbytes
                    last_stamp = stamp
                    if progress_interval and frame_count % progress_interval == 0:
                        print(f"{video.name} | {frame_count}/{reader.metadata['declared_frames'] or '?'} frames"
                              f" | {png_bytes / 2**30:.2f} GiB PNG"
                              f" | {frame_count / (time.monotonic() - started):.1f} frames/s", flush=True)

    manifest.update(
        status="complete" if reader.metadata.get("reached_end") else "limited",
        video=reader.metadata,
        frame_count=frame_count,
        message_count=2 * frame_count,
        first_stamp_ns=base_time_ns,
        last_stamp_ns=last_stamp,
        duration_ns=last_stamp - base_time_ns,
        png_bytes=png_bytes,
        mcap_bytes=(output / f"{output.name}.mcap").stat().st_size,
        elapsed_seconds=time.monotonic() - started,
    )
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the ROS 2 bag")
    parser.add_argument("--calib", required=True, type=Path, help="Text calibration with fx fy cx cy and D")
    parser.add_argument("--calib-size", required=True, nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--png-compression", type=int, choices=range(10), default=1)
    parser.add_argument("--fast-png", action="store_true", help="Use PNG Up filter and RLE if supported by OpenCV")
    parser.add_argument("--max-frames", type=int, help="Write a limited bag for inspection")
    parser.add_argument("--base-time-ns", type=int, default=BASE_TIME_NS, help="Synthetic ROS timestamp of the first frame")
    parser.add_argument("--frame-id", default=FRAME_ID)
    parser.add_argument("--decode-threads", type=int, default=2)
    parser.add_argument("--encode-workers", type=int, default=1, help="Parallel PNG encoders")
    parser.add_argument("--progress-interval", type=int, default=1000, help="Frames between updates, or 0 to disable")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    manifest = convert_video(**vars(args))
    print(json.dumps({key: manifest[key] for key in
                      ("status", "frame_count", "duration_ns", "mcap_bytes", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
