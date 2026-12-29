#!/usr/bin/env python3
"""Localize a video or image using DROID against an immutable reference map."""

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys

import cv2

from localization.export import ResultWriter, write_json
from localization.features import FeatureConfig, FeatureDatabase
from localization.fixed_map_tracker import FixedMapTracker, FixedMapTrackerConfig
from localization.map import ReferenceMap, file_digest
from localization.pose import PoseConfig
from localization.video import Preprocessor, VideoReader, VideoSample


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--map", required=True, type=Path, help="Saved DROID reconstruction .pth")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--image", type=Path, help="Localize one image at time zero")
    parser.add_argument("--calib", required=True, type=Path)
    parser.add_argument("--calib-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="Calibration resolution in displayed orientation")
    parser.add_argument("--weights", type=Path, default=Path("droid.pth"))
    parser.add_argument("--output", required=True, type=Path, help="New or empty result directory")
    parser.add_argument("--max-frames", type=int, help="Limit processed frames")
    parser.add_argument("--window-size", type=int, choices=(1, 2), default=1,
                        help="Use individual frames or experimental two-frame refinement")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/localization"),
                        help="SIFT map feature cache for startup only")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.calib_size is not None and min(args.calib_size) <= 0:
        parser.error("--calib-size values must be positive")
    return args


def create_solver(reference_map, weights):
    # Avoid loading CUDA dependencies for --help or existing localization modes.
    from localization.fixed_map import FixedMapSolver
    return FixedMapSolver(reference_map, weights=weights)


def _check_output(directory):
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError("Output must be a new or empty directory; existing results are protected")


def run(args):
    _check_output(args.output)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(42)
    reference_map = ReferenceMap.load(args.map)
    preprocessor = Preprocessor(args.calib, args.calib_size)
    source_path = args.video or args.image
    feature_config = FeatureConfig()
    pose_config = PoseConfig()
    tracker_config = FixedMapTrackerConfig(window_size=args.window_size)
    metadata = {"mode": "droid_fixed_map", "map": str(reference_map.path), "map_sha256": reference_map.digest,
                "map_keyframes": len(reference_map.images), "input": str(source_path.resolve()),
                "input_sha256": file_digest(source_path), "calib": str(args.calib.resolve()),
                "calib_sha256": file_digest(args.calib), "weights": str(args.weights.resolve()),
                "weights_sha256": file_digest(args.weights), "features": asdict(feature_config),
                "pose": asdict(pose_config), "preprocessing": preprocessor.metadata,
                "opencv": cv2.__version__, "seed": 42, "window_size": args.window_size,
                "selection": {"max_frames": args.max_frames}, "map_timestamps_are_video_times": False,
                "diagnostics": "diagnostics.jsonl"}
    solver = create_solver(reference_map, args.weights)
    tracker = FixedMapTracker(solver, FeatureDatabase.build(reference_map, feature_config, args.cache_dir),
                              pose_config, reference_map, tracker_config)
    metadata.update(tracker=tracker.parameters, solver=solver.parameters)
    # Recheck after potentially slow initialization and reserve the directory
    # with an exclusive file creation before ResultWriter opens trajectory.csv.
    _check_output(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "diagnostics.jsonl").open("x") as diagnostics:
        writer = ResultWriter(args.output, metadata)
        error = None
        completed = False

        def emit(results):
            for result in results:
                row = dict(result.diagnostics(), window_size=args.window_size)
                encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
                writer.append(result.sample, result.pose, result.status, result.reason)
                diagnostics.write(encoded + "\n")
                diagnostics.flush()
                if writer.rows == 1 or writer.rows % 100 == 0:
                    logging.info("Frame %d, %.3fs: %s (%s); localized %d/%d; startup attempts %d",
                                 result.sample.index, result.sample.timestamp, result.status, result.reason,
                                 writer.rows - writer.counts["lost"], writer.rows, result.bootstrap_pnp_calls)

        def process(sample):
            image, K = preprocessor.process(sample.image)
            emit(tracker.process(sample, image, K))

        try:
            if args.image:
                image = cv2.imread(str(args.image))
                if image is None:
                    raise ValueError(f"Cannot read image: {args.image}")
                process(VideoSample(0, 0., None, "", "still_image", image, 0))
            else:
                with VideoReader(args.video) as reader:
                    import av
                    metadata.update(video=reader.metadata, pyav=av.__version__)
                    for count, sample in enumerate(reader, 1):
                        process(sample)
                        if args.max_frames is not None and count >= args.max_frames:
                            break
            emit(tracker.flush())
            if not writer.rows:
                raise ValueError("No frames decoded")
            completed = True
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            metadata.update(tracker_stats=tracker.stats, solver_stats=solver.stats)
            report = writer.close(completed, error)
            report.update(mode="droid_fixed_map", window_size=args.window_size,
                          tracker_stats=tracker.stats, solver_stats=solver.stats)
            write_json(args.output / "report.json", report)
            logging.info("Saved %s (%d frames, %.1f%% localized)", args.output / "trajectory.csv",
                         report["processed_frames"], 100 * report["localized_fraction"])
    return report


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as exc:
        logging.error("%s", exc)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
