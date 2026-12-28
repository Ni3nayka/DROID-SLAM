#!/usr/bin/env python3
"""Offline RGB-D mapping: prepare ROS 2 MCAP or explicit ROS 1 raw Image bags."""
import argparse
import json
from pathlib import Path
import sys
import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='Synchronize and register selected RGB-D frames')
    prep.add_argument('--bag', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--calibration', type=Path, required=True, help='Factory intrinsics/extrinsics JSON')
    prep.add_argument('--rgb-topic', default='/camera/color/image_raw/png')
    prep.add_argument('--depth-topic', default='/camera/depth/image_rect_raw/png')
    prep.add_argument('--color-info-topic', default='/camera/color/camera_info')
    prep.add_argument('--depth-info-topic', default='/camera/depth/camera_info')
    prep.add_argument('--sync-ms', type=float, default=10.)
    prep.add_argument('--stride', type=positive_int, default=2)
    prep.add_argument('--max-frames', type=positive_int)
    prep.add_argument('--pixels', type=positive_int, default=384*512)
    prep.add_argument('--min-depth', type=float, default=.3)
    prep.add_argument('--max-depth', type=float, default=8.)
    prep.add_argument('--ros1-raw', action='store_true',
                      help='Read a ROS 1 .bag with raw sensor_msgs/Image streams and external calibration')
    prep.add_argument('--allow-no-camera-info', action='store_true',
                      help='Explicitly acknowledge verified external calibration/device/depth units for a CameraInfo-free ROS 1 bag')
    run = commands.add_parser('run', help='Build and save a new RGB-D reconstruction')
    run.add_argument('--data', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--weights', type=Path, required=True)
    run.add_argument('--buffer', type=positive_int, default=512)
    run.add_argument('--anchor-step', type=positive_int, default=8)
    run.add_argument('--max-frames', type=positive_int)
    run.add_argument('--skip-export', action='store_true')
    export = commands.add_parser('export', help='Validate a saved reconstruction and export map.ply/preview')
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--voxel-size', type=float, default=.01)
    export.add_argument('--filter-count', type=positive_int, default=3)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    if args.command == 'prepare':
        if args.ros1_raw:
            from rgbd_reconstruction.ros1_bag import prepare_ros1_bag
            manifest = prepare_ros1_bag(args.bag, args.output,
                rgb_topic=args.rgb_topic, depth_topic=args.depth_topic,
                calibration_path=args.calibration, sync_tolerance_ms=args.sync_ms, stride=args.stride,
                max_frames=args.max_frames, pixels=args.pixels, min_depth=args.min_depth, max_depth=args.max_depth,
                allow_missing_camera_info=args.allow_no_camera_info)
        else:
            if args.allow_no_camera_info:
                raise ValueError('--allow-no-camera-info applies only with --ros1-raw')
            from rgbd_reconstruction.bag import prepare_bag
            manifest = prepare_bag(args.bag, args.output, rgb_topic=args.rgb_topic, depth_topic=args.depth_topic,
                color_info_topic=args.color_info_topic, depth_info_topic=args.depth_info_topic,
                calibration_path=args.calibration, sync_tolerance_ms=args.sync_ms, stride=args.stride,
                max_frames=args.max_frames, pixels=args.pixels, min_depth=args.min_depth, max_depth=args.max_depth)
        print(json.dumps({'prepared': str(args.output.resolve()), 'image_size': manifest['image_size'],
                          'stats': manifest['stats']}, indent=2), flush=True)
    elif args.command == 'run':
        from rgbd_reconstruction.runner import run_mapping
        run_mapping(args.data, args.output, args.weights, buffer=args.buffer,
                    anchor_step=args.anchor_step, max_frames=args.max_frames)
        if not args.skip_export:
            from rgbd_reconstruction.artifacts import export_map
            export_map(args.output)
    else:
        from rgbd_reconstruction.artifacts import export_map
        export_map(args.output, voxel_size=args.voxel_size, filter_count=args.filter_count)


if __name__ == '__main__':
    main()
