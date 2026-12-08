#!/usr/bin/env python3
"""Convert a metric DROID reconstruction into a floor-aligned static Nav2 map."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reconstruction', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    parser.add_argument('--config', type=Path, default=ROOT / 'config/robot_map2d.yaml')
    parser.add_argument('--data', type=Path, help='Prepared measured RGB-D directory; auto-discovered by default')
    parser.add_argument('--floor', type=Path, help='Verified floor reference; auto-discovered/estimated by default')
    parser.add_argument('--resolution', type=float, help='Meters per cell; profile default 0.05')
    parser.add_argument('--resolution-from', type=Path, help='Read only resolution from another Nav2 map YAML/directory')
    parser.add_argument('--min-obstacle-height', type=float, help='Meters above floor; default 0.05')
    parser.add_argument('--robot-height', type=float, help='Top of collision/clearance band in meters; default 0.30')
    parser.add_argument('--assume-metric', action='store_true', help='Explicitly certify metric scale for maps lacking provenance')
    args = parser.parse_args(argv)
    if args.resolution is not None and args.resolution_from is not None:
        parser.error('Choose --resolution OR --resolution-from')
    from map2d.exporter import load_config, read_resolution, export_map2d
    resolution, reference = args.resolution, None
    if args.resolution_from:
        resolution, reference = read_resolution(args.resolution_from)
    config = load_config(args.config, resolution=resolution,
        min_obstacle_height=args.min_obstacle_height, robot_height=args.robot_height)
    import torch
    torch.set_num_threads(4)
    export_map2d(args.reconstruction, args.output, config, prepared=args.data,
                 floor_path=args.floor, assume_metric=args.assume_metric,
                 resolution_reference=reference)


if __name__ == '__main__':
    main()
