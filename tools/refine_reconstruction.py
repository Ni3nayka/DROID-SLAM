#!/usr/bin/env python3
"""Refine an existing RGB-D map using soft floor priors, revisits and TSDF."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True, help='Original prepared RGB-D directory')
    parser.add_argument('--output', type=Path, required=True, help='New .pth filename; existing outputs are protected')
    parser.add_argument('--voxel-size', type=float, default=.008)
    parser.add_argument('--sdf-trunc', type=float, default=.03)
    parser.add_argument('--max-candidates', type=int, default=220)
    parser.add_argument('--max-edges', type=int, default=24)
    args = parser.parse_args(argv)
    if not 0 < args.voxel_size < args.sdf_trunc or args.max_candidates < 1 or args.max_edges < 1:
        parser.error('Require 0 < voxel-size < sdf-trunc, positive candidate/edge counts')
    import cv2
    import torch
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    from rgbd_reconstruction.refinement import refine_reconstruction
    refine_reconstruction(args.source, args.data, args.output, voxel_size=args.voxel_size,
        sdf_trunc=args.sdf_trunc, max_candidates=args.max_candidates, max_edges=args.max_edges)


if __name__ == '__main__':
    main()
