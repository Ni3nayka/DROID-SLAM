"""Validate and export a metric DROID RGB-D reconstruction."""
import json
from pathlib import Path

import numpy as np
import torch

from .runner import write_json, validate_sensor_values


def _export_map(output, *, voxel_size=.01, filter_count=3):
    output = Path(output).resolve()
    if not np.isfinite(voxel_size) or voxel_size <= 0 or filter_count < 1:
        raise ValueError('Require voxel_size > 0 and filter_count >= 1')
    blob = torch.load(output / 'reconstruction.pth', map_location='cpu', weights_only=True)
    sensor = torch.load(output / 'sensor_inverse_depths.pth', map_location='cpu', weights_only=True)
    rows = json.loads((output / 'selected_frames.json').read_text())
    n = len(blob['tstamps'])
    if n < 8 or blob['poses'].shape != (n, 7) or blob['intrinsics'].shape != (n, 4):
        raise ValueError('Invalid map structure or too few keyframes')
    if blob['images'].shape[:2] != (n, 3) or blob['disps'].shape != (n, *blob['images'].shape[2:]):
        raise ValueError('Map images and full-resolution inverse depths must match')
    if not all(torch.isfinite(value).all() for value in blob.values()) or not torch.isfinite(sensor).all():
        raise ValueError('Non-finite reconstruction values')
    if not (blob['disps'] > 0).all() or not (blob['tstamps'][1:] > blob['tstamps'][:-1]).all():
        raise ValueError('Invalid depths or nonmonotonic keyframe timestamps')
    if not torch.allclose(blob['poses'][:, 3:].norm(dim=1), torch.ones(n), atol=1e-3):
        raise ValueError('Invalid quaternion norms')
    if not torch.allclose(blob['intrinsics'], blob['intrinsics'][0].expand_as(blob['intrinsics'])):
        raise ValueError('Viewer requires constant intrinsics')
    predicted = blob['disps'][:, 3::8, 3::8]
    if sensor.shape != predicted.shape or (sensor < 0).any():
        raise ValueError('Invalid sensor constraint shape/range')
    mask = sensor > 0
    timestamps = blob['tstamps']
    if not torch.equal(timestamps, timestamps.round()):
        raise ValueError('Expected integer DROID frame indices')
    indices = timestamps.int().tolist()
    if not set(indices) <= set(range(len(rows))):
        raise ValueError('Keyframe indices outside processed frames')
    actual = set(timestamps[mask.flatten(1).any(1)].int().tolist())
    expected = {row['index'] for row in rows if row.get('depth')}
    if not actual or not actual <= expected:
        raise ValueError('Missing depth support or stale depth associations')
    run_report = json.loads((output / 'run_report.json').read_text())
    validate_sensor_values(sensor, timestamps, rows, Path(run_report['prepared']))
    ratio = (predicted[mask] / sensor[mask]).numpy()
    median_ratio = float(np.median(ratio))
    report = {'status': 'OK', 'keyframes': n, 'sensor_keyframes': len(actual),
              'sensor_pixels': int(mask.sum()), 'image_size': list(blob['images'].shape[2:]),
              'positive_depth_fraction': 1., 'median_predicted_to_sensor_inverse_depth_ratio': median_ratio,
              'sensor_ratio_p10_p90': np.percentile(ratio, [10, 90]).tolist(),
              'sensor_scale_check': 'OK' if .7 <= median_ratio <= 1.3 else 'FAILED',
              'timestamp_span_sec': (rows[-1]['timestamp_ns'] - rows[0]['timestamp_ns']) / 1e9,
              'units': 'meters', 'note': 'Checks are internal consistency checks, not ground-truth accuracy.'}
    if report['sensor_scale_check'] != 'OK':
        write_json(output / 'validation_failed.json', report)
        raise ValueError('Reconstructed depth scale inconsistent with sensor measurements')
    from reconstruction_view import build_reconstruction
    import open3d as o3d
    cloud, poses = build_reconstruction(output / 'reconstruction.pth', filter_count=filter_count)
    report['filtered_dense_points'] = len(cloud.points)
    cloud = cloud.voxel_down_sample(voxel_size)
    xyz = np.asarray(cloud.points)
    if len(xyz) < 1000 or not np.isfinite(xyz).all():
        raise ValueError('Insufficient finite multi-view map points')
    if not o3d.io.write_point_cloud(str(output / 'map.ply'), cloud):
        raise OSError('Could not write map.ply')
    report.update(exported_points=len(xyz), voxel_size_m=voxel_size,
                  bounds_min_m=xyz.min(0).tolist(), bounds_max_m=xyz.max(0).tolist())
    from scipy.spatial.transform import Rotation
    import csv
    with (output / 'keyframes.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['index', 'source_index', 'timestamp_ns', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        for index, pose in zip(indices, poses):
            row = rows[index]
            writer.writerow([index, row['source_index'], row['timestamp_ns'], *pose[:3, 3],
                             *Rotation.from_matrix(pose[:3, :3]).as_quat()])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sample = np.arange(0, len(xyz), max(1, len(xyz)//150000))
    colors = np.asarray(cloud.colors)
    trajectory = np.genfromtxt(output / 'trajectory.csv', delimiter=',', names=True)
    centers = np.column_stack([trajectory[k] for k in ['x', 'y', 'z']])
    report['trajectory_length_m'] = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
    report['camera_extent_m'] = np.ptp(centers, axis=0).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, dimensions, title in zip(axes, [(0, 2), (0, 1)], ['Map view: x/z', 'Map view: x/y']):
        a, b = dimensions
        ax.scatter(xyz[sample, a], xyz[sample, b], c=colors[sample], s=.6, rasterized=True)
        ax.plot(centers[:, a], centers[:, b], color='crimson', lw=1, label='Camera trajectory')
        ax.scatter(centers[0, a], centers[0, b], color='blue', s=15, label='Start')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('xyz'[a] + ', m'); ax.set_ylabel('xyz'[b] + ', m')
        ax.set_title(title); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(output / 'map_preview.png', dpi=150); plt.close(fig)
    write_json(output / 'validation.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def export_map(output, *, voxel_size=.01, filter_count=3):
    output = Path(output).resolve()
    artifacts = ['map.ply', 'map_preview.png', 'validation.json', 'keyframes.csv', 'validation_failed.json']
    if any((output / name).exists() for name in artifacts):
        raise FileExistsError('Refusing to overwrite exported artifacts; use a fresh mapping output')
    report_path = output / 'run_report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    try:
        validation = _export_map(output, voxel_size=voxel_size, filter_count=filter_count)
    except BaseException as exc:
        if report:
            report.update(status='export_failed', export_status='failed', export_error=f'{type(exc).__name__}: {exc}')
            write_json(report_path, report)
        raise
    if report:
        report.update(status='complete', export_status='complete')
        write_json(report_path, report)
    return validation
