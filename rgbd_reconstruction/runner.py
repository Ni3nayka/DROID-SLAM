"""Build a new RGB-D map using the unchanged DROID mapping core."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_frame(directory, row, intrinsics, with_depth=True):
    image = cv2.imread(str(directory / row['rgb']))
    if image is None:
        raise ValueError(f"Cannot decode prepared RGB: {row['rgb']}")
    depth = None
    if with_depth and row.get('depth'):
        array = np.load(directory / row['depth'], allow_pickle=False)
        if array.dtype != np.float32 or array.shape != image.shape[:2] or not np.isfinite(array).all() or (array < 0).any():
            raise ValueError(f"Invalid prepared metric depth: {row['depth']}")
        depth = torch.from_numpy(np.ascontiguousarray(array))
    image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None]
    return row['index'], image, depth, torch.tensor(intrinsics, dtype=torch.float32)


def save_map(video, path):
    count = video.counter.value
    blob = {key: getattr(video, attr)[:count].detach().cpu().clone() for key, attr in
            [('tstamps', 'tstamp'), ('images', 'images'), ('disps', 'disps_up'),
             ('poses', 'poses'), ('intrinsics', 'intrinsics')]}
    if count < 8 or not all(torch.isfinite(value).all() for value in blob.values()):
        raise ValueError('Reconstruction has insufficient keyframes or non-finite values')
    temporary = path.with_suffix('.tmp')
    torch.save(blob, temporary)
    temporary.replace(path)
    return count


def validate_sensor_associations(video, rows):
    """Never accept old depth from a reused keyframe slot as a new measurement."""
    n = video.counter.value
    sensor = video.disps_sens[:n]
    active = (sensor > 0).flatten(1).any(1)
    allowed = {row['index'] for row in rows if row.get('depth')}
    actual = set(video.tstamp[:n][active].int().cpu().tolist())
    if not actual <= allowed:
        raise ValueError('Stale sensor depth is associated with an RGB-only frame')
    return int(active.sum().item())


def validate_sensor_values(sensor, stamps, rows, prepared):
    """Verify exact observation identity, including pairs where both have depth."""
    if not torch.equal(stamps, stamps.round()) or len(set(stamps.int().tolist())) != len(stamps):
        raise ValueError('Noninteger or duplicate keyframe indices')
    if sensor.shape[0] != len(stamps) or not torch.isfinite(sensor).all() or (sensor < 0).any():
        raise ValueError('Invalid sensor constraint dimensions or range')
    active = (sensor > 0).flatten(1).any(1)
    for i, index in enumerate(stamps.int().tolist()):
        if not 0 <= index < len(rows):
            raise ValueError('Sensor keyframe index outside selected frames')
        row = rows[index]
        expected = torch.zeros_like(sensor[i])
        if row.get('depth'):
            depth = torch.from_numpy(np.load(Path(prepared) / row['depth'], allow_pickle=False))[3::8, 3::8]
            expected = torch.where(depth > 0, depth.reciprocal(), torch.zeros_like(depth))
        if expected.shape != sensor[i].shape or not torch.allclose(sensor[i], expected, rtol=1e-5, atol=1e-6):
            raise ValueError(f'Sensor constraint differs from actual depth observation for frame {index}')
    return int(active.sum())


def run_mapping(prepared, output, weights, *, buffer=512, max_frames=None, anchor_step=8):
    prepared, output, weights = Path(prepared).resolve(), Path(output).resolve(), Path(weights).resolve()
    if not weights.is_file():
        raise ValueError(f'Model weights not found: {weights}')
    if buffer < 32 or anchor_step < 1 or (max_frames is not None and max_frames < 8):
        raise ValueError('Require buffer >= 32, anchor_step >= 1, max_frames >= 8')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing output directory: {output}')
    manifest = json.loads((prepared / 'manifest.json').read_text())
    rows = manifest['images'][:max_frames]
    if len(rows) < 8 or not any(row.get('depth') for row in rows):
        raise ValueError('Need at least 8 RGB frames and synchronized depth')
    if [row['index'] for row in rows] != list(range(len(rows))):
        raise ValueError('Prepared DROID indices must be consecutive, starting at zero')
    if not torch.cuda.is_available():
        raise RuntimeError('DROID mapping requires a CUDA-capable PyTorch environment')
    output.mkdir(parents=True)
    started = time.monotonic()
    report = {'status': 'running', 'prepared': str(prepared), 'weights': str(weights),
              'mode': 'RGB-D', 'processed_rgb_count': len(rows), 'buffer': buffer,
              'anchor_step': anchor_step, 'trajectory_convention': 'camera-to-world, quaternion xyzw',
              'units': 'meters', 'note': 'Wheel odometry, LiDAR and IMU are not fused.'}
    write_json(output / 'run_report.json', report)
    try:
        sys.path.insert(0, str(ROOT / 'droid_slam'))
        from droid import Droid
        torch.multiprocessing.set_start_method('spawn', force=True)
        torch.set_num_threads(8)
        cv2.setNumThreads(2)
        first = read_frame(prepared, rows[0], manifest['intrinsics'])
        config = argparse.Namespace(weights=str(weights), buffer=buffer, image_size=list(first[1].shape[-2:]),
            disable_vis=True, beta=.5, filter_thresh=2., warmup=8, keyframe_thresh=3.5,
            frontend_thresh=16., frontend_window=25, frontend_radius=2, frontend_nms=1,
            backend_thresh=28., backend_radius=2, backend_nms=2, upsample=True,
            stereo=False, motion_damping=.5)
        report['config'] = vars(config)
        calibration = manifest.get('calibration_snapshot')
        if calibration is None:
            calibration = json.loads(Path(manifest['calibration']).read_text())
        write_json(output / 'calibration.json', calibration)
        droid = Droid(config)
        # Preserve a bounded, spaced subset of sensor observations. Other RGB-D
        # frames still use their measurements whenever the normal filter admits
        # them; do not turn every sensor frame into a mandatory keyframe.
        depth_rows = [row for row in rows if row.get('depth')]
        usable_depth_rows = [row for row in depth_rows
            if (np.load(prepared / row['depth'], mmap_mode='r', allow_pickle=False)[3::8, 3::8] > 0).any()]
        if not usable_depth_rows:
            raise ValueError('No positive depth measurements at DROID sampling locations')
        anchors = {row['index'] for row in usable_depth_rows[::anchor_step]}
        with (output / 'tracking.csv').open('w', buffering=1) as stream:
            writer = csv.writer(stream)
            writer.writerow(['index', 'source_index', 'timestamp_ns', 'has_depth', 'keyframes', 'sensor_keyframes', 'elapsed_sec'])
            for j, row in enumerate(rows):
                n = droid.video.counter.value
                if n >= buffer - 17:
                    raise RuntimeError('Keyframe buffer full; increase --buffer or use a larger --stride/--anchor-step')
                t, image, depth, intrinsics = read_frame(prepared, row, manifest['intrinsics'])
                droid.video.disps_sens[n].zero_()
                old_filter, old_remove = droid.filterx.thresh, droid.frontend.keyframe_thresh
                if t in anchors:
                    droid.filterx.thresh = -1.
                removal_index = droid.frontend.t1 - 2
                if droid.frontend.is_initialized and removal_index >= 0:
                    if int(droid.video.tstamp[removal_index].item()) in anchors:
                        droid.frontend.keyframe_thresh = 0.
                try:
                    droid.track(t, image, depth=depth, intrinsics=intrinsics)
                finally:
                    droid.filterx.thresh, droid.frontend.keyframe_thresh = old_filter, old_remove
                sensor_count = validate_sensor_associations(droid.video, rows)
                writer.writerow([t, row['source_index'], row['timestamp_ns'], int(depth is not None),
                                 droid.video.counter.value, sensor_count, time.monotonic() - started])
                if j % 25 == 0 or j == len(rows) - 1:
                    print(f'Track {j+1}/{len(rows)}; keyframes={droid.video.counter.value}; sensor={sensor_count}', flush=True)
        if not droid.frontend.is_initialized:
            raise RuntimeError('Insufficient camera motion to initialize SLAM')
        save_map(droid.video, output / 'tracking_checkpoint.pth')
        print('Global RGB-D optimization and trajectory filling...', flush=True)
        n = droid.video.counter.value
        droid.video.disps_sens[n:n+16].zero_()
        def image_stream():
            for row in rows:
                t, image, _, intrinsics = read_frame(prepared, row, manifest['intrinsics'], False)
                yield t, image, intrinsics
        trajectory = droid.terminate(image_stream())
        if trajectory.shape != (len(rows), 7) or not np.isfinite(trajectory).all():
            raise ValueError('Invalid filled camera trajectory')
        sensor_count = validate_sensor_associations(droid.video, rows)
        if sensor_count == 0:
            raise ValueError('No real depth measurements survived in the map')
        n = save_map(droid.video, output / 'reconstruction.pth')
        sensor = droid.video.disps_sens[:n].detach().cpu().clone()
        stamps = droid.video.tstamp[:n].detach().cpu().clone()
        validate_sensor_values(sensor, stamps, rows, prepared)
        retained = set(stamps[(sensor > 0).flatten(1).any(1)].int().tolist())
        if not anchors <= retained:
            raise ValueError(f'Protected depth anchors were lost: {sorted(anchors-retained)}')
        torch.save(sensor, output / 'sensor_inverse_depths.pth')
        write_json(output / 'selected_frames.json', rows)
        with (output / 'trajectory.csv').open('w') as stream, (output / 'trajectory.tum').open('w') as tum:
            writer = csv.writer(stream)
            writer.writerow(['index', 'source_index', 'timestamp_ns', 'time_sec', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
            for row, pose in zip(rows, trajectory):
                writer.writerow([row['index'], row['source_index'], row['timestamp_ns'],
                                 (row['timestamp_ns'] - rows[0]['timestamp_ns']) / 1e9, *pose.tolist()])
                sec, ns = divmod(row['timestamp_ns'], 10**9)
                tum.write(f'{sec}.{ns:09d} ' + ' '.join(f'{v:.9f}' for v in pose) + '\n')
        report.update(status='mapped', mapping_status='complete', keyframes=n, sensor_keyframes=sensor_count,
                      processed_depth_count=len(depth_rows), protected_anchor_count=len(anchors),
                      usable_depth_count=len(usable_depth_rows),
                      elapsed_sec=time.monotonic()-started)
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_sec=time.monotonic()-started)
        raise
    finally:
        write_json(output / 'run_report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report
