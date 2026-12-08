"""Offline, auditable pose refinement and surface fusion of an existing map.

This does not change DROID's online optimizer. Sensor depths and the input map
are immutable; corrected SE(3) keyframe poses and a TSDF cloud are saved apart.
"""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from .runner import write_json, validate_sensor_values


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def camera_matrices(blob):
    """Convert stored world-to-camera xyz/xyzw to camera-to-world matrices."""
    poses = np.asarray(blob['poses'], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7 or not np.isfinite(poses).all():
        raise ValueError('Invalid world-to-camera poses')
    matrices = np.tile(np.eye(4), (len(poses), 1, 1))
    matrices[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix().transpose(0, 2, 1)
    matrices[:, :3, 3] = -np.einsum('nij,nj->ni', matrices[:, :3, :3], poses[:, :3])
    return matrices


def stored_poses(c2w):
    matrices = np.linalg.inv(c2w)
    return torch.from_numpy(np.column_stack((matrices[:, :3, 3],
        Rotation.from_matrix(matrices[:, :3, :3]).as_quat())).astype(np.float32))


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def split_edges(edges):
    """Keep a deterministic subset of verified pairs out of pose optimization."""
    if len(edges) < 5:
        return (edges[:-1], edges[-1:]) if len(edges) >= 2 else (edges, [])
    holdout = [edge for i, edge in enumerate(edges) if i % 5 == 4]
    train = [edge for i, edge in enumerate(edges) if i % 5 != 4]
    return train, holdout


def edge_errors(c2w, edges):
    translations, rotations = [], []
    for edge in edges:
        predicted = np.linalg.inv(c2w[edge['j']]) @ c2w[edge['i']]
        error = np.linalg.inv(edge['transform']) @ predicted
        translations.append(np.linalg.norm(error[:3, 3]))
        rotations.append(np.degrees(Rotation.from_matrix(error[:3, :3]).magnitude()))
    return {'pairs': len(edges),
            'translation_median_m': float(np.median(translations)) if translations else None,
            'rotation_median_deg': float(np.median(rotations)) if rotations else None,
            'translation_p90_m': float(np.percentile(translations, 90)) if translations else None}


def floor_overlap_metrics(blob, prepared, rows, c2w, observations, reference):
    """Compare early/late observed floor patches in a common fixed coordinate grid.

    This is internal consistency, not known physical point correspondence or GT.
    Only raw depth points close to independently fitted local planes are used.
    """
    normal = np.asarray(reference['normal_world'], dtype=float)
    normal /= np.linalg.norm(normal)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = np.cross(normal, axis); tangent /= np.linalg.norm(tangent)
    other = np.cross(normal, tangent)
    times = np.array([rows[int(t)]['timestamp_ns'] for t in blob['tstamps']])
    seconds = (times - times[0]) / 1e9
    early_end, late_start = min(30., seconds[-1] * .2), min(60., seconds[-1] * .5)
    groups = [{}, {}]
    for obs in observations:
        i = int(obs['index'])
        group = 0 if seconds[i] < early_end else (1 if seconds[i] >= late_start else -1)
        if group < 0:
            continue
        row = rows[int(blob['tstamps'][i])]
        if not row.get('depth'):
            continue
        depth = np.load(Path(prepared) / row['depth'], allow_pickle=False)
        h, w = depth.shape
        y, x = np.mgrid[int(h * .63):h:4, int(w * .1):int(w * .9):4]
        z = depth[y, x].ravel()
        fx, fy, cx, cy = np.asarray(blob['intrinsics'][i]) * 8.
        points = np.column_stack(((x.ravel()-cx)*z/fx, (y.ravel()-cy)*z/fy, z))
        mask = (z > .3) & (z < 8.) & (np.abs(points @ np.asarray(obs['normal_camera']) + obs['offset_camera']) < .012)
        world = points[mask] @ c2w[i, :3, :3].T + c2w[i, :3, 3]
        cells = np.floor(np.column_stack((world @ tangent, world @ other)) / .05).astype(int)
        heights = world @ normal
        for cell, height in zip(map(tuple, cells), heights):
            groups[group].setdefault(cell, []).append(float(height))
    differences = [abs(np.median(groups[0][key]) - np.median(groups[1][key]))
                   for key in groups[0].keys() & groups[1].keys()
                   if len(groups[0][key]) >= 5 and len(groups[1][key]) >= 5]
    return {'overlap_cells': len(differences), 'cell_size_m': .05,
            'early_end_sec': early_end, 'late_start_sec': late_start,
            'layer_separation_median_m': float(np.median(differences)) if differences else None,
            'layer_separation_p90_m': float(np.percentile(differences, 90)) if differences else None,
            'note': 'Heuristic floor patches and estimated-map overlap; not ground truth.'}


def corrected_trajectory(source_csv, stamps, old_c2w, new_c2w):
    """Interpolate world corrections, overriding keyframe poses exactly.

    Dense poses between keyframes are interpolated corrections of the original
    filled trajectory, rather than a new DROID trajectory-filler optimization.
    """
    with Path(source_csv).open() as stream:
        source = list(csv.DictReader(stream))
    indices = np.array([int(row['index']) for row in source])
    stamps = np.asarray(stamps, dtype=float)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError('Need increasing keyframe indices')
    if (not len(indices) or not np.array_equal(indices, np.arange(len(indices)))
            or not set(stamps.astype(int)).issubset(set(indices))):
        raise ValueError('Source trajectory must cover consecutive frames and all keyframes')
    if np.any(np.diff([int(row['timestamp_ns']) for row in source]) <= 0):
        raise ValueError('Source trajectory timestamps must increase')
    corrections = new_c2w @ np.linalg.inv(old_c2w)
    bounded = np.clip(indices, stamps[0], stamps[-1])
    rotations = Slerp(stamps, Rotation.from_matrix(corrections[:, :3, :3]))(bounded).as_matrix()
    translations = np.column_stack([np.interp(bounded, stamps, corrections[:, k, 3]) for k in range(3)])
    keyframes = {int(stamp): matrix for stamp, matrix in zip(stamps, new_c2w)}
    result = []
    for row, index, rotation, translation in zip(source, indices, rotations, translations):
        old = np.eye(4)
        old[:3, :3] = Rotation.from_quat([float(row[k]) for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()
        old[:3, 3] = [float(row[k]) for k in ('x', 'y', 'z')]
        matrix = np.eye(4)
        matrix[:3, :3] = rotation @ old[:3, :3]
        matrix[:3, 3] = rotation @ old[:3, 3] + translation
        matrix = keyframes.get(int(index), matrix)
        values = [*matrix[:3, 3], *Rotation.from_matrix(matrix[:3, :3]).as_quat()]
        updated = dict(row)
        updated.update(zip(('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'), values))
        result.append(updated)
    return result


def _write_trajectories(work, stem, rows, stamps, c2w, dense):
    keys = ['index', 'source_index', 'timestamp_ns', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
    with (work / f'{stem}_keyframes.csv').open('w') as stream:
        writer = csv.writer(stream); writer.writerow(keys)
        for stamp, matrix in zip(stamps, c2w):
            row = rows[int(stamp)]
            writer.writerow([int(stamp), row['source_index'], row['timestamp_ns'],
                             *matrix[:3, 3], *Rotation.from_matrix(matrix[:3, :3]).as_quat()])
    with (work / f'{stem}_trajectory.csv').open('w') as stream, (work / f'{stem}_trajectory.tum').open('w') as tum:
        writer = csv.DictWriter(stream, fieldnames=list(dense[0])); writer.writeheader(); writer.writerows(dense)
        for row in dense:
            sec, ns = divmod(int(row['timestamp_ns']), 10**9)
            tum.write(f'{sec}.{ns:09d} ' + ' '.join(f'{float(row[k]):.9f}' for k in keys[3:]) + '\n')


def _preview(path, points, colors, old_c2w, new_c2w, normal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    normal = np.asarray(normal); normal = normal / np.linalg.norm(normal)
    axis = np.eye(3)[np.argmin(abs(normal))]
    a = np.cross(normal, axis); a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    sample = np.arange(0, len(points), max(1, len(points) // 150000))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, u, v, title in zip(axes, [a, a], [b, normal], ['Ground view', 'Side view (estimated vertical)']):
        ax.scatter(points[sample] @ u, points[sample] @ v, c=colors[sample], s=.5, rasterized=True)
        for poses, color, label in [(old_c2w, 'orange', 'Original trajectory'), (new_c2w, 'crimson', 'Refined trajectory')]:
            ax.plot(poses[:, :3, 3] @ u, poses[:, :3, 3] @ v, color=color, lw=1, label=label)
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=.2); ax.legend(); ax.set_title(title)
        ax.set_xlabel('m'); ax.set_ylabel('m')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def refine_reconstruction(source, prepared, output, *, voxel_size=.008,
                          sdf_trunc=.03, max_candidates=220, max_edges=24):
    from .refinement_geometry import estimate_floor_observations, optimize_poses
    from .revisit import find_revisit_edges
    from .fusion import integrate_tsdf
    import open3d as o3d

    source, prepared, output = map(lambda p: Path(p).resolve(), (source, prepared, output))
    if output.suffix != '.pth' or source == output:
        raise ValueError('Choose a new .pth output path')
    if (not np.isfinite([voxel_size, sdf_trunc]).all() or not 0 < voxel_size < sdf_trunc < 8.
            or max_candidates < 1 or max_edges < 1):
        raise ValueError('Require positive candidate/edge counts and 0 < voxel < truncation < 8m')
    stem, parent = output.stem, output.parent
    suffixes = ['.pth', '.ply', '_mesh.ply', '_preview.png', '_report.json',
                '_keyframes.csv', '_trajectory.csv', '_trajectory.tum']
    if any((parent / f'{stem}{suffix}').exists() for suffix in suffixes):
        raise FileExistsError('Refusing to overwrite previous refinement outputs')
    work = parent / f'{stem}_audit'
    work.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {'status': 'running', 'source': str(source), 'prepared': str(prepared),
              'output': str(output), 'units': 'meters',
              'mode': 'Offline soft SE(3) pose refinement, verified RGB-D revisits, TSDF',
              'configuration': {'voxel_size_m': voxel_size, 'sdf_trunc_m': sdf_trunc,
                                'max_revisit_candidates': max_candidates, 'max_revisit_edges': max_edges},
              'note': 'Internal consistency checks, not ground-truth accuracy. No LiDAR, IMU or wheel odometry.'}
    protected = [source, source.parent / 'sensor_inverse_depths.pth', source.parent / 'selected_frames.json',
                 source.parent / 'trajectory.csv', prepared / 'manifest.json']
    root = Path(__file__).resolve().parents[1]
    protected += [p for p in (root / 'run.md', root / '.gitignore') if p.exists()]
    hashes = {str(path): digest(path) for path in protected}
    report['source_sha256'] = hashes[str(source)]
    write_json(work / 'input_hashes.json', hashes)
    write_json(work / 'report.json', report)
    try:
        blob = torch.load(source, map_location='cpu', weights_only=True)
        rows = json.loads((source.parent / 'selected_frames.json').read_text())
        manifest = json.loads((prepared / 'manifest.json').read_text())
        if rows != manifest['images'][:len(rows)]:
            raise ValueError('Selected frames do not match prepared manifest')
        raw_paths = {str(prepared / row[key]) for row in rows for key in ('rgb', 'depth') if row.get(key)}
        raw_hashes = {path: digest(path) for path in sorted(raw_paths)}
        write_json(work / 'prepared_file_hashes.json', raw_hashes)
        n = len(blob['tstamps'])
        stamps = blob['tstamps'].numpy()
        if n < 8 or not np.isfinite(stamps).all() or np.any(stamps != np.rint(stamps)) or np.any(np.diff(stamps) <= 0):
            raise ValueError('Invalid keyframe indices')
        if stamps[0] < 0 or stamps[-1] >= len(rows):
            raise ValueError('Keyframe outside selected frames')
        for name in ('disps', 'poses', 'intrinsics'):
            if not torch.isfinite(blob[name]).all():
                raise ValueError(f'Non-finite {name}')
        if (blob['disps'] <= 0).any():
            raise ValueError('Nonpositive reconstructed inverse depths')
        sensor = torch.load(source.parent / 'sensor_inverse_depths.pth', map_location='cpu', weights_only=True)
        sensor_count = validate_sensor_values(sensor, blob['tstamps'], rows, prepared)
        original = camera_matrices(blob)
        print('Estimating sensor floor observations...', flush=True)
        observations, reference, floor_report = estimate_floor_observations(blob, prepared, rows)
        write_json(work / 'floor_observations.json', _jsonable({'observations': observations, 'reference': reference, 'report': floor_report}))
        if len(observations) < max(8, n // 10):
            raise ValueError('Insufficient confident floor observations for soft refinement')
        print(f'Soft pose refinement with {len(observations)} floor observations...', flush=True)
        preliminary, first_report = optimize_poses(original, observations, reference, [])
        np.save(work / 'preliminary_c2w.npy', preliminary)
        write_json(work / 'preliminary_optimization.json', _jsonable(first_report))
        if not first_report.get('success'):
            raise ValueError('Preliminary pose optimization did not converge; inspect audit report')
        print('Finding and verifying nonadjacent RGB-D revisits...', flush=True)
        edges, revisit_report = find_revisit_edges(blob, prepared, rows, preliminary,
                                                   max_candidates=max_candidates, max_edges=max_edges)
        train, holdout = split_edges(edges)
        write_json(work / 'revisit_edges.json', _jsonable({'edges': edges, 'heldout_pairs': [[e['i'], e['j']] for e in holdout], 'report': revisit_report}))
        if not train:
            raise ValueError('No verified revisit edges; refusing to label all three stages complete')
        print(f'Joint soft refinement with {len(train)} revisit edges ({len(holdout)} held out)...', flush=True)
        corrected, final_report = optimize_poses(original, observations, reference, train)
        write_json(work / 'final_optimization.json', _jsonable(final_report))
        if not final_report.get('success'):
            raise ValueError('Joint pose optimization did not converge; inspect audit report')
        np.save(work / 'corrected_c2w.npy', corrected)
        before = floor_overlap_metrics(blob, prepared, rows, original, observations, reference)
        after = floor_overlap_metrics(blob, prepared, rows, corrected, observations, reference)
        if not np.isfinite(corrected).all() or not np.allclose(corrected[0], original[0], atol=1e-8):
            raise ValueError('Invalid refined poses or changed fixed gauge')
        if after['layer_separation_median_m'] is None or before['layer_separation_median_m'] is None:
            raise ValueError('Insufficient overlapping floor patches to validate refinement')
        if after['layer_separation_median_m'] >= before['layer_separation_median_m']:
            raise ValueError('Refinement did not improve floor overlap')
        held_before, held_after = edge_errors(original, holdout), edge_errors(corrected, holdout)
        if holdout and held_after['translation_median_m'] > max(.05, 1.25 * held_before['translation_median_m']):
            raise ValueError('Held-out revisit geometry degraded')
        if holdout and held_after['rotation_median_deg'] > max(2., 1.25 * held_before['rotation_median_deg']):
            raise ValueError('Held-out revisit rotation consistency degraded')
        print('Integrating registered measured RGB-D into TSDF...', flush=True)
        points, colors, mesh, fusion_report = integrate_tsdf(blob, prepared, rows, corrected,
            voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_sampling_stride=2)
        if len(points) < 1000 or not np.isfinite(points).all() or not np.isfinite(colors).all():
            raise ValueError('Invalid or insufficient TSDF surface')
        refined = dict(blob)
        refined['poses'] = stored_poses(corrected)
        refined['fused_points'] = torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32))
        refined['fused_colors'] = torch.from_numpy(np.ascontiguousarray(colors, dtype=np.float32))
        refined['fusion_metadata'] = _jsonable({'schema_version': 1, 'source_sha256': hashes[str(source)],
            'method': 'soft_floor_verified_revisits_tsdf', 'fusion': fusion_report,
            'pose_convention': 'world-to-camera xyz xyzw; fused points in same world frame'})
        torch.save(refined, work / output.name)
        saved = torch.load(work / output.name, map_location='cpu', weights_only=True)
        for key in ('tstamps', 'images', 'intrinsics', 'disps'):
            if not torch.equal(saved[key], blob[key]):
                raise ValueError(f'Unexpected change to source {key}')
        if not np.allclose(camera_matrices(saved), corrected, atol=1e-6):
            raise ValueError('Saved pose convention round-trip failed')
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        cloud.colors = o3d.utility.Vector3dVector(colors)
        if not o3d.io.write_point_cloud(str(work / f'{stem}.ply'), cloud):
            raise OSError('Could not export fused cloud')
        if mesh is None or not len(mesh.triangles) or not o3d.io.write_triangle_mesh(str(work / f'{stem}_mesh.ply'), mesh):
            raise OSError('Could not export TSDF mesh')
        dense = corrected_trajectory(source.parent / 'trajectory.csv', stamps, original, corrected)
        if len(dense) != len(rows) or any(int(a['timestamp_ns']) != b['timestamp_ns'] or int(a['source_index']) != b['source_index'] for a, b in zip(dense, rows)):
            raise ValueError('Source trajectory frame identity does not match prepared frames')
        _write_trajectories(work, stem, rows, stamps, corrected, dense)
        _preview(work / f'{stem}_preview.png', points, colors, original, corrected, reference['normal_world'])
        changed = [path for path, value in hashes.items() if digest(path) != value]
        if changed:
            raise ValueError(f'Protected input changed: {changed}')
        if any(digest(path) != value for path, value in raw_hashes.items()):
            raise ValueError('Prepared RGB-D file changed during refinement')
        report.update(status='complete', elapsed_sec=time.monotonic()-started,
            keyframes=n, sensor_keyframes=sensor_count, floor_observations=floor_report,
            preliminary_optimization=first_report, final_optimization=final_report,
            verified_revisit_edges=len(edges), optimized_revisit_edges=len(train),
            heldout_revisit_edges=len(holdout), heldout_before=held_before, heldout_after=held_after,
            floor_before=before, floor_after=after, fusion=fusion_report,
            source_arrays_unchanged=True, protected_input_hashes_unchanged=True,
            prepared_file_hashes_unchanged=True, prepared_file_count=len(raw_hashes),
            dense_trajectory_method='Interpolated world corrections; keyframe poses set exactly to corrected PTH poses',
            bounds_min_m=points.min(axis=0).tolist(), bounds_max_m=points.max(axis=0).tolist())
        write_json(work / f'{stem}_report.json', _jsonable(report))
        write_json(work / 'report.json', _jsonable(report))
        # Publish only a fully built and validated set; original files are untouched.
        for suffix in suffixes:
            staged = work / f'{stem}{suffix}'
            if not staged.is_file():
                raise FileNotFoundError(staged)
        # Hard links fail rather than overwrite if a target appears concurrently.
        # Keep the requested PTH and success report last; roll back this attempt's
        # published names on an ordinary exception. Audit retains every artifact.
        published = []
        publication_order = [s for s in suffixes if s not in ('.pth', '_report.json')] + ['.pth', '_report.json']
        try:
            for suffix in publication_order:
                staged, target = work / f'{stem}{suffix}', parent / f'{stem}{suffix}'
                target.hardlink_to(staged)
                published.append(target)
        except BaseException:
            for path in reversed(published):
                path.unlink()
            raise
        try:
            print(json.dumps(_jsonable(report), indent=2, allow_nan=False), flush=True)
        except BrokenPipeError:
            pass  # Artifacts were already published successfully.
        return report
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_sec=time.monotonic()-started)
        write_json(work / 'report.json', _jsonable(report))
        raise
