"""Export floor-aligned static Nav2 maps without modifying input artifacts."""
from dataclasses import asdict, dataclass, fields
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import yaml


@dataclass(frozen=True)
class ExportConfig:
    resolution: float = .05
    min_obstacle_height: float = .05
    robot_height: float = .30
    min_free_views: int = 2
    depth_margin: float = .02
    depth_relative_margin: float = .01
    padding: float = .20
    max_depth: float = 8.
    temporal_filter: bool = True
    source_frame: str = 'droid_map'
    target_frame: str = 'map'

    def __post_init__(self):
        numeric = [self.resolution, self.min_obstacle_height, self.robot_height,
                   self.depth_margin, self.depth_relative_margin, self.padding, self.max_depth]
        if not np.isfinite(numeric).all():
            raise ValueError('Export distances must be finite')
        if not 0 <= self.min_obstacle_height < self.robot_height or self.resolution <= 0 or self.max_depth <= 0:
            raise ValueError('Require positive resolution/range and 0 <= min_obstacle_height < robot_height')
        if min(self.depth_margin, self.depth_relative_margin, self.padding) < 0:
            raise ValueError('Margins and padding must be nonnegative')
        if isinstance(self.min_free_views, bool) or not isinstance(self.min_free_views, int) or self.min_free_views < 2:
            raise ValueError('min_free_views must be an integer >= 2')
        if not isinstance(self.temporal_filter, bool):
            raise ValueError('temporal_filter must be boolean')
        if (not self.source_frame or not self.target_frame or self.source_frame == self.target_frame
                or not isinstance(self.source_frame, str) or not isinstance(self.target_frame, str)):
            raise ValueError('Choose distinct, nonempty source_frame and target_frame names')


def load_config(path=None, **overrides):
    values = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text())
        if not isinstance(values, dict):
            raise ValueError('Expected a YAML dictionary for map export config')
    unknown = set(values) - {f.name for f in fields(ExportConfig)}
    if unknown:
        raise ValueError(f'Unknown export settings: {sorted(unknown)}')
    values.update({key: value for key, value in overrides.items() if value is not None})
    return ExportConfig(**values)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(path, data):
    Path(path).write_text(json.dumps(jsonable(data), indent=2, allow_nan=False) + '\n')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_resolution(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / 'map.yaml'
    data = yaml.safe_load(path.read_text())
    value = data.get('resolution') if isinstance(data, dict) else None
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or value <= 0:
        raise ValueError('Reference map YAML needs a positive resolution in meters per cell')
    return float(value), {'path': str(path), 'sha256': sha256(path), 'resolution': float(value)}


def save_nav2_map(directory, grid, resolution, origin_xy):
    """PGM row zero is top; OccupancyGrid/our array row zero is bottom."""
    directory = Path(directory)
    grid = np.asarray(grid)
    if grid.ndim != 2 or not grid.size or not np.isin(grid, [-1, 0, 100]).all():
        raise ValueError('Expected nonempty trinary -1/0/100 occupancy array')
    if not np.isfinite([resolution, *origin_xy]).all() or resolution <= 0 or len(origin_xy) != 2:
        raise ValueError('Invalid map geometry')
    image = np.full(grid.shape, 205, dtype=np.uint8)
    image[grid == 0] = 254
    image[grid == 100] = 0
    h, w = grid.shape
    with (directory / 'map.pgm').open('wb') as stream:
        stream.write(f'P5\n{w} {h}\n255\n'.encode('ascii'))
        stream.write(np.flipud(image).tobytes())
    info = {'image': 'map.pgm', 'mode': 'trinary', 'resolution': float(resolution),
            'origin': [float(origin_xy[0]), float(origin_xy[1]), 0.0],
            'negate': 0, 'occupied_thresh': .65, 'free_thresh': .196}
    (directory / 'map.yaml').write_text(yaml.safe_dump(info, sort_keys=False))
    np.save(directory / 'occupancy.npy', grid.astype(np.int8), allow_pickle=False)
    return info


def transform_points(points, transform):
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


def _preview(path, grid, origin, resolution, centers):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    # Unknown gray, free white, occupied black; exact same grid as saved PGM.
    display = np.where(grid == -1, 0, np.where(grid == 0, 1, 2))
    extent = [origin[0], origin[0]+grid.shape[1]*resolution,
              origin[1], origin[1]+grid.shape[0]*resolution]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(display, origin='lower', extent=extent, interpolation='nearest',
              cmap=ListedColormap(['#cdcdcd', '#fefefe', '#000000']),
              norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3))
    ax.plot(centers[:, 0], centers[:, 1], color='crimson', lw=1, label='Mapping camera trajectory')
    ax.scatter(*centers[0, :2], color='limegreen', edgecolor='black', s=45, label='Start')
    ax.set_aspect('equal'); ax.set_xlabel('map X, m'); ax.set_ylabel('map Y, m')
    ax.set_title(f'Nav2 occupancy map ({resolution:g} m/cell)'); ax.legend(); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def export_map2d(reconstruction, output, config=ExportConfig(), *, prepared=None,
                 floor_path=None, assume_metric=False, resolution_reference=None):
    from .geometry import load_reconstruction, discover_inputs, find_floor, iter_depth_frames
    from .evidence import OccupancyBuilder

    source, output = Path(reconstruction).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing output: {output}')
    work = output.with_name(output.name + '.working')
    if work.exists():
        raise FileExistsError(f'An earlier attempt remains at {work}; choose a fresh output')
    work.mkdir(parents=True)
    started = time.monotonic()
    report = {'status': 'running', 'source': str(source), 'output': str(output), 'units': 'meters',
              'config': asdict(config), 'resolution_reference': resolution_reference,
              'note': 'Observed, discretized clearance evidence; not ground-truth collision certification.'}
    save_json(work / 'report.json', report)
    try:
        source_hash = sha256(source)
        blob, c2w, input_report = load_reconstruction(source, assume_metric=assume_metric)
        inputs = discover_inputs(source, prepared=prepared, floor_path=floor_path, blob=blob)
        frame, floor_report = find_floor(blob, c2w, inputs.get('floor_reference'),
                                         prepared=inputs.get('prepared'), rows=inputs.get('rows'))
        transform = np.asarray(frame['T_map_from_droid'], dtype=np.float64)
        centers = transform_points(c2w[:, :3, 3], transform)
        if 'fused_points' in blob:
            points = np.asarray(blob['fused_points'], dtype=np.float64)
            obstacle_source = 'Stored fused measured-depth TSDF surface'
        else:
            # Use estimated points only as occupied evidence. Their rays are
            # never automatically promoted to measured free-space evidence.
            point_sets = []
            for i, disp in enumerate(np.asarray(blob['disps'])):
                sampled = disp[::4, ::4]
                v, u = np.mgrid[:disp.shape[0]:4, :disp.shape[1]:4]
                valid = np.isfinite(sampled) & (sampled > 0)
                z = 1. / sampled[valid]
                valid_range = (z > 0) & (z <= config.max_depth)
                u, v, z = u[valid][valid_range], v[valid][valid_range], z[valid_range]
                if not len(z):
                    continue
                fx, fy, cx, cy = 8.*np.asarray(blob['intrinsics'][i])
                p = np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z))
                point_sets.append(transform_points(p, c2w[i]))
            if not point_sets:
                raise ValueError('No valid estimated depth points within max_depth')
            points = np.concatenate(point_sets)
            obstacle_source = 'Estimated DROID surface (not measured raw depth)'
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('No finite 3D surface points for occupancy projection')
        mapped = transform_points(points, transform)
        near_floor = (mapped[:, 2] >= -.05) & (mapped[:, 2] <= config.robot_height+1e-7)
        footprint = np.concatenate((mapped[near_floor, :2], centers[:, :2]))
        if not len(footprint):
            raise ValueError('No supported map bounds')
        low = np.floor((footprint.min(axis=0)-config.padding)/config.resolution)*config.resolution
        high = np.ceil((footprint.max(axis=0)+config.padding)/config.resolution)*config.resolution
        builder = OccupancyBuilder([*low, *high], resolution=config.resolution,
            min_obstacle_height=config.min_obstacle_height, robot_height=config.robot_height,
            min_free_views=config.min_free_views, depth_margin=config.depth_margin,
            depth_relative_margin=config.depth_relative_margin)
        builder.add_obstacle_points(mapped)
        depths = iter_depth_frames(blob, c2w, inputs.get('prepared'), inputs.get('rows'),
                                   pixel_stride=1, max_depth=config.max_depth,
                                   temporal_filter=config.temporal_filter)
        measured = inputs.get('prepared') is not None and inputs.get('rows') is not None
        print(f'Projecting {len(points)} surface points; grid {builder.width}x{builder.height}, '
              f'resolution {config.resolution:g}m, obstacle band '
              f'{config.min_obstacle_height:g}..{config.robot_height:g}m', flush=True)
        depth_hashes = {}
        if measured:
            selected = np.asarray(blob['tstamps']).astype(int)
            for index in selected:
                row = inputs['rows'][index]
                if row.get('depth'):
                    path = Path(inputs['prepared']) / row['depth']
                    depth_hashes[str(path)] = sha256(path)
            for count, item in enumerate(depths, 1):
                fx, fy, cx, cy = item['intrinsic']
                intrinsic_matrix = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
                builder.add_depth(item['depth'], intrinsic_matrix, transform @ item['c2w'],
                                  frame_id=int(item['index']))
                if count % 25 == 0:
                    print(f'Visibility checked in {count} measured RGB-D keyframes', flush=True)
        else:
            depths.report.update(free_space_enabled=False,
                reason='No measured depth source; estimated depths are not used to clear space.')
        grid, evidence_report = builder.finalize()
        map_info = save_nav2_map(work, grid, config.resolution, builder.origin_xy)
        frame_info = {'schema_version': 1, 'source_frame': config.source_frame,
                      'target_frame': config.target_frame, **frame,
                      'transform_convention': f'p_target = T_map_from_droid @ p_source; TF parent {config.target_frame}, child {config.source_frame} uses this matrix'}
        save_json(work / 'frame_transform.json', frame_info)
        with (work / 'keyframes_map.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['keyframe', 'selected_index', 'camera_x', 'camera_y', 'camera_z', 'optical_heading_yaw'])
            for i, (stamp, center) in enumerate(zip(np.asarray(blob['tstamps']), centers)):
                forward = transform[:3, :3] @ c2w[i, :3, 2]
                writer.writerow([i, int(stamp), *center, float(np.arctan2(forward[1], forward[0]))])
        _preview(work / 'preview.png', grid, builder.origin_xy, config.resolution, centers)
        if sha256(source) != source_hash or any(sha256(path) != value for path, value in depth_hashes.items()):
            raise ValueError('Input changed during export')
        warnings = []
        if not np.any(grid == 100):
            warnings.append('No occupied cells in the requested height band; verify this is consistent with the scene.')
        if not measured:
            warnings.append('No measured depth source: free-space clearing disabled, unobserved cells remain unknown.')
        if not np.any(grid == 0):
            warnings.append('No cells have fully observed sampled robot-height clearance; map is not ready for free-space planning.')
        report.update(status='complete', elapsed_sec=time.monotonic()-started,
            source_sha256=source_hash, inputs=input_report, provenance=inputs.get('provenance'),
            floor=floor_report, surface_evidence=obstacle_source,
            measured_free_space_enabled=measured, depth=depths.report, evidence=evidence_report,
            map=map_info, warnings=warnings, source_unchanged=True, depth_inputs_unchanged=True,
            free_space_policy='Every height-bin center and its eight corners observed in front of measured depth in at least min_free_views distinct frames; occupied wins.',
            inflation='Not baked into the map. Configure robot footprint and inflation in Nav2 costmaps.')
        save_json(work / 'depth_input_hashes.json', depth_hashes)
        save_json(work / 'report.json', report)
        # A fresh directory is the publication unit; existing maps are untouched.
        if output.exists():
            raise FileExistsError(output)
        # Reserve the destination atomically. rename then only replaces the
        # empty directory created by this invocation, never an old map.
        output.mkdir(exist_ok=False)
        try:
            work.rename(output)
        except BaseException:
            output.rmdir()
            raise
        try:
            print(json.dumps(jsonable(report), indent=2, allow_nan=False), flush=True)
        except BrokenPipeError:
            pass
        return report
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_sec=time.monotonic()-started)
        save_json(work / 'report.json', report)
        raise
