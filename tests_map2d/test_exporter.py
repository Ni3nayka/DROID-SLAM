"""Export format and end-to-end measured RGB-D scene checks."""
import hashlib
import json

import cv2
import numpy as np
import pytest
import torch
import yaml

from map2d.exporter import ExportConfig, export_map2d, load_config, read_resolution, save_nav2_map


def test_nav2_image_rows_origin_and_three_states(tmp_path):
    grid = np.array([[100, 0, -1], [-1, 100, 0]], dtype=np.int8)
    metadata = save_nav2_map(tmp_path, grid, .05, [-1.25, 2.5])
    image = cv2.imread(str(tmp_path/'map.pgm'), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(image, [[205, 0, 254], [0, 254, 205]])
    assert metadata['origin'] == [-1.25, 2.5, 0.]
    assert metadata['resolution'] == .05
    probability = 1.-np.flipud(image)/255.
    decoded = np.full(grid.shape, -1, np.int8)
    decoded[probability < metadata['free_thresh']] = 0
    decoded[probability > metadata['occupied_thresh']] = 100
    np.testing.assert_array_equal(grid, decoded)


def test_config_defaults_and_resolution_only_reference(tmp_path):
    cfg = ExportConfig()
    assert (cfg.min_obstacle_height, cfg.robot_height, cfg.resolution) == (.05, .30, .05)
    reference = tmp_path/'map.yaml'
    reference.write_text('resolution: 0.05\norigin: [-9.392, -3.685, 0]\nimage: unrelated.pgm\n')
    before = reference.read_bytes()
    resolution, source = read_resolution(tmp_path)
    assert resolution == .05 and source['path'] == str(reference)
    assert reference.read_bytes() == before
    bad = tmp_path/'config.yaml'; bad.write_text('unknown_key: 4\n')
    with pytest.raises(ValueError, match='Unknown'):
        load_config(bad)
    for values in [dict(min_free_views=1), dict(robot_height=.04), dict(resolution=float('nan'))]:
        with pytest.raises(ValueError):
            ExportConfig(**values)


def scene(tmp_path, wall=True):
    source = tmp_path/'source'; source.mkdir()
    data = tmp_path/'prepared'; data.mkdir()
    n, h, w = 6, 64, 80
    K = np.array([80., 80., 40., 32.])
    v, u = np.mgrid[:h,:w]
    denominator = np.maximum(v-32., 1e-10)
    floor = .17*80/denominator
    floor[v <= 32] = 0
    if wall:
        depth = np.where((floor > 0) & (floor < 1.5), floor, 1.5).astype(np.float32)
    else:
        depth = np.where((floor >= .15) & (floor < 3.), floor, 0).astype(np.float32)
    depth[:2,:2] = 0
    rows = []
    image = np.zeros((h,w,3), np.uint8)
    for i in range(n):
        cv2.imwrite(str(data/f'{i}.png'), image)
        np.save(data/f'{i}.npy', depth)
        rows.append(dict(index=i,source_index=i,timestamp_ns=1_000_000_000+i*100_000_000,
                         rgb=f'{i}.png',depth=f'{i}.npy'))
    (data/'manifest.json').write_text(json.dumps(dict(images=rows,intrinsics=K.tolist(),image_size=[h,w])))
    (source/'selected_frames.json').write_text(json.dumps(rows))
    (source/'scene_report.json').write_text(json.dumps(dict(status='complete',prepared=str(data),keyframes=n,units='meters')))
    x,z = np.mgrid[-.9:.9:.025, .3:1.6:.025]
    points = np.column_stack([x.ravel(),np.full(x.size,.17),z.ravel()])
    if wall:
        x,y = np.mgrid[-.9:.9:.025,-.3:.17:.025]
        points = np.concatenate((points,np.column_stack([x.ravel(),y.ravel(),np.full(x.size,1.5)])))
    poses = torch.zeros(n,7); poses[:,6] = 1.; poses[:,0] = -torch.arange(n)*.02
    disparity = np.where(depth > 0,1./np.maximum(depth,1e-10),0)
    blob = dict(images=torch.from_numpy(np.repeat(image.transpose(2,0,1)[None],n,0)),
                tstamps=torch.arange(n).float(),intrinsics=torch.tensor(np.repeat((K/8)[None],n,0)).float(),
                poses=poses,disps=torch.from_numpy(np.repeat(disparity[None],n,0)),units='meters',
                fused_points=torch.tensor(points,dtype=torch.float32))
    path = source/'scene.pth'; torch.save(blob,path)
    return path,data


def test_auto_export_measured_scene_and_protect_inputs(tmp_path):
    path,data = scene(tmp_path)
    before = hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
    output = tmp_path/'export'
    report = export_map2d(path,output)
    assert report['status'] == 'complete'
    assert report['measured_free_space_enabled']
    assert report['depth']['yielded_keyframes'] == 6
    grid = np.load(output/'occupancy.npy')
    assert (grid == 100).any() and (grid == 0).any() and (grid == -1).any()
    assert report['provenance']['rgb_identity_verified_keyframes'] == 6
    transform = json.loads((output/'frame_transform.json').read_text())
    # The robust raw-depth fit includes a few wall/floor junction samples;
    # require millimetric recovery rather than an algebraically exact plane.
    np.testing.assert_allclose(np.array(transform['T_map_from_droid']) @ [0,0,0,1], [0,0,.17,1],atol=.001)
    assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest() == before
    with pytest.raises(FileExistsError):
        export_map2d(path,output)


def test_empty_floor_scene_exports_without_inventing_obstacles_or_clearance(tmp_path):
    path,data = scene(tmp_path,wall=False)
    report = export_map2d(path,tmp_path/'empty_export')
    assert report['status'] == 'complete'
    assert report['evidence']['occupied_cells'] == 0
    # A horizontal camera with measurements only below its optical axis has
    # not observed the robot's full 30cm height, so unknown is appropriate.
    assert report['evidence']['free_cells'] == 0
    assert report['evidence']['unknown_cells'] == report['evidence']['width']*report['evidence']['height']
    assert any('No occupied cells' in w for w in report['warnings'])


def test_predicted_only_zeros_do_not_invent_free_space(tmp_path):
    path,_ = scene(tmp_path)
    # Keep a portable, metric PTH while deliberately withholding raw sidecars.
    portable = tmp_path/'portable'; portable.mkdir()
    target = portable/'portable.pth'
    blob = torch.load(path, map_location='cpu', weights_only=True)
    # Exercise estimated-point backprojection itself, including zero
    # disparities, rather than taking the pre-fused surface shortcut.
    del blob['fused_points']
    torch.save(blob,target)
    report = export_map2d(target,tmp_path/'portable_export')
    assert report['status'] == 'complete'
    assert not report['measured_free_space_enabled']
    assert report['evidence']['free_cells'] == 0
    assert report['evidence']['unknown_cells'] > 0
    assert report['depth']['free_space_enabled'] is False
    assert report['surface_evidence'].startswith('Estimated DROID')
