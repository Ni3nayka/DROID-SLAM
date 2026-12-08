import numpy as np
import pytest

from map2d.evidence import OccupancyBuilder


def down_camera(height=1.0, xy=(0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1, -1, -1])
    pose[:3, 3] = (*xy, height)
    return pose


def intrinsics(f=60, cx=64, cy=64):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=float)


def observe(builder, depth, pose, ids=(0, 1), k=None):
    if k is None:
        k = intrinsics()
    for frame_id in ids:
        builder.add_depth(depth, k, pose, frame_id)


def test_observed_floor_needs_independent_views_before_free():
    builder = OccupancyBuilder((-0.2, -0.2, 0.2, 0.2))
    depth = np.ones((128, 128), dtype=np.float32)
    pose = down_camera()
    observe(builder, depth, pose, ids=(0,))
    first, report = builder.finalize()
    assert np.all(first == -1)
    assert report["center_samples_seen"] == report["center_samples"]
    assert report["depth_frames"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        observe(builder, depth, pose, ids=(0,))
    assert np.all(builder.build()[0] == -1)
    observe(builder, depth, pose, ids=(1,))
    grid, report = builder.finalize()
    assert grid.dtype == np.int8
    assert grid.shape == (8, 8)
    assert np.all(grid == 0)
    assert report["known_coverage"] == 1
    assert report["free_cells"] == 64
    assert report["depth_frames"] == 2


def test_foreground_wall_hides_space_behind_it():
    # Camera looking along +map-X, with optical -Y aligned to map height.
    pose = np.eye(4)
    pose[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    pose[:3, 3] = [0, 0, 0.175]
    uniform_wall = np.full((128, 128), 0.8, dtype=np.float32)
    builder = OccupancyBuilder((0.3, -0.1, 1.3, 0.1))
    wall = np.array([[0.81, y, 0.15] for y in [-0.075, -0.025, 0.025, 0.075]])
    builder.add_obstacle_points(wall)
    observe(builder, uniform_wall, pose)
    grid, report = builder.finalize()
    assert np.all(grid[:, :9] == 0)
    # Wall cell never clears and space behind has no observations.
    assert np.all(grid[:, 10] == 100)
    assert np.all(grid[:, 11:] == -1)
    assert report["occupied_cells"] == 4
    assert report["unknown_cells"] > 0


def test_partial_height_visibility_not_enough_to_clear_column():
    builder = OccupancyBuilder((-0.05, -0.05, 0.05, 0.05))
    # Camera sees only above a horizontal sheet at Z=.10 m.
    # Some upper-layer samples are visible; lower ones are occluded.
    observe(builder, np.full((128, 128), 0.9), down_camera())
    grid, report = builder.finalize()
    assert np.all(grid == -1)
    assert 0 < report["center_samples_supported"] < report["center_samples"]
    assert 0 < report["corner_samples_supported"] < report["corner_samples"]


def test_height_thresholds_overhang_and_thin_hits_override_free():
    builder = OccupancyBuilder((-0.2, -0.05, 0.2, 0.05))
    observe(builder, np.ones((128, 128)), down_camera())
    # Each isolated point is enough to occupy one cell, in collision band.
    points = np.array([
        [-0.175, 0.025, 0.0499],  # Too low
        [-0.125, 0.025, 0.05],    # Inclusive lower endpoint
        [-0.075, 0.025, 0.15],    # Thin leg
        [-0.025, 0.025, 0.25],    # Collision with low overhang
        [0.025, 0.025, 0.30],     # Inclusive top endpoint
        [0.075, 0.025, 0.3001],   # Overhead beyond robot height
    ], dtype=np.float32).astype(np.float64)
    # Fused point coordinates can be promoted from float32 before applying
    # the floor transform; the nominal inclusive endpoints still count.
    builder.add_obstacle_points(points)
    grid, report = builder.finalize()
    np.testing.assert_array_equal(grid[1, :6], [0, 100, 100, 100, 100, 0])
    assert report["occupied_cells"] == 4
    assert report["complete_free_evidence_cells"] == grid.size
    # Additional visibility does not erase a hit.
    observe(builder, np.ones((128, 128)), down_camera(), ids=(2, 3))
    np.testing.assert_array_equal(builder.finalize()[0], grid)


@pytest.mark.parametrize("invalid", [0, -1, np.nan, np.inf])
def test_invalid_adjacent_depth_cannot_clear(invalid):
    # Only one of the 4 neighbors of the center projection is invalid.
    builder = OccupancyBuilder((-0.025, -0.025, 0.025, 0.025))
    depth = np.ones((128, 128))
    depth[65, 65] = invalid
    observe(builder, depth, down_camera())
    grid, report = builder.finalize()
    assert grid[0, 0] == -1
    assert report["center_samples_supported"] == 0


def test_minimum_neighbor_rejects_foreground_edge():
    builder = OccupancyBuilder((-0.025, -0.025, 0.025, 0.025))
    depth = np.ones((128, 128))
    depth[65, 65] = 0.5
    observe(builder, depth, down_camera())
    assert builder.finalize()[0][0, 0] == -1


def test_translated_camera_floor_and_bounds_row_orientation():
    builder = OccupancyBuilder((3.2, -2.1, 3.3, -1.95))
    pose = down_camera(xy=(3.25, -2.025))
    observe(builder, np.ones((128, 128)), pose)
    assert builder.width == 2
    assert builder.height == 3
    assert np.all(builder.finalize()[0] == 0)
    builder.add_obstacle_points(np.array([
        [3.225, -2.075, 0.2], # row 0, column 0
        [3.275, -1.975, 0.2], # row 2, column 1
        [3.3, -2.0, 0.2],    # Exclusive right boundary
        [3.25, -1.95, 0.2],  # Exclusive upper boundary
        [np.nan, -2.0, 0.2],
    ]))
    grid, report = builder.finalize()
    np.testing.assert_array_equal(grid, [[100, 0], [0, 0], [0, 100]])
    assert report["origin_xy"] == [3.2, -2.1]
    assert report["fused_hit_points_outside_grid"] == 2


def test_nonmultiple_collision_height_is_clipped_at_robot_top():
    builder = OccupancyBuilder((-0.04, -0.04, 0.04, 0.04), robot_height=0.27)
    np.testing.assert_allclose(builder.layer_edges, [0.05, 0.10, 0.15, 0.20, 0.25, 0.27])
    builder.add_obstacle_points(np.array([[0.035, 0.035, 0.28]]))
    assert np.all(builder.finalize()[0] == -1)
    assert builder.width == builder.height == 2


def test_rejects_bad_calibration_pose_inputs_and_oversize_grid():
    with pytest.raises(ValueError, match="grid"):
        OccupancyBuilder((0, 0, 10000, 10000))
    with pytest.raises(ValueError):
        OccupancyBuilder((0, 0, 1, 1), min_obstacle_height=0.31)
    with pytest.raises(ValueError):
        OccupancyBuilder((0, 0, 1, 1), resolution=0)
    with pytest.raises(ValueError):
        OccupancyBuilder((0, 0, 1, 1), min_free_views=0)
    builder = OccupancyBuilder((0, 0, 0.1, 0.1))
    depth = np.ones((128, 128))
    pose = np.eye(4)
    pose[0, 0] = 2
    with pytest.raises(ValueError, match="rigid"):
        builder.add_depth(depth, intrinsics(), pose, 0)
    with pytest.raises(ValueError, match="intrinsic"):
        builder.add_depth(depth, np.ones((3, 3)), down_camera(), 0)
    with pytest.raises(ValueError, match="depth"):
        builder.add_depth(np.ones((128, 128, 3)), intrinsics(), down_camera(), 0)
    assert builder.finalize()[1]["depth_frames"] == 0

def test_height_boundary_tolerance_is_numeric_not_physical():
    builder = OccupancyBuilder((0.0, 0.0, 0.20, 0.05))
    builder.add_obstacle_points(np.array([
        [0.025, 0.025, 0.04],
        [0.075, 0.025, 0.05],
        [0.125, 0.025, 0.30],
        [0.175, 0.025, 0.31],
    ], dtype=np.float32).astype(np.float64))
    np.testing.assert_array_equal(builder.finalize()[0], [[-1, 100, 100, -1]])
