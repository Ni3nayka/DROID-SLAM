"""Conservative, sampled 3-D visibility evidence for a floor-aligned 2-D map.

Coordinates are metric, with +Z up from the floor; camera poses transform
optical-frame coordinates (+X right, +Y down, +Z forward) to map coordinates.
A column is free only if its entire sampled collision-height interval is
observed free. Unobserved space is unknown, never implicitly cleared.

This is a discretized test at voxel centers and corners, not a continuous
geometric proof of clearance. Thin temporally fused surface hits are projected
without any density/size threshold and always override free evidence.
"""

from numbers import Integral

import numpy as np


class OccupancyBuilder:
    """Accumulate fused hits and independent RGB-D visibility observations.

    The returned grid is row-major (height, width), row 0 at minimum Y; its
    signed int8 values are -1 (unknown), 0 (free), 100 (occupied). Bounds are
    lower-inclusive, upper-exclusive and rounded up to whole cells. The
    collision interval is inclusive at both height endpoints.

    Depth frames must have unique integer IDs, metric optical-Z depth, a 3x3
    pinhole camera intrinsic matrix, and a rigid camera-to-map transformation.
    The images must be rectified/undistorted by the caller.
    """

    _MAX_CELLS = 2_000_000
    _MAX_SAMPLES = 10_000_000

    def __init__(
        self,
        bounds_xy,
        resolution=0.05,
        min_obstacle_height=0.05,
        robot_height=0.30,
        min_free_views=2,
        depth_margin=0.02,
        depth_relative_margin=0.01,
    ):
        bounds = np.asarray(bounds_xy, dtype=np.float64)
        if bounds.shape != (4,) or not np.all(np.isfinite(bounds)):
            raise ValueError("bounds_xy must be finite [xmin, ymin, xmax, ymax]")
        if np.any(bounds[2:] <= bounds[:2]):
            raise ValueError("bounds_xy must have positive X and Y extent")
        self.resolution = float(resolution)
        self.min_obstacle_height = float(min_obstacle_height)
        self.robot_height = float(robot_height)
        self.depth_margin = float(depth_margin)
        self.depth_relative_margin = float(depth_relative_margin)
        if not np.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be finite and positive")
        if (
            not np.isfinite(self.min_obstacle_height)
            or not np.isfinite(self.robot_height)
            or not 0 <= self.min_obstacle_height < self.robot_height
        ):
            raise ValueError("require 0 <= min_obstacle_height < robot_height")
        if (
            not isinstance(min_free_views, Integral)
            or isinstance(min_free_views, (bool, np.bool_))
            or not 1 <= min_free_views <= np.iinfo(np.uint16).max
        ):
            raise ValueError("min_free_views must be an integer in [1, 65535]")
        self.min_free_views = int(min_free_views)
        if (
            not np.isfinite(self.depth_margin)
            or self.depth_margin < 0
            or not np.isfinite(self.depth_relative_margin)
            or not 0 <= self.depth_relative_margin < 1
        ):
            raise ValueError("depth margins must be nonnegative; relative margin < 1")

        self.origin_xy = tuple(float(v) for v in bounds[:2])
        with np.errstate(over="ignore"):
            cells = (bounds[2:] - bounds[:2]) / self.resolution
            layers = (self.robot_height - self.min_obstacle_height) / self.resolution
        if (
            not np.all(np.isfinite(cells))
            or np.any(cells > self._MAX_CELLS)
            or not np.isfinite(layers)
            or layers > self._MAX_SAMPLES
        ):
            raise ValueError("requested grid too large")

        # Suppress floating-point overshoot at exact integer multiples only.
        def whole_cells(n):
            rounded = np.rint(n)
            return max(1, int(rounded if abs(n - rounded) < 1e-9 else np.ceil(n)))

        self.width, self.height = (whole_cells(n) for n in cells)
        n_layers = whole_cells(layers)
        upper_xy = bounds[:2] + self.resolution * np.array([self.width, self.height])
        # Preserve exact requested endpoints when already aligned. In
        # particular 3.2 + 0.1 may round above the requested 3.3, which
        # must still be excluded from hit indexing.
        aligned = (np.rint(cells) >= 1) & (np.abs(cells - np.rint(cells)) < 1e-9)
        upper_xy[aligned] = bounds[2:][aligned]
        self.bounds_xy = (*self.origin_xy, *(float(v) for v in upper_xy))
        self._center_shape = (n_layers, self.height, self.width)
        self._corner_shape = (n_layers + 1, self.height + 1, self.width + 1)
        center_count = n_layers * self.height * self.width
        corner_count = (n_layers + 1) * (self.height + 1) * (self.width + 1)
        if (
            self.width * self.height > self._MAX_CELLS
            or center_count + corner_count > self._MAX_SAMPLES
        ):
            raise ValueError("requested occupancy grid exceeds sample budget")

        self.layer_edges = self.min_obstacle_height + (
            np.arange(n_layers + 1, dtype=np.float64) * self.resolution
        )
        # Last interval can be shorter than resolution: never sample above robot.
        self.layer_edges[-1] = self.robot_height
        if not np.all(np.diff(self.layer_edges) > 0):
            raise ValueError("height intervals are not representable")
        x0, y0 = self.origin_xy
        xe = x0 + self.resolution * np.arange(self.width + 1, dtype=np.float64)
        ye = y0 + self.resolution * np.arange(self.height + 1, dtype=np.float64)
        xe[-1], ye[-1] = self.bounds_xy[2:]
        xc = (xe[:-1] + xe[1:]) * 0.5
        yc = (ye[:-1] + ye[1:]) * 0.5
        zc = (self.layer_edges[:-1] + self.layer_edges[1:]) * 0.5

        # Float32 projections are intentional for bounded CPU memory and
        # throughput. Reject a grid that cannot represent adjacent samples
        # instead of silently collapsing many of them into one coordinate.
        for axis_edges, axis_centers in ((xe, xc), (ye, yc), (self.layer_edges, zc)):
            with np.errstate(over="ignore", invalid="ignore"):
                edges32 = axis_edges.astype(np.float32)
                centers32 = axis_centers.astype(np.float32)
            if (
                not np.all(np.isfinite(edges32))
                or not np.all((edges32[:-1] < centers32) & (centers32 < edges32[1:]))
            ):
                raise ValueError("grid resolution is not representable in float32 coordinates")

        def sample_points(x, y, z):
            points = np.empty((len(z), len(y), len(x), 3), dtype=np.float32)
            points[..., 0] = x[None, None, :]
            points[..., 1] = y[None, :, None]
            points[..., 2] = z[:, None, None]
            return points.reshape(-1, 3)

        self._centers = sample_points(xc, yc, zc)
        self._corners = sample_points(xe, ye, self.layer_edges)
        self._center_votes = np.zeros(center_count, dtype=np.uint16)
        self._corner_votes = np.zeros(corner_count, dtype=np.uint16)
        self._occupied = np.zeros((self.height, self.width), dtype=bool)
        self._frame_ids = set()
        self._hit_points_in_collision_band = 0
        self._hit_points_outside_grid = 0

    def add_obstacle_points(self, points_map):
        """Mark in-bounds fused points in the inclusive collision height band.

        Nonfinite points are ignored, and points outside the grid do not
        expand it. This is an obstacle-only operation: surface points cannot
        provide free-space evidence.
        """
        points = np.asarray(points_map)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_map must be an Nx3 array")
        if points.dtype.kind not in "fiu":
            raise ValueError("points_map must contain real numeric coordinates")

        # The upstream fused points are often stored as float32 and then
        # transformed in float64. A nominal 0.30 m becomes 0.3000000119 m
        # after that conversion. This numerical tolerance preserves the
        # inclusive band endpoints without changing the physical threshold.
        height_tolerance = 1e-7  # meters
        keep = (
            np.isfinite(points).all(axis=1)
            & (points[:, 2] >= self.min_obstacle_height - height_tolerance)
            & (points[:, 2] <= self.robot_height + height_tolerance)
        )
        xy = points[keep, :2].astype(np.float64, copy=False)
        self._hit_points_in_collision_band += len(xy)
        xmin, ymin, xmax, ymax = self.bounds_xy
        inside = (
            (xy[:, 0] >= xmin)
            & (xy[:, 0] < xmax)
            & (xy[:, 1] >= ymin)
            & (xy[:, 1] < ymax)
        )
        self._hit_points_outside_grid += int((~inside).sum())
        xy = xy[inside]
        if not len(xy):
            return
        indices = np.floor((xy - self.origin_xy) / self.resolution).astype(np.int64)
        # Near the exclusive upper edge, arithmetic may round the last valid
        # point up by one. The bounds check above is authoritative.
        indices[:, 0] = np.minimum(indices[:, 0], self.width - 1)
        indices[:, 1] = np.minimum(indices[:, 1], self.height - 1)
        self._occupied[indices[:, 1], indices[:, 0]] = True

    def _add_visibility(self, points, votes, depth, k, pose):
        # Rigid inverse: p_camera = R.T @ (p_map - t), using row vectors.
        # Explicit low-dimensional einsum avoids tiny, repeatedly threaded
        # BLAS calls for the two independent projection batches per frame.
        camera = np.einsum("ni,ij->nj", points, pose[:3, :3])
        camera -= pose[:3, 3] @ pose[:3, :3]
        indices = np.flatnonzero(camera[:, 2] > 0)
        if not len(indices):
            return
        camera = camera[indices]
        z = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            u = (k[0, 0] * camera[:, 0] + k[0, 1] * camera[:, 1]) / z + k[0, 2]
            v = k[1, 1] * camera[:, 1] / z + k[1, 2]
        height, width = depth.shape
        inside = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
        if not np.any(inside):
            return
        indices = indices[inside]
        z = z[inside]
        px = np.floor(u[inside]).astype(np.intp)
        py = np.floor(v[inside]).astype(np.intp)

        # A sample is supported only when ALL four adjacent pixels are valid
        # and their nearest measured surface is beyond the sample. In
        # particular, a zero/NaN pixel or a foreground edge cannot clear
        # otherwise occluded space.
        depths = (depth[py, px], depth[py, px + 1], depth[py + 1, px], depth[py + 1, px + 1])
        nearest = np.minimum.reduce(depths)
        valid = np.isfinite(nearest) & (nearest > 0)
        for measured in depths:
            valid &= np.isfinite(measured) & (measured > 0)
        visible = valid & (z + self.depth_margin < nearest * (1 - self.depth_relative_margin))
        indices = indices[visible]
        votes[indices] += votes[indices] < np.iinfo(votes.dtype).max

    def add_depth(self, depth, K, camera_to_map, frame_id):
        """Accumulate one validated depth frame, rejecting repeated frame IDs."""
        if not isinstance(frame_id, Integral) or isinstance(frame_id, (bool, np.bool_)):
            raise ValueError("frame_id must be an integer")
        frame_id = int(frame_id)
        if frame_id in self._frame_ids:
            raise ValueError(f"duplicate depth frame_id: {frame_id}")

        depth = np.asarray(depth)
        if depth.ndim != 2 or min(depth.shape) < 2 or depth.dtype.kind not in "fiu":
            raise ValueError("depth must be a numeric HxW image of optical-Z meters")
        k = np.asarray(K, dtype=np.float64)
        if (
            k.shape != (3, 3)
            or not np.all(np.isfinite(k))
            or not np.allclose(k[2], (0, 0, 1), rtol=0, atol=1e-8)
            or not np.isclose(k[1, 0], 0, rtol=0, atol=1e-8)
            or k[0, 0] <= 0
            or k[1, 1] <= 0
        ):
            raise ValueError("K must be a finite pinhole 3x3 intrinsic matrix")
        pose = np.asarray(camera_to_map, dtype=np.float64)
        if (
            pose.shape != (4, 4)
            or not np.all(np.isfinite(pose))
            or not np.allclose(pose[3], (0, 0, 0, 1), rtol=0, atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), rtol=0, atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, rtol=0, atol=1e-4)
        ):
            raise ValueError("camera_to_map must be a finite rigid 4x4 transformation")
        with np.errstate(over="ignore", invalid="ignore"):
            depth = depth.astype(np.float32, copy=False)
            k = k.astype(np.float32)
            pose = pose.astype(np.float32)
        if not np.all(np.isfinite(k)) or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("intrinsics are not representable in float32")
        if not np.all(np.isfinite(pose)):
            raise ValueError("pose is not representable in float32")
        self._add_visibility(self._centers, self._center_votes, depth, k, pose)
        self._add_visibility(self._corners, self._corner_votes, depth, k, pose)
        self._frame_ids.add(frame_id)

    def finalize(self):
        """Collapse 3-D evidence onto the 2-D collision grid, returning report."""
        center = self._center_votes.reshape(self._center_shape) >= self.min_free_views
        corner = self._corner_votes.reshape(self._corner_shape) >= self.min_free_views
        # Shared corners: requiring every boundary height and these four XY
        # corners is equivalent to requiring all eight corners of every layer.
        column_centers_ready = np.all(center, axis=0)
        vertex_columns_ready = np.all(corner, axis=0)
        column_corners_ready = (
            vertex_columns_ready[:-1, :-1]
            & vertex_columns_ready[1:, :-1]
            & vertex_columns_ready[:-1, 1:]
            & vertex_columns_ready[1:, 1:]
        )
        complete = column_centers_ready & column_corners_ready
        grid = np.full(self._occupied.shape, -1, dtype=np.int8)
        grid[complete] = 0
        grid[self._occupied] = 100
        report = {
            "width": self.width,
            "height": self.height,
            "resolution": self.resolution,
            "origin_xy": list(self.origin_xy),
            "bounds_xy": list(self.bounds_xy),
            "layer_edges": self.layer_edges.tolist(),
            "min_obstacle_height": self.min_obstacle_height,
            "robot_height": self.robot_height,
            "min_free_views": self.min_free_views,
            "depth_margin": self.depth_margin,
            "depth_relative_margin": self.depth_relative_margin,
            "depth_frames": len(self._frame_ids),
            "free_cells": int(np.count_nonzero(grid == 0)),
            "occupied_cells": int(np.count_nonzero(grid == 100)),
            "unknown_cells": int(np.count_nonzero(grid == -1)),
            "known_coverage": float(np.count_nonzero(grid != -1) / grid.size),
            "complete_free_evidence_cells": int(np.count_nonzero(complete)),
            "center_samples": int(center.size),
            "center_samples_seen": int(np.count_nonzero(self._center_votes)),
            "center_samples_supported": int(np.count_nonzero(center)),
            "corner_samples": int(corner.size),
            "corner_samples_seen": int(np.count_nonzero(self._corner_votes)),
            "corner_samples_supported": int(np.count_nonzero(corner)),
            "fused_hit_points_in_collision_band": self._hit_points_in_collision_band,
            "fused_hit_points_outside_grid": self._hit_points_outside_grid,
        }
        return grid, report

    build = finalize
