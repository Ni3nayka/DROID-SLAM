"""Live map display tests without creating an OpenGL window."""

import queue
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from localization.live_view import _camera_scale, _fresh_pose, _map_view_basis, _put_latest, _reference_frustums, _viewer
from reconstruction_view import create_camera_actor


class LiveViewerTests(unittest.TestCase):
    def test_live_frustum_readable_across_map_sizes(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        self.assertAlmostEqual(_camera_scale(poses), .025)
        poses[1, :3, 3] = [3., 4., 0.]
        self.assertAlmostEqual(_camera_scale(poses), .10)
        poses[1, :3, 3] *= 100
        self.assertAlmostEqual(_camera_scale(poses), .12)

    def test_oblique_map_view_above_tilted_trajectory_plane(self):
        pose_rotation = Rotation.from_euler('xyz', [.3, -.4, .1]).as_matrix()
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, :3, :3] = pose_rotation
        poses[:, :3, 3] = np.array([[0., 0., 0.], [5., 0., 0.], [5., 0., 3.], [0., 0., 3.]]) @ pose_rotation.T
        optical_up = -pose_rotation[:, 1]
        optical_forward = pose_rotation[:, 2]
        center = poses[:, :3, 3].mean(axis=0)
        bounds_center = center + 2. * optical_up
        target, front, image_up = _map_view_basis(poses, bounds_center - 1, bounds_center + 1)
        np.testing.assert_allclose(target, center, atol=1e-12)
        self.assertGreater(front @ optical_up, .95)
        self.assertGreater(image_up @ optical_forward, .95)
        self.assertAlmostEqual(front @ image_up, 0.)
        self.assertAlmostEqual(np.linalg.norm(front), 1.)
        self.assertAlmostEqual(np.linalg.norm(image_up), 1.)

    def test_oblique_map_view_short_or_straight_path_falls_back_to_optical_up(self):
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, :3, 3] = np.column_stack((np.arange(4), np.zeros(4), np.zeros(4)))
        for subset in (poses[:1], poses[:2], poses):
            target, front, image_up = _map_view_basis(subset, [-2, -2, -2], [2, 2, 2])
            np.testing.assert_array_equal(target, [0., 0., 0.])
            self.assertLess(front[1], -.95)
            self.assertGreater(image_up[2], .95)

    def test_batched_reference_geometry_matches_original_actors(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[1, :3, :3] = Rotation.from_euler('x', 40, degrees=True).as_matrix()
        poses[2, :3, 3] = [3., 4., 5.]
        batched = _reference_frustums(poses)
        original = [create_camera_actor(pose) for pose in poses]
        vertices = np.asarray(batched.points)
        edges = np.asarray(batched.lines)
        colors = np.asarray(batched.colors)
        vertex_offset = edge_offset = 0
        for actor in original:
            n, m = len(actor.points), len(actor.lines)
            np.testing.assert_array_equal(vertices[vertex_offset:vertex_offset+n], actor.points)
            np.testing.assert_array_equal(edges[edge_offset:edge_offset+m] - vertex_offset, actor.lines)
            np.testing.assert_array_equal(colors[edge_offset:edge_offset+m], actor.colors)
            vertex_offset += n
            edge_offset += m
        self.assertEqual(len(vertices), vertex_offset)
        self.assertEqual(len(edges), edge_offset)

    def test_latest_updates_replace_oldest_queue_item(self):
        messages = queue.Queue(maxsize=2)
        self.assertEqual(_put_latest(messages, 'oldest'), 0)
        self.assertEqual(_put_latest(messages, 'older'), 0)
        self.assertEqual(_put_latest(messages, 'latest'), 1)
        self.assertEqual(messages.get_nowait(), 'older')
        self.assertEqual(messages.get_nowait(), 'latest')
        self.assertTrue(messages.empty())

    def test_packet_freshness_delta(self):
        packet = {'valid': True, 'valid_until_monotonic': 42.0}
        self.assertTrue(_fresh_pose(packet, 41.99))
        self.assertTrue(_fresh_pose(packet, 42.0))
        self.assertFalse(_fresh_pose(packet, 42.01))
        self.assertFalse(_fresh_pose(dict(packet, valid=False), 41.99))
        self.assertFalse(_fresh_pose(None, 41.99))

    def run_viewer_once(self, now, screenshot_time):
        import open3d as o3d
        visualizer = MagicMock()
        visualizer.create_window.return_value = True
        visualizer.poll_events.return_value = True
        messages, ready, stop = queue.Queue(), queue.Queue(), threading.Event()
        messages.put(({'valid': True, 'valid_until_monotonic': 42.0,
                       'quaternion_xyzw': [0., 0., 0., 1.], 'position': [1., 2., 3.]}, None))
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, :3, 3] = [3., 0., 4.]
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector([[0., 0., 0.]])
        # One viewer iteration is enough to exercise the rendering and capture path.
        with patch('open3d.visualization.Visualizer', return_value=visualizer), \
             patch('reconstruction_view.build_reconstruction', return_value=(cloud, poses)), \
             patch('reconstruction_view.configure_rendering'), \
             patch('localization.live_view.time.monotonic', side_effect=[now, screenshot_time]), \
             patch.object(stop, 'wait', side_effect=lambda timeout: stop.set()):
            _viewer(messages, ready, stop, 'unused.pth', True, False, 'map.png')
        self.assertEqual(ready.get_nowait(), {'ready': True, 'map_points': 1})
        self.assertTrue(ready.empty(), 'Unexpected worker error')
        return visualizer

    def test_screenshot_requires_fresh_displayed_camera(self):
        visualizer = self.run_viewer_once(41.9, 41.95)
        visualizer.capture_screen_image.assert_called_once_with('map.png', do_render=True)
        # Static geometries plus one live camera, not a reference object per pose.
        self.assertEqual(visualizer.add_geometry.call_count, 4)
        live = visualizer.add_geometry.call_args.args[0]
        np.testing.assert_allclose(np.asarray(live.points)[0], [1., 2., 3.])
        np.testing.assert_allclose(np.asarray(live.colors), np.repeat([[.95, .05, .05]], len(live.lines), axis=0))
        self.run_viewer_once(41.9, 42.1).capture_screen_image.assert_not_called()
        self.run_viewer_once(42.1, 42.1).capture_screen_image.assert_not_called()


if __name__ == '__main__':
    unittest.main()
