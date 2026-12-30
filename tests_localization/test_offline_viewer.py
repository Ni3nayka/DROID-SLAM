"""Offline map/video comparison, with no desktop or external map required."""

from contextlib import ExitStack
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import open3d as o3d

import view_localization as viewer


class OfflineViewerTests(unittest.TestCase):
    def test_comparison_layout_and_video_aspect(self):
        for width, height in ((2880, 1620), (1280, 720), (800, 600)):
            with self.subTest(screen=(width, height)):
                left, right = viewer.comparison_layout(width, height)
                self.assertLess(left['left'] + left['width'], right['left'])
                for rect in (left, right):
                    self.assertGreater(rect['width'], 0)
                    self.assertGreater(rect['height'], 0)
                    self.assertGreaterEqual(rect['left'], 0)
                    self.assertGreaterEqual(rect['top'], 0)
                    self.assertLessEqual(rect['left'] + rect['width'], width)
                    self.assertLessEqual(rect['top'] + rect['height'], height)
                self.assertEqual(left['width'], left['height'])
                for h, w in ((1080, 1920), (1920, 1080)):
                    image = np.zeros((h, w, 3), dtype=np.uint8)
                    resized = viewer.resize_video(image, right['width'], right['height'])
                    self.assertLessEqual(resized.shape[0], right['height'])
                    self.assertLessEqual(resized.shape[1], right['width'])
                    self.assertLessEqual(abs(resized.shape[1] - resized.shape[0] * w / h), 2)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.trajectory = self.path / 'trajectory.csv'
        self.rows = [dict(frame_index=i, timestamp_sec=f'{i/5:.9f}', status=status,
                          x=x, y=y, z=z, qx=0, qy=0, qz=0, qw=1)
                     for i, status, (x, y, z) in ((0, 'localized', (0, 0, 0)),
                         (1, 'lost', ('nan', 'nan', 'nan')), (2, 'localized', (2, 3, 4)))]
        with self.trajectory.open('w', newline='') as stream:
            output = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            output.writeheader()
            output.writerows(self.rows)
        self.metadata = {'map': 'map.pth', 'map_sha256': 'fixture', 'input': 'video.mp4',
                         'video': {'first_pts_seconds': 10.5, 'display_rotation': 90}}
        self.write_metadata()
        self.reference = SimpleNamespace(digest='fixture', path='map.pth',
            centers=np.array([[0., 0., 0.]]), poses=np.array([[0., 0., 0., 0., 0., 0., 1.]]))
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector([[0., 0., 0.]])
        self.geometry = (cloud, o3d.geometry.LineSet(), o3d.geometry.LineSet())
        self.vis = MagicMock()
        self.vis.create_window.return_value = True
        self.video = MagicMock()
        self.video.streams.video = [SimpleNamespace(time_base=Fraction(1, 1000))]
        self.images = [np.arange(18, dtype=np.uint8).reshape(2, 3, 3) + i*30 for i in range(3)]
        self.video.decode.return_value = [SimpleNamespace(time=10.5+i/5,
            to_ndarray=MagicMock(return_value=image)) for i, image in enumerate(self.images)]
        self.now = 10.
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(viewer.ReferenceMap, 'load', return_value=self.reference))
        stack.enter_context(patch.object(viewer, 'build_geometry', return_value=self.geometry))
        stack.enter_context(patch.object(viewer, 'configure_rendering'))
        self.screen = stack.enter_context(patch.object(viewer, 'screen_size', return_value=(2880, 1620)))
        stack.enter_context(patch('open3d.visualization.VisualizerWithKeyCallback', return_value=self.vis))
        self.open_video = stack.enter_context(patch('av.open', return_value=self.video))
        self.named = stack.enter_context(patch.object(viewer.cv2, 'namedWindow'))
        self.move_window = stack.enter_context(patch.object(viewer.cv2, 'moveWindow'))
        self.imshow = stack.enter_context(patch.object(viewer.cv2, 'imshow'))
        self.wait_key = stack.enter_context(patch.object(viewer.cv2, 'waitKey'))
        self.close_cv = stack.enter_context(patch.object(viewer.cv2, 'destroyAllWindows'))
        stack.enter_context(patch.object(viewer.time, 'monotonic', side_effect=lambda: self.now))
        stack.enter_context(patch.dict(os.environ))
        os.environ.pop('QT_AUTO_SCREEN_SCALE_FACTOR', None)

    def write_metadata(self):
        (self.path / 'metadata.json').write_text(json.dumps(self.metadata))

    def run_main(self, *args):
        with patch.object(sys, 'argv', ['view_localization.py', '--trajectory', str(self.trajectory), *args]):
            viewer.main()

    def assert_map_only(self, visible=True):
        self.open_video.assert_not_called()
        self.screen.assert_not_called()
        self.named.assert_not_called()
        self.move_window.assert_not_called()
        self.wait_key.assert_not_called()
        self.close_cv.assert_not_called()
        self.assertNotIn('QT_AUTO_SCREEN_SCALE_FACTOR', os.environ)
        self.vis.create_window.assert_called_once_with(window_name='Localization: N/P frame, Space play/pause',
                                                       visible=visible, width=960, height=960)

    def test_default_map_only(self):
        self.run_main()
        self.assert_map_only()

    def test_missing_video_metadata_map_only(self):
        del self.metadata['video']
        self.write_metadata()
        self.run_main('--show-video')
        self.assert_map_only()

    def test_screenshot_map_only(self):
        screenshot = self.path / 'render.png'
        self.vis.capture_screen_image.side_effect = lambda path, **_: Path(path).touch()
        self.run_main('--show-video', '--screenshot', str(screenshot))
        self.assert_map_only(visible=False)
        self.assertTrue(screenshot.is_file())

    def test_no_window_skips_all_window_apis(self):
        self.run_main('--show-video', '--no-window')
        self.vis.create_window.assert_not_called()
        self.screen.assert_not_called()
        self.open_video.assert_not_called()
        self.named.assert_not_called()
        self.assertNotIn('QT_AUTO_SCREEN_SCALE_FACTOR', os.environ)

    def test_legacy_export_keeps_geometry_names(self):
        for geometry in self.geometry[1:]:
            geometry.points = o3d.utility.Vector3dVector([[0., 0., 0.], [1., 0., 0.]])
            geometry.lines = o3d.utility.Vector2iVector([[0, 1]])
        destination = self.path / 'export'
        self.run_main('--show-video', '--no-window', '--export', str(destination))
        self.assertEqual(sorted(p.name for p in destination.iterdir()),
                         ['map.ply', 'map_trajectory.ply', 'video_trajectory.ply'])
        self.vis.create_window.assert_not_called()
        self.open_video.assert_not_called()

    def test_comparison_uses_single_index_for_lost_navigation_and_pause(self):
        def assert_image(index, sought=True):
            title, image = self.imshow.call_args.args
            self.assertEqual(title, 'Source video')
            np.testing.assert_array_equal(image, np.rot90(self.images[index]))
            # The decoder seeks relative to the stream's original PTS offset.
            if sought:
                tick = self.video.seek.call_args.args[0]
                self.assertLessEqual(abs(tick - (10500 + index * 200)), 1)

        def run():
            callbacks = dict(call.args for call in self.vis.register_key_callback.call_args_list)
            animate = self.vis.register_animation_callback.call_args.args[0]
            assert_image(1)
            self.assertFalse(any(c.kwargs.get('reset_bounding_box') is False
                                 for c in self.vis.add_geometry.call_args_list))
            waits, seeks = self.wait_key.call_count, self.video.seek.call_count
            self.now += 5
            animate(self.vis)
            animate(self.vis)
            self.assertEqual(self.wait_key.call_count, waits + 2)
            self.assertEqual(self.video.seek.call_count, seeks)
            callbacks[ord('N')](self.vis)
            assert_image(2, sought=False)
            self.assertEqual(self.video.seek.call_count, seeks)
            live = self.vis.add_geometry.call_args.args[0]
            np.testing.assert_allclose(np.asarray(live.points)[0], [2, 3, 4])
            callbacks[ord('P')](self.vis)
            assert_image(1)
            self.vis.remove_geometry.assert_called_once_with(live, reset_bounding_box=False)
            callbacks[ord('P')](self.vis)
            assert_image(0)
            np.testing.assert_allclose(np.asarray(self.vis.add_geometry.call_args.args[0].points)[0], [0, 0, 0])
            callbacks[32](self.vis)
            seeks = self.video.seek.call_count
            self.now += .21
            animate(self.vis)
            assert_image(1, sought=False)
            self.assertEqual(self.video.seek.call_count, seeks)
            callbacks[32](self.vis)
            seeks = self.video.seek.call_count
            self.now += 5
            animate(self.vis)
            self.assertEqual(self.video.seek.call_count, seeks)
            assert_image(1, sought=False)

        self.vis.run.side_effect = run
        self.run_main('--show-video', '--frame', '1')
        self.assertEqual(os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'], '0')
        self.screen.assert_called_once_with()
        self.named.assert_called_once()
        self.move_window.assert_called_once()
        left, right = viewer.comparison_layout(2880, 1620)
        self.assertTrue(all(self.vis.create_window.call_args.kwargs[k] == v for k, v in left.items()))
        self.move_window.assert_called_once_with('Source video', right['left'], right['top'])
        self.vis.destroy_window.assert_called_once_with()
        self.video.close.assert_called_once_with()
        self.close_cv.assert_called_once_with()

    def test_explicit_user_qt_setting_retained(self):
        os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'] = '1'
        self.run_main('--show-video')
        self.assertEqual(os.environ['QT_AUTO_SCREEN_SCALE_FACTOR'], '1')

    def test_missing_video_fails_clearly_and_closes_map(self):
        self.open_video.side_effect = FileNotFoundError('missing')
        with self.assertRaisesRegex(RuntimeError, 'Cannot open source video video.mp4'):
            self.run_main('--show-video')
        self.vis.destroy_window.assert_called_once_with()
        self.named.assert_not_called()

    def test_continuous_geometry_breaks_and_odometry_color(self):
        def row(index, status, segment, generation):
            return dict(frame_index=index, x=index, y=0, z=0, status=status,
                        segment_id=segment, generation=generation)

        rows = [row(0, 'localized', '1', '0'), row(1, 'odometry', '1', '0'),
                row(2, 'localized', '1', '0'), row(3, 'localized', '1', '0'),
                row(4, 'lost', '', ''), row(5, 'relocalized', '2', '0'),
                row(6, 'localized', '3', '0'), row(7, 'odometry', '3', '1'),
                row(8, 'localized', '3', '1')]
        points, lines, colors = viewer.colored_trajectory(rows)
        self.assertEqual(points[:, 0].tolist(), [0, 1, 2, 3, 5, 6, 7, 8])
        self.assertEqual(lines.tolist(), [[0, 1], [1, 2], [2, 3], [6, 7]])
        np.testing.assert_array_equal(colors, [viewer.ODOMETRY_COLOR, viewer.ODOMETRY_COLOR,
                                               viewer.DIRECT_COLOR, viewer.ODOMETRY_COLOR])

    def test_continuous_late_playback_home_end_and_pose_color(self):
        self.metadata['mode'] = 'droid_fixed_map_continuous'
        self.write_metadata()
        for i, row in enumerate(self.rows):
            row.update(pts=10500 + 200*i, time_base='1/1000', timestamp_source='pts',
                       segment_id='1', generation='0', repeat='0', representative_frame=i, direct='1')
        self.rows[2].update(status='odometry', direct='0', qz=np.sqrt(.5), qw=np.sqrt(.5))
        with self.trajectory.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)
        for i, frame in enumerate(self.video.decode.return_value):
            frame.pts = 10500 + 200*i
            frame.time_base = Fraction(1, 1000)

        def run():
            callbacks = dict(call.args for call in self.vis.register_key_callback.call_args_list)
            animate = self.vis.register_animation_callback.call_args.args[0]
            callbacks[32](self.vis)
            seeks = self.video.seek.call_count
            self.now += .49
            animate(self.vis)
            self.assertEqual(self.video.seek.call_count, seeks)
            np.testing.assert_array_equal(self.imshow.call_args.args[1], np.rot90(self.images[2]))
            camera = self.vis.add_geometry.call_args.args[0]
            np.testing.assert_allclose(np.asarray(camera.points)[0], [2, 3, 4])
            np.testing.assert_allclose(np.asarray(camera.points)[1], [2.006, 2.99, 4.015])
            np.testing.assert_allclose(np.asarray(camera.colors)[0], viewer.ODOMETRY_COLOR)
            callbacks[268](self.vis)
            np.testing.assert_array_equal(self.imshow.call_args.args[1], np.rot90(self.images[0]))
            callbacks[269](self.vis)
            np.testing.assert_array_equal(self.imshow.call_args.args[1], np.rot90(self.images[2]))
            seeks = self.video.seek.call_count
            callbacks[ord('N')](self.vis)
            self.assertEqual(self.video.seek.call_count, seeks)
            callbacks[32](self.vis)
            callbacks[268](self.vis)
            callbacks[32](self.vis)
            self.now += .19
            animate(self.vis)
            np.testing.assert_array_equal(self.imshow.call_args.args[1], np.rot90(self.images[0]))
            self.now += .02
            animate(self.vis)
            np.testing.assert_array_equal(self.imshow.call_args.args[1], np.rot90(self.images[1]))

        self.vis.run.side_effect = run
        self.run_main('--show-video')


if __name__ == '__main__':
    unittest.main()
