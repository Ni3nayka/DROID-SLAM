"""Verify the map launch and alignment without starting a ROS graph."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from launch import LaunchContext

SPEC = importlib.util.spec_from_file_location('map2d_launch',
    Path(__file__).resolve().parents[1] / 'launch/map2d.launch.py')
map2d_launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(map2d_launch)


class TestMap2dLaunch(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'frame_transform.json'
        self.data = {'schema_version': 1, 'source_frame': 'droid_map', 'target_frame': 'map',
                     'T_map_from_droid': [[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 0.171], [0, 0, 0, 1]],
                     'T_droid_from_map': [[0, 1, 0, -3], [-1, 0, 0, 2], [0, 0, 1, -0.171], [0, 0, 0, 1]]}

    def arguments(self):
        self.path.write_text(json.dumps(self.data))
        return map2d_launch.transform_arguments(self.path, 'droid_map', 'map')

    def test_transform_direction(self):
        args = self.arguments()
        values = dict(zip(args[::2], args[1::2]))
        self.assertEqual(values['--frame-id'], 'map')
        self.assertEqual(values['--child-frame-id'], 'droid_map')
        self.assertEqual([float(values[k]) for k in ('--x', '--y', '--z')], [2, 3, 0.171])
        # The old DROID point [1,0,0] becomes [2,4,0.171].
        x, y, z, w = [float(values[k]) for k in ('--qx', '--qy', '--qz', '--qw')]
        result = [2+1-2*(y*y+z*z), 3+2*(x*y+z*w), 0.171+2*(x*z-y*w)]
        for a, b in zip(result, [2, 4, 0.171]):
            self.assertAlmostEqual(a, b)

    def test_half_turns(self):
        for axis in range(3):
            matrix = [[float((1 if i==axis else -1) if i==j else 0) for j in range(3)] for i in range(3)]
            q = map2d_launch._quaternion(matrix)
            self.assertAlmostEqual(abs(q[axis]), 1)
            self.assertAlmostEqual(sum(v*v for v in q), 1)

    def test_bad_transform(self):
        matrix = self.data['T_map_from_droid']
        matrix[2][2] = -1
        with self.assertRaisesRegex(ValueError, 'proper'):
            self.arguments()
        matrix[2][2] = 2
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            self.arguments()
        matrix[2][2] = 1
        matrix[3][1] = 0.1
        with self.assertRaisesRegex(ValueError, 'homogeneous'):
            self.arguments()
        matrix[3][1] = 0
        matrix[2][3] = 10
        with self.assertRaisesRegex(ValueError, 'disagree'):
            self.arguments()
        matrix[2][3] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.arguments()

    def test_yaml_only_explicit_opt_out(self):
        yaml = self.path.with_name('map.yaml')
        yaml.write_text('image: map.pgm\n')
        context = LaunchContext()
        context.launch_configurations.update({'map_yaml': str(yaml), 'source_frame': 'droid_map',
            'target_frame': 'map', 'use_sim_time': 'false', 'publish_transform': 'true'})
        with self.assertRaisesRegex(FileNotFoundError, 'Missing alignment'):
            map2d_launch._setup(context)
        context.launch_configurations['publish_transform'] = 'false'
        self.assertEqual(len(map2d_launch._setup(context)), 2)
        self.arguments()
        context.launch_configurations['publish_transform'] = 'true'
        self.assertEqual(len(map2d_launch._setup(context)), 3)

    def test_mismatched_frames(self):
        self.data['target_frame'] = 'other'
        with self.assertRaisesRegex(ValueError, 'frame names'):
            self.arguments()
