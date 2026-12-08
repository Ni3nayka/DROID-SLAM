"""Serve an exported 2D map and optionally its alignment to the DROID frame."""
import json
import math
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from droid_slam.bootstrap import repository


_TOL = 1e-6


def _matrix(value):
    if not isinstance(value, list) or len(value) != 4 or any(
        not isinstance(row, list) or len(row) != 4 for row in value
    ) or any(type(v) not in (int, float) or not math.isfinite(v) for row in value for v in row):
        raise ValueError('Expected a finite 4x4 transform matrix')
    if any(abs(a - b) > _TOL for a, b in zip(value[3], [0, 0, 0, 1])):
        raise ValueError('Invalid homogeneous transform row')
    r = value
    if any(abs(sum(r[k][i] * r[k][j] for k in range(3)) - (i == j)) > _TOL
           for i in range(3) for j in range(3)):
        raise ValueError('Transform rotation is not orthonormal')
    determinant = (r[0][0] * (r[1][1]*r[2][2] - r[1][2]*r[2][1])
                   - r[0][1] * (r[1][0]*r[2][2] - r[1][2]*r[2][0])
                   + r[0][2] * (r[1][0]*r[2][1] - r[1][1]*r[2][0]))
    if abs(determinant - 1) > _TOL:
        raise ValueError('Transform rotation is not proper')
    return r


def _quaternion(r):
    # Choose the largest quaternion component to avoid divisions near zero,
    # including rotations through 180 degrees.
    w2, x2, y2, z2 = (1+r[0][0]+r[1][1]+r[2][2],
                      1+r[0][0]-r[1][1]-r[2][2],
                      1-r[0][0]+r[1][1]-r[2][2],
                      1-r[0][0]-r[1][1]+r[2][2])
    k = max(range(4), key=[w2, x2, y2, z2].__getitem__)
    s = 2*math.sqrt([w2, x2, y2, z2][k])
    if k == 0:
        q = ((r[2][1]-r[1][2])/s, (r[0][2]-r[2][0])/s, (r[1][0]-r[0][1])/s, s/4)
    elif k == 1:
        q = (s/4, (r[0][1]+r[1][0])/s, (r[0][2]+r[2][0])/s, (r[2][1]-r[1][2])/s)
    elif k == 2:
        q = ((r[0][1]+r[1][0])/s, s/4, (r[1][2]+r[2][1])/s, (r[0][2]-r[2][0])/s)
    else:
        q = ((r[0][2]+r[2][0])/s, (r[1][2]+r[2][1])/s, s/4, (r[1][0]-r[0][1])/s)
    norm = math.sqrt(sum(v*v for v in q))
    return tuple(v/norm for v in q)


def transform_arguments(path, source_frame, target_frame):
    """Read T_map_from_droid, which is precisely parent-map/child-droid TF."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 1:
        raise ValueError('Unsupported frame_transform.json schema')
    if data.get('source_frame') != source_frame or data.get('target_frame') != target_frame:
        raise ValueError('Requested TF frame names do not match frame_transform.json')
    if not source_frame or not target_frame or source_frame == target_frame:
        raise ValueError('Source and target frames must be distinct and nonempty')
    transform = _matrix(data.get('T_map_from_droid'))
    inverse = _matrix(data.get('T_droid_from_map'))
    if any(abs(sum(transform[i][k]*inverse[k][j] for k in range(4)) - (i == j)) > _TOL
           for i in range(4) for j in range(4)):
        raise ValueError('Forward and inverse transforms disagree')
    args = ['--frame-id', target_frame, '--child-frame-id', source_frame]
    for key, value in zip(['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'],
                          tuple(row[3] for row in transform[:3]) + _quaternion(transform)):
        args.extend([f'--{key}', str(value)])
    return args


def _bool(context, name):
    value = LaunchConfiguration(name).perform(context).lower()
    if value not in ('true', 'false'):
        raise ValueError(f'{name} must be true or false')
    return value == 'true'


def _setup(context):
    value = lambda name: LaunchConfiguration(name).perform(context)
    path = Path(value('map_yaml')).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Map YAML does not exist: {path}')
    source_frame, target_frame = value('source_frame'), value('target_frame')
    if not target_frame:
        raise ValueError('target_frame must be nonempty')
    use_sim_time = _bool(context, 'use_sim_time')
    nodes = [
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[{'yaml_filename': str(path), 'frame_id': target_frame,
                          'topic_name': 'map', 'use_sim_time': use_sim_time}], output='screen'),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='map2d_lifecycle_manager', parameters=[{'autostart': True,
             'node_names': ['map_server'], 'use_sim_time': use_sim_time}], output='screen'),
    ]
    if _bool(context, 'publish_transform'):
        transform_path = path.with_name('frame_transform.json')
        if not transform_path.is_file():
            raise FileNotFoundError(f'Missing alignment: {transform_path}; use publish_transform:=false for YAML-only maps')
        nodes.append(Node(package='tf2_ros', executable='static_transform_publisher',
                          name='map2d_static_transform',
                          arguments=transform_arguments(transform_path, source_frame, target_frame),
                          parameters=[{'use_sim_time': use_sim_time}], output='screen'))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map_yaml', default_value=str(repository() / 'outputs/mapping/map2d/map.yaml')),
        DeclareLaunchArgument('source_frame', default_value='droid_map'),
        DeclareLaunchArgument('target_frame', default_value='map'),
        DeclareLaunchArgument('publish_transform', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        OpaqueFunction(function=_setup),
    ])
