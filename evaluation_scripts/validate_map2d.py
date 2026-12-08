#!/usr/bin/env python3
"""Validate map2d PGM/YAML and its actual Nav2 Map Server/TF publication."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from tf2_msgs.msg import TFMessage
from lifecycle_msgs.srv import GetState
from scipy.spatial.transform import Rotation
import yaml


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stop(process):
    if process is not None and process.poll() is None:
        # Launch forwards SIGINT to each child. Sending it to the whole group
        # as well can interrupt the same Python child twice during cleanup.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True, help='Export directory or map.yaml')
    parser.add_argument('--output', type=Path, required=True, help='Fresh validation directory')
    parser.add_argument('--domain-id', type=int, default=77)
    args = parser.parse_args(argv)
    path = args.map.resolve()
    if path.is_dir():
        path /= 'map.yaml'
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'completed': False, 'map_yaml': str(path), 'ros_domain_id': args.domain_id}
    process = node = None
    initialized = False
    try:
        metadata = yaml.safe_load(path.read_text())
        frame = json.loads(path.with_name('frame_transform.json').read_text())
        expected = np.load(path.with_name('occupancy.npy'), allow_pickle=False)
        image = cv2.imread(str(path.parent / metadata['image']), cv2.IMREAD_GRAYSCALE)
        require(image is not None, 'PGM cannot be read')
        probability = 1.-np.flipud(image).astype(float)/255
        decoded = np.full(image.shape, -1, np.int8)
        decoded[probability < metadata['free_thresh']] = 0
        decoded[probability > metadata['occupied_thresh']] = 100
        require(np.array_equal(decoded, expected), 'PGM occupancy or row orientation differs')
        os.environ['ROS_DOMAIN_ID'] = str(args.domain_id)
        rclpy.init(args=[]); initialized = True
        node = rclpy.create_node('map2d_validation')
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        maps, transforms, late = [], [], []
        node.create_subscription(OccupancyGrid, '/map', maps.append, qos)
        node.create_subscription(TFMessage, '/tf_static', lambda m: transforms.extend(m.transforms), qos)
        for _ in range(25):
            rclpy.spin_once(node, timeout_sec=.02)
        require(node.count_publishers('/map') == 0, 'Choose an unused ROS domain')
        command = ['ros2', 'launch', 'droid_slam', 'map2d.launch.py', f'map_yaml:={path}',
                   f'source_frame:={frame["source_frame"]}', f'target_frame:={frame["target_frame"]}']
        result['command'] = command
        with (args.output / 'map_server.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic()+30
            while not maps or not any(t.child_frame_id == frame['source_frame'] for t in transforms):
                require(process.poll() is None, 'Map server launch exited early')
                require(time.monotonic() < deadline, 'Timed out waiting for map/TF')
                rclpy.spin_once(node, timeout_sec=.05)
            message = maps[-1]
            require(message.header.frame_id == frame['target_frame'], 'Wrong map frame')
            require((message.info.height, message.info.width) == expected.shape, 'Wrong map dimensions')
            require(np.isclose(message.info.resolution, metadata['resolution']), 'Wrong map resolution')
            require(np.allclose([message.info.origin.position.x, message.info.origin.position.y], metadata['origin'][:2]), 'Wrong map origin')
            require(np.array_equal(np.asarray(message.data).reshape(expected.shape), expected), 'Nav2 published different occupancy')
            transform = next(t for t in transforms if t.child_frame_id == frame['source_frame'])
            require(transform.header.frame_id == frame['target_frame'], 'Wrong TF parent')
            q = transform.transform.rotation
            t = transform.transform.translation
            matrix = np.eye(4); matrix[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
            matrix[:3,3] = [t.x,t.y,t.z]
            require(np.allclose(matrix, frame['T_map_from_droid'], atol=1e-6), 'Wrong TF direction/matrix')
            client = node.create_client(GetState, '/map_server/get_state')
            require(client.wait_for_service(timeout_sec=5), 'Missing map server lifecycle service')
            future = client.call_async(GetState.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=5)
            require(future.done() and future.result().current_state.id == 3, 'Map server is not active')
            node.create_subscription(OccupancyGrid, '/map', late.append, qos)
            deadline = time.monotonic()+5
            while not late:
                require(time.monotonic() < deadline, 'Map is not transient-local for late subscribers')
                rclpy.spin_once(node, timeout_sec=.05)
            stop(process)
            require(process.returncode == 0, 'Map server launch did not close cleanly')
        result.update(completed=True, dimensions=list(expected.shape[::-1]),
            resolution=metadata['resolution'], map_matches_exactly=True,
            static_transform_matches=True, lifecycle_active=True, transient_local_late_join=True,
            cells={str(v): int((expected == v).sum()) for v in [-1,0,100]}, clean_exit=True)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        stop(process)
        if node is not None:
            node.destroy_node()
        if initialized and rclpy.ok():
            rclpy.shutdown()
        (args.output / 'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
