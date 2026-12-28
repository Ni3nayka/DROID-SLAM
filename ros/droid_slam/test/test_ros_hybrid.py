"""Exercise the hybrid ROS consumer and the real pose/TF publishing path."""

from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'ros/droid_slam'))
sys.path.insert(0, str(ROOT))

import json
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from droid_slam.node import LocalizationNode
from droid_slam.image_source import RosFrame
import localization.droid_odometry as native_module
from tests_localization.test_hybrid import A, BGR, EPOCH, FakeMatcher, FakeOdometry, transform
from scipy.spatial.transform import Rotation


class ImmediateMatcher(FakeMatcher):
    def poll(self):
        if self.busy:
            self.match()
        return super().poll()


def test_hybrid_ros_exact_stamps_scale_tf_and_loss(tmp_path):
    native = FakeOdometry()
    map_path, calib_path = tmp_path / 'fixture.pth', tmp_path / 'calib.txt'
    map_path.touch()
    calib_path.write_text('120 125 32 24\n')
    arguments = ['--ros-args', '-p', f'map_path:={map_path}', '-p', f'calib_path:={calib_path}',
        '-p', 'calib_width:=64', '-p', 'calib_height:=48', '-p', 'pixels:=3072',
        '-p', 'tracking_backend:=hybrid', '-p', 'show_gui:=false', '-p', 'show_preview:=false',
        '-p', 'check_header_age:=true', '-p', 'max_frame_age:=0.5', '-p', 'scale_to_meters:=2.0',
        '-p', 'publish_tf:=true', '-p', 'map_frame:=fixture_map', '-p', 'camera_frame:=fixture_optical']
    packets, poses, tfs = [], [], []
    rclpy.init(args=arguments, domain_id=81)
    localizer = consumer = executor = None
    try:
        with patch('droid_slam.node.BackgroundMatcher', ImmediateMatcher), \
                patch.object(native_module, 'NativeDroidOdometry', return_value=native):
            localizer = LocalizationNode()
            consumer = Node('hybrid_fixture')
            consumer.create_subscription(String, '/droid_slam/status', lambda m: packets.append(json.loads(m.data)), 10)
            consumer.create_subscription(PoseStamped, '/droid_slam/pose', poses.append, 10)
            consumer.create_subscription(TFMessage, '/tf', tfs.append, 10)
            executor = SingleThreadedExecutor()
            executor.add_node(localizer)
            executor.add_node(consumer)

            def wait(predicate, seconds=4.):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    executor.spin_once(timeout_sec=.005)
                    if predicate():
                        return
                raise AssertionError(f'ROS wait timed out, error={localizer.error}, last packets={packets[-2:]}')

            # The worker may finish waiting_for_camera before DDS discovery.
            wait(lambda: localizer.state == 'WAITING_IMAGE' and localizer.status_pub.get_subscription_count() > 0)

            def send(index, stamp, camera='fixture_input', received=None, header_age_ns=2000000):
                image = Image(height=48, width=64, encoding='bgr8', step=192, data=BGR.tobytes())
                image.header.frame_id = camera
                image.header.stamp.sec, image.header.stamp.nanosec = divmod(stamp, 1000000000)
                # Supply the exact simulated ROS clock and host receipt pair.
                received = time.monotonic() if received is None else received
                localizer.frames.put(RosFrame(index, image, received, stamp + header_age_ns))
                wait(lambda: any(p.get('frame_index') == index for p in packets))
                return next(p for p in reversed(packets) if p.get('frame_index') == index)

            stamp = lambda i: EPOCH + 16666667 * i
            for i in range(3):
                assert not send(i, stamp(i))['valid']
            for i in (3, 4):
                packet = send(i, stamp(i))
                assert packet['valid'] and packet['method'] == 'droid_odometry'
                assert packet['ros_stamp_ns'] == stamp(i)
                assert packet['anchor_stamp_ns'] == stamp(2)
                wait(lambda: len(poses) >= i - 2 and len(tfs) >= i - 2)
                p = poses[-1]
                assert (p.header.stamp.sec, p.header.stamp.nanosec) == divmod(stamp(i), 1000000000)
                assert p.header.frame_id == 'fixture_map'
                t = tfs[-1].transforms[0]
                assert t.header == p.header and t.child_frame_id == 'fixture_optical'
                expected = 2 * np.asarray(packet['position'])
                np.testing.assert_allclose([p.pose.position.x, p.pose.position.y, p.pose.position.z], expected)
                np.testing.assert_allclose([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z], expected)
                q = p.pose.orientation
                np.testing.assert_allclose(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), A @ transform(i)[:3, :3], atol=1e-8)
            count, tf_count = len(poses), len(tfs)
            localizer._send(dict(packet, valid_until_monotonic=time.monotonic()-1.))
            wait(lambda: any(p.get('reason') == 'publisher_deadline' for p in packets))
            assert localizer.last_packet['position'] is None
            assert len(poses) == count and len(tfs) == tf_count
            # Distinct rejected images must have their own source and latency metadata.
            stale_stamp = stamp(5) + 200000000
            stale_received = time.monotonic() - .7
            stale = send(5, stale_stamp, received=stale_received, header_age_ns=20000000)
            assert not stale['valid'] and stale['reason'] == 'frame_expired_in_input_queue'
            assert stale['position'] is None and stale['quaternion_xyzw'] is None
            assert stale['ros_stamp_ns'] == stale_stamp and stale['timestamp_sec'] == stale_stamp / 1e9
            assert stale['timestamp_source'] == 'ros_header' and stale['received_monotonic'] == stale_received
            assert stale['frame_age_ms'] >= 700.
            assert 0 <= stale['processing_ms'] <= stale['frame_age_ms'] - 650.
            np.testing.assert_allclose(stale['image_to_pose_ms'], stale['frame_age_ms'] + 20., atol=1e-5)
            header_stamp = stale_stamp + 16666667
            header_received = time.monotonic()
            stale_header = send(6, header_stamp, received=header_received, header_age_ns=600000000)
            assert not stale_header['valid'] and stale_header['reason'] == 'expired_ros_timestamp'
            assert stale_header['ros_stamp_ns'] == header_stamp and stale_header['timestamp_sec'] == header_stamp / 1e9
            assert stale_header['received_monotonic'] == header_received
            np.testing.assert_allclose(stale_header['image_to_pose_ms'], stale_header['frame_age_ms'] + 600., atol=1e-5)
            assert len(poses) == count and len(tfs) == tf_count
            # Backward stamp and a changed image frame each create a fresh generation.
            reversed_packet = send(7, EPOCH - 1)
            assert not reversed_packet['valid'] and reversed_packet['anchor_frame_id'] is None
            assert reversed_packet['odometry_generation'] > packet['odometry_generation']
            changed = send(8, EPOCH, 'other_input')
            assert not changed['valid'] and changed['odometry_generation'] > reversed_packet['odometry_generation']
            assert len(poses) == count and len(tfs) == tf_count
            assert localizer.error is None
    finally:
        if localizer:
            localizer.close()
        if executor:
            executor.shutdown()
        if localizer:
            localizer.destroy_node()
        if consumer:
            consumer.destroy_node()
        rclpy.shutdown()
