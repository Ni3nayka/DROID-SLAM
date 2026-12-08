#!/usr/bin/env python3
"""Validate live metric localization against the real easy_run ROS 2 bag.

Run from the activated DROID runtime with Jazzy and ros/install sourced. The
runner owns only its own subprocess groups in an isolated ROS domain. It does
not start a physical robot or replay command, odometry, depth or LiDAR topics.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[1]
COLOR = '/camera/color/image_raw/png'
INFO = '/camera/color/camera_info'
# The bag retained one transient-local image from the preceding mapping run.
STALE_IMAGE = 1796660732914206055
FIRST_IMAGE = 1796660758166416748


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stamp_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def image_inventory(bag):
    """Read authoritative MCAP records; never decompress the image PNG payloads."""
    from rosbags.highlevel import AnyReader

    with AnyReader([Path(bag)]) as reader:
        start_ns = reader.start_time
        connections = [c for c in reader.connections if c.topic == COLOR and
                       c.msgtype == 'sensor_msgs/msg/CompressedImage']
        require(connections, f'Bag lacks {COLOR} CompressedImage messages')
        records = [(stamp_ns(reader.deserialize(raw, conn.msgtype).header), record_ns)
                   for conn, record_ns, raw in reader.messages(connections=connections)]
    require(records, 'Bag contains no color images')
    return start_ns, records


def tested_image_stamps(start_ns, records, seconds=None):
    """Genuine source image stamps in the requested *record-time* playback range."""
    stop_ns = None if seconds is None else start_ns + round(seconds * 1e9)
    return {stamp for stamp, record_ns in records if stamp != STALE_IMAGE and
            start_ns <= record_ns and (stop_ns is None or record_ns <= stop_ns)}


def source_pose_coverage(poses, source_stamps):
    """Compare each pose to the selected bag records, not a lossy DDS monitor."""
    pose_stamps = {p['stamp_ns'] for p in poses}
    require(len(pose_stamps) == len(poses), 'Duplicate pose timestamp')
    require(pose_stamps <= source_stamps,
            f'Pose timestamps outside genuine bag playback records: {sorted(pose_stamps - source_stamps)[:10]}')
    require(source_stamps, 'No genuine images in the selected playback range')
    return pose_stamps, len(pose_stamps) / len(source_stamps)


def coordinates(position, rotation):
    return [position.x, position.y, position.z, rotation.x, rotation.y, rotation.z, rotation.w]


def stop(process):
    if process is None or process.poll() is not None:
        return
    for sig, timeout in [(signal.SIGINT, 20), (signal.SIGTERM, 5), (signal.SIGKILL, 5)]:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError(f'Cannot stop owned process group {process.pid}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, default=ROOT / 'outputs/mapping/reconstruction1.pth')
    parser.add_argument('--bag', type=Path, default=ROOT / 'log_bag_2026-12-07/easy_run')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--domain-id', type=int, default=64)
    parser.add_argument('--gui', action='store_true', help='Open the actual visible map and camera preview')
    parser.add_argument('--seconds', type=float, help='Limit playback for a shorter smoke test')
    parser.add_argument('--min-valid-fraction', type=float, default=.25,
                        help='Minimum fraction of genuine bag image timestamps in the playback interval with a published pose')
    parser.add_argument('--min-poses', type=int, default=20)
    parser.add_argument('--min-motion', type=float, default=.3, help='Minimum displacement from first pose in meters')
    parser.add_argument('--start-radius', type=float, default=.5, help='Maximum norm of first valid camera position (meters)')
    args = parser.parse_args(argv)
    require(0 <= args.domain_id <= 232, 'Invalid ROS_DOMAIN_ID')
    require(args.seconds is None or args.seconds > 0, '--seconds must be positive')
    require(0 <= args.min_valid_fraction <= 1 and args.min_poses > 0 and args.min_motion >= 0 and args.start_radius > 0,
            'Invalid acceptance thresholds')
    require(args.map.is_file() and (args.bag / 'metadata.yaml').is_file(), 'Missing map or bag')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ['ROS_DOMAIN_ID'] = str(args.domain_id)
    launch_cmd = ['ros2', 'launch', 'droid_slam', 'mapping_localization.launch.py',
                  f'map_path:={args.map.resolve()}', f'output_dir:={output / "localization"}',
                  f'show_gui:={str(args.gui).lower()}', f'show_preview:={str(args.gui).lower()}']
    play_cmd = ['ros2', 'bag', 'play', str(args.bag.resolve()), '--clock', '100',
                '--topics', COLOR, INFO, '--disable-keyboard-controls']
    if args.seconds is not None:
        play_cmd += ['--playback-duration', str(args.seconds)]
    result = {'completed': False, 'map': str(args.map.resolve()), 'bag': str(args.bag.resolve()),
              'output': str(output), 'ros_domain_id': args.domain_id, 'gui': args.gui,
              'playback_seconds_limit': args.seconds, 'commands': {'localizer': launch_cmd, 'player': play_cmd},
              'acceptance': {'min_image_pose_fraction': args.min_valid_fraction, 'min_poses': args.min_poses,
                             'min_motion_m': args.min_motion, 'start_radius_m': args.start_radius}}
    localizer = player = monitor = None
    images, infos, poses, transforms, packets, diagnostics = set(), set(), [], [], [], []
    started = time.monotonic()
    ros_initialized = False
    try:
        bag_start_ns, source_records = image_inventory(args.bag)
        source_stamps = tested_image_stamps(bag_start_ns, source_records, args.seconds)
        result.update(bag_start_ns=bag_start_ns, source_image_count=len(source_records),
                      source_genuine_image_count=len(tested_image_stamps(bag_start_ns, source_records)),
                      tested_range_image_count=len(source_stamps))
        require(source_stamps, 'No genuine images in requested playback interval')
        rclpy.init(args=[])
        ros_initialized = True
        monitor = rclpy.create_node('droid_bag_validation')
        image_qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT)
        monitor.create_subscription(CompressedImage, COLOR, lambda m: images.add(stamp_ns(m.header)), image_qos)
        monitor.create_subscription(CameraInfo, INFO, lambda m: infos.add(stamp_ns(m.header)), image_qos)
        monitor.create_subscription(String, '/droid_slam/status', lambda m: packets.append(json.loads(m.data)), 100)
        monitor.create_subscription(DiagnosticArray, '/droid_slam/diagnostics',
                                    lambda m: diagnostics.extend((d.level[0] if isinstance(d.level, bytes) else d.level,
                                                                 d.message) for d in m.status), 100)
        monitor.create_subscription(PoseStamped, '/droid_slam/pose', lambda m: poses.append({
            'stamp_ns': stamp_ns(m.header), 'frame': m.header.frame_id,
            'xyz_xyzw': coordinates(m.pose.position, m.pose.orientation), 'observed_monotonic': time.monotonic()}), 100)
        monitor.create_subscription(TFMessage, '/tf', lambda m: transforms.extend({
            'stamp_ns': stamp_ns(t.header), 'frame': t.header.frame_id, 'child': t.child_frame_id,
            'xyz_xyzw': coordinates(t.transform.translation, t.transform.rotation)}
            for t in m.transforms), 100)

        def spin():
            rclpy.spin_once(monitor, timeout_sec=.01)
            require(localizer is None or localizer.poll() is None,
                    f'Localizer exited unexpectedly; see {output / "node.log"}')
            require(not any(p.get('state') == 'ERROR' for p in packets),
                    f'Localizer reported ERROR; see {output / "node.log"}')

        # DDS discovery is also a chance to detect existing unrelated publishers.
        for _ in range(50):
            rclpy.spin_once(monitor, timeout_sec=.02)
        require(not any(monitor.count_publishers(topic) for topic in (COLOR, INFO, '/droid_slam/status',
                                                                      '/droid_slam/pose', '/clock', '/tf')),
                'Validation ROS domain already contains publishers; choose an unused --domain-id')
        with (output / 'node.log').open('w') as node_log, (output / 'bag.log').open('w') as bag_log:
            localizer = subprocess.Popen(launch_cmd, stdout=node_log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 300
            while not any(p.get('state') == 'WAITING_IMAGE' for p in packets):
                spin()
                require(time.monotonic() < deadline, 'Timed out waiting for map matcher and GUI to load')
            result['startup_seconds'] = time.monotonic() - started
            player = subprocess.Popen(play_cmd, stdout=bag_log, stderr=subprocess.STDOUT, start_new_session=True)
            playback_started = time.monotonic()
            deadline = playback_started + max(120, (args.seconds or 60) + 60)
            while player.poll() is None:
                spin()
                require(time.monotonic() < deadline, 'Timed out waiting for bag playback to finish')
            playback_ended = time.monotonic()
            result.update(player_exit_code=player.returncode, playback_wall_seconds=playback_ended - playback_started)
            require(player.returncode == 0, 'ros2 bag play failed; see bag.log')
            while time.monotonic() < playback_ended + 3.:
                spin()
            result['stale_after_eof'] = bool(packets and packets[-1].get('state') == 'STALE'
                                             and not packets[-1].get('valid') and packets[-1].get('position') is None)
            result['poses_after_eof_grace'] = sum(p['observed_monotonic'] > playback_ended + 1. for p in poses)
            stop(localizer)
            result['localizer_exit_code'] = localizer.returncode
            localizer = None
        report = json.loads((output / 'localization/ros_report.json').read_text())
        metadata = json.loads((output / 'localization/metadata.json').read_text())
        result['ros_report'] = report
        result['calibration'] = metadata.get('calibration')
        result['ros_parameters'] = metadata.get('ros_parameters')
        require(result['localizer_exit_code'] == 0, 'Localizer did not exit cleanly')
        require(metadata.get('ros_parameters', {}).get('scale_to_meters') == 1.0, 'Map is not published at metric scale')
        require(report.get('error') is None, f'Localizer error: {report.get("error")}')
        require(result['calibration'] and result['calibration'].get('source') == INFO, 'Missing or wrong CameraInfo calibration')
        require(result['stale_after_eof'] and not result['poses_after_eof_grace'], 'Pose did not expire cleanly after bag EOF')
        require(not any(level == DiagnosticStatus.ERROR for level, _ in diagnostics), 'ERROR received on diagnostics topic')
        bad_inputs = [p for p in packets if p.get('state') == 'INVALID_INPUT']
        unexpected_inputs = [p for p in bad_inputs if not (p.get('ros_stamp_ns') == STALE_IMAGE and
                             'expired ROS timestamp' in p.get('reason', ''))]
        result['invalid_input_reasons'] = dict(Counter(p.get('reason') for p in bad_inputs))
        require(not unexpected_inputs, f'Unexpected INVALID_INPUT: {unexpected_inputs[:3]}')
        require(infos, 'No camera calibration messages observed')
        require(len(poses) >= args.min_poses, f'Only {len(poses)} poses published')
        pose_stamps, fraction = source_pose_coverage(poses, source_stamps)
        result['pose_stamps_not_received_by_monitor'] = len(pose_stamps - images)
        require(all(p['stamp_ns'] >= FIRST_IMAGE and p['frame'] == 'droid_map' for p in poses),
                'Pose contains stale timestamp or incorrect map frame')
        xyzq = np.array([p['xyz_xyzw'] for p in poses])
        require(np.isfinite(xyzq).all() and np.allclose(np.linalg.norm(xyzq[:, 3:], axis=1), 1., atol=1e-3),
                'Pose has nonfinite coordinates or nonunit quaternion')
        tf_by_stamp = {t['stamp_ns']: t for t in transforms if t['child'] == 'droid_camera_optical_frame'}
        missing_tf = pose_stamps - tf_by_stamp.keys()
        require(not missing_tf, f'TF missing for {len(missing_tf)} poses')
        require(all(tf_by_stamp[p['stamp_ns']]['frame'] == 'droid_map' and
                    np.allclose(tf_by_stamp[p['stamp_ns']]['xyz_xyzw'], p['xyz_xyzw']) for p in poses),
                'TF disagrees with PoseStamped')
        start = float(np.linalg.norm(xyzq[0, :3]))
        extent = float(np.linalg.norm(xyzq[:, :3] - xyzq[0, :3], axis=1).max())
        result.update(first_pose=poses[0], first_pose_distance_m=start, movement_extent_m=extent,
                      valid_image_fraction=fraction, tf_unique_count=len(tf_by_stamp))
        require(start <= args.start_radius, f'Initial pose {start:.3f}m away from mapping origin')
        require(extent >= args.min_motion, f'Position moved only {extent:.3f}m')
        require(fraction >= args.min_valid_fraction, f'Valid pose/image fraction only {fraction:.1%}')
        result['clean_shutdown'] = True
        result['completed'] = True
    except (Exception, KeyboardInterrupt) as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        for process in (player, localizer):
            try:
                stop(process)
            except Exception as exc:
                result.update(completed=False, cleanup_error=str(exc))
        if monitor is not None:
            monitor.destroy_node()
        if ros_initialized and rclpy.ok():
            rclpy.shutdown()
        result.update(received_image_stamps=len(images), received_camera_info_stamps=len(infos),
                      pose_count=len(poses), status_counts=dict(Counter(p.get('state') for p in packets)),
                      status_reasons=dict(Counter(p.get('reason') for p in packets)),
                      elapsed_seconds=time.monotonic() - started)
        # Preserve evidence even when an acceptance assertion failed.
        (output / 'observed_poses.json').write_text(json.dumps(poses, indent=2) + '\n')
        (output / 'observed_status.json').write_text(json.dumps(packets, indent=2) + '\n')
        (output / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
