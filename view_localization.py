#!/usr/bin/env python3
"""View a localization CSV over its reference map; supports headless PLY export."""

import argparse
import csv
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from localization.map import ReferenceMap
from localization.offline_video import OfflineVideo, PlaybackClock
from reconstruction_view import build_reconstruction, configure_rendering, create_camera_actor


DIRECT_COLOR = [1., .25, .1]
ODOMETRY_COLOR = [0., .9, .8]


def colored_trajectory(rows):
    """Connect adjacent valid rows within the same verified chain."""
    points, edges, colors = [], [], []
    previous = None
    for row in rows:
        point = np.array([float(row[k]) for k in ("x", "y", "z")])
        if row["status"] == "lost" or not np.isfinite(point).all():
            previous = None
            continue
        index = len(points)
        points.append(point)
        chain = row.get("segment_id"), row.get("generation")
        if (previous is not None and previous[1] == chain
                and ("segment_id" not in row or row["segment_id"] not in (None, ""))):
            edges.append([previous[0], index])
            relative = previous[2] == "odometry" or row["status"] == "odometry"
            colors.append(ODOMETRY_COLOR if relative else DIRECT_COLOR)
        previous = index, chain, row["status"]
    return (np.array(points).reshape(-1, 3), np.array(edges, dtype=int).reshape(-1, 2),
            np.array(colors).reshape(-1, 3))


def trajectory_segments(rows):
    points, edges, _ = colored_trajectory(rows)
    return points, edges


def build_geometry(reference_map, rows, scale=1., stride=2, filter_threshold=.005, filter_count=3):
    import open3d as o3d
    cloud, _ = build_reconstruction(reference_map.path, filter_threshold, filter_count, stride)
    cloud.scale(scale, center=(0, 0, 0))

    def lines(points, edges, color):
        geometry = o3d.geometry.LineSet()
        geometry.points = o3d.utility.Vector3dVector(points)
        geometry.lines = o3d.utility.Vector2iVector(edges)
        geometry.paint_uniform_color(color)
        return geometry

    centers = reference_map.centers * scale
    old = lines(centers, np.array([[i, i + 1] for i in range(len(centers) - 1)]).reshape(-1, 2), [.2, .5, 1.])
    points, edges, colors = colored_trajectory(rows)
    new = lines(points, edges, DIRECT_COLOR)
    new.colors = o3d.utility.Vector3dVector(colors)
    return cloud, old, new


def screen_size():
    """Use physical screen dimensions when a desktop is available."""
    try:
        import tkinter
    except ImportError:
        return 1280, 720
    try:
        root = tkinter.Tk()
        try:
            root.withdraw()
            return root.winfo_screenwidth(), root.winfo_screenheight()
        finally:
            root.destroy()
    except tkinter.TclError:
        return 1280, 720


def comparison_layout(width, height):
    """Reserve room for desktop panels, window decorations and a horizontal gap."""
    side = min(40, width // 16)
    top = min(90, height // 8)
    gap = min(80, width // 8)
    available_height = max(1, height - top - min(120, height // 5))
    map_size = max(1, min(960, (width - 2 * side - gap) // 2, available_height))
    video_left = side + map_size + gap
    return (dict(left=side, top=top, width=map_size, height=map_size),
            dict(left=video_left, top=top, width=max(1, min(1440, width - video_left - side)),
                 height=available_height))


def resize_video(image, width, height):
    factor = min(1., width / image.shape[1], height / image.shape[0])
    size = (max(1, round(image.shape[1] * factor)), max(1, round(image.shape[0] * factor)))
    return cv2.resize(image, size) if size != (image.shape[1], image.shape[0]) else image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--map", type=Path, help="Defaults to map path in metadata.json")
    parser.add_argument("--frame", type=int, help="Initial original video frame index")
    parser.add_argument("--step", type=int, default=1, help="Rows to advance with N/P")
    parser.add_argument("--cloud-stride", type=int, default=2, help="Pixel stride; 2 matches view_reconstruction")
    parser.add_argument("--filter-threshold", "--filter_threshold", type=float, default=.005,
                        help="Multi-view depth threshold, as in view_reconstruction")
    parser.add_argument("--filter-count", "--filter_count", type=int, default=3,
                        help="Required agreeing views, as in view_reconstruction")
    parser.add_argument("--show-video", action="store_true", help="Show source image at selected PTS")
    parser.add_argument("--export", type=Path, help="Export map and trajectory geometries as PLY")
    parser.add_argument("--no-window", action="store_true", help="Only load/check/export geometry")
    parser.add_argument("--screenshot", type=Path, help="Render a PNG in a hidden window and exit (requires a display)")
    args = parser.parse_args()
    if args.step < 1 or args.cloud_stride < 1:
        parser.error("--step and --cloud-stride must be positive")
    if args.screenshot and args.no_window:
        parser.error("--screenshot requires rendering; omit --no-window")
    with args.trajectory.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("Trajectory contains no rows")
    metadata = json.loads(args.trajectory.with_name("metadata.json").read_text())
    reference_map = ReferenceMap.load(args.map or metadata["map"])
    if reference_map.digest != metadata["map_sha256"]:
        parser.error("Map content does not match the map used for localization")
    scale = metadata.get("position_scale", 1.)
    cloud, old, new = build_geometry(reference_map, rows, scale, args.cloud_stride,
                                     args.filter_threshold, args.filter_count)
    import open3d as o3d
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_point_cloud(str(args.export / "map.ply"), cloud):
            raise OSError("Could not export map")
        for name, geometry in [("map_trajectory", old), ("video_trajectory", new)]:
            if len(geometry.lines) and not o3d.io.write_line_set(str(args.export / f"{name}.ply"), geometry):
                raise OSError(f"Could not export {name}")
    print(f"Map points: {len(cloud.points)}; trajectory rows: {len(rows)}; valid positions: {len(new.points)}")
    if args.no_window:
        return
    clock = PlaybackClock(rows)
    show_video = args.show_video and not args.screenshot and isinstance(metadata.get("video"), dict)
    if args.show_video and not args.screenshot and not show_video:
        print("No source video metadata; opening map only.")
    map_window = dict(width=960, height=960)
    video_window = None
    if show_video:
        # Qt can otherwise auto-scale an already screen-sized image on X11.
        # Explicit user DPI settings retain priority.
        os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")
        map_window, video_window = comparison_layout(*screen_size())
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window_name="Localization: N/P frame, Space play/pause",
                             visible=not bool(args.screenshot), **map_window):
        raise RuntimeError("Cannot open visualization window; use --no-window --export for headless export")
    configure_rendering(vis)
    for geometry in [cloud, old, new]:
        if len(geometry.points):
            vis.add_geometry(geometry)
    # Show the same reference-camera frustums as view_reconstruction. These also
    # give both viewers the same scene bounds and initial view scale.
    for pose in reference_map.poses:
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix().T
        matrix[:3, 3] = -matrix[:3, :3] @ pose[:3] * scale
        vis.add_geometry(create_camera_actor(matrix, scale=.05 * scale))
    centers = reference_map.centers
    span = np.linalg.norm(np.ptp(centers, axis=0))
    camera_size = max(span * .02, .01) * scale
    camera = o3d.geometry.LineSet()
    state = {"row": 0, "playing": False, "camera_added": False}
    if args.frame is not None:
        state["row"] = min(range(len(rows)), key=lambda i: abs(int(rows[i]["frame_index"]) - args.frame))
    video = None
    decoder = None
    video_window_created = False

    def show(index, seek=False):
        row = rows[index]
        image = decoder.read(row, seek=seek) if decoder is not None else None
        state["row"] = index
        print(f"Frame {row['frame_index']}, {row['timestamp_sec']} s: {row['status']}  "
              f"xyz=({row['x']}, {row['y']}, {row['z']})"
              + (f"  repeat of frame {row['representative_frame']}" if row.get("repeat") == "1" else ""))
        if state["camera_added"]:
            vis.remove_geometry(camera, reset_bounding_box=False)
            state["camera_added"] = False
        if row["status"] != "lost":
            center = np.array([float(row[k]) for k in ("x", "y", "z")])
            rotation = Rotation.from_quat([float(row[k]) for k in ("qx", "qy", "qz", "qw")]).as_matrix()
            base = np.array([[0, 0, 0], [-1, -.6, 1.5], [1, -.6, 1.5], [1, .6, 1.5], [-1, .6, 1.5]])
            camera.points = o3d.utility.Vector3dVector((base * camera_size) @ rotation.T + center)
            camera.lines = o3d.utility.Vector2iVector([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
            camera.paint_uniform_color(ODOMETRY_COLOR if row["status"] == "odometry" else [1, .8, 0])
            vis.add_geometry(camera, reset_bounding_box=False)
            state["camera_added"] = True
        if image is not None:
            cv2.imshow("Source video", resize_video(image, video_window["width"],
                                                   video_window["height"]))
            cv2.waitKey(1)

    def jump(index, next_frame=False):
        index = max(0, min(len(rows) - 1, index))
        if index != state["row"]:
            adjacent = (next_frame and index == state["row"] + 1 and
                        int(rows[index]["frame_index"]) == int(rows[state["row"]]["frame_index"]) + 1)
            show(index, seek=not adjacent)
        if state["playing"]:
            clock.start(index, time.monotonic())
        return False

    def toggle(_):
        state["playing"] = not state["playing"]
        if state["playing"]:
            clock.start(state["row"], time.monotonic())
        return False

    def animate(_):
        index = state["row"]
        if state["playing"] and index < len(rows) - 1:
            due = clock.due(index, time.monotonic())
            if due != index:
                show(due)
        if video is not None:
            cv2.waitKey(1)
        return False

    vis.register_key_callback(ord("N"), lambda _: jump(state["row"] + args.step, next_frame=True))
    vis.register_key_callback(ord("P"), lambda _: jump(state["row"] - args.step))
    # Open3D uses GLFW key identifiers for Home/End.
    vis.register_key_callback(268, lambda _: jump(0))
    vis.register_key_callback(269, lambda _: jump(len(rows) - 1))
    vis.register_key_callback(32, toggle)
    vis.register_animation_callback(animate)
    try:
        if show_video:
            import av
            source = metadata.get("input")
            if not source:
                raise ValueError("Source video path is missing from metadata.json")
            try:
                video = av.open(source)
            except (OSError, ValueError, av.error.FFmpegError) as exc:
                raise RuntimeError(f"Cannot open source video {source}: {exc}") from exc
            decoder = OfflineVideo(video, metadata["video"])
            cv2.namedWindow("Source video", cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
            video_window_created = True
            cv2.moveWindow("Source video", video_window["left"], video_window["top"])
        if metadata.get("mode") == "droid_fixed_map_continuous":
            print("Trajectory: orange = map localization, turquoise = odometry; "
                  "camera: yellow = map localization, turquoise = odometry.")
        print("N/P: next/previous row(s); Home/End: first/last; Space: play/pause. "
              "Late playback skips rendering intermediate rows to catch up with source time.")
        show(state["row"], seek=True)
        if args.screenshot:
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(str(args.screenshot), do_render=True)
            if not args.screenshot.is_file():
                raise OSError(f"Could not save screenshot: {args.screenshot}")
            print(f"Screenshot: {args.screenshot}")
        else:
            vis.run()
    finally:
        vis.destroy_window()
        if video is not None:
            video.close()
        if video_window_created:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
