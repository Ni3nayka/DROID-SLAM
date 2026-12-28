"""Current-frame monocular DROID odometry for one serial tracking worker."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


_ROOT = Path(__file__).resolve().parents[1]
_WARMUP = 8


def _load_runtime(weights, buffer):
    # The upstream modules import their siblings by top-level names. Resolve
    # their path from this file since the installed ROS node can run anywhere.
    native_path = str(_ROOT / "droid_slam")
    if native_path not in sys.path:
        sys.path.insert(0, native_path)
    import torch
    from droid import Droid

    if not torch.cuda.is_available():
        raise RuntimeError("Hybrid odometry requires CUDA")

    class NetworkLoader(Droid):
        def __init__(self):
            self.load_weights(str(weights))

    network = NetworkLoader().net

    class Session(Droid):
        def load_weights(self, path):
            # All sequence-specific state is created afresh by Droid.__init__.
            self.net = network

    def start_sequence(shape):
        # Match the synchronous monocular demo settings. No visualization,
        # upsampling, or global terminate() pass is needed by a live frontend.
        args = SimpleNamespace(
            weights=str(weights), buffer=buffer, image_size=shape, stereo=False,
            disable_vis=True, upsample=False, filter_thresh=2.4, warmup=_WARMUP,
            beta=0.3, keyframe_thresh=4.0, frontend_thresh=16.0,
            frontend_window=25, frontend_radius=2, frontend_nms=1,
            backend_thresh=22.0, backend_radius=2, backend_nms=3,
        )
        return Session(args)

    return torch, start_sequence


def _camera_in_odometry(native_pose):
    # DROID stores camera_from_world as [tx, ty, tz, qx, qy, qz, qw].
    pose = native_pose.detach().cpu().double().numpy()
    if pose.shape != (7,) or not np.isfinite(pose).all():
        return None
    if abs(np.linalg.norm(pose[3:]) - 1.0) > 1e-3:
        return None
    rotation = Rotation.from_quat(pose[3:]).as_matrix().T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = rotation @ -pose[:3]
    return transform


def _current_native_pose(session, tick, image, intrinsics):
    video = session.video
    count = video.counter.value
    # The frontend may remove an older keyframe on the same update that
    # inserts this one. The counter alone cannot tell which frame it holds.
    indices = (video.tstamp[:count] == tick).nonzero().flatten()
    if len(indices):
        return video.poses[indices[-1]], "keyframes"

    # Filler uses slot N for its motion-only solve. Online, this slot already
    # holds the frontend's prediction for the next keyframe (pose AND depth).
    predicted_pose = video.poses[count].clone()
    predicted_disparity = video.disps[count].clone()
    try:
        filled = session.traj_filler([(tick, image, intrinsics)])
        return filled.data[0].clone(), "filled"
    finally:
        video.counter.value = count
        video.poses[count].copy_(predicted_pose)
        video.disps[count].copy_(predicted_disparity)


class NativeDroidOdometry:
    """Load weights now; create a size-specific graph on its first BGR frame."""

    def __init__(self, weights=_ROOT / "droid.pth", buffer=128):
        if not isinstance(buffer, int) or buffer < _WARMUP + 2:
            raise ValueError(f"DROID buffer must hold at least {_WARMUP + 2} frames")
        self._buffer = buffer
        self._torch, self._start_sequence = _load_runtime(weights, buffer)
        self._session = None
        self._K = self._shape = None
        self._tick = 0
        self.generation = 0
        self.stats = dict(track_calls=0, warmup=0, keyframes=0, filled=0,
                          resets=0, failures=0, last_reset=None, last_frame_id=None)

    def reset(self):
        """Begin a new odometry coordinate system, retaining trained weights."""
        self._reset("requested")

    def _reset(self, reason):
        self._session = None
        self._K = self._shape = None
        self._tick = 0
        self.generation += 1
        self.stats["resets"] += 1
        self.stats["last_reset"] = reason

    def track(self, frame_id, bgr, K):
        """Return T_oc for this image, or None during warmup or tracking loss."""
        shape = bgr.shape[:2]
        if (bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8
                or any(n <= 0 or n % 8 for n in shape)):
            raise ValueError("DROID requires a uint8 BGR image with dimensions divisible by 8")
        K = np.asarray(K)
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError("DROID requires a finite 3x3 camera matrix with positive focal lengths")

        if self._session is not None:
            if shape != self._shape or not np.array_equal(K, self._K):
                self._reset("geometry_changed")
            elif self._session.video.counter.value + 2 > self._buffer:
                self._reset("buffer_full")
            elif self._tick >= 2**24:
                self._reset("float32_tick_limit")

        try:
            if self._session is None:
                self._session = self._start_sequence(shape)
                self._shape, self._K = shape, K.copy()
            image = self._torch.from_numpy(np.ascontiguousarray(bgr)).permute(2, 0, 1)[None]
            intrinsics = self._torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                                             dtype=self._torch.float32)
            tick = self._tick
            self._tick += 1
            self.stats["track_calls"] += 1
            self.stats["last_frame_id"] = int(frame_id)
            self._session.track(tick, image, intrinsics=intrinsics)
            if not self._session.frontend.is_initialized:
                self.stats["warmup"] += 1
                return None
            native, source = _current_native_pose(self._session, tick, image, intrinsics)
            transform = _camera_in_odometry(native)
            if transform is None:
                self.stats["failures"] += 1
                self._reset("invalid_native_pose")
                return None
            self.stats[source] += 1
            return transform
        except Exception:
            self.stats["failures"] += 1
            self._reset("native_error")
            raise
