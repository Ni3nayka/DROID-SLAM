"""Contract tests for the synchronous native odometry adapter (no GPU)."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from localization import droid_odometry as module


class FakeSession:
    def __init__(self, buffer):
        self.video = SimpleNamespace(
            counter=SimpleNamespace(value=0), tstamp=torch.full((buffer,), -1.0),
            poses=torch.zeros(buffer, 7), disps=torch.full((buffer, 2, 2), 3.0),
        )
        self.video.poses[:, -1] = 1
        self.frontend = SimpleNamespace(is_initialized=False)
        self.calls = []
        self.failure = None

    def track(self, tick, image, intrinsics):
        self.calls.append((tick, image.clone(), intrinsics.clone()))
        if self.failure == "track":
            raise RuntimeError("native track failed")
        if tick == 0:
            self.video.counter.value = 1
            self.video.tstamp[0] = tick
        elif tick == 1:
            self.frontend.is_initialized = True
            # A new current keyframe despite an unchanged counter.
            self.video.tstamp[0] = tick
            q = np.sqrt(0.5)
            self.video.poses[0] = torch.tensor([0, -2, 0, 0, 0, q, q])
        elif tick == 2:
            # Regular append which increments the keyframe counter.
            self.video.tstamp[1] = tick
            self.video.counter.value = 2
            self.video.poses[1, 0] = -3

    def traj_filler(self, stream):
        (tick, image, intrinsics), = stream
        last_tick, last_image, last_K = self.calls[-1]
        assert tick == last_tick
        assert torch.equal(image, last_image) and torch.equal(intrinsics, last_K)
        n = self.video.counter.value
        self.video.counter.value += 1
        self.video.poses[n, 0] = -7
        self.video.disps[n] = 500
        if self.failure == "filler":
            raise RuntimeError("native filler failed")
        if self.failure == "invalid quaternion":
            self.video.poses[n, -1] = 0.01
        if self.failure == "nonfinite":
            self.video.poses[n, 1] = float("nan")
        return SimpleNamespace(data=self.video.poses[n:n+1])


@pytest.fixture
def setup(monkeypatch):
    graphs, loads = [], []

    def loader(weights, buffer):
        loads.append(str(weights))
        def start(shape):
            session = FakeSession(buffer)
            graphs.append(session)
            return session
        return torch, start

    monkeypatch.setattr(module, "_load_runtime", loader)
    odometry = module.NativeDroidOdometry("example.pth", buffer=12)
    bgr = np.zeros((16, 24, 3), dtype=np.uint8)
    bgr[..., :] = [25, 99, 242]
    K = np.array([[8., 0, 3], [0, 9, 5], [0, 0, 1.]])
    return odometry, bgr, K, graphs, loads


def test_keyframes_current_tick_and_filler(setup):
    odometry, bgr, K, graphs, loads = setup
    assert loads == ["example.pth"] and not graphs
    origin = 1700000000000000001
    assert odometry.track(origin, bgr, K) is None
    tick, image, intrinsics = graphs[0].calls[0]
    assert tick == 0
    assert tuple(image.shape) == (1, 3, 16, 24)
    assert image.dtype == torch.uint8 and image[0, :, 3, 3].tolist() == [25, 99, 242]
    assert intrinsics.dtype == torch.float32 and intrinsics.tolist() == [8, 9, 3, 5]

    expected = [[0, 1, 0, 2], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    first = odometry.track(origin+10, bgr, K)
    np.testing.assert_allclose(first, expected, atol=1e-8)
    second = odometry.track(origin+30, bgr, K)
    np.testing.assert_allclose(second[:3, 3], [3, 0, 0])
    video = graphs[0].video
    pose, disparity = video.poses[2].clone(), video.disps[2].clone()
    filled = odometry.track(origin+90, bgr, K)
    np.testing.assert_allclose(filled[:3, 3], [7, 0, 0])
    np.testing.assert_allclose(first, expected, atol=1e-8)
    assert video.counter.value == 2
    assert torch.equal(video.poses[2], pose) and torch.equal(video.disps[2], disparity)
    assert [call[0] for call in graphs[0].calls] == [0, 1, 2, 3]
    assert odometry.stats["keyframes"] == 2 and odometry.stats["filled"] == 1
    json.dumps(odometry.stats, allow_nan=False)


@pytest.mark.parametrize("reason", ["buffer_full", "float32_tick_limit", "geometry_changed", "new_size", "requested"])
def test_discontinuity_discards_coordinate_frame(setup, reason):
    odometry, bgr, K, graphs, loads = setup
    assert odometry.track(1, bgr, K) is None
    assert odometry.track(2, bgr, K) is not None
    if reason == "buffer_full":
        graphs[0].video.counter.value = 11
    elif reason == "float32_tick_limit":
        odometry._tick = 2**24
    elif reason == "geometry_changed":
        K[0, 0] += 1
    elif reason == "new_size":
        bgr = bgr[:8]
    else:
        odometry.reset()
    assert odometry.track(3, bgr, K) is None
    assert len(graphs) == 2 and len(loads) == 1 and graphs[-1].calls[0][0] == 0
    assert odometry.generation == 1
    assert odometry.stats["last_reset"] == ("geometry_changed" if reason == "new_size" else reason)


@pytest.mark.parametrize("failure", ["track", "filler", "invalid quaternion", "nonfinite"])
def test_error_cannot_reuse_old_graph(setup, failure):
    odometry, bgr, K, graphs, loads = setup
    for i in range(3):
        odometry.track(i, bgr, K)
    session = graphs[0]
    session.failure = failure
    prediction = session.video.poses[2].clone()
    depth = session.video.disps[2].clone()
    if failure in ("track", "filler"):
        with pytest.raises(RuntimeError, match="native .* failed"):
            odometry.track(3, bgr, K)
    else:
        assert odometry.track(3, bgr, K) is None
    assert odometry.generation == 1 and odometry.stats["failures"] == 1
    assert session.video.counter.value == 2
    assert torch.equal(session.video.poses[2], prediction) and torch.equal(session.video.disps[2], depth)
    assert odometry.track(4, bgr, K) is None
    assert graphs[-1] is not session and len(loads) == 1


def test_import_without_native_stack():
    repo = Path(module.__file__).resolve().parents[1]
    code = "import sys; import localization.droid_odometry; assert not {'torch','droid','lietorch','droid_backends'} & sys.modules.keys()"
    subprocess.run([sys.executable, "-c", code], cwd=repo, check=True)
