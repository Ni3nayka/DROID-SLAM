from fractions import Fraction
import json

import cv2
import numpy as np
import pytest

from tools import video_to_rosbag as converter


@pytest.fixture
def calibrated_video(tmp_path):
    av = pytest.importorskip("av")
    video = tmp_path / "source.mp4"
    width, height = 32, 24
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for index, pts in enumerate((16, 56, 136, 176)):
            image = np.zeros((height, width, 3), dtype=np.uint8)
            image[..., index % 3] = 100
            image[4:10, 4 + index:12 + index] = (220, 100, 25)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    calib = tmp_path / "calibration.txt"
    calib.write_text("30 31 16 12 .1 .02 0 0 .003 .01 .001 .0001\n")
    return video, calib, (width, height)


def test_video_to_mcap_preserves_images_calibration_and_vfr(calibrated_video, tmp_path):
    from rosbags.rosbag2 import Reader

    video, calib, size = calibrated_video
    output = tmp_path / "converted"
    manifest = converter.convert_video(video, output, calib, size, encode_workers=2, fast_png=True)
    assert manifest["status"] == "complete"
    assert manifest["frame_count"] == 4
    assert manifest["message_count"] == 8
    assert manifest["duration_ns"] == 160_000_000
    assert json.loads((output / "conversion.json").read_text()) == manifest
    provenance = [
        json.loads(line) for line in (output / manifest["frame_timestamps_file"]).read_text().splitlines()
    ]

    with converter.VideoReader(video) as source:
        source_frames = list(source)
    typestore = converter.get_typestore(converter.Stores.ROS2_JAZZY)
    with Reader(output) as bag:
        assert {item.topic: item.msgtype for item in bag.connections} == {
            "/camera/color/image_raw/png": "sensor_msgs/msg/CompressedImage",
            "/camera/color/camera_info": "sensor_msgs/msg/CameraInfo",
        }
        messages = {item.topic: [] for item in bag.connections}
        for connection, stamp, data in bag.messages():
            msg = typestore.deserialize_cdr(data, connection.msgtype)
            assert msg.header.frame_id == "romanov_camera_optical_frame"
            assert msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec == stamp
            messages[connection.topic].append((stamp, msg))

    expected_stamps = [converter.BASE_TIME_NS + offset for offset in (0, 40_000_000, 120_000_000, 160_000_000)]
    images = messages[converter.IMAGE_TOPIC]
    infos = messages[converter.INFO_TOPIC]
    assert [stamp for stamp, _ in images] == [stamp for stamp, _ in infos] == expected_stamps
    assert len(provenance) == 4
    for (stamp, image), (_, info), original, timing in zip(images, infos, source_frames, provenance):
        assert timing == dict(index=original.index, pts=original.pts, time_base=original.time_base, stamp_ns=stamp)
        assert image.format == "bgr8; png compressed bgr8"
        assert image.data[:8].tobytes() == b"\x89PNG\r\n\x1a\n"
        np.testing.assert_array_equal(cv2.imdecode(image.data, cv2.IMREAD_UNCHANGED), original.image)
        assert (info.width, info.height) == size
        assert info.distortion_model == "rational_polynomial"
        np.testing.assert_array_equal(info.d, [.1, .02, 0, 0, .003, .01, .001, .0001])
        np.testing.assert_array_equal(info.k, [30, 0, 16, 0, 31, 12, 0, 0, 1])
        np.testing.assert_array_equal(info.r, np.eye(3).ravel())
        np.testing.assert_array_equal(info.p, [30, 0, 16, 0, 0, 31, 12, 0, 0, 0, 1, 0])


def test_video_to_mcap_marks_frame_limit(calibrated_video, tmp_path):
    video, calib, size = calibrated_video
    output = tmp_path / "limited"
    manifest = converter.convert_video(video, output, calib, size, max_frames=2)
    assert (manifest["status"], manifest["frame_count"]) == ("limited", 2)
    with pytest.raises(FileExistsError):
        converter.convert_video(video, output, calib, size)


def test_video_to_mcap_validates_size_before_creating_output(calibrated_video, tmp_path):
    video, calib, _ = calibrated_video
    output = tmp_path / "bad_size"
    with pytest.raises(ValueError, match="differs from calibration size"):
        converter.convert_video(video, output, calib, (40, 24))
    assert not output.exists()


def test_video_to_mcap_rejects_four_distortion_coefficients(calibrated_video, tmp_path):
    video, calib, size = calibrated_video
    calib.write_text("30 31 16 12 .1 .02 0 0\n")
    output = tmp_path / "bad_distortion"
    with pytest.raises(ValueError, match="0, 5 or 8 distortion coefficients"):
        converter.convert_video(video, output, calib, size)
    assert not output.exists()


def test_video_to_mcap_marks_failed_encode_incomplete(calibrated_video, tmp_path, monkeypatch):
    video, calib, size = calibrated_video
    output = tmp_path / "failed"
    encode = converter.cv2.imencode
    attempts = 0

    def fail_on_second_frame(*args):
        nonlocal attempts
        attempts += 1
        return (False, None) if attempts == 2 else encode(*args)

    monkeypatch.setattr(converter.cv2, "imencode", fail_on_second_frame)
    with pytest.raises(RuntimeError, match="PNG encoding failed at frame 1"):
        converter.convert_video(video, output, calib, size)
    assert json.loads((output / "conversion.json").read_text())["status"] == "incomplete"
