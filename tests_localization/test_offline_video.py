"""CPU-only exact PTS, legacy navigation, display order and deadline checks."""

from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import numpy as np
import pytest

from localization.offline_video import OfflineVideo, PlaybackClock
from localization.video import VideoReader


def row(sample):
    return dict(frame_index=sample.index, pts=str(sample.pts), time_base=sample.time_base,
                timestamp_sec=f"{sample.timestamp:.9f}", timestamp_source="pts")


def test_real_variable_pts_sparse_rows_rotation_and_seek(tmp_path):
    path = tmp_path / "variable.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=30)
        stream.width, stream.height = 80, 64
        stream.pix_fmt = "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for index, pts in enumerate([100, 133, 201, 267, 300, 410]):
            image = np.arange(64 * 80 * 3, dtype=np.uint8).reshape(64, 80, 3) + index * 17
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with VideoReader(path, rotation=90) as reader:
        reference = list(reader)
        metadata = reader.metadata
    assert metadata['first_pts_seconds'] == .1
    assert [sample.pts for sample in reference] == [100, 133, 201, 267, 300, 410]
    with av.open(str(path)) as container:
        decoder = OfflineVideo(container, metadata)
        for index, seek in [(0, True), (2, False), (5, False), (1, True), (4, True), (5, False), (0, True)]:
            sample = reference[index]
            selection = row(sample)
            # Equivalent rational PTS despite different CSV and stream units.
            selection['pts'] = str(sample.pts * 3)
            selection['time_base'] = str(Fraction(sample.time_base) / 3)
            np.testing.assert_array_equal(decoder.read(selection, seek), sample.image)
            assert decoder.frame.pts * decoder.frame.time_base == sample.pts * Fraction(sample.time_base)
        invalid = row(reference[2])
        invalid['pts'] = '202'
        with pytest.raises(ValueError, match='expected PTS time'):
            decoder.read(invalid, seek=True)
        legacy = [{k: v for k, v in row(sample).items() if k not in ('pts', 'time_base')} for sample in reference]
        for index, seek in [(1, True), (3, False), (5, False), (2, True), (0, True)]:
            # Legacy timestamp rounding must not select the next picture.
            legacy[index]['timestamp_sec'] = f'{reference[index].timestamp + 1e-8:.6f}'
            np.testing.assert_array_equal(decoder.read(legacy[index], seek), reference[index].image)


def test_duplicate_pts_uses_source_display_index_on_seeks():
    frames = [SimpleNamespace(pts=pts, time_base=Fraction(1, 1000), time=pts/1000,
                             to_ndarray=MagicMock(return_value=np.full((2, 3, 3), i, dtype=np.uint8)))
              for i, pts in enumerate([100, 133, 133, 200])]
    container = MagicMock()
    container.streams.video = [SimpleNamespace(time_base=Fraction(1, 1000), start_time=100)]
    container.decode.side_effect = lambda _: iter(frames)
    decoder = OfflineVideo(container, dict(first_pts_seconds=.1))
    rows = [dict(frame_index=i, pts=frame.pts, time_base='1/1000', timestamp_sec=str(frame.time - .1))
            for i, frame in enumerate(frames)]
    for index, seek in [(0, True), (1, False), (2, False), (1, True), (2, True), (3, False)]:
        np.testing.assert_array_equal(decoder.read(rows[index], seek), frames[index].to_ndarray.return_value)
    for index in (1, 2):
        legacy = dict(frame_index=index, timestamp_sec='0.0330000001')
        np.testing.assert_array_equal(decoder.read(legacy, seek=True), frames[index].to_ndarray.return_value)


def test_missing_pts_explicit_fps_fallback_by_source_index():
    frames = [SimpleNamespace(pts=None, time=None, time_base=None,
                             to_ndarray=MagicMock(return_value=np.full((2, 3, 3), i, dtype=np.uint8)))
              for i in range(3)]
    container = MagicMock()
    container.streams.video = [SimpleNamespace(time_base=Fraction(1, 1000), start_time=0)]
    container.decode.side_effect = lambda _: iter(frames)
    decoder = OfflineVideo(container, {})
    rows = [dict(frame_index=i, pts='', time_base='None', timestamp_sec=f'{i/30:.9f}',
                 timestamp_source='fps_fallback') for i in range(3)]
    for index, seek in [(1, True), (2, False), (0, True)]:
        np.testing.assert_array_equal(decoder.read(rows[index], seek), frames[index].to_ndarray.return_value)


def test_absolute_deadlines_with_variable_intervals_and_late_callbacks():
    clock = PlaybackClock([dict(timestamp_sec=str(t)) for t in (0., .033, .071, .105, .21, .29)])
    clock.start(0, 100.)
    assert clock.due(0, 100.032) == 0
    assert clock.due(0, 100.045) == 1
    assert clock.due(1, 100.109) == 3  # late: skip rendering row 2
    assert clock.due(3, 100.211) == 4  # original timeline retained
    assert clock.due(4, 100.290) == 5
    clock.start(3, 200.)  # seek or resume at selected frame after pause
    assert clock.due(3, 200.104) == 3
    assert clock.due(3, 200.105) == 4
    assert clock.due(4, 200.185) == 5
    with pytest.raises(ValueError, match='nondecreasing'):
        PlaybackClock([dict(timestamp_sec='2'), dict(timestamp_sec='1')])
