"""Display-order source playback with exact CSV PTS matching and an absolute clock."""

from bisect import bisect_right
from decimal import Decimal
from fractions import Fraction
import math

import numpy as np


class PlaybackClock:
    """Use one time origin per play/resume/explicit move.

    A late callback selects the last due row. Intermediate images can be skipped
    for display, but video decoding still advances in presentation order.
    """

    def __init__(self, rows):
        self.timestamps = [float(row["timestamp_sec"]) for row in rows]
        if (not all(math.isfinite(value) for value in self.timestamps)
                or any(a > b for a, b in zip(self.timestamps, self.timestamps[1:]))):
            raise ValueError("Trajectory timestamps must be finite and nondecreasing")
        self.origin = None

    def start(self, index, now):
        self.origin = now - self.timestamps[index]

    def due(self, index, now):
        if self.origin is None:
            return index
        # CSV timestamps have nanosecond precision. Permit floating-point
        # roundoff at an exact deadline, not the next video tick.
        return max(index, bisect_right(self.timestamps, now - self.origin + 1e-9) - 1)


class OfflineVideo:
    """Read a trajectory row from an opened PyAV container.

    Explicit navigation seeks before the target in stream ticks. Continuous
    playback keeps the decode iterator, with source frame indices disambiguating
    equal PTS and sparse CSV rows. The caller owns the container lifetime.
    """

    def __init__(self, container, metadata):
        self.container = container
        if not container.streams.video:
            raise ValueError("Input has no video stream")
        self.stream = container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.rotation = metadata.get("display_rotation", 0)
        if self.rotation % 90:
            raise ValueError("Only quarter-turn display rotations are supported")
        self.origin = Fraction(str(metadata.get("first_pts_seconds", 0.)))
        self.iterator = None
        self.pending = None
        self.frame = None
        self.index = None

    @staticmethod
    def frame_time(frame):
        pts, time_base = getattr(frame, "pts", None), getattr(frame, "time_base", None)
        if pts is not None and time_base:
            return pts * Fraction(time_base)
        if getattr(frame, "time", None) is not None:
            return Fraction(str(frame.time))
        return None

    def _target(self, row):
        if row.get("pts") not in (None, "", "None") and row.get("time_base") not in (None, "", "None"):
            time_base = Fraction(row["time_base"])
            if time_base <= 0:
                raise ValueError("CSV time_base must be positive")
            return int(row["pts"]) * time_base, Fraction(0)
        timestamp = row["timestamp_sec"]
        # Legacy timestamps are decimal strings, normally written to 9 places.
        # Their rounding interval plus origin roundoff defines matching tolerance.
        precision = max(0, -Decimal(str(timestamp)).as_tuple().exponent)
        tolerance = (Fraction(1, 2 * 10**precision) + Fraction(1, 10**9)
                     + Fraction(math.ulp(float(self.origin))))
        return self.origin + Fraction(str(timestamp)), tolerance

    def _seek(self, seconds):
        tick = math.floor(seconds / Fraction(self.stream.time_base))
        self.container.seek(tick, stream=self.stream, backward=True)
        self.iterator = iter(self.container.decode(self.stream))
        self.pending = None

    def _next(self):
        if self.pending is not None:
            frame, self.pending = self.pending, None
        else:
            frame = next(self.iterator, None)
        if frame is not None and getattr(frame, "is_corrupt", False) is True:
            raise ValueError("Corrupt source video frame")
        return frame

    def _peek(self):
        if self.pending is None:
            self.pending = self._next()
        return self.pending

    def _from_start(self, index):
        # Seek to the start, then count display-order frames. This resolves
        # repeated PTS or explicitly missing PTS without inventing timestamps.
        start = getattr(self.stream, "start_time", None)
        seconds = start * Fraction(self.stream.time_base) if isinstance(start, int) else self.origin
        self._seek(seconds)
        frame = None
        for _ in range(index + 1):
            frame = self._next()
            if frame is None:
                break
        return frame

    def _seek_frame(self, index, target, tolerance):
        # Seek just before the target tick, so duplicate timestamps at a
        # keyframe can also be detected rather than silently selecting it.
        self._seek(target - Fraction(self.stream.time_base))
        previous = None
        repeated_previous = False
        while (frame := self._next()) is not None:
            timestamp = self.frame_time(frame)
            if timestamp is None:
                continue
            if timestamp < target:
                repeated_previous = previous is not None and self.frame_time(previous) == timestamp
                previous = frame
                continue
            if previous is not None and tolerance and target - self.frame_time(previous) <= timestamp - target:
                if repeated_previous:
                    return self._from_start(index)
                self.pending = frame
                frame = previous
                timestamp = self.frame_time(frame)
            if abs(timestamp - target) > tolerance:
                break
            following = self._peek()
            if following is not None and self.frame_time(following) == timestamp:
                return self._from_start(index)
            return frame
        # The rounded final legacy timestamp may lie just beyond its PTS.
        if previous is not None and abs(self.frame_time(previous) - target) <= tolerance:
            return self._from_start(index) if repeated_previous else previous
        return None

    def read(self, row, seek=False):
        index = int(row["frame_index"])
        if index < 0:
            raise ValueError("Negative source frame index")
        target, tolerance = self._target(row)
        if seek or self.index is None or index < self.index:
            if row.get("timestamp_source") == "fps_fallback":
                frame = self._from_start(index)
            else:
                frame = self._seek_frame(index, target, tolerance)
        else:
            frame = self.frame
            for _ in range(index - self.index):
                frame = self._next()
                if frame is None:
                    break
        timestamp = self.frame_time(frame) if frame is not None else None
        if (frame is None or (timestamp is None and row.get("timestamp_source") != "fps_fallback")
                or (timestamp is not None and abs(timestamp - target) > tolerance)):
            # Keep failures explicit: a neighboring image must never be shown
            # against this row's position.
            self.index = None
            raise ValueError(f"Source frame {index}: expected PTS time {target}, decoded {timestamp}")
        self.frame, self.index = frame, index
        image = frame.to_ndarray(format="bgr24")
        return np.ascontiguousarray(np.rot90(image, (self.rotation // 90) % 4))
