"""Video decoding with presentation timestamps and calibrated preprocessing."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .map import intrinsic_matrix


@dataclass
class VideoSample:
    index: int
    timestamp: float
    pts: int | None
    time_base: str
    timestamp_source: str
    image: np.ndarray
    rotation: int
    source_luma: np.ndarray | None = None
    luma_source: str | None = None


def normalized_source_luma(frame, displayed_bgr, rotation):
    """Luminance in TV8 contrast units, before calibrated remap.

    PyAV's decoded frame dimensions already describe the visible image.
    Slice each row to that extent, excluding decoder allocation padding.
    """
    fmt = frame.format.name
    component = frame.format.components[0]
    bits = component.bits
    color_range = int(frame.color_range)
    if color_range == 0 and fmt.startswith("yuvj"):
        color_range = 2  # JPEG pixel formats explicitly denote full range.
    if (frame.format.is_planar and fmt.startswith("yuv") and component.is_luma
            and component.plane == 0 and 8 <= bits <= 16 and color_range in (1, 2)):
        plane = frame.planes[0]
        dtype = np.dtype('uint8' if bits == 8 else ('>u2' if fmt.endswith('be') else '<u2'))
        if (plane.width >= frame.width and plane.height >= frame.height
                and plane.line_size >= frame.width * dtype.itemsize
                and plane.line_size % dtype.itemsize == 0):
            data = np.frombuffer(plane, dtype=dtype).reshape(plane.height, plane.line_size // dtype.itemsize)
            y = data[:frame.height, :frame.width].astype(np.float32)
            if color_range == 1:
                factor = float(2 ** (bits - 8))
                y = y / factor - 16.
                source = f'native_y_tv{bits}'
            else:
                y *= 219. / (2 ** bits - 1)
                source = f'native_y_full{bits}'
            return np.ascontiguousarray(np.rot90(y, (rotation // 90) % 4)), source
    # Explicit, approximate full-range BGR fallback. Decoding already used
    # FFmpeg's color conversion. Prefer known matrix, BT.709 if unspecified.
    matrix = int(frame.colorspace)
    weights = (0.114, 0.587, 0.299) if matrix in (5, 6) else (0.0722, 0.7152, 0.2126)
    source = 'bgr_bt601_full_fallback' if matrix in (5, 6) else 'bgr_bt709_full_fallback'
    if matrix not in (1, 5, 6):
        source += '_assumed_matrix'
    luminance = cv2.transform(displayed_bgr.astype(np.float32), np.array(weights, dtype=np.float32)[None, :])
    return luminance * (219. / 255.), source


class VideoReader:
    def __init__(self, path, rotation=None, allow_fps_fallback=False, include_source_luma=False):
        import av
        self.path = Path(path)
        self.rotation = rotation
        self.allow_fps_fallback = allow_fps_fallback
        self.include_source_luma = include_source_luma
        self.container = av.open(str(path))
        if not self.container.streams.video:
            self.container.close()
            raise ValueError("Input has no video stream")
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.metadata = {
            "path": str(self.path.resolve()), "width": self.stream.width,
            "height": self.stream.height, "declared_frames": self.stream.frames,
            "average_rate": str(self.stream.average_rate),
            "time_base": str(self.stream.time_base), "decoded_frames": 0,
            "fallback_timestamps": 0, "rotation_override": rotation,
        }

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.container.close()

    def __iter__(self):
        import av
        origin = None
        previous = None
        rate = float(self.stream.average_rate) if self.stream.average_rate else 0
        try:
            for index, frame in enumerate(self.container.decode(self.stream)):
                if frame.is_corrupt:
                    raise ValueError(f"Corrupt decoded video frame {index}")
                if frame.pts is not None and frame.time_base:
                    time = float(frame.pts * frame.time_base)
                    if origin is None:
                        origin = time - index / rate if index and rate > 0 else time
                        self.metadata["first_pts_seconds"] = origin
                    timestamp = time - origin
                    source = "pts"
                elif self.allow_fps_fallback and rate > 0:
                    timestamp = index / rate
                    source = "fps_fallback"
                    self.metadata["fallback_timestamps"] += 1
                else:
                    raise ValueError(f"Frame {index} has no PTS; explicit --allow-fps-fallback is required")
                if previous is not None and timestamp < previous:
                    raise ValueError(f"Non-monotonic timestamp at frame {index}: {timestamp} < {previous}")
                previous = timestamp
                rotation = self.rotation if self.rotation is not None else frame.rotation
                if rotation % 90:
                    raise ValueError("Only quarter-turn display rotations are supported")
                if self.rotation is None:
                    for item in frame.side_data:
                        # PyAV 19 iterates side-data type keys; older versions
                        # yielded SideData objects. Handle both representations.
                        side = item if hasattr(item, "type") else frame.side_data[item]
                        if "DISPLAYMATRIX" in str(side.type):
                            matrix = np.frombuffer(bytes(side), dtype=np.int32).reshape(3, 3)
                            if np.linalg.det(matrix[:2, :2].astype(float)) < 0:
                                raise ValueError("Mirrored display matrix is unsupported; normalize the video first")
                image = frame.to_ndarray(format="bgr24")
                if rotation % 360:
                    image = np.ascontiguousarray(np.rot90(image, (rotation // 90) % 4))
                self.metadata["decoded_frames"] = index + 1
                self.metadata["display_rotation"] = rotation
                self.metadata["display_size"] = [image.shape[1], image.shape[0]]
                luma, luma_source = (normalized_source_luma(frame, image, rotation)
                                     if self.include_source_luma else (None, None))
                yield VideoSample(index, timestamp, frame.pts, str(frame.time_base), source, image, rotation,
                                  luma, luma_source)
        except av.error.FFmpegError as exc:
            raise RuntimeError(f"Video decoding failed after {self.metadata['decoded_frames']} frames: {exc}") from exc
        declared = self.metadata["declared_frames"]
        if declared and declared != self.metadata["decoded_frames"]:
            raise ValueError(f"Decoded {self.metadata['decoded_frames']} frames, container declares {declared}")
        self.metadata["reached_end"] = True


class Preprocessor:
    def __init__(self, calib_path, calibration_size=None, pixels=384 * 512):
        self._configure(np.loadtxt(calib_path), calibration_size, pixels)

    @classmethod
    def from_values(cls, values, calibration_size=None, pixels=384 * 512):
        """Use an in-memory calibration (e.g. ROS CameraInfo), with identical preprocessing."""
        instance = cls.__new__(cls)
        instance._configure(values, calibration_size, pixels)
        return instance

    def _configure(self, values, calibration_size, pixels):
        self.values = np.asarray(values, dtype=np.float64).reshape(-1).copy()
        if (len(self.values) not in (4, 8, 9, 12, 16, 18)
                or not np.isfinite(self.values).all() or np.any(self.values[:2] <= 0)):
            raise ValueError("Calibration must contain fx fy cx cy and 0/4/5/8/12/14 distortion coefficients")
        self.calibration_size = calibration_size
        self.pixels = pixels
        self._shape = None
        self.metadata = {"values": self.values.tolist(), "calibration_size": calibration_size,
                         "target_pixels": pixels, "calibration_orientation": "displayed image"}

    def process(self, image):
        h, w = image.shape[:2]
        if self._shape != (h, w):
            K = intrinsic_matrix(self.values[:4])
            if self.calibration_size is not None:
                cw, ch = self.calibration_size
                K[0] *= w / cw
                K[1] *= h / ch
            self.remap = None
            if len(self.values) > 4:
                self.remap = cv2.initUndistortRectifyMap(K, self.values[4:], None, K, (w, h), cv2.CV_32FC1)
            scale = np.sqrt(self.pixels / (h * w))
            self.resized = (int(w * scale), int(h * scale))
            if min(self.resized) < 8:
                raise ValueError("Working image is too small")
            self.K = K.copy()
            self.K[0] *= self.resized[0] / w
            self.K[1] *= self.resized[1] / h
            self._shape = (h, w)
            self.metadata.update(input_size=[w, h], resized_size=list(self.resized),
                                 working_size=[v - v % 8 for v in self.resized], K=self.K.tolist())
        if self.remap is not None:
            image = cv2.remap(image, *self.remap, interpolation=cv2.INTER_LINEAR)
        image = cv2.resize(image, self.resized, interpolation=cv2.INTER_LINEAR)
        rh, rw = image.shape[:2]
        image = np.ascontiguousarray(image[:rh - rh % 8, :rw - rw % 8])
        return image, self.K.copy()
