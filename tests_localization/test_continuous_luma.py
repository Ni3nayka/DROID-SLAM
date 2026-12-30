"""Independent source-plane and range oracles for the repeat measurement."""

from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import av
import cv2
import numpy as np

from localization.video import VideoReader, VideoSample, normalized_source_luma
from localization.continuous.tracker import ContinuousTracker
from test_continuous import scenario, image, K


def plane_frame(values, pixel_format='yuv420p', color_range=1):
    height, width = values.shape
    frame = av.VideoFrame(width, height, pixel_format)
    frame.color_range = color_range
    frame.colorspace = 1
    plane = frame.planes[0]
    dtype = values.dtype
    # Nonzero padding must not enter the visible source luma.
    buffer = np.full((plane.height, plane.line_size // dtype.itemsize), 201, dtype=dtype)
    buffer[:, :width] = values
    plane.update(buffer.tobytes())
    for chroma in frame.planes[1:]:
        chroma.update(bytes(chroma.buffer_size))
    return frame


def read_plane(values, pixel_format='yuv420p', color_range=1, rotation=0):
    frame = plane_frame(values, pixel_format, color_range)
    displayed = np.rot90(frame.to_ndarray(format='bgr24'), rotation // 90).copy()
    return normalized_source_luma(frame, displayed, rotation)


class SourceLumaTests(unittest.TestCase):
    def test_padding_rotation_and_higher_bit_depth(self):
        values = np.arange(60, 120, dtype=np.uint8).reshape(6, 10)
        tv, source = read_plane(values, rotation=90)
        self.assertEqual(source, 'native_y_tv8')
        np.testing.assert_array_equal(tv, np.rot90(values.astype(np.float32) - 16))
        high, source = read_plane(values.astype('<u2') * 4, 'yuv420p10le')
        self.assertEqual(source, 'native_y_tv10')
        np.testing.assert_array_equal(high, values.astype(np.float32) - 16)
        superwhite = np.full((6, 10), 250, np.uint8)
        np.testing.assert_array_equal(read_plane(superwhite)[0], 234.)

    def test_tv_full_contrast_threshold_and_constant_shift(self):
        # Full range about 1.16 codes per TV code. A 2-code full-range
        # contrast change across 60% of pixels is just above 1 TV code.
        base_tv = np.full((20, 32), 100, np.uint8)
        base_full = np.full((20, 32), 98, np.uint8)
        for changed_columns, expected_repeat in ((16, True), (20, False)):
            tv_next = base_tv.copy()
            full_next = base_full.copy()
            tv_next[:, :changed_columns] += 2
            full_next[:, :changed_columns] += 2
            # Use changed ratios of .5 and .625 in the central ROI itself.
            # For this test use the entire visible source plane; tracker ROI
            # and classification are independently covered below.
            tv_mae = cv2.norm(read_plane(tv_next)[0], read_plane(base_tv)[0], cv2.NORM_L1) / base_tv.size
            full_mae = cv2.norm(read_plane(full_next, color_range=2)[0], read_plane(base_full, color_range=2)[0], cv2.NORM_L1) / base_full.size
            self.assertEqual(tv_mae, 2 * changed_columns / 32)
            self.assertAlmostEqual(full_mae, 2 * changed_columns / 32 * 219 / 255, places=5)
            self.assertEqual(full_mae < 1., expected_repeat)
        # Same physical contrasts represented at 10 bits remove 8-bit rounding.
        tv10 = base_tv.astype('<u2') * 4
        full10 = np.full(tv10.shape, 402, dtype='<u2')
        for tv_delta, full_delta in ((2, 2), (4, 5), (5, 6), (12, 14)):
            a = read_plane(tv10, 'yuv420p10le')[0]
            b = read_plane(tv10 + tv_delta, 'yuv420p10le')[0]
            c = read_plane(full10, 'yuv420p10le', 2)[0]
            d = read_plane(full10 + full_delta, 'yuv420p10le', 2)[0]
            self.assertAlmostEqual(float(np.mean(abs(a-b))), tv_delta/4)
            self.assertAlmostEqual(float(np.mean(abs(c-d))), full_delta*219/1023, places=5)
            self.assertEqual(float(np.mean(abs(a-b))) < 1., float(np.mean(abs(c-d))) < 1.)

    def test_roi_source_luma_drives_representative_and_arrays_are_discarded(self):
        tracker, _ = scenario({0:[0,0,0],1:[.2,0,0],2:[.4,0,0]})
        # Resolution-scaled audited ROI: rows 5:85, columns 25:135.
        base = np.full((90,160), 80., np.float32)
        outside = base.copy()
        outside[:5] = 220
        outside[:, :25] = 10
        near = outside.copy()
        near[5:85,25:135] += .9
        farther = near.copy()
        farther[5:85,25:135] += .2
        for i, luma in enumerate((base,outside,near,farther)):
            source = VideoSample(i,i*.04,i,'1/25','pts',image(i),0,luma,'native_y_tv8')
            record = tracker.process(source,image(i),K)
            self.assertIsNone(record.sample.source_luma)
            self.assertIsNone(tracker.last_input.source_luma)
            self.assertIsNone(tracker.last_input.image)
        self.assertEqual(tracker.native.calls,[0,3])
        self.assertTrue(tracker.records[1].repeat)
        self.assertAlmostEqual(tracker.records[2].repeat_mae,.9,places=5)
        self.assertFalse(tracker.records[3].repeat)
        self.assertAlmostEqual(tracker.records[3].repeat_mae,1.1,places=5)

    def test_unknown_range_uses_explicit_bgr_fallback(self):
        base = np.full((6,10),100,np.uint8)
        frame = plane_frame(base,color_range=0)
        bgr = np.full((6,10,3),120,np.uint8)
        y, source = normalized_source_luma(frame,bgr,0)
        self.assertEqual(source,'bgr_bt709_full_fallback')
        np.testing.assert_allclose(y,120*219/255,rtol=1e-6)

    def test_real_decode_default_unchanged_and_native_y_matches_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'source.mkv'
            with av.open(str(path),'w') as container:
                stream=container.add_stream('ffv1',rate=25)
                stream.width=10
                stream.height=6
                stream.pix_fmt='yuv420p'
                stream.codec_context.color_range=1
                stream.codec_context.colorspace=1
                for i in range(3):
                    frame=plane_frame(np.full((6,10),70+i,np.uint8))
                    frame.pts=i+3
                    frame.time_base=Fraction(1,25)
                    for packet in stream.encode(frame): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            with VideoReader(path,rotation=90) as reader:
                legacy=list(reader)
            with VideoReader(path,rotation=90,include_source_luma=True) as reader:
                rows=list(reader)
            with av.open(str(path)) as container:
                decoded=list(container.decode(video=0))
            self.assertEqual(len(rows),3)
            for previous,row,frame in zip(legacy,rows,decoded):
                self.assertIsNone(previous.source_luma)
                self.assertEqual(row.pts,previous.pts)
                self.assertEqual(row.timestamp,previous.timestamp)
                np.testing.assert_array_equal(row.image,previous.image)
                native = frame.to_ndarray(format='yuv420p')[:frame.height,:frame.width]
                np.testing.assert_array_equal(row.source_luma,np.rot90(native.astype(np.float32)-16))
