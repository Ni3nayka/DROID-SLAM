"""Test bag-range and authoritative pose timestamp validation without a ROS graph."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[3] / 'evaluation_scripts/validate_rosbag_localization.py'
SPEC = importlib.util.spec_from_file_location('bag_validation', SCRIPT)
bag_validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bag_validation)


class TestBagValidation(unittest.TestCase):
    def test_interval_uses_recording_time_and_excludes_contaminating_image(self):
        start = 1800000000000000000
        stale = bag_validation.STALE_IMAGE
        records = [(stale, start + 10), (start - 20, start + 50),
                   (start + 500000000, start + 1000000000),
                   (start + 900000000, start + 1000000001)]
        self.assertEqual(bag_validation.tested_image_stamps(start, records, 1.),
                         {start - 20, start + 500000000})
        self.assertEqual(bag_validation.tested_image_stamps(start, records),
                         {start - 20, start + 500000000, start + 900000000})

    def test_pose_coverage_does_not_depend_on_dds_monitor(self):
        stamps, coverage = bag_validation.source_pose_coverage([{'stamp_ns': 2}], {1, 2, 3})
        self.assertEqual(stamps, {2})
        self.assertEqual(coverage, 1/3)
        with self.assertRaisesRegex(RuntimeError, 'outside genuine bag'):
            bag_validation.source_pose_coverage([{'stamp_ns': 4}], {1, 2, 3})
        with self.assertRaisesRegex(RuntimeError, 'Duplicate pose'):
            bag_validation.source_pose_coverage([{'stamp_ns': 2}, {'stamp_ns': 2}], {1, 2, 3})
