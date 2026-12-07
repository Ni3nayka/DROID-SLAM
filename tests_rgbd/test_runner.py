"""Depth provenance and export guards independent of CUDA mapping."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from rgbd_reconstruction.runner import read_frame, validate_sensor_associations, validate_sensor_values
from rgbd_reconstruction.artifacts import export_map


class RunnerTests(unittest.TestCase):
    def test_export_failure_is_not_reported_as_a_complete_run(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            report = base/'run_report.json'
            report.write_text(json.dumps({'status':'mapped','mapping_status':'complete'}))
            with patch('rgbd_reconstruction.artifacts._export_map', side_effect=ValueError('bad depth scale')):
                with self.assertRaisesRegex(ValueError, 'bad depth scale'):
                    export_map(base)
            failed = json.loads(report.read_text())
            self.assertEqual(failed['status'],'export_failed')
            self.assertEqual(failed['mapping_status'],'complete')
            self.assertEqual(failed['export_status'],'failed')

    def test_export_refuses_existing_keyframe_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            (base/'keyframes.csv').write_text('previous result\n')
            with self.assertRaises(FileExistsError):
                export_map(base)
            self.assertEqual((base/'keyframes.csv').read_text(),'previous result\n')

    def test_exact_sensor_values_reject_wrong_depth_from_another_depth_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            np.save(base/'a.npy', np.full((16,16), 2., np.float32))
            np.save(base/'b.npy', np.full((16,16), 4., np.float32))
            rows = [{'index':0,'depth':'a.npy'}, {'index':1,'depth':'b.npy'}]
            sensor = torch.stack([torch.full((2,2),.5),torch.full((2,2),.5)])
            with self.assertRaisesRegex(ValueError, 'actual depth observation for frame 1'):
                validate_sensor_values(sensor,torch.tensor([0.,1.]),rows,base)
            sensor[1].fill_(.25)
            self.assertEqual(validate_sensor_values(sensor,torch.tensor([0.,1.]),rows,base),2)
            with self.assertRaisesRegex(ValueError,'Noninteger or duplicate'):
                validate_sensor_values(sensor,torch.tensor([0.,.9]),rows,base)

    def test_sensor_provenance_rejects_reused_depth_on_rgb_only_frame(self):
        video = SimpleNamespace(counter=SimpleNamespace(value=2), tstamp=torch.tensor([0., 2.]),
                                disps_sens=torch.ones(2, 2, 2))
        rows = [{'index': 0, 'depth': '0.npy'}, {'index': 1}, {'index': 2}]
        with self.assertRaisesRegex(ValueError, 'Stale'):
            validate_sensor_associations(video, rows)
        video.disps_sens[1].zero_()
        self.assertEqual(validate_sensor_associations(video, rows), 1)

    def test_prepared_depth_stays_metric_and_invalid_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cv2.imwrite(str(base / 'rgb.png'), np.full((16, 24, 3), 127, np.uint8))
            np.save(base / 'depth.npy', np.full((16, 24), 2.5, np.float32))
            row = {'index': 0, 'rgb': 'rgb.png', 'depth': 'depth.npy'}
            t, image, depth, intrinsics = read_frame(base, row, [20, 20, 12, 8])
            self.assertEqual(image.shape, (1, 3, 16, 24))
            self.assertEqual(float(depth.mean()), 2.5)
            self.assertEqual(intrinsics.tolist(), [20, 20, 12, 8])
            self.assertIsNone(read_frame(base, row, [20, 20, 12, 8], False)[2])
            bad = np.zeros((16, 24), np.float32); bad[0, 0] = np.nan
            np.save(base / 'depth.npy', bad)
            with self.assertRaisesRegex(ValueError, 'Invalid prepared metric depth'):
                read_frame(base, row, [20, 20, 12, 8])

    def test_export_rejects_sensor_on_non_sensor_frame_before_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            n = 8
            poses = torch.zeros(n, 7); poses[:, 6] = 1
            blob = {'tstamps': torch.arange(n).float(), 'images': torch.zeros(n, 3, 16, 16, dtype=torch.uint8),
                    'disps': torch.ones(n, 16, 16), 'poses': poses,
                    'intrinsics': torch.tensor([[2., 2., 1., 1.]]).repeat(n, 1)}
            torch.save(blob, base / 'reconstruction.pth')
            torch.save(torch.ones(n, 2, 2), base / 'sensor_inverse_depths.pth')
            (base / 'selected_frames.json').write_text(json.dumps([{'index': i} for i in range(n)]))
            with self.assertRaisesRegex(ValueError, 'Missing depth support or stale'):
                export_map(base)


if __name__ == '__main__':
    unittest.main()
