import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from map2d.geometry import (load_reconstruction, discover_inputs, make_floor_frame,
                            find_floor, iter_depth_frames)


def _blob(n=4, h=16, w=24):
    return {
        "images": torch.zeros((n, 3, h, w), dtype=torch.uint8),
        "tstamps": torch.arange(n, dtype=torch.float32),
        "intrinsics": torch.tensor([[w / 8., h / 8., w / 16., h / 16.]] * n),
        "poses": torch.tensor([[0, 0, 0, 0, 0, 0, 1]] * n, dtype=torch.float32),
        "disps": torch.ones((n,h,w), dtype=torch.float32),
        "units": "meters",
    }


class TestGeometry(unittest.TestCase):
    def test_w2c_inverse_and_metric_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "map.pth"
            b = _blob()
            quat = Rotation.from_euler("z", 90, degrees=True).as_quat()
            b["poses"][0] = torch.tensor([1, 2, 3, *quat], dtype=torch.float32)
            torch.save(b, p)
            _, c2w, report = load_reconstruction(p)
            expected = np.eye(4)
            expected[:3,:3] = Rotation.from_quat(quat).as_matrix()
            expected[:3,3] = [1,2,3]
            np.testing.assert_allclose(c2w[0], np.linalg.inv(expected), atol=1e-6)
            self.assertFalse(report["metric_assumed"])
            del b["units"]
            torch.save(b, p)
            with self.assertRaisesRegex(ValueError, "metre-scale"):
                load_reconstruction(p)
            self.assertTrue(load_reconstruction(p, assume_metric=True)[2]["metric_assumed"])

    def test_rolled_nonzero_origin_floor_frame(self):
        c2w = np.eye(4)
        c2w[:3,:3] = Rotation.from_euler("xyz", [15,20,-30], degrees=True).as_matrix()
        c2w[:3,3] = [1.25, 2.5, -.75]
        down = c2w[:3,1]
        floor_center = c2w[:3,3] + .17 * down
        floor_offset = -float(down @ floor_center)
        f = make_floor_frame(down, floor_offset, c2w)
        T = f["T_map_from_droid"]
        np.testing.assert_allclose(T @ f["T_droid_from_map"], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T @ np.r_[floor_center, 1], [0, 0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(T @ np.r_[c2w[:3,3], 1], [0, 0, .17, 1], atol=1e-12)
        np.testing.assert_allclose(T[:3,:3] @ c2w[:3,2], [1, 0, 0], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(T[:3,:3]), 1.)
        np.testing.assert_allclose(make_floor_frame(-down, -floor_offset, c2w)["T_map_from_droid"], T)

    def test_fused_floor_and_wall_rejection(self):
        b = _blob()
        c2w = np.tile(np.eye(4), (4,1,1))
        x, z = np.mgrid[-1.:1.:.05, .2:2.:.05]
        p = np.column_stack([x.ravel(), np.full(x.size, .17), z.ravel()])
        b["fused_points"] = p
        frame, report = find_floor(b, c2w)
        self.assertEqual(report["method"], "constrained fused-surface RANSAC")
        self.assertAlmostEqual(frame["first_camera_height_m"], .17, places=5)
        # Vertical wall only; learned depth is also a wall (constant Z).
        b["fused_points"] = np.column_stack([x.ravel(), (z.ravel()-.5), np.ones(x.size)])
        with self.assertRaisesRegex(ValueError, "Could not establish a floor plane"):
            find_floor(b, c2w)

    def test_reject_false_floor_reference(self):
        b = _blob()
        c2w = np.tile(np.eye(4), (4,1,1))
        for n, d in (([1,0,0], -.2), ([0,-1,0], -.2)):
            with self.assertRaises(ValueError):
                find_floor(b, c2w, {"normal_world":n,"offset_world":d})

    def test_reference_requires_independent_floor_geometry(self):
        b = _blob()
        c2w = np.tile(np.eye(4), (4,1,1))
        rotation = Rotation.from_euler("xyz", [4., 8., -6.], degrees=True).as_matrix()
        center = np.array([.8, -.3, .4])
        c2w[:, :3,:3] = rotation
        c2w[:, :3,3] = center + np.arange(4)[:, None] * .1 * rotation[:,2]
        down = rotation[:,1]
        x, z = np.mgrid[-1.:1.:.04, .2:2.:.04]
        local_points = np.column_stack([x.ravel(), np.full(x.size,.17), z.ravel()])
        b["fused_points"] = local_points @ rotation.T + center
        ref = {"normal_world": down, "offset_world": -float(down @ center + .17)}
        frame, report = find_floor(b, c2w, ref)
        self.assertAlmostEqual(frame["first_camera_height_m"], .17)
        self.assertLess(report["reference_max_height_difference_m"], 1e-8)
        self.assertLess(report["reference_normal_difference_deg"], 1e-5)
        wrong = dict(ref, offset_world=ref["offset_world"] - .18)
        with self.assertRaisesRegex(ValueError, "reference disagrees"):
            find_floor(b, c2w, wrong)
        # A broadly plausible mounting angle is not sufficient, either.
        wrong_normal = rotation @ np.array([.08, np.sqrt(1-.08**2), 0])
        wrong = dict(normal_world=wrong_normal,
                     offset_world=-float(wrong_normal @ center + .17))
        with self.assertRaisesRegex(ValueError, "reference disagrees"):
            find_floor(b, c2w, wrong)

    def test_prepared_dataset_match_depth_filter_no_filling(self):
        b = _blob()
        c2w = np.tile(np.eye(4), (4,1,1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "map.pth"
            p.touch()
            prepared = root / "data"
            prepared.mkdir()
            rows = []
            for i in range(4):
                row = dict(index=i, source_index=i*2, timestamp_ns=100+i, rgb=f"{i}.png")
                if i != 3:
                    depth = np.ones((16,24), np.float32)
                    depth[0,0] = 0
                    if i == 0:
                        depth[2,2] = 2  # unsupported by either other view.
                    depth[4,4] = 7     # beyond inverse-depth range cutoff.
                    row["depth"] = f"{i}.npy"
                    np.save(prepared / row["depth"], depth)
                rows.append(row)
            manifest = {"images": rows, "image_size": [16,24],
                        "intrinsics": (b["intrinsics"][0]*8).tolist()}
            (prepared/"manifest.json").write_text(json.dumps(manifest))
            (root/"selected_frames.json").write_text(json.dumps(rows))
            self.assertEqual(discover_inputs(p, prepared)["rows"], rows)
            source = iter_depth_frames(b, c2w, prepared, rows, pixel_stride=2)
            frames = list(source)
            self.assertEqual(len(frames), 3)
            self.assertTrue(source.report["is_measured"])
            self.assertEqual(source.report["missing_depth_keyframes"], 1)
            self.assertEqual(source.report["global_range_cutoff_m"], 4.)
            self.assertEqual(frames[0]["depth"][0,0], 0.)
            self.assertEqual(frames[0]["depth"][2,2], 0.)
            self.assertEqual(frames[0]["depth"][4,4], 0.)
            self.assertEqual(frames[0]["depth"][6,6], 1.)
            self.assertEqual(frames[0]["depth"].shape, (16,24))
            np.testing.assert_equal(frames[0]["intrinsic"], manifest["intrinsics"])
            bad_rows = [dict(r) for r in rows]
            bad_rows[0]["timestamp_ns"] += 1
            (root/"selected_frames.json").write_text(json.dumps(bad_rows))
            with self.assertRaisesRegex(ValueError, "manifest prefix"):
                discover_inputs(p, prepared)
            with self.assertRaisesRegex(ValueError, "Explicit prepared"):
                discover_inputs(p, root/"nonexistent")
            depth[0,0] = np.nan
            np.save(prepared/"0.npy", depth)
            with self.assertRaisesRegex(ValueError, "Invalid prepared metric depth"):
                list(iter_depth_frames(b, c2w, prepared, rows))

    def test_predicted_fallback_explicit_and_no_invalid_depth(self):
        b = _blob()
        b["disps"][0,0,0] = 0
        b["disps"][0,2,2] = float("nan")
        # Invalid learned values are not allowed by load_reconstruction.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "map.pth"
            torch.save(b, p)
            with self.assertRaisesRegex(ValueError, "Invalid saved inverse depth"):
                load_reconstruction(p)
        b["disps"][0,2,2] = .02
        source = iter_depth_frames(b, np.tile(np.eye(4),(4,1,1)), None, None)
        frames = list(source)
        self.assertFalse(source.report["is_measured"])
        self.assertFalse(source.report["temporal_filter"])
        self.assertEqual(frames[0]["depth"][0,0], 0)
        self.assertEqual(frames[0]["depth"][2,2], 0)
        self.assertEqual(frames[0]["depth"][2,3], 1)


if __name__ == "__main__":
    unittest.main()
