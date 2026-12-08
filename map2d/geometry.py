"""Read-only metric DROID inputs, floor alignment and measured depth source.

All poses in a saved DROID map are world-to-camera (xyz, quaternion xyzw).
Depth is optical-axis Z in metres, not Euclidean range. Intrinsics in the PTH
are stored at 1/8 image scale.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from rgbd_reconstruction.refinement_geometry import _camera_to_world, _fit_floor
from rgbd_reconstruction.fusion import _consistent_depth


def _read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def _neighbor_report(path):
    path = Path(path)
    candidate = path.with_name(path.stem + "_report.json")
    if candidate.is_file():
        return _read_json(candidate), candidate
    # run_report describes the original RGB-D reconstruction, not arbitrary
    # other PTHs placed next to it.
    if path.name == "reconstruction.pth":
        candidate = path.with_name("run_report.json")
        if candidate.is_file():
            return _read_json(candidate), candidate
    return {}, None


def _metric_units(units):
    return isinstance(units, str) and units.lower() in {"m", "meter", "meters", "metre", "metres"}


def load_reconstruction(path, *, assume_metric=False):
    """Safely load a CPU PTH, validate arrays, and invert its stored poses."""
    import torch

    path = Path(path).resolve()
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict):
        raise ValueError("Expected a DROID reconstruction dictionary")
    names = ("tstamps", "images", "disps", "intrinsics", "poses")
    if any(not isinstance(blob.get(k), torch.Tensor) for k in names):
        raise ValueError("Missing DROID reconstruction tensors")
    stamps, images, disps, intrinsics, poses = (np.asarray(blob[k]) for k in names)
    if images.ndim != 4 or images.shape[1] != 3 or images.dtype != np.uint8:
        raise ValueError("Expected uint8 DROID images in N x 3 x H x W layout")
    n, _, h, w = images.shape
    if min(n, h, w) == 0:
        raise ValueError("Empty reconstruction")
    if (stamps.shape != (n,) or not np.isfinite(stamps).all()
            or np.any(stamps < 0) or np.any(stamps != np.rint(stamps))
            or np.any(np.diff(stamps) <= 0)):
        raise ValueError("Expected distinct chronological integer DROID frame indices")
    if (intrinsics.shape != (n, 4) or not np.isfinite(intrinsics).all()
            or (intrinsics[:, :2] <= 0).any()):
        raise ValueError("Invalid DROID intrinsics")
    if (poses.shape != (n, 7) or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-3)):
        raise ValueError("Invalid DROID world-to-camera poses")
    if disps.shape != (n, h, w) or not np.issubdtype(disps.dtype, np.floating):
        raise ValueError("Inverse depth tensors must match the full working image size")
    # Validate in small slices, not a second N x H x W allocation.
    for disparity in disps:
        if not np.isfinite(disparity).all() or (disparity < 0).any():
            raise ValueError("Invalid saved inverse depth (non-finite or negative)")
    fused = blob.get("fused_points")
    if fused is not None:
        p = np.asarray(fused)
        if (p.ndim != 2 or p.shape[1] != 3 or len(p) == 0
                or not np.issubdtype(p.dtype, np.floating) or not np.isfinite(p).all()):
            raise ValueError("Invalid fused surface points")
    fusion = blob.get("fusion_metadata", {})
    if not isinstance(fusion, dict) or not isinstance(fusion.get("fusion", {}), dict):
        raise ValueError("Malformed fusion metadata")
    report, report_path = _neighbor_report(path)
    if report.get("keyframes", n) != n:
        raise ValueError("Neighbor report keyframe count disagrees with the PTH")
    if report.get("status") not in (None, "complete"):
        raise ValueError("Neighbor reconstruction report is not complete")
    if report.get("source_sha256") and fusion.get("source_sha256") and (
            report["source_sha256"] != fusion["source_sha256"]):
        raise ValueError("Neighbor report source hash disagrees with fusion metadata")
    declared_units = [("PTH fusion_metadata", fusion.get("fusion", {}).get("units")),
                      ("PTH fusion_metadata", fusion.get("units")),
                      ("PTH units", blob.get("units")),
                      ("neighbor report", report.get("units"))]
    if any(units is not None and not _metric_units(units) for _, units in declared_units):
        raise ValueError("Reconstruction declares non-metric units")
    sources = [name for name, units in declared_units if _metric_units(units)]
    if not sources and not assume_metric:
        raise ValueError("No metre-scale provenance: use a metric RGB-D map, or explicitly assume metre units")
    provenance = {"path": str(path), "units": "meters",
                  "metric_provenance": sources or ["explicit user assumption"],
                  "metric_assumed": not sources,
                  "report": str(report_path) if report_path else None,
                  "keyframes": n, "image_size": [h, w],
                  "fused_points": len(fused) if fused is not None else 0,
                  "pose_convention": "stored W2C xyz xyzw inverted to C2W",
                  "intrinsics_scale": 8}
    return blob, _camera_to_world(poses), provenance


def _validate_rows(rows, manifest):
    all_rows = manifest.get("images")
    if not isinstance(rows, list) or not rows or not isinstance(all_rows, list) or rows != all_rows[:len(rows)]:
        raise ValueError("Selected frames do not match prepared manifest prefix")
    if any(r.get("index") != i for i, r in enumerate(rows)):
        raise ValueError("Prepared indices must be consecutive starting at zero")
    stamps = [r.get("timestamp_ns") for r in rows]
    source_indices = [r.get("source_index") for r in rows]
    for values in (stamps, source_indices):
        if any(not isinstance(x, int) for x in values) or any(b <= a for a, b in zip(values, values[1:])):
            raise ValueError("Prepared source indices/timestamps must be strictly chronological")


def _member_path(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Prepared file lies outside its dataset")
    return path


def _validate_prepared_geometry(blob, manifest, rows):
    shape = tuple(blob["images"].shape[2:])
    k = np.asarray(manifest.get("intrinsics"), dtype=float)
    if (tuple(manifest.get("image_size", ())) != shape or k.shape != (4,)
            or not np.allclose(8. * np.asarray(blob["intrinsics"]), k, rtol=1e-5, atol=1e-4)):
        raise ValueError("Prepared image size or intrinsics disagree with the reconstruction")
    stamps = np.asarray(blob["tstamps"], dtype=np.int64)
    if stamps[-1] >= len(rows) or stamps[0] < 0:
        raise ValueError("DROID keyframe index outside selected prepared frames")


def discover_inputs(path, prepared=None, floor_path=None, *, blob=None):
    """Find associated selected-frame/manifest and trusted floor sidecars.

    Ambiguous or absent automatic sidecars do not cause guessing a dataset.
    A missing automatic dataset is reported; an explicit invalid dataset or
    contradictory identity always fails.
    """
    path = Path(path).resolve()
    report, report_path = _neighbor_report(path)
    source = Path(report["source"]).resolve() if report.get("source") else path
    selected_candidates = [path.parent / "selected_frames.json"]
    if source.parent != path.parent:
        selected_candidates.append(source.parent / "selected_frames.json")
    selected_path = next((p for p in selected_candidates if p.is_file()), None)
    provenance = {"report": str(report_path) if report_path else None}
    explicit = prepared is not None
    if prepared is None and report.get("prepared"):
        prepared = report["prepared"]
    if prepared is not None:
        prepared = Path(prepared).resolve()
        if not (prepared / "manifest.json").is_file() or not selected_path:
            if explicit:
                raise ValueError("Explicit prepared input requires manifest.json and associated selected_frames.json")
            provenance["raw_depth_unavailable"] = "Associated prepared manifest or selected frames missing"
            prepared = None
    rows = None
    if prepared is not None:
        manifest = _read_json(prepared / "manifest.json")
        rows = _read_json(selected_path)
        _validate_rows(rows, manifest)
        if blob is not None:
            _validate_prepared_geometry(blob, manifest, rows)
            # Check existence and confinement before validating depth identities.
            for i in np.asarray(blob["tstamps"], dtype=np.int64):
                row = rows[i]
                for key in ("rgb", "depth"):
                    if row.get(key) and not _member_path(prepared, row[key]).is_file():
                        raise FileNotFoundError(f"Missing associated {key} for keyframe {i}")
            sensor_path = source.parent / "sensor_inverse_depths.pth"
            if sensor_path.is_file():
                import torch
                from rgbd_reconstruction.runner import validate_sensor_values
                sensor = torch.load(sensor_path, map_location="cpu", weights_only=True)
                count = validate_sensor_values(sensor, blob["tstamps"], rows, prepared)
                provenance["sensor_identity_verified_keyframes"] = count
            else:
                # Selected-frame rows are not embedded in a plain PTH. When
                # no sensor sidecar exists, verify archived RGB identity.
                import cv2
                for k, i in enumerate(np.asarray(blob["tstamps"], dtype=np.int64)):
                    image = cv2.imread(str(_member_path(prepared, rows[i]["rgb"])))
                    if image is None or not np.array_equal(image.transpose(2, 0, 1), np.asarray(blob["images"][k])):
                        raise ValueError(f"Prepared RGB does not match saved keyframe {i}")
                provenance["rgb_identity_verified_keyframes"] = len(blob["tstamps"])
        provenance.update(prepared=str(prepared), selected_frames=str(selected_path),
                          selected_frame_count=len(rows))
    else:
        provenance.setdefault("raw_depth_unavailable", "No associated prepared dataset")

    floor_reference = None
    if floor_path is not None:
        floor_path = Path(floor_path).resolve()
        obj = _read_json(floor_path)
        floor_reference = obj.get("reference", obj)
        provenance["floor_reference"] = str(floor_path)
    elif report.get("floor_observations") and report.get("status") == "complete":
        # Audit floor observations and the complete reconstruction report
        # must identify the same world plane. Never use an unrelated audit.
        ref_report = report["floor_observations"]
        candidate = path.parent / (path.stem + "_audit") / "floor_observations.json"
        if candidate.is_file():
            floor_reference = _read_json(candidate)["reference"]
            for k in ("normal_world", "offset_world"):
                if not np.allclose(np.asarray(floor_reference[k]), np.asarray(ref_report[k]), atol=1e-10, rtol=0):
                    raise ValueError("Audit floor plane differs from complete reconstruction report")
            provenance["floor_reference"] = str(candidate)
        else:
            floor_reference = ref_report
            provenance["floor_reference"] = str(report_path) + "#floor_observations"
    return dict(prepared=prepared, rows=rows, floor_reference=floor_reference, provenance=provenance)


def make_floor_frame(normal_world, offset_world, c2w0):
    """Define map Z up, X along projected first optical forward, origin on floor."""
    n = np.asarray(normal_world, dtype=float)
    d = float(offset_world)
    c2w0 = np.asarray(c2w0, dtype=float)
    if (n.shape != (3,) or not np.isfinite(n).all() or not np.isfinite(d)
            or not np.isfinite(c2w0).all() or c2w0.shape != (4, 4)):
        raise ValueError("Invalid floor plane or first camera pose")
    r = c2w0[:3, :3]
    if (not np.allclose(c2w0[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-6)):
        raise ValueError("First camera pose must be rigid SE(3)")
    length = np.linalg.norm(n)
    if length < 1e-8:
        raise ValueError("Degenerate floor normal")
    n, d = n / length, d / length
    center = c2w0[:3, 3]
    height = float(n @ center + d)
    if height < 0:
        n, d, height = -n, -d, -height
    if height <= 1e-6:
        raise ValueError("First camera lies on floor plane")
    origin = center - height * n
    forward = c2w0[:3, 2]
    x = forward - (forward @ n) * n
    norm = np.linalg.norm(x)
    if norm < 1e-6:
        raise ValueError("First camera looks perpendicular to the floor")
    x /= norm
    y = np.cross(n, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, n])
    T[:3, 3] = -T[:3, :3] @ origin
    return {"T_map_from_droid": T, "T_droid_from_map": np.linalg.inv(T),
            "origin_world": origin, "normal_world": n, "offset_world": d,
            "first_camera_height_m": height}


def _validate_floor(frame, c2w, *, strict=True):
    normal = frame["normal_world"]
    heights = c2w[:, :3, 3] @ normal + frame["offset_world"]
    # The typical forward-looking optical camera on a ground robot has +Y
    # approximately down. A wall or ceiling must not masquerade as a floor.
    angle = float(np.degrees(np.arccos(np.clip(-normal @ c2w[0, :3, 1], -1, 1))))
    p10, p50, p90 = np.percentile(heights, [10, 50, 90])
    if (angle > 30.0 or not .06 < heights[0] < .6 or not .06 < p50 < .6
            or p10 <= .02 or (strict and p90 - p10 > .12)):
        raise ValueError("Floor plane is inconsistent with a forward-looking ground robot camera and its trajectory")
    return {"first_optical_down_angle_deg": angle,
            "camera_height_p10_p50_p90_m": [float(p10), float(p50), float(p90)]}


def _raw_depth(prepared, row, shape, index):
    if not row.get("depth"):
        return None
    path = _member_path(prepared, row["depth"])
    d = np.load(path, allow_pickle=False)
    if (d.shape != shape or d.dtype != np.float32 or not np.isfinite(d).all()
            or (d < 0).any()):
        raise ValueError(f"Invalid prepared metric depth at keyframe {index}: {path}")
    return d


def _predicted_depth(disp):
    # Invalid and absent depth is unknown, never filled.
    d = np.zeros(disp.shape, dtype=np.float32)
    np.divide(1., disp, where=np.isfinite(disp) & (disp > 0), out=d)
    d[~np.isfinite(d)] = 0
    return d


def _fit_observed_floor(blob, c2w, prepared, rows):
    """Bounded camera-local floor observations aggregated in the world frame."""
    rng = np.random.default_rng(23)
    n = len(c2w)
    chosen = np.unique(np.linspace(0, n-1, min(n, 48), dtype=int))
    intrinsic = 8. * np.asarray(blob["intrinsics"], dtype=float)
    stamps = np.asarray(blob["tstamps"], dtype=np.int64)
    shape = tuple(blob["images"].shape[2:])
    observations = []
    for i in chosen:
        if prepared is not None:
            d = _raw_depth(prepared, rows[stamps[i]], shape, stamps[i])
            if d is None:
                continue
        else:
            d = _predicted_depth(np.asarray(blob["disps"][i]))
        plane = _fit_floor(d, intrinsic[i], rng)
        if plane:
            observations.append((i, plane))
    if len(observations) < 3:
        raise ValueError("Fewer than three broad floor observations")
    height = np.array([-o["offset_camera"] for _, o in observations])
    normals = np.array([o["normal_camera"] for _, o in observations])
    nh = np.median(normals, axis=0)
    nh /= np.linalg.norm(nh)
    keep = (np.abs(height - np.median(height)) <= .05) & (normals @ nh > np.cos(np.deg2rad(12)))
    good = [item for item, ok in zip(observations, keep) if ok]
    if len(good) < 3 or len(good) < .5 * len(observations):
        raise ValueError("No consistent camera-relative floor observation cohort")
    world_normals = np.array([c2w[i, :3, :3] @ o["normal_camera"] for i, o in good])
    nw = np.median(world_normals, axis=0)
    nw /= np.linalg.norm(nw)
    offsets = np.array([o["offset_camera"] - nw @ c2w[i, :3, 3] for i, o in good])
    consistent = ((world_normals @ nw > np.cos(np.deg2rad(12)))
                  & (np.abs(offsets - np.median(offsets)) < .04))
    if consistent.sum() < 3 or consistent.sum() < .5 * len(good):
        raise ValueError("Floor observations do not agree on a single world plane")
    return nw, float(np.median(offsets[consistent])), {
        "sampled_keyframes": len(chosen), "local_observations": len(observations),
        "accepted_observations": int(consistent.sum())}


def _fit_fused_floor(points, c2w):
    """Constrained RANSAC on a bounded sample of fused world points."""
    rng = np.random.default_rng(23)
    points = np.asarray(points)
    if len(points) > 20000:
        points = points[rng.choice(len(points), 20000, replace=False)]
    points = np.asarray(points, dtype=float)
    center = c2w[0, :3, 3]
    down = c2w[0, :3, 1]
    # Select only points near plausible floor-level distance in optical +Y.
    plausible = ((points - center) @ down > .04) & ((points - center) @ down < 2.)
    points = points[plausible]
    if len(points) < 100:
        raise ValueError("Insufficient plausible fused floor points")
    a, b, c = points[rng.integers(len(points), size=(3, 1024))]
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-12)
    normals *= np.where((normals @ down)[:, None] < 0., -1., 1.)
    offsets = -np.sum(normals*a, axis=1)
    height = -(normals @ center + offsets)
    mask = (lengths > 1e-6) & (normals @ down > np.cos(np.deg2rad(30))) & (height > .06) & (height < .6)
    best = None
    for normal, offset in zip(normals[mask], offsets[mask]):
        residual = np.abs(np.einsum("ij,j->i", points, normal) + offset)
        support = residual < .02
        if support.sum() < max(100, .1 * len(points)):
            continue
        if best is not None and support.sum() <= best[0]:
            continue
        frame = make_floor_frame(normal, offset, c2w[0])
        try:
            _validate_floor(frame, c2w)
        except ValueError:
            continue
        tangent = points[support] @ frame["T_map_from_droid"][:2, :3].T
        if np.min(np.ptp(np.percentile(tangent, [10, 90], axis=0), axis=0)) < .25:
            continue
        best = support.sum(), support
    if best is None:
        raise ValueError("No broad, ground-level fused floor plane found")
    p = points[best[1]]
    centroid = p.mean(axis=0)
    _, _, v = np.linalg.svd(p - centroid, full_matrices=False)
    nw = v[-1]
    dw = -float(nw @ centroid)
    return nw, dw, {"sampled_points": len(points), "plane_inliers": int(best[0])}


def find_floor(blob, c2w, floor_reference=None, *, prepared=None, rows=None):
    """Check any provided plane against actual geometry before using it.

    Camera mounting plausibility alone cannot detect a geometrically plausible
    but false, parallel floor (e.g. a 17 cm mount shifted to 35 cm). Recover an
    independent broad floor from the selected map's data and require agreement.
    """
    errors = []
    methods = []
    if prepared is not None and rows is not None:
        methods.append(("registered measured depth floor observations",
                        lambda: _fit_observed_floor(blob, c2w, Path(prepared), rows)))
    if blob.get("fused_points") is not None:
        methods.append(("constrained fused-surface RANSAC",
                        lambda: _fit_fused_floor(blob["fused_points"], c2w)))
    methods.append(("predicted depth floor observations (uncertain)",
                    lambda: _fit_observed_floor(blob, c2w, None, None)))
    reference_frame = None
    if floor_reference is not None:
        reference_frame = make_floor_frame(floor_reference["normal_world"],
                                           floor_reference["offset_world"], c2w[0])
        reference_report = _validate_floor(reference_frame, c2w)
    for method, fit in methods:
        try:
            nw, dw, report = fit()
            frame = make_floor_frame(nw, dw, c2w[0])
            validated = _validate_floor(frame, c2w)
        except ValueError as error:
            errors.append(f"{method}: {error}")
            continue
        details = {"method": method, **report, **validated, "previous_fit_failures": errors}
        if reference_frame is None:
            return frame, details

        # Evaluate height discrepancy at the observed camera positions, not
        # the world-frame plane offset d in isolation (which depends on world
        # origin and can be misleading for a tilted plane).
        ref_normal = reference_frame["normal_world"]
        fit_normal = frame["normal_world"]
        angle = float(np.degrees(np.arccos(np.clip(ref_normal @ fit_normal, -1., 1.))))
        centers = c2w[:, :3, 3]
        delta = np.abs(centers @ (ref_normal - fit_normal)
                       + reference_frame["offset_world"] - frame["offset_world"])
        height_error = float(np.max(delta))
        if angle > 3. or height_error > .02:
            raise ValueError(
                f"Provided floor reference disagrees with {method}: "
                f"normal difference {angle:.3f} deg, max height difference {height_error:.4f} m "
                "(limits 3 deg / 0.02 m)")
        return reference_frame, {
            "method": "provided floor reference verified against reconstruction",
            **reference_report, "independent_floor_fit": details,
            "reference_normal_difference_deg": angle,
            "reference_max_height_difference_m": height_error,
            "reference_normal_tolerance_deg": 3.,
            "reference_height_tolerance_m": .02,
        }
    prefix = ("Could not verify provided floor reference against the reconstruction"
              if reference_frame is not None else "Could not establish a floor plane")
    raise ValueError(prefix + "; " + "; ".join(errors))


class DepthSource:
    """Reiterable full-resolution depth source with per-pass evidence counts.

    Filtering only rejects samples; missing measured values stay zero and
    absent measured frames are skipped. Predicted-only fallback is clearly
    labeled; it is not evidence of measured free space.
    """
    def __init__(self, blob, c2w, prepared, rows, *, pixel_stride, max_depth, temporal_filter):
        if not isinstance(pixel_stride, (int, np.integer)) or pixel_stride < 1:
            raise ValueError("pixel_stride must be a positive integer")
        if not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError("max_depth must be positive and finite")
        if (prepared is None) != (rows is None):
            raise ValueError("Prepared directory and selected rows must be supplied together")
        self.blob, self.c2w = blob, np.asarray(c2w)
        self.prepared = Path(prepared) if prepared is not None else None
        self.rows = rows
        self.pixel_stride, self.max_depth = int(pixel_stride), float(max_depth)
        self.temporal_filter = bool(temporal_filter)
        self.report = {}
        if self.prepared is not None:
            manifest = _read_json(self.prepared / "manifest.json")
            _validate_rows(rows, manifest)
            _validate_prepared_geometry(blob, manifest, rows)

    def __iter__(self):
        stamps = np.asarray(self.blob["tstamps"], dtype=np.int64)
        intrinsics = np.asarray(self.blob["intrinsics"], dtype=float) * 8.
        shape = tuple(self.blob["images"].shape[2:])
        w2c = np.linalg.inv(self.c2w)
        disps = np.asarray(self.blob["disps"])
        mean = float(disps.mean(dtype=np.float64))
        global_cutoff = 1. / (.25 * mean) if mean > 0 else self.max_depth
        cutoff = min(self.max_depth, global_cutoff)
        raw = self.prepared is not None
        temporal = self.temporal_filter and raw
        self.report.clear()
        self.report.update(source="registered measured metric Z-depth" if raw else "predicted inverse depth only (uncertain)",
                           is_measured=raw, temporal_filter=temporal, temporal_radius=3,
                           temporal_min_other_views=2, consistency_abs_tol_m=.03,
                           consistency_rel_tol=.01, range_cutoff_m=cutoff, global_range_cutoff_m=global_cutoff,
                           requested_max_depth_m=self.max_depth, pixel_stride=self.pixel_stride,
                           keyframes=len(stamps), missing_depth_keyframes=0, yielded_keyframes=0,
                           raw_nonzero_pixels=0, range_candidate_pixels=0, consistent_pixels=0,
                           sampled_pixels=0, frame_depth_counts=[])

        @lru_cache(maxsize=7)
        def candidate(i):
            if raw:
                d = _raw_depth(self.prepared, self.rows[stamps[i]], shape, stamps[i])
            else:
                d = _predicted_depth(disps[i])
            if d is None:
                return None, 0, 0
            count = int(np.count_nonzero(d))
            mask = (d > 0) & (d < cutoff)
            return np.where(mask, d, np.float32(0)), count, int(mask.sum())

        for i, index in enumerate(stamps):
            depth, original, count = candidate(i)
            self.report["raw_nonzero_pixels"] += original
            self.report["range_candidate_pixels"] += count
            row = dict(index=int(index), raw_pixels=original, range_candidate_pixels=count,
                       consistent_pixels=0, sampled_pixels=0)
            self.report["frame_depth_counts"].append(row)
            if depth is None:
                self.report["missing_depth_keyframes"] += 1
                continue
            if count and temporal:
                neighbors = []
                for step in range(1, 4):
                    for j in (i-step, i+step):
                        if 0 <= j < len(stamps):
                            d, _, c = candidate(j)
                            if c:
                                neighbors.append((d, intrinsics[j], w2c[j] @ self.c2w[i]))
                mask = _consistent_depth(depth, intrinsics[i], neighbors, min_views=2,
                                         abs_tol=.03, rel_tol=.01)
                depth = np.where(mask, depth, np.float32(0))
                count = int(mask.sum())
            row["consistent_pixels"] = count
            self.report["consistent_pixels"] += count
            if not count:
                continue
            row["sampled_pixels"] = int(np.count_nonzero(depth[::self.pixel_stride, ::self.pixel_stride]))
            self.report["sampled_pixels"] += row["sampled_pixels"]
            self.report["yielded_keyframes"] += 1
            yield dict(index=int(index), keyframe_index=i, depth=depth,
                       intrinsic=intrinsics[i], c2w=self.c2w[i], is_measured=raw)


def iter_depth_frames(blob, c2w, prepared, rows, *, pixel_stride=2, max_depth=8., temporal_filter=True):
    return DepthSource(blob, c2w, prepared, rows, pixel_stride=pixel_stride,
                       max_depth=max_depth, temporal_filter=temporal_filter)
