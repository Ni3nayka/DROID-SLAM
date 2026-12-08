"""Conservative metric floor priors and offline SE(3) pose graph refinement.

Only measured registered Z-depth enters floor fitting. DROID's original
relative poses are kept as soft graph edges; no poses are flattened.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def _camera_to_world(pose_vectors):
    poses = np.asarray(pose_vectors, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 7 or not np.isfinite(poses).all():
        raise ValueError("Expected finite DROID W2C xyz/xyzw poses")
    rot = Rotation.from_quat(poses[:, 3:]).as_matrix().transpose(0, 2, 1)
    out = np.tile(np.eye(4), (len(poses), 1, 1))
    out[:, :3, :3] = rot
    out[:, :3, 3] = -(rot @ poses[:, :3, None])[:, :, 0]
    return out


def _fit_floor(depth, intrinsics, rng, *, max_points=3000, iterations=192):
    """Fit a near-down plane in the lower central image; reject small support."""
    if depth.ndim != 2 or not np.isfinite(intrinsics).all():
        raise ValueError("Invalid depth or intrinsics")
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics
    if fx <= 0 or fy <= 0:
        raise ValueError("Focal lengths must be positive")
    yy, xx = np.mgrid[max(int(.50*h), int(cy+.02*h)):h:2, int(.12*w):int(.88*w):2]
    z = depth[yy, xx]
    valid = np.isfinite(z) & (z >= .15) & (z <= 3.)
    y, x, z = yy[valid], xx[valid], z[valid]
    if len(z) < 150:
        return None
    if len(z) > max_points:
        idx = rng.choice(len(z), max_points, replace=False)
        y, x, z = y[idx], x[idx], z[idx]
    pts = np.column_stack([(x-cx)*z/fx, (y-cy)*z/fy, z]).astype(float)

    # Generate hypotheses in a bounded batch. Normals must face down in the
    # optical frame and have plausible distance from the ground-mounted camera.
    a, b, c = pts[rng.integers(len(pts), size=(3, iterations))]
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths[:, None], 1e-15)
    normals *= np.where(normals[:, 1:2] < 0., -1., 1.)
    offsets = -(normals*a).sum(1)
    valid_hypothesis = (lengths > 1e-7) & (normals[:, 1] > np.cos(np.deg2rad(30))) & (offsets < -.06) & (offsets > -.6)
    if not valid_hypothesis.any():
        return None
    normals, offsets = normals[valid_hypothesis], offsets[valid_hypothesis]
    # Threshold is slightly wider for far, uncertain RGB-D returns.
    thresh = .006 + .003*z
    residual = np.abs(pts @ normals.T + offsets)
    masks = residual <= thresh[:, None]
    score = np.sum(masks*(1. - .5*np.minimum(residual/thresh[:, None], 1.)), axis=0)
    mask = masks[:, score.argmax()]
    if mask.sum() < max(100, .25*len(pts)):
        return None
    for _ in range(3):
        center = pts[mask].mean(0)
        _, _, v = np.linalg.svd(pts[mask]-center, full_matrices=False)
        normal = v[-1] * (-1 if v[-1, 1] < 0 else 1)
        offset = -float(normal @ center)
        error = np.abs(pts @ normal + offset)
        mask = error <= thresh
        if mask.sum() < max(100, .25*len(pts)):
            return None
    if normal[1] < np.cos(np.deg2rad(30)) or not -.6 < offset < -.06:
        return None
    span_x = np.ptp(x[mask])/w
    span_y = np.ptp(y[mask])/h
    # Percentile spread, rather than just min/max, guards against tiny support
    # on a single object's top with a handful of remote accidental inliers.
    spread_x = np.diff(np.percentile(x[mask], [10,90]))[0]/w
    spread_y = np.diff(np.percentile(y[mask], [10,90]))[0]/h
    if spread_x < .23 or spread_y < .075 or span_x < .42 or span_y < .14:
        return None
    ratio = float(mask.mean())
    rmse = float(np.sqrt(np.mean(error[mask]**2)))
    conf = float(np.clip(ratio * min(1., spread_x/.45) * min(1., spread_y/.15)
                         * min(1., .005/max(rmse, 1e-9)), .1, 1.))
    return dict(normal_camera=normal, offset_camera=offset, confidence=conf,
                inliers=int(mask.sum()), candidates=len(pts), inlier_fraction=ratio,
                rmse_m=rmse, spread_x=float(spread_x), spread_y=float(spread_y))


def estimate_floor_observations(blob, prepared, rows, seed=23):
    """Return measured floor observations, an early-map plane, and statistics.

    Observation index is the keyframe array index, not DROID's timestamp.
    The normal points approximately down; n.T @ p + d = 0. Negative
    camera offsets therefore denote positive clearance above the floor.
    """
    from pathlib import Path
    prepared = Path(prepared)
    rng = np.random.default_rng(seed)
    intrinsics = 8.*np.asarray(blob['intrinsics'], dtype=float)
    stamps = np.asarray(blob['tstamps'], dtype=float)
    c2w = _camera_to_world(blob['poses'])
    if len(c2w) != len(stamps) or intrinsics.shape != (len(stamps), 4):
        raise ValueError("Inconsistent map arrays")
    if not np.isfinite(stamps).all() or (stamps != stamps.astype(int)).any():
        raise ValueError("Expected integer selected-frame timestamps")
    row_by_index = {int(row['index']): row for row in rows}
    observations = []
    sensor_count = 0
    for k, stamp in enumerate(stamps.astype(int)):
        if stamp not in row_by_index:
            raise ValueError(f"Missing selected frame {stamp}")
        row = row_by_index[stamp]
        if not row.get('depth'):
            continue
        sensor_count += 1
        depth = np.load(prepared / row['depth'], allow_pickle=False)
        if depth.shape != tuple(blob['images'].shape[2:]):
            raise ValueError(f"Wrong registered depth shape at frame {stamp}")
        plane = _fit_floor(depth, intrinsics[k], rng)
        if plane:
            plane.update(index=k, selected_index=int(stamp))
            observations.append(plane)
    if len(observations) < 5:
        raise ValueError("Fewer than five usable raw-depth floor observations")
    # A ground robot's camera mount stays at approximately constant height
    # and tilt relative to the local floor. Reject competing horizontal
    # surfaces and inconsistent measurements by robust cohort consensus.
    normals = np.array([o['normal_camera'] for o in observations])
    heights = -np.array([o['offset_camera'] for o in observations])
    normal_center = np.median(normals, axis=0)
    normal_center /= np.linalg.norm(normal_center)
    height_center = np.median(heights)
    height_gate = np.clip(4.*1.4826*np.median(np.abs(heights-height_center)), .018, .05)
    angles = np.degrees(np.arccos(np.clip(normals @ normal_center, -1., 1.)))
    angle_gate = np.clip(3.*np.median(angles), 3., 12.)
    keep = (np.abs(heights-height_center) <= height_gate) & (angles <= angle_gate)
    good = [o for o, k in zip(observations, keep) if k]
    if len(good) < 5:
        raise ValueError("Fewer than five consistent raw-depth floor observations")

    # Earliest trusted estimates set the world plane, retaining the original
    # world gauge. Never fit a plane across a trajectory with accumulated drift.
    early = [o for o in good if o['confidence'] >= .25][:10]
    if len(early) < 3:
        early = good[:10]
    indices = np.array([o['index'] for o in early])
    world_normals = (c2w[indices, :3, :3] @ np.array([o['normal_camera'] for o in early])[:, :, None])[:, :, 0]
    nw = np.median(world_normals, axis=0)
    nw /= np.linalg.norm(nw)
    dw = np.median([o['offset_camera'] - nw @ c2w[o['index'], :3, 3] for o in early])
    ref = dict(normal_world=nw, offset_world=float(dw),
               reference_keyframes=indices.tolist(),
               median_height_m=float(np.median([-o['offset_camera'] for o in good])))
    report = dict(sensor_keyframes=sensor_count, fitted_keyframes=len(observations),
                  accepted_keyframes=len(good), rejected_keyframes=len(observations)-len(good),
                  height_gate_m=float(height_gate), angle_gate_deg=float(angle_gate),
                  median_camera_height_m=ref['median_height_m'],
                  normal_camera_median=normal_center.tolist(),
                  height_p10_p90_m=np.percentile([-o['offset_camera'] for o in good], [10,90]).tolist(),
                  median_inlier_rmse_m=float(np.median([o['rmse_m'] for o in good])),
                  median_confidence=float(np.median([o['confidence'] for o in good])),
                  reference_keyframes=ref['reference_keyframes'],
                  normal_world=nw.tolist(), offset_world=float(dw))
    return good, ref, report


def _validate_poses(poses):
    p = np.asarray(poses, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (4, 4) or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Expected at least two finite 4x4 camera poses")
    if not np.allclose(p[:, 3, :], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("Invalid SE(3) homogeneous rows")
    r = p[:, :3, :3]
    if not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-5) or not np.allclose(np.linalg.det(r), 1., atol=1e-5):
        raise ValueError("Invalid SE(3) rotations")
    return p


def _unit_vector(value):
    n = np.asarray(value, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or not np.isclose(np.linalg.norm(n), 1., atol=1e-5):
        raise ValueError("Expected a finite unit normal")
    return n


def optimize_poses(initial_c2w, observations, reference, loop_edges, *,
                   height_sigma=.015, tilt_sigma_deg=1., translation_sigma=.02,
                   rotation_sigma_deg=1., max_nfev=300):
    """Joint soft floor and relative SE(3) pose graph least-squares refinement.

    All relative transforms, including loop measurements, take camera i
    coordinates to camera j coordinates. Pose zero is held exactly fixed.
    Floor priors do not constrain rotation about the floor normal or position
    along the floor. No flat-ground assumptions are applied to depth.
    """
    p0 = _validate_poses(initial_c2w)
    n = len(p0)
    sigmas = [height_sigma, tilt_sigma_deg, translation_sigma, rotation_sigma_deg]
    if not np.isfinite(sigmas).all() or min(sigmas) <= 0 or max_nfev < 1:
        raise ValueError("Expected positive finite prior sigmas and evaluation limit")
    nw = _unit_vector(reference['normal_world'])
    dw = float(reference['offset_world'])
    if not np.isfinite(dw):
        raise ValueError("Invalid world plane offset")
    idx, nc, dc, confidence = [], [], [], []
    for o in observations:
        k = int(o['index'])
        if k != o['index'] or not 0 <= k < n or k in idx:
            raise ValueError("Invalid or repeated floor observation index")
        c, d = float(o['confidence']), float(o['offset_camera'])
        if not np.isfinite([c,d]).all() or not 0 < c <= 1 or d >= 0:
            raise ValueError("Invalid measured floor confidence or offset")
        idx.append(k); nc.append(_unit_vector(o['normal_camera'])); dc.append(d); confidence.append(c)
    idx = np.asarray(idx, dtype=int)
    nc = np.asarray(nc, dtype=float).reshape(-1,3)
    dc = np.asarray(dc, dtype=float)
    conf = np.sqrt(confidence)

    # Relative priors at the original sequential estimates. Each independent
    # measurement uses meters and radians normalized by its uncertainty.
    i, j = list(range(n-1)), list(range(1,n))
    rel = list(np.linalg.inv(p0[1:]) @ p0[:-1])
    ts = [translation_sigma]*(n-1)
    rs = [np.deg2rad(rotation_sigma_deg)]*(n-1)
    for e in loop_edges:
        a, b = int(e['i']), int(e['j'])
        if (a != e['i'] or b != e['j'] or not 0 <= a < n or not 0 <= b < n or a == b):
            raise ValueError("Invalid revisit edge endpoint")
        transform = np.asarray(e['transform'], dtype=float)
        # _validate_poses takes a stack; identity supplies the second entry.
        _validate_poses(np.stack([transform, np.eye(4)]))
        t_sigma = float(e.get('translation_sigma', translation_sigma))
        r_sigma = float(e.get('rotation_sigma_deg', rotation_sigma_deg))
        # Verified revisit metadata may store confidence diagnostics as a
        # dictionary. Its measurement sigmas encode the actual uncertainty.
        raw_confidence = e.get('confidence', 1.)
        c = float(e.get('weight', 1. if isinstance(raw_confidence, dict) else raw_confidence))
        if not np.isfinite([t_sigma, r_sigma, c]).all() or min(t_sigma,r_sigma,c) <= 0 or c > 1:
            raise ValueError("Invalid revisit measurement uncertainty")
        i.append(a); j.append(b); rel.append(transform)
        ts.append(t_sigma/np.sqrt(c)); rs.append(np.deg2rad(r_sigma)/np.sqrt(c))
    i,j = np.asarray(i),np.asarray(j)
    rel = np.asarray(rel)
    ts, rs = np.asarray(ts), np.asarray(rs)
    r0, t0 = p0[:, :3, :3], p0[:, :3, 3]
    r_meas_t = rel[:, :3, :3].transpose(0,2,1)
    t_meas = rel[:, :3, 3]
    tilt_sigma = np.deg2rad(tilt_sigma_deg)

    def unpack(x):
        dx = np.vstack([np.zeros(6), x.reshape(-1,6)])
        r = Rotation.from_rotvec(dx[:,3:]).as_matrix() @ r0
        return r, t0 + dx[:,:3]

    def relative_errors(r,t):
        rj_t = r[j].transpose(0,2,1)
        t_pred = (rj_t @ (t[i]-t[j])[:,:,None])[:,:,0]
        r_err = r_meas_t @ rj_t @ r[i]
        return t_pred-t_meas, Rotation.from_matrix(r_err).as_rotvec()

    def floor_errors(r,t):
        normals = (r[idx] @ nc[:,:,None])[:,:,0]
        return t[idx] @ nw + dw - dc, normals-nw

    def residual(x):
        r,t = unpack(x)
        te,re = relative_errors(r,t)
        he,ne = floor_errors(r,t)
        return np.concatenate([
            np.column_stack([te/ts[:,None], re/rs[:,None]]).ravel(),
            np.column_stack([he*conf/height_sigma, ne*conf[:,None]/tilt_sigma]).ravel()
        ])

    # Sparse finite-difference Jacobian: every residual involves at most two
    # neighboring/loop poses; floor observation blocks involve just one.
    jac = lil_matrix((6*len(i)+4*len(idx),6*(n-1)),dtype=int)
    for row, (a,b) in enumerate(zip(i,j)):
        for k in (a,b):
            if k:
                jac[6*row:6*row+6,6*(k-1):6*k]=1
    for row,k in enumerate(idx):
        if k:
            start = 6*len(i)+4*row
            jac[start:start+4,6*(k-1):6*k]=1

    x0 = np.zeros(6*(n-1))
    e0 = residual(x0)
    result = least_squares(residual, x0, jac_sparsity=jac.tocsr(),
                           method='trf', loss='soft_l1', f_scale=2.,
                           max_nfev=max_nfev, ftol=1e-7, xtol=1e-7,
                           gtol=1e-7, x_scale='jac')
    r,t = unpack(result.x)
    out = p0.copy()
    out[:, :3, :3], out[:, :3, 3] = r,t
    out[0] = p0[0]
    _validate_poses(out)
    if not np.isfinite(result.cost) or result.cost > float(np.sum(4.*(np.sqrt(1.+(e0/2.)**2)-1.)))+1e-8:
        raise RuntimeError("Pose refinement did not reduce the robust objective")
    def stats(r,t):
        he,ne = floor_errors(r,t)
        theta = 2.*np.arcsin(np.clip(np.linalg.norm(ne,axis=1)/2.,0.,1.))
        floor_world_offsets = dc - t[idx] @ nw
        te,re = relative_errors(r,t)
        summary = dict(adjacent_translation_rmse_m=float(np.sqrt(np.mean(np.sum(te[:n-1]**2,axis=1)))),
                       adjacent_rotation_rmse_deg=float(np.degrees(np.sqrt(np.mean(np.sum(re[:n-1]**2,axis=1))))))
        if len(idx):
            summary.update(floor_height_rmse_m=float(np.sqrt(np.mean(he**2))),
                           floor_height_p10_p90_m=np.percentile(-floor_world_offsets, [10,90]).tolist(),
                           floor_height_spread_m=float(np.std(floor_world_offsets)),
                           floor_normal_rmse_deg=float(np.degrees(np.sqrt(np.mean(theta**2)))))
        if len(loop_edges):
            summary.update(loop_translation_rmse_m=float(np.sqrt(np.mean(np.sum(te[n-1:]**2,axis=1)))),
                           loop_rotation_rmse_deg=float(np.degrees(np.sqrt(np.mean(np.sum(re[n-1:]**2,axis=1))))))
        return summary
    shift = np.linalg.norm(t-t0,axis=1)
    angle = Rotation.from_matrix(r @ r0.transpose(0,2,1)).magnitude()
    report = dict(success=bool(result.success), status=int(result.status), termination=str(result.message),
                  function_evaluations=int(result.nfev), optimality=float(result.optimality),
                  cost_before=float(np.sum(4.*(np.sqrt(1.+(e0/2.)**2)-1.))),
                  cost_after=float(result.cost), floor_observations=len(idx), revisit_edges=len(loop_edges),
                  before=stats(r0,t0), after=stats(r,t),
                  pose0_fixed=bool(np.array_equal(out[0],p0[0])),
                  pose_translation_change_m=np.percentile(shift,[50,90,100]).tolist(),
                  pose_rotation_change_deg=np.degrees(np.percentile(angle,[50,90,100])).tolist())
    return out, report
