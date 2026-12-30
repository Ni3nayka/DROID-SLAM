"""A bounded multi-pose least-squares graph with genuine relative SE(3) edges."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix

from .native import valid_transform
from .geometry import pose_difference, scaled_relative, pose_vector


@dataclass(frozen=True)
class GraphConfig:
    max_nodes: int = 90
    relative_translation_sigma: float = .06
    relative_rotation_sigma_deg: float = 3.
    absolute_translation_sigma: float = .15
    absolute_rotation_sigma_deg: float = 5.
    max_relative_translation_error: float = .25
    max_relative_rotation_error_deg: float = 12.
    max_absolute_translation_error: float = .40
    max_absolute_rotation_error_deg: float = 12.
    max_evaluations: int = 60


@dataclass(frozen=True)
class GraphResult:
    poses: dict
    diagnostics: dict


def refine_graph(raw, edges, anchors, scale, config=GraphConfig()):
    """`raw`: ordered frame→T_mc; edges adjacent frame IDs and native Z.

    First pose fixed at its confirmed absolute anchor. All other SE(3) nodes
    jointly vary. Residuals compare measured relative transforms in the source
    camera's frame and independent absolute observations in the map frame.
    A failed gate returns an empty update, never synthesizes poses.
    """
    ids = list(raw)
    diagnostics = dict(accepted=False, reason='graph_unavailable', frames=ids, scale=scale,
                       relative_edges=len(edges), absolute_observations=len(anchors), independent_absolute_observations=max(0, len(anchors) - 1))
    if len(ids) < 3 or len(ids) > config.max_nodes:
        diagnostics['reason'] = 'graph_node_limit'
        return GraphResult({}, diagnostics)
    if (not np.isfinite(scale) or scale <= 0 or
            any(not valid_transform(t) for t in raw.values()) or
            any(not valid_transform(z) for _, _, z in edges) or
            any(not valid_transform(t) for t in anchors.values())):
        diagnostics['reason'] = 'graph_invalid_measurement'
        return GraphResult({}, diagnostics)
    if ids[0] not in anchors or ids[-1] not in anchors or len(anchors) < 2 or any(i not in raw for i in anchors):
        diagnostics['reason'] = 'graph_absolute_anchor_missing'
        return GraphResult({}, diagnostics)
    if [(a, b) for a, b, _ in edges] != list(zip(ids, ids[1:])):
        diagnostics['reason'] = 'graph_disconnected'
        return GraphResult({}, diagnostics)
    metric_edges = [(a, b, scaled_relative(z, scale)) for a, b, z in edges]
    fixed = anchors[ids[0]].copy()
    index = {i: k for k, i in enumerate(ids[1:])}

    def matrices(x):
        results = {ids[0]: fixed}
        increments = x.reshape(-1, 6)
        for k, frame in enumerate(ids[1:]):
            matrix = raw[frame].copy()
            matrix[:3, 3] += increments[k, :3]
            matrix[:3, :3] = matrix[:3, :3] @ Rotation.from_rotvec(increments[k, 3:]).as_matrix()
            results[frame] = matrix
        return results

    def residuals(x):
        transforms = matrices(x)
        values = []
        for i, j, measurement in metric_edges:
            predicted = np.linalg.inv(transforms[i]) @ transforms[j]
            values.extend((predicted[:3, 3] - measurement[:3, 3]) / config.relative_translation_sigma)
            angle = Rotation.from_matrix(measurement[:3, :3].T @ predicted[:3, :3]).as_rotvec()
            values.extend(angle / np.deg2rad(config.relative_rotation_sigma_deg))
        for i, measurement in anchors.items():
            values.extend((transforms[i][:3, 3] - measurement[:3, 3]) / config.absolute_translation_sigma)
            angle = Rotation.from_matrix(measurement[:3, :3].T @ transforms[i][:3, :3]).as_rotvec()
            values.extend(angle / np.deg2rad(config.absolute_rotation_sigma_deg))
        return np.asarray(values)

    sparsity = lil_matrix((6 * (len(edges) + len(anchors)), 6 * (len(ids) - 1)), dtype=int)
    for k, (i, j, _) in enumerate(metric_edges):
        for node in (i, j):
            if node in index:
                sparsity[6 * k:6 * k + 6, 6 * index[node]:6 * index[node] + 6] = 1
    for k, i in enumerate(anchors, len(edges)):
        if i in index:
            sparsity[6 * k:6 * k + 6, 6 * index[i]:6 * index[i] + 6] = 1
    x0 = np.zeros(6 * (len(ids) - 1))

    def cost(residual):
        absolute = np.abs(residual)
        return float(np.sum(np.where(absolute <= 1, .5 * absolute**2, absolute - .5)))

    try:
        before = cost(residuals(x0))
        result = least_squares(residuals, x0, loss='huber', jac_sparsity=sparsity.tocsr(),
                               max_nfev=config.max_evaluations, ftol=1e-6, gtol=1e-6, xtol=1e-6)
        after = cost(residuals(result.x))
        poses = matrices(result.x)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        diagnostics.update(reason='graph_solver_error', error=str(exc))
        return GraphResult({}, diagnostics)
    diagnostics.update(cost_before=before, cost_after=after, evaluations=int(result.nfev),
                       solver_success=bool(result.success), variables=len(ids) - 1,
                       edge_factors=[dict(from_frame=i, to_frame=j, Z=z.tolist()) for i, j, z in metric_edges],
                       absolute_factors=[dict(frame=i, pose=pose_vector(m),
                                              role='fixed_continuity' if i == ids[0] else 'independent_map_observation')
                                         for i, m in anchors.items()])

    def errors(transforms):
        relative = [pose_difference(np.linalg.inv(transforms[i]) @ transforms[j], z) for i, j, z in metric_edges]
        absolute = [pose_difference(transforms[i], m) for i, m in anchors.items()]
        return dict(max_relative_translation_error=max(a for a, b in relative),
                    max_relative_rotation_error_deg=max(b for a, b in relative),
                    max_absolute_translation_error=max(a for a, b in absolute),
                    max_absolute_rotation_error_deg=max(b for a, b in absolute))

    diagnostics.update({'before_' + name: value for name, value in errors(matrices(x0)).items()})
    diagnostics.update(errors(poses))
    if (not result.success or not np.isfinite(after) or after > before + 1e-8 or
            any(not valid_transform(t) for t in poses.values())):
        diagnostics['reason'] = 'graph_not_converged'
        return GraphResult({}, diagnostics)
    if (diagnostics['max_relative_translation_error'] > config.max_relative_translation_error or
            diagnostics['max_relative_rotation_error_deg'] > config.max_relative_rotation_error_deg or
            diagnostics['max_absolute_translation_error'] > config.max_absolute_translation_error or
            diagnostics['max_absolute_rotation_error_deg'] > config.max_absolute_rotation_error_deg):
        diagnostics['reason'] = 'graph_residual_conflict'
        return GraphResult({}, diagnostics)
    diagnostics.update(accepted=True, reason='ok',
                       max_pose_change=max(pose_difference(raw[i], poses[i])[0] for i in ids),
                       raw_poses={str(i): pose_vector(raw[i]) for i in ids},
                       final_poses={str(i): pose_vector(poses[i]) for i in ids})
    return GraphResult(poses, diagnostics)
