"""Native DROID matching and fixed-map motion-only localisation."""

from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from localization.pose import PoseEstimate
from .geometry import (camera_center, coarse_disparity, motion_only, pose_vector,
                       project_world, projected_depth, visible_projection)


@dataclass(frozen=True)
class Candidate:
    pose: PoseEstimate | None
    score: float
    diagnostics: dict


@dataclass(frozen=True)
class Parameters:
    references: int = 4
    iterations: int = 4
    retry_iterations: int = 4
    moba_steps: int = 2
    recovery_hypotheses: int = 5
    virtual_zoom_min_ratio: float = 1.15
    virtual_zoom_max: float = 2.5
    cache_references: int = 24
    appearance_shortlist: int = 16
    descriptor_seed_min_matches: int = 24
    descriptor_seed_iterations: int = 8
    descriptor_seed_min_similarity: float = .42
    descriptor_seed_min_margin: float = .015
    descriptor_seed_min_inlier_fraction: float = .20
    descriptor_seed_max_error_feature_px: float = 2.0
    min_view_points: int = 40
    min_points: int = 100
    min_coverage: float = .035
    min_cells: int = 4
    min_weight: float = .05
    min_cosine: float = .10
    max_residual_feature_px: float = 1.0
    max_median_residual_px: float = 3.0
    min_condition: float = 1e-5
    temporal_min_points: int = 80
    max_window_iterations: int = 3


@dataclass
class Features:
    fmap: torch.Tensor
    net: torch.Tensor
    context: torch.Tensor


@dataclass
class QueryFrame:
    features: Features
    intrinsics: np.ndarray  # full pixels, after exactly one image resize if necessary
    textured: bool
    image: np.ndarray | None = None
    virtual_scale: float = 1.


class FixedMapSolver:
    def __init__(self, reference_map, weights=None, parameters=Parameters()):
        if not torch.cuda.is_available():
            raise RuntimeError('droid_fixed_map requires CUDA')
        root = Path(__file__).resolve().parents[2]
        native = str(root / 'droid_slam')
        if native not in sys.path:
            sys.path.insert(0, native)
        from droid_net import DroidNet
        self.reference = reference_map
        self.config = parameters
        self.parameters = asdict(parameters)
        self.h, self.w = reference_map.images.shape[1:3]
        if self.h % 8 or self.w % 8 or min(self.h, self.w) < 128:
            raise ValueError('Fixed map image geometry must be divisible by 8 and at least 128 px per side')
        self.grid_h, self.grid_w = self.h // 8, self.w // 8
        self.device = torch.device('cuda:0')
        self.network = DroidNet()
        weights = root / 'droid.pth' if weights is None else Path(weights)
        state = OrderedDict((key.replace('module.', ''), value)
                            for key, value in torch.load(weights, map_location='cpu', weights_only=True).items())
        for name in ('update.weight.2.weight', 'update.weight.2.bias', 'update.delta.2.weight', 'update.delta.2.bias'):
            state[name] = state[name][:2]
        self.network.load_state_dict(state)
        self.network.to(self.device).eval()
        self.cache = OrderedDict()
        self.retrieval = None
        self.centers = reference_map.centers
        self.rotations = Rotation.from_quat(reference_map.poses[:, 3:]).as_matrix()
        self.map_focal = np.median(reference_map.intrinsics[:, :2], axis=0)
        self.stats = dict(network_updates=0, moba_calls=0, candidates=0, accepted=0,
                          global_searches=0, descriptor_seeds=0, descriptor_seed_matches=0, refinement_retries=0,
                          temporal_edges=0, window_accepted=0, peak_cuda_mb=0.)
        self._geometry_index()

    def _geometry_index(self):
        # Sample a sparse, fixed geometry index to rank projected overlap.
        v, u = np.mgrid[0:self.h:32, 0:self.w:32]
        pixels = np.column_stack((u.ravel(), v.ravel()))
        self.world = np.stack([self.reference.lift(i, pixels)[0] for i in range(len(self.centers))])
        self.scene_depth = np.empty(len(self.centers))
        for i in range(len(self.centers)):
            distances = np.linalg.norm(self.world[i] - self.centers[i], axis=1)
            valid = np.isfinite(distances)
            self.scene_depth[i] = np.median(distances[valid]) if valid.any() else 0.

    @torch.no_grad()
    def _encode(self, images):
        tensor = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)[None].to(self.device)
        fmap, net, context = self.network.extract_features(tensor)
        return Features(fmap[0], net[0], context[0])

    def prepare(self, image_bgr, K):
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
            raise ValueError('Fixed-map query must be uint8 BGR')
        K = np.asarray(K, dtype=np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('Invalid query intrinsics')
        h, w = image_bgr.shape[:2]
        intrinsics = np.array([K[0, 0]*self.w/w, K[1, 1]*self.h/h,
                               K[0, 2]*self.w/w, K[1, 2]*self.h/h], dtype=np.float32)
        image = image_bgr if (h, w) == (self.h, self.w) else cv2.resize(image_bgr, (self.w, self.h))
        texture = np.std(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) >= 2.
        return QueryFrame(self._encode(image[None]), intrinsics, bool(texture), np.ascontiguousarray(image))

    def _reference_features(self, index):
        if index not in self.cache:
            self.cache[index] = self._encode(self.reference.images[index:index+1])
            if len(self.cache) > self.config.cache_references:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def _rank(self, vector, query_intrinsics, preferred=()):
        # Geometry uses the query K, not the D435 K. A nearby viewpoint with
        # projected coverage is more useful than time-adjacent map indexing.
        coords, depth = project_world(self.world, vector, query_intrinsics)
        visible = (np.isfinite(coords).all(axis=-1) & (depth > 0) &
                   (coords[..., 0] >= 0) & (coords[..., 0] < self.w) &
                   (coords[..., 1] >= 0) & (coords[..., 1] < self.h))
        overlap = visible.mean(axis=1)
        distance = np.linalg.norm(self.centers - camera_center(vector), axis=1)
        direction = self.rotations[:, 2] @ Rotation.from_quat(vector[3:]).as_matrix()[2]
        merit = overlap * np.exp(-3. * distance / np.maximum(self.scene_depth, .1)) * np.maximum(.05, (1.+direction)/2.)
        for i in preferred:
            if 0 <= int(i) < len(merit):
                merit[int(i)] *= 1.35
        return [int(i) for i in np.argsort(-merit) if overlap[i] >= .08 and self.scene_depth[i] > 0]

    @torch.no_grad()
    def _rank_appearance(self, query, vector, preferred):
        """Re-rank a bounded geometry shortlist by projected learned features."""
        refs = self._rank(vector, query.intrinsics, preferred)[:self.config.appearance_shortlist]
        if len(refs) <= self.config.references:
            return refs
        features, poses, disps, intrinsics, valid = self._pack(refs, [query], [vector])
        ii = torch.arange(len(refs), device=self.device)
        jj = torch.full_like(ii, len(refs))
        coords, visible, _, _ = visible_projection(poses, disps, intrinsics, ii, jj, valid)
        fmaps = torch.cat([f.fmap for f in features])[None]
        cosine = self._descriptor_agreement(fmaps, ii, jj, coords)
        score = ((cosine-.10).clamp(min=0.) * visible).mean(dim=(-1,-2))[0]
        order = score.argsort(descending=True).tolist()
        return [refs[i] for i in order]

    def _virtual_query(self, query):
        """Optical crop/scale to match reference feature scale; K remains independent."""
        if query.image is None or query.virtual_scale != 1.:
            return None
        ratio = float(np.sqrt(np.prod(self.map_focal / query.intrinsics[:2])))
        factor = min(self.config.virtual_zoom_max, ratio)
        if factor < self.config.virtual_zoom_min_ratio:
            return None
        # Zoom about the optical centre and put it at the centre of the output.
        # Reject any crop that would fabricate pixels outside the real image.
        principal = np.array([self.w/2., self.h/2.], dtype=np.float32)
        offset = principal - factor * query.intrinsics[2:]
        lower, upper = -offset/factor, (np.array([self.w-1, self.h-1])-offset)/factor
        if np.any(lower < 0) or np.any(upper > [self.w-1, self.h-1]):
            return None
        affine = np.array([[factor, 0., offset[0]], [0., factor, offset[1]]], dtype=np.float32)
        image = cv2.warpAffine(query.image, affine, (self.w, self.h), flags=cv2.INTER_LINEAR)
        K = np.r_[factor*query.intrinsics[:2], principal].astype(np.float32)
        return QueryFrame(self._encode(image[None]), K, query.textured, image, factor)

    @staticmethod
    def _descriptors(fmap):
        # Local learned descriptors retained on a denser grid; global mean
        # appearance alone cannot reliably distinguish neighbouring rooms.
        pooled = F.adaptive_avg_pool2d(fmap, (8, 12)).flatten(2).transpose(1, 2)
        return F.normalize(pooled, dim=-1)

    @torch.no_grad()
    def _retrieve(self, query, virtual=None, rectified=None):
        if self.retrieval is None:
            chunks = []
            for i in range(0, len(self.centers), 8):
                f = self._encode(self.reference.images[i:i+8]).fmap
                chunks.append(self._descriptors(f))
            self.retrieval = torch.cat(chunks)
        def similarity(frame):
            q = self._descriptors(frame.features.fmap)[0]
            sim = torch.einsum('nkd,ld->nkl', self.retrieval, q)
            values, ix = sim.max(dim=-1)
            reverse = sim.argmax(dim=-2)
            mutual = reverse.gather(-1, ix) == torch.arange(sim.shape[-2], device=self.device)
            return (mutual * (values-self.config.descriptor_seed_min_similarity).clamp(min=0.)**2).mean(dim=-1)
        scores = similarity(query)
        if virtual is not None:
            scores = torch.maximum(scores, similarity(virtual))
        ranked = scores.argsort(descending=True).tolist()
        if rectified is not None:
            rectified_rank = similarity(rectified).argsort(descending=True).tolist()
            # Keep both views of appearance: rectification is based on the last
            # observed orientation, which can become stale after a large turn.
            ranked = list(dict.fromkeys(i for pair in zip(rectified_rank, ranked) for i in pair))
        return ranked

    def _rectified_retrieval_query(self, query, relative):
        """Appearance-only virtual view halfway toward the last D435 orientation."""
        if query.image is None or relative is None:
            return None
        def matrix(values):
            fx, fy, cx, cy = values
            return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]], dtype=np.float64)
        camera = np.median(self.reference.intrinsics, axis=0)
        rotation = Rotation.from_rotvec(.5 * Rotation.from_matrix(relative.T).as_rotvec()).as_matrix()
        homography = matrix(camera) @ rotation @ np.linalg.inv(matrix(query.intrinsics))
        image = cv2.warpPerspective(query.image, homography, (self.w, self.h), flags=cv2.INTER_LINEAR)
        return QueryFrame(self._encode(image[None]), camera, query.textured)

    @torch.no_grad()
    def _descriptor_seed(self, query, ref, initial):
        """Try a motion-only seed from mutual DROID feature correspondences.

        This is a hypothesis only. It must still pass the ordinary independent
        DROID update/MoBA confirmation using multiple fixed views.
        """
        source = self._reference_features(ref).fmap[0]
        target = query.features.fmap[0]
        source = F.normalize(source, dim=0)[:, ::2, ::2].flatten(1).T
        target = F.normalize(target, dim=0).flatten(1)
        similarity = source @ target
        values, matches = similarity.topk(2, dim=-1)
        reverse = similarity.argmax(dim=0)
        mutual = reverse[matches[:, 0]] == torch.arange(len(source), device=self.device)
        disparity, depth_mask = coarse_disparity(self.reference.disps[ref])
        sampled_depth = torch.as_tensor(depth_mask[::2, ::2].ravel(), device=self.device)
        keep = (mutual & sampled_depth & (values[:, 0] >= self.config.descriptor_seed_min_similarity)
                & (values[:, 0]-values[:, 1] >= self.config.descriptor_seed_min_margin))
        count = int(keep.sum().item())
        if count < self.config.descriptor_seed_min_matches:
            return None, count
        features, poses, disps, ks, valid = self._pack([ref], [query], [initial])
        ii = torch.tensor([0], device=self.device)
        jj = torch.tensor([1], device=self.device)
        coords, visible, _, _ = visible_projection(poses, disps, ks, ii, jj, valid)
        observations = coords.clone()
        weights = torch.zeros_like(observations)
        v, u = torch.meshgrid(torch.arange(0, self.grid_h, 2, device=self.device),
                              torch.arange(0, self.grid_w, 2, device=self.device), indexing='ij')
        x, y = u.flatten()[keep], v.flatten()[keep]
        tx, ty = matches[keep, 0] % self.grid_w, matches[keep, 0] // self.grid_w
        observations[0,0,y,x] = torch.stack((tx,ty), dim=-1).float()
        weights[0,0,y,x] = values[keep,0,None].expand(-1,2)
        for _ in range(self.config.descriptor_seed_iterations):
            residual = (observations - coords).norm(dim=-1)
            robust = 1. / (1. + (residual/6.)**2)
            solve_weight = weights * (visible * robust)[...,None]
            poses = motion_only(observations, solve_weight, poses, disps, ks, ii, jj, 1)
            self.stats['moba_calls'] += 1
            if not torch.isfinite(poses).all():
                return None, count
            coords, visible, _, _ = visible_projection(poses, disps, ks, ii, jj, valid)
        # A mutual descriptor pair alone is not geometric confirmation. Reject
        # a seed with a scattered/inconsistent projected correspondence set.
        residual = (observations - coords).norm(dim=-1)
        inliers = (weights[...,0] > 0) & visible & (residual <= self.config.descriptor_seed_max_error_feature_px)
        supported = int(inliers.sum().item())
        if supported < max(self.config.descriptor_seed_min_matches, count*self.config.descriptor_seed_min_inlier_fraction):
            return None, count
        points = coords[inliers].cpu().numpy()
        coverage = cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / (self.grid_h*self.grid_w)
        if coverage < self.config.min_coverage:
            return None, count
        self.stats['descriptor_seeds'] += 1
        self.stats['descriptor_seed_matches'] += count
        return poses[0,1].cpu().numpy(), count

    def _record_peak(self):
        self.stats['peak_cuda_mb'] = max(self.stats['peak_cuda_mb'], torch.cuda.max_memory_allocated(self.device)/1024**2)

    def _pack(self, references, queries, vectors):
        features = [self._reference_features(i) for i in references] + [q.features for q in queries]
        poses = np.vstack([self.reference.poses[references], np.asarray(vectors)])
        intrinsics = np.vstack([self.reference.intrinsics[references], [q.intrinsics for q in queries]]) / 8.
        disps, valid = zip(*(coarse_disparity(self.reference.disps[i]) for i in references))
        depth_shape = (len(queries), self.grid_h, self.grid_w)
        disps = np.concatenate([np.stack(disps), np.ones(depth_shape, dtype=np.float32)])
        valid = np.concatenate([np.stack(valid), np.zeros(depth_shape, dtype=bool)])
        def cuda(a, dtype=torch.float32):
            return torch.as_tensor(a, dtype=dtype, device=self.device)[None]
        return (features, cuda(poses), cuda(disps), cuda(intrinsics), cuda(valid, torch.bool))

    def _descriptor_agreement(self, fmaps, ii, jj, coordinates):
        safe = coordinates[0].clone()
        safe[..., 0] = safe[..., 0] * 2. / (self.grid_w-1) - 1.
        safe[..., 1] = safe[..., 1] * 2. / (self.grid_h-1) - 1.
        sampled = F.grid_sample(fmaps[0, jj], safe, align_corners=True)
        return F.cosine_similarity(fmaps[0, ii], sampled, dim=1)[None]

    @torch.no_grad()
    def _optimize(self, features, poses, disps, intrinsics, valid, ii, jj, fixedp, steps, optimize_edges=None):
        from modules.corr import CorrBlock
        from geom.projective_ops import coords_grid
        fmaps = torch.cat([f.fmap for f in features])[None]
        net = torch.cat([f.net for f in features])[None, ii].contiguous()
        context = torch.cat([f.context for f in features])[None, ii].contiguous()
        corr = CorrBlock(fmaps[:, ii], fmaps[:, jj], num_levels=4, radius=3)
        coords, visible, _, _ = visible_projection(poses, disps, intrinsics, ii, jj, valid)
        base = coords_grid(self.grid_h, self.grid_w, device=self.device)
        target = coords.clone()
        for _ in range(steps):
            flow = torch.cat((coords-base, target-coords), dim=-1).permute(0, 1, 4, 2, 3).clamp(-64., 64.)
            net, delta, weight = self.network.update(net, context, corr(coords), flow)
            self.stats['network_updates'] += 1
            target = coords + delta.float()
            in_bounds = (torch.isfinite(target).all(dim=-1) & (target[..., 0] >= 0) &
                         (target[..., 0] <= self.grid_w-1) & (target[..., 1] >= 0) &
                         (target[..., 1] <= self.grid_h-1))
            weight = torch.nan_to_num(weight.float(), nan=0., posinf=0., neginf=0.)
            weight = weight * (visible & in_bounds)[..., None]
            target = torch.where(in_bounds[..., None], target, coords)
            # A geometrically ranked extra view confirms the final pose but
            # never participates in estimating it. Its learned observations
            # are retained for independent validation.
            if optimize_edges is None:
                solve_weight = weight
            else:
                solve_weight = weight * optimize_edges[None, :, None, None, None]
            poses = motion_only(target, solve_weight, poses, disps, intrinsics, ii, jj, fixedp, self.config.moba_steps)
            self.stats['moba_calls'] += self.config.moba_steps
            if not torch.isfinite(poses).all():
                return None
            coords, visible, _, _ = visible_projection(poses, disps, intrinsics, ii, jj, valid)
        cosine = self._descriptor_agreement(fmaps, ii, jj, coords)
        residual = (target - coords).norm(dim=-1)
        return poses, coords, visible, weight.mean(dim=-1), cosine, residual

    def _quality(self, optimized, disps, intrinsics, ii, jj, fixedp, destination, refs, held_out=None):
        from lietorch import SE3
        from geom.projective_ops import projective_transform
        config = self.config
        poses, coords, visible, weight, cosine, residual = optimized
        # Restrict validation to *absolute* map→query observations. Learned
        # weight and direct feature agreement are independent of MoBA residual.
        edges = (jj == destination) & (ii < fixedp)
        accepted = (visible & (weight >= config.min_weight) & (cosine >= config.min_cosine)
                    & (residual <= config.max_residual_feature_px))[:, edges]
        counts = accepted[0].sum(dim=(-1, -2)).cpu().numpy()
        map_edges = ii[edges].cpu().tolist()
        used = [refs[i] for i, count in zip(map_edges, counts) if count >= config.min_view_points]
        good_edges = torch.as_tensor(counts >= config.min_view_points, device=self.device)
        accepted &= good_edges[None, :, None, None]
        selected = coords[:, edges][accepted].cpu().numpy()
        support = len(selected)
        coverage = 0.
        cells = 0
        if support >= 3:
            coverage = float(cv2.contourArea(cv2.convexHull(selected.astype(np.float32)))) / (self.grid_h*self.grid_w)
            tiles = np.clip((selected / [self.grid_w, self.grid_h] * 4).astype(int), 0, 3)
            cells = len(np.unique(tiles, axis=0))
        med_error = float(residual[:, edges][accepted].median().item()*8.) if support else None
        med_cosine = float(cosine[:, edges][accepted].median().item()) if support else None
        med_weight = float(weight[:, edges][accepted].median().item()) if support else None
        condition = 0.
        if support >= config.min_points:
            _, _, (_, jacobian, _) = projective_transform(SE3(poses), disps, intrinsics, ii[edges], jj[edges], jacobian=True)
            jac = jacobian[accepted].reshape(-1, 6)
            # Normalise each coordinate's sensitivity before detecting a rank loss.
            normalised = jac / jac.norm(dim=0).clamp(min=1e-9)
            eigen = torch.linalg.eigvalsh(normalised.T @ normalised).cpu().numpy()
            condition = float(max(0., eigen[0]) / max(1e-9, eigen[-1]))
        reason = 'ok'
        if len(used) < 2 or support < config.min_points:
            reason = 'insufficient_dense_support'
        elif coverage < config.min_coverage or cells < config.min_cells:
            reason = 'insufficient_spatial_coverage'
        elif held_out is not None and held_out not in used:
            reason = 'independent_view_unconfirmed'
        elif condition < config.min_condition:
            reason = 'degenerate_geometry'
        elif med_error > config.max_median_residual_px:
            reason = 'dense_residual_too_large'
        diag = dict(reason=reason, reference_ids=used, attempted_reference_ids=refs,
                    view_support=counts.tolist(), dense_observations=int(support), coverage=coverage,
                    occupied_cells=cells, median_residual_px=med_error, median_feature_cosine=med_cosine,
                    median_confidence=med_weight, geometry_condition=condition, held_out_reference_id=held_out)
        if reason != 'ok':
            return Candidate(None, 0., diag)
        vector = poses[0, destination].cpu().numpy()
        if not np.isfinite(vector).all() or abs(np.linalg.norm(vector[3:])-1.) > .01:
            diag['reason'] = 'nonfinite_or_invalid_pose'
            return Candidate(None, 0., diag)
        r = Rotation.from_quat(vector[3:]).as_matrix()
        pose = PoseEstimate.from_camera_pose(camera_center(vector), r.T, 'droid_fixed_map')
        score = float(support * np.sqrt(coverage) * med_cosine * med_weight / (1. + med_error/8.))
        return Candidate(pose, score, diag)

    def _candidate(self, query, vector, reference_ids, source, appearance=False):
        self.stats['candidates'] += 1
        ranked = self._rank_appearance(query, vector, reference_ids) if appearance else self._rank(vector, query.intrinsics, reference_ids)
        refs = ranked[:self.config.references]
        if len(refs) < 2:
            return Candidate(None, 0., dict(reason='insufficient_visible_references', reference_ids=refs, initialization=source))
        packed = self._pack(refs, [query], [vector])
        features, poses, disps, intrinsics, valid = packed
        m = len(refs)
        ii = torch.arange(m, device=self.device)
        jj = torch.full_like(ii, m)
        held_out = refs[-1]
        optimized = self._optimize(*packed, ii, jj, m, self.config.iterations, optimize_edges=(ii != m-1))
        self._record_peak()
        if optimized is None:
            return Candidate(None, 0., dict(reason='nonfinite_solver', reference_ids=refs, initialization=source))
        candidate = self._quality(optimized, disps, intrinsics, ii, jj, m, m, refs, held_out)
        # Continue once only when multi-view support, coverage, held-out view
        # and conditioning all passed, and residual is the sole failed gate.
        # A weakly supported wrong place must not be iteratively reinforced.
        previous_reason = candidate.diagnostics['reason']
        if candidate.pose is None and previous_reason == 'dense_residual_too_large':
            self.stats['refinement_retries'] += 1
            retry = self._optimize(features, optimized[0], disps, intrinsics, valid, ii, jj, m,
                                   self.config.retry_iterations, optimize_edges=(ii != m-1))
            if retry is not None:
                candidate = self._quality(retry, disps, intrinsics, ii, jj, m, m, refs, held_out)
            candidate.diagnostics['prior_refinement_reason'] = previous_reason
        self._record_peak()
        candidate.diagnostics['initialization'] = source
        candidate.diagnostics['query_virtual_scale'] = query.virtual_scale
        candidate.diagnostics['query_intrinsics_full_px'] = query.intrinsics.tolist()
        candidate.diagnostics['residual_unit'] = 'virtual_query_px' if query.virtual_scale != 1. else 'working_query_px'
        if query.virtual_scale != 1.:
            candidate = Candidate(candidate.pose, candidate.score / query.virtual_scale**2, candidate.diagnostics)
        if candidate.pose is not None:
            self.stats['accepted'] += 1
        return candidate

    @torch.no_grad()
    def localize(self, query, prior, reference_ids=(), global_search=False):
        if not query.textured:
            return [Candidate(None, 0., dict(reason='empty_query', reference_ids=[]))]
        results = []
        vectors = []
        virtual = None
        if prior is not None:
            vector = pose_vector(prior)
            vectors.append(vector)
            results.append(self._candidate(query, vector, reference_ids, 'prior'))
            if results[-1].pose is None:
                results.append(self._candidate(query, vector, reference_ids, 'prior_appearance', appearance=True))
            if results[-1].pose is None:
                virtual = self._virtual_query(query)
                if virtual is not None:
                    results.append(self._candidate(virtual, vector, reference_ids, 'prior_virtual', appearance=True))
        if global_search:
            self.stats['global_searches'] += 1
            if virtual is None:
                virtual = self._virtual_query(query)
            # Transfer the observed Romanov-to-reference orientation relationship
            # from the last confirmed place. D435 and Romanov need not face the
            # same direction even when their centres are close.
            relative = None
            last_ref = None
            if prior is not None and reference_ids:
                available = [int(i) for i in reference_ids if 0 <= int(i) < len(self.centers)]
                if available:
                    last_ref = min(available, key=lambda i: np.linalg.norm(self.centers[i]-prior.center))
                    relative = prior.rotation @ self.rotations[last_ref].T
            rectified = self._rectified_retrieval_query(query, relative)
            for i in self._retrieve(query, virtual, rectified):
                vector = self.reference.poses[i].astype(np.float32)
                if relative is not None:
                    rotation = relative @ self.rotations[i]
                    vector = np.r_[-rotation @ self.centers[i], Rotation.from_matrix(rotation).as_quat()].astype(np.float32)
                # Avoid spending recovery hypotheses on the same camera place.
                if any(np.linalg.norm(camera_center(v)-self.centers[i]) < .15*self.scene_depth[i]
                       and abs(np.dot(v[3:], vector[3:])) > .97 for v in vectors):
                    continue
                vectors.append(vector)
                retrieval_query = virtual or query
                seeded, match_count = self._descriptor_seed(retrieval_query, i, vector)
                candidate = self._candidate(retrieval_query, vector if seeded is None else seeded, [i],
                                            'droid_retrieval', appearance=True)
                candidate.diagnostics['retrieval_reference_id'] = int(i)
                candidate.diagnostics['descriptor_seed_matches'] = match_count
                candidate.diagnostics['descriptor_seed_confirmed'] = seeded is not None
                candidate.diagnostics['rectified_retrieval'] = rectified is not None
                candidate.diagnostics['relative_orientation_reference_id'] = last_ref
                results.append(candidate)
                if len(results) >= self.config.recovery_hypotheses:
                    break
        return results or [Candidate(None, 0., dict(reason='no_initial_hypothesis', reference_ids=[]))]

    @torch.no_grad()
    def refine_window(self, previous_query, previous_candidate, current_query, current_candidate):
        diagnostic = dict(accepted=False, temporal_edges=0, reason='window_unavailable')
        prior, current = previous_candidate.pose, current_candidate.pose
        if prior is None or current is None:
            return previous_candidate, current_candidate, diagnostic
        # Union accepted map references, capped to bound the absolute edges.
        refs = sorted(set(previous_candidate.diagnostics['reference_ids']) | set(current_candidate.diagnostics['reference_ids']))
        held = [c.diagnostics.get('held_out_reference_id') for c in (previous_candidate, current_candidate)]
        if len(refs) < 2 or any(i is None or i not in c.diagnostics['reference_ids']
                               for i, c in zip(held, (previous_candidate, current_candidate))):
            diagnostic['reason'] = 'window_independent_view_missing'
            return previous_candidate, current_candidate, diagnostic
        m = len(refs)
        queries = [previous_query, current_query]
        packed = self._pack(refs, queries, [pose_vector(prior), pose_vector(current)])
        features, poses, disps, intrinsics, valid = packed
        # Infer temporal depth from previous frame's solved map views only;
        # preserve its independently checked view outside the temporal solve.
        previous_views = set(previous_candidate.diagnostics['reference_ids']) - {held[0]}
        depth_valid = valid.clone()
        for index, ref in enumerate(refs):
            if ref not in previous_views:
                depth_valid[:, index] = False
        depth, support = projected_depth(poses, disps, intrinsics, m, depth_valid, m)
        if support.sum().item() < self.config.temporal_min_points:
            diagnostic['reason'] = 'insufficient_projected_depth'
            return previous_candidate, current_candidate, diagnostic
        disps[:, m] = depth
        valid[:, m] = support
        # Absolute factors for each query from its independently accepted views;
        # the previous→current factor couples both unknown poses in MoBA.
        edges = [(refs.index(i), j) for j, candidate in ((m, previous_candidate), (m+1, current_candidate))
                 for i in candidate.diagnostics['reference_ids']]
        edges.append((m, m+1))
        ii, jj = (torch.tensor(x, device=self.device) for x in zip(*edges))
        _, visible, _, _ = visible_projection(poses, disps, intrinsics, ii, jj, valid)
        if visible[0, -1].sum().item() < self.config.temporal_min_points:
            diagnostic['reason'] = 'insufficient_temporal_overlap'
            return previous_candidate, current_candidate, diagnostic
        solve_edges = ~(((ii == refs.index(held[0])) & (jj == m)) |
                        ((ii == refs.index(held[1])) & (jj == m+1)))
        optimized = self._optimize(*packed, ii, jj, m, self.config.max_window_iterations,
                                   optimize_edges=solve_edges)
        self._record_peak()
        diagnostic['temporal_edges'] = 1
        self.stats['temporal_edges'] += 1
        if optimized is None:
            diagnostic['reason'] = 'nonfinite_window'
            return previous_candidate, current_candidate, diagnostic
        _, _, visible, confidence, cosine, residual = optimized
        temporal = (visible[0, -1] & (confidence[0, -1] >= self.config.min_weight)
                    & (cosine[0, -1] >= self.config.min_cosine)
                    & (residual[0, -1] <= self.config.max_residual_feature_px))
        diagnostic['temporal_support'] = int(temporal.sum().item())
        if diagnostic['temporal_support'] < self.config.temporal_min_points:
            diagnostic['reason'] = 'weak_temporal_factor'
            return previous_candidate, current_candidate, diagnostic
        refined = [self._quality(optimized, disps, intrinsics, ii, jj, m, j, refs, holdout)
                   for j, holdout in zip((m, m+1), held)]
        for before, after in zip((previous_candidate, current_candidate), refined):
            if after.pose is None or after.score < .7*before.score:
                diagnostic['reason'] = 'window_map_confirmation_degraded'
                return previous_candidate, current_candidate, diagnostic
            # Candidate residuals belong to the image on which they were
            # measured. Convert a virtual crop's pixel error to the original
            # working query pixels for the window comparison only.
            before_error = before.diagnostics['median_residual_px'] / before.diagnostics.get('query_virtual_scale', 1.)
            if after.diagnostics['median_residual_px'] > before_error + 2.:
                diagnostic['reason'] = 'window_map_residual_degraded'
                return previous_candidate, current_candidate, diagnostic
        for after, q in zip(refined, queries):
            after.diagnostics.update(query_virtual_scale=1., query_intrinsics_full_px=q.intrinsics.tolist(),
                                     residual_unit='working_query_px')
        diagnostic.update(accepted=True, reason='ok')
        self.stats['window_accepted'] += 1
        return refined[0], refined[1], diagnostic
