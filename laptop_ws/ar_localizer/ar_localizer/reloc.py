import json
import math
import os
import time
from collections import OrderedDict

import cv2
import numpy as np
import torch

from . import se3
from .align import camera_height_ok

class VisualDB:
    def __init__(self, root, cache_size=300):
        self.root = root
        with open(os.path.join(root, 'meta.json')) as f:
            self.meta = json.load(f)
        self.kfs = self.meta['keyframes']
        self.retrieval = self.meta.get('retrieval', 'megaloc')
        self.T = np.array([kf['T_map_color'] for kf in self.kfs])
        self.pos = self.T[:, :3, 3]
        self.fwd = self.T[:, :3, 2]
        self.wh = (self.meta['width'], self.meta['height'])
        self.gdesc = np.load(os.path.join(root, 'global_desc.npy')).astype(np.float32)
        self._cache = OrderedDict()
        self.cache_size = cache_size

    def __len__(self):
        return len(self.kfs)

    def feats(self, i):
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        d = np.load(os.path.join(self.root, 'feats', self.kfs[i]['name'] + '.npz'))
        item = {k: d[k] for k in ('kpts', 'scores', 'desc', 'pts3d')}
        self._cache[i] = item
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return item

class Relocalizer:
    def __init__(self, db, models, cfg, camera_height=None):
        self.db = db
        self.fm = models
        self.cfg = cfg
        self.camera_height = camera_height
        self.gdesc_t = torch.from_numpy(db.gdesc).to(models.device)
        self._match_cache = OrderedDict()

    def _match_features(self, index, features):
        if index in self._match_cache:
            self._match_cache.move_to_end(index)
            return self._match_cache[index]
        tensors = self.fm.feats_from_numpy(features['kpts'], features['scores'], features['desc'], self.db.wh)
        self._match_cache[index] = tensors
        if len(self._match_cache) > 32:
            self._match_cache.popitem(last=False)
        return tensors

    def candidates(self, gd, prior_T_map_cam=None, global_search=False):
        c = self.cfg
        sims = (self.gdesc_t @ gd).cpu().numpy()
        if global_search:
            pool = np.argsort(-sims)[:c.get('global_pool', 24)].tolist()
            limit = c.get('global_candidates', 8)
            selected = pool[:min(3, limit)]
            for i in pool[len(selected):]:
                if len(selected) >= limit:
                    break
                nearby = np.linalg.norm(self.db.pos[selected] - self.db.pos[i], axis=1) < 0.7
                same_view = self.db.fwd[selected] @ self.db.fwd[i] > math.cos(math.radians(20))
                if not np.any(nearby & same_view):
                    selected.append(i)
            selected += [i for i in pool if i not in selected][:max(0, limit - len(selected))]
            return selected, sims
        order = list(np.argsort(-sims)[:c['retrieval_topk']])
        if prior_T_map_cam is not None:
            d = np.linalg.norm(self.db.pos - prior_T_map_cam[:3, 3], axis=1)
            cosang = self.db.fwd @ prior_T_map_cam[:3, 2]
            ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
            ok = (d < c['prior_radius']) & (ang < c['prior_max_angle'])
            idx = np.where(ok)[0]
            if len(idx):
                score = d[idx] / c['prior_radius'] + ang[idx] / c['prior_max_angle']
                prior = list(idx[np.argsort(score)[:c['prior_topk']]])
                order = prior + [i for i in order if i not in prior]
        seen, out = set(), []
        for i in order:
            if i not in seen:
                seen.add(i)
                out.append(int(i))
        return out[:c['max_candidates']], sims

    def _estimate_pose(self, obj, img, K, iterations):
        c = self.cfg
        result = {'ok': False, 'n_corr': len(obj), 'inliers': 0}
        if len(obj) < c['min_inliers']:
            return result
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=iterations, reprojectionError=c['ransac_px'], confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        result['inliers'] = 0 if inl is None else len(inl)
        if not ok or result['inliers'] < c['min_inliers']:
            return result
        inl = inl[:, 0]
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
        proj, _ = cv2.projectPoints(obj[inl], rvec, tvec, K, None)
        err = float(np.mean(np.linalg.norm(proj[:, 0] - img[inl], axis=1)))
        R, _ = cv2.Rodrigues(rvec)
        ratio = len(inl) / len(obj)
        T_map_cam = se3.inv_T(se3.make_T(R, tvec.ravel()))
        result.update(ok=ratio >= c['min_inlier_ratio'] and err < c['max_reproj_px'] and camera_height_ok(T_map_cam, self.camera_height), T_map_cam=T_map_cam, ratio=float(ratio), reproj_px=err, inlier_map_points=obj[inl], inlier_pixels=img[inl])
        return result

    @staticmethod
    def _recovery_quality(result, size):
        if not result['ok'] or result['inliers'] < 60 or result['ratio'] < 0.45 or result['reproj_px'] >= 2.0:
            return False
        pixels = result['inlier_pixels']
        return (len(np.unique(pixels, axis=0)) >= 60 and bool(np.all(np.ptp(pixels, axis=0) >= 0.15 * np.asarray(size))))

    @staticmethod
    def _unique_correspondences(query_ids, points, scores):
        ranked = np.lexsort((-scores, query_ids))
        sorted_ids = query_ids[ranked]
        _, first, groups = np.unique(sorted_ids, return_index=True, return_inverse=True)
        winner = ranked[first]
        residual = np.linalg.norm(points[ranked] - points[winner[groups]], axis=1)
        conflicting = (residual > 0.25) & (scores[ranked] >= scores[winner[groups]] - 0.12)
        good = np.bincount(groups, weights=conflicting, minlength=len(winner)) == 0
        return winner[good]

    def localize(self, bgr, K, prior_T_map_cam=None, recovering=False, cancelled=None):
        t0 = time.perf_counter()
        c = self.cfg
        cancelled = cancelled or (lambda: False)
        if cancelled():
            return None
        if recovering:
            prior_T_map_cam = None
        fq = self.fm.extract(bgr)
        gd = self.fm.global_desc(bgr, fq)
        cands, sims = self.candidates(gd, prior_T_map_cam, global_search=recovering)
        kq = fq['keypoints'][0].cpu().numpy()
        t_extract = time.perf_counter()
        pnp_time = 0.0
        image_size = bgr.shape[1::-1]

        def measured(result, method, candidates):
            now = time.perf_counter()
            result.update(method=method, cands=candidates, time_ms=(now - t0) * 1000, extract_ms=(t_extract - t0) * 1000, match_ms=(now - t_extract - pnp_time) * 1000, pnp_ms=pnp_time * 1000, top_sim=float(np.max(sims)))
            if recovering:
                result['recovery_quality'] = self._recovery_quality(result, image_size)
            return result

        if prior_T_map_cam is not None or recovering:
            limit = c.get('recovery_candidates', 0) if recovering else c.get('fast_candidates', 0)
            for i in cands[:limit]:
                if cancelled():
                    return None
                f = self.db.feats(i)
                fd = self._match_features(i, f)
                pairs = self.fm.match_descriptors(fq, fd)
                p3 = f['pts3d'][pairs[:, 1]]
                valid = np.isfinite(p3).all(axis=1)
                count = int(valid.sum())
                if count < max(60, c['min_inliers']):
                    continue
                t_pnp = time.perf_counter()
                fast = self._estimate_pose(p3[valid].astype(np.float64), kq[pairs[valid, 0]].astype(np.float64), K, 100)
                pnp_time += time.perf_counter() - t_pnp
                if self._recovery_quality(fast, image_size):
                    shift, turn = (0.0, 0.0) if recovering else pose_diff(prior_T_map_cam, fast['T_map_cam'])
                    if shift < 0.25 and turn < 5.0:
                        fast['best_kf'] = i
                        return measured(fast, 'descriptor', [(i, count)])

        obj, query_ids, scores, per_kf = [], [], [], []
        best_fix = None
        for i in cands:
            if cancelled():
                return None
            f = self.db.feats(i)
            fd = self._match_features(i, f)
            m, s = self.fm.match(fq, fd)
            eligible = s > c['match_min_score']
            m, s = m[eligible], s[eligible]
            p3 = f['pts3d'][m[:, 1]]
            ok = np.isfinite(p3).all(axis=1)
            per_kf.append((i, int(ok.sum())))
            obj.append(p3[ok])
            query_ids.append(m[ok, 0])
            scores.append(s[ok])
            if recovering and len(obj[-1]) >= c['min_inliers']:
                t_pnp = time.perf_counter()
                candidate = self._estimate_pose(obj[-1].astype(np.float64), kq[query_ids[-1]].astype(np.float64), K, 200)
                pnp_time += time.perf_counter() - t_pnp
                candidate['best_kf'] = i
                if self._recovery_quality(candidate, image_size):
                    return measured(candidate, 'lightglue', per_kf)
                if candidate['ok'] and (best_fix is None or candidate['inliers'] > best_fix['inliers']):
                    best_fix = candidate
        if best_fix is not None:
            return measured(best_fix, 'lightglue_single', per_kf)
        if not obj:
            return measured({'ok': False, 'n_corr': 0, 'inliers': 0}, 'lightglue', per_kf)
        obj = np.concatenate(obj).astype(np.float64)
        ids = np.concatenate(query_ids)
        selected = self._unique_correspondences(ids, obj, np.concatenate(scores))
        img = kq[ids[selected]].astype(np.float64)
        t_pnp = time.perf_counter()
        result = self._estimate_pose(obj[selected], img, K, c['ransac_iters'])
        pnp_time += time.perf_counter() - t_pnp
        if result['ok']:
            result['best_kf'] = int(cands[0])
        return measured(result, 'lightglue', per_kf)

def pose_diff(Ta, Tb):
    d = se3.inv_T(Ta) @ Tb
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(d[:3, :3]) - 1) / 2))))
    return float(np.linalg.norm(d[:3, 3])), ang
